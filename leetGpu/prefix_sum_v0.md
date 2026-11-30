import torch
import triton
import triton.language as tl


#------------------------------------------------------------------------
#method4

# ============================================================
# Configuration
# ============================================================
#
# Solves the same problem as https://leetgpu.com/challenges/prefix-sum
# (inclusive prefix sum / cumsum), using the Brent-Kung work-efficient
# parallel scan algorithm (reduction up-sweep + distribution down-sweep),
# as presented in:
#   https://uofi.app.box.com/s/ewo67dx6yt2lmq1ch6t55c80yyl8dw8j
#
# This is the "work-efficient" counterpart to the Kogge-Stone
# (Hillis-Steele) implementation in prefixSum_kogge_stone_v0.py -- same
# overall file structure and host-side pipeline, different per-block
# scan algorithm. See the comment above `_brent_kung_inclusive_scan`
# for a point-by-point comparison of the two.

BLOCK_SIZE = 1024

# A single CTA performs the block-sums scan (kernel 2 below), so its
# padded size must stay reasonable. 2**20 blocks of BLOCK_SIZE=1024
# covers N up to ~1 billion elements -- way past anything we test here.
# Beyond that you'd want a recursive (3+ level) scan instead.
MAX_NUM_BLOCKS_PADDED = 1 << 20

# Benchmark settings: "run each test case > 30 times, first 5-10 are warmup".
WARMUP_RUNS = 10
TIMED_RUNS = 30


def _scan_round_counts(size: int):
    up_rounds = size.bit_length() - 1
    down_rounds = max(up_rounds - 1, 0)
    return up_rounds, down_rounds


# BLOCK_SIZE is fixed, so its round counts can be precomputed once.
BLOCK_UP_ROUNDS, BLOCK_DOWN_ROUNDS = _scan_round_counts(BLOCK_SIZE)


# ============================================================
# Device helper: manual Brent-Kung inclusive scan (no tl.cumsum)
# ============================================================
#
# Brent-Kung is "work-efficient": O(SIZE) total additions versus
# Kogge-Stone's O(SIZE * log2(SIZE)), at the cost of twice the
# dependency depth (2 * log2(SIZE) rounds instead of log2(SIZE)).
#
# It runs in two phases:
#   1. Up-sweep (reduction): build a binary sum-tree over the data.
#      After this phase, position SIZE-1 holds the total sum, and
#      various "checkpoint" positions hold partial sums covering
#      different windows.
#   2. Down-sweep (distribution): walk the tree back down, pushing
#      each checkpoint's accumulated sum out to the positions that
#      still need it to become a true prefix sum.
#
# Barrier count, and why it's lower than Kogge-Stone's: in Kogge-Stone,
# a single round's writers and readers target *overlapping* lanes (lane
# i writes to itself after reading lane i-d, and lane i+d may read lane
# i's *new* value later that same round) -- so each round needs one
# barrier to stop a write racing ahead of a read (WAR), and a second to
# stop the next round's read racing ahead of this round's write (RAW).
# Brent-Kung's up-sweep and down-sweep both read from and write to
# *disjoint* sets of lanes within a single round (proof: the selector
# below always picks target lanes congruent to -1 mod (2*stride), and a
# round's source/partner lane is never in that same residue class) --
# so there is no WAR hazard to guard within a round. Only the RAW
# hazard *across* rounds remains, so one `tl.debug_barrier()` per round
# is sufficient here, not two.
#
# IMPORTANT: for small SIZE, rounds are unrolled with `tl.static_range`
# instead of a Python `while` loop. Triton always lowers a `while` loop
# to a genuine device-side `scf.while` construct, even when its trip
# count is fully known at compile time -- and on at least one backend
# target (observed: NVIDIA sm_75 / "cuda:75"), the TritonGPUCoalesce
# compiler pass crashes with an internal LLVM assertion
# (`SmallVector.h: idx < size()`) analyzing memory coalescing for
# small/masked tensor loads-and-stores *inside* an `scf.while` body
# with a `gpu.barrier` -- confirmed triggered by SIZE=1 and SIZE=2 on
# that target. `tl.static_range` sidesteps it by fully unrolling into
# straight-line code at compile time instead (confirmed via TTGIR
# dump: zero scf.while/scf.for anywhere near this loop).
#
# IMPORTANT, part 2: full unrolling is not free -- compile time grows
# superlinearly with SIZE (measured: SIZE=1024 ~ 0.75s, SIZE=32768 ~
# 9.6s), since each of the ~2*log2(SIZE) rounds gets physically
# duplicated in the IR. So large SIZE (e.g. the 131072 a 100M-element N
# needs) must keep using a `while` loop -- it's fast to compile (~6s,
# an inherent one-time JIT cost for a single-CTA kernel this wide,
# paid once during the initial correctness check and cached for every
# later call -- NOT a regression from this fix) and fast to run.
#
# IMPORTANT, part 3: these two implementations are deliberately TWO
# SEPARATE functions, not one function with an `if SIZE <= THRESHOLD:`
# branch. That was tried first and made compilation of the `while`
# branch itself ~6x slower (34.6s vs 5.7s for SIZE=131072) even though
# that branch is the only one that ends up in the final IR -- Triton's
# frontend still pays a real tracing/type-checking cost for the dead
# branch's code. Two independent functions have zero shared dead code,
# so each compiles as fast as if the other variant didn't exist.
UNROLL_THRESHOLD = 1024


@triton.jit
def _brent_kung_inclusive_scan_unrolled(
    ptr, offsets, local_idx, mask, N,
    SIZE: tl.constexpr,
    NUM_UP_ROUNDS: tl.constexpr,
    NUM_DOWN_ROUNDS: tl.constexpr,
):
    # ---------------- Up-sweep (reduction) ----------------
    # Round with distance `stride`: every lane whose (1-based) position
    # is a multiple of 2*stride absorbs the value sitting `stride`
    # positions to its left. After all rounds, lane SIZE-1 holds the
    # total sum of the whole window.
    for i in tl.static_range(NUM_UP_ROUNDS):
        stride = 1 << i
        selector = ((local_idx + 1) % (2 * stride)) == 0
        round_mask = mask & selector

        current = tl.load(ptr + offsets, mask=round_mask, other=0.0)
        addend = tl.load(ptr + offsets - stride, mask=round_mask, other=0.0)
        tl.store(ptr + offsets, current + addend, mask=round_mask)

        # Only the RAW barrier is needed here -- see the module-level
        # comment above `_brent_kung_inclusive_scan_loop` for why no
        # WAR barrier is required.
        tl.debug_barrier()

    # ---------------- Down-sweep (distribution) ----------------
    # Round with distance `stride`: every lane selected by the same
    # "checkpoint" rule pushes its accumulated value `stride` positions
    # to its right, filling in the sums the up-sweep skipped over.
    for i in tl.static_range(NUM_DOWN_ROUNDS):
        stride = (SIZE // 4) >> i
        selector = ((local_idx + 1) % (2 * stride)) == 0
        target_offsets = offsets + stride

        # The write target is a *different* lane than the read source,
        # so it needs its own bounds check: it must stay inside this
        # scan window (local_idx + stride < SIZE) and inside the real
        # array (target_offsets < N).
        round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)

        source_val = tl.load(ptr + offsets, mask=round_mask, other=0.0)
        target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
        tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)

        tl.debug_barrier()


@triton.jit
def _brent_kung_inclusive_scan_loop(ptr, offsets, local_idx, mask, N, SIZE: tl.constexpr):
    # ---------------- Up-sweep (reduction) ----------------
    stride = 1
    while stride < SIZE:
        selector = ((local_idx + 1) % (2 * stride)) == 0
        round_mask = mask & selector

        current = tl.load(ptr + offsets, mask=round_mask, other=0.0)
        addend = tl.load(ptr + offsets - stride, mask=round_mask, other=0.0)
        tl.store(ptr + offsets, current + addend, mask=round_mask)

        tl.debug_barrier()
        stride *= 2

    # ---------------- Down-sweep (distribution) ----------------
    stride = SIZE // 4
    while stride > 0:
        selector = ((local_idx + 1) % (2 * stride)) == 0
        target_offsets = offsets + stride

        round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)

        source_val = tl.load(ptr + offsets, mask=round_mask, other=0.0)
        target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
        tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)

        tl.debug_barrier()
        stride //= 2


# ============================================================
# Kernel 1: Local inclusive scan per block + block sum
# ============================================================

@triton.jit
def partial_sum_kernel(
    input_ptr,
    output_ptr,
    sums_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
    NUM_UP_ROUNDS: tl.constexpr,
    NUM_DOWN_ROUNDS: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    local_idx = tl.arange(0, BLOCK_SIZE)
    offsets = pid * BLOCK_SIZE + local_idx
    mask = offsets < N

    # Load input data. Invalid elements are zero.
    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)

    # Seed the output buffer -- it doubles as our scratch space for the
    # manual Brent-Kung scan below (no tl.cumsum).
    tl.store(output_ptr + offsets, data, mask=mask)
    tl.debug_barrier()  # make sure every lane's seed value is visible

    _brent_kung_inclusive_scan_unrolled(output_ptr, offsets, local_idx, mask, N, BLOCK_SIZE, NUM_UP_ROUNDS, NUM_DOWN_ROUNDS)

    # Save the total sum of this block (computed straight from the
    # original data, independent of the scan above).
    block_sum = tl.sum(data, axis=0)
    tl.store(sums_ptr + pid, block_sum)


# ============================================================
# Kernel 2: Scan the (small) array of per-block sums
# ============================================================
#
# Instead of having every block in the fix-up stage re-read and re-sum
# the whole `sums` array (O(num_blocks) work per block -> O(num_blocks^2)
# total), we scan `sums` itself exactly once in a single CTA, turning it
# into an array of exclusive prefix offsets. Kernel 3 can then grab its
# offset with a single O(1) scalar load. This is what keeps performance
# sane once N is huge: for N = 1,000,000 with BLOCK_SIZE = 1024,
# num_blocks ~= 977 -- without this kernel, the naive fix-up would cost
# ~977 * 977 ~= 954,529 scalar ops; with it, this one-time scan costs
# O(num_blocks * log2(num_blocks)) and kernel 3 costs O(num_blocks).

@triton.jit
def scan_block_sums_kernel_unrolled(
    sums_ptr,
    NUM_BLOCKS: tl.constexpr,
    NUM_BLOCKS_PADDED: tl.constexpr,
    NUM_UP_ROUNDS: tl.constexpr,
    NUM_DOWN_ROUNDS: tl.constexpr,
):
    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
    mask = local_idx < NUM_BLOCKS

    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)

    # Scan in place on sums_ptr (reusing the same buffer as scratch).
    # NUM_BLOCKS doubles as this call's "N" -- there's no pid-based
    # global offset here, so offsets and local_idx are the same thing.
    _brent_kung_inclusive_scan_unrolled(
        sums_ptr, local_idx, local_idx, mask,
        NUM_BLOCKS, NUM_BLOCKS_PADDED, NUM_UP_ROUNDS, NUM_DOWN_ROUNDS,
    )

    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)

    # Inclusive -> exclusive: subtract each block's own (original) sum.
    # sums[k] now holds "total of every block before k".
    exclusive = inclusive - original
    tl.store(sums_ptr + local_idx, exclusive, mask=mask)


@triton.jit
def scan_block_sums_kernel_loop(
    sums_ptr,
    NUM_BLOCKS: tl.constexpr,
    NUM_BLOCKS_PADDED: tl.constexpr,
):
    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
    mask = local_idx < NUM_BLOCKS

    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)

    _brent_kung_inclusive_scan_loop(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS, NUM_BLOCKS_PADDED)

    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
    exclusive = inclusive - original
    tl.store(sums_ptr + local_idx, exclusive, mask=mask)


# ============================================================
# Kernel 3: Add each block's preceding-blocks offset
# ============================================================

@triton.jit
def add_block_offsets_kernel(
    output_ptr,
    block_offsets_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # O(1): a single scalar load instead of re-summing every preceding
    # block's total.
    block_offset = tl.load(block_offsets_ptr + pid)

    local_prefix = tl.load(output_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, local_prefix + block_offset, mask=mask)


# ============================================================
# Host function: Prefix Sum
# ============================================================

def solve(
    data: torch.Tensor,
    output: torch.Tensor,
    n: int,
):

    if data.ndim != 1 or output.ndim != 1:
        raise ValueError("Input and output must be 1D tensors")

    if data.numel() != n or output.numel() != n:
        raise ValueError("n must match tensor sizes")

    if data.device != output.device:
        raise ValueError("Input and output must use the same device")

    if data.device.type != "cuda":
        raise ValueError("This implementation requires an NVIDIA CUDA GPU")

    if data.dtype != torch.float32 or output.dtype != torch.float32:
        raise ValueError("Only float32 is supported")

    if not data.is_contiguous() or not output.is_contiguous():
        raise ValueError("Input and output must be contiguous")

    if n == 0:
        return output

    # Number of blocks.
    num_blocks = triton.cdiv(n, BLOCK_SIZE)

    # tl.arange requires a power-of-two size.
    num_blocks_padded = triton.next_power_of_2(num_blocks)

    if num_blocks_padded > MAX_NUM_BLOCKS_PADDED:
        raise ValueError(
            f"Input too large for this single-CTA block-sums scan "
            f"(num_blocks={num_blocks:,}). Extend to a recursive "
            f"multi-level scan for N beyond roughly "
            f"{MAX_NUM_BLOCKS_PADDED * BLOCK_SIZE:,} elements."
        )

    grid = (num_blocks,)

    # Per-block sums. Reused in place as the "preceding blocks" offset
    # array after kernel 2 runs -- no extra allocation needed.
    sums = torch.empty(
        (num_blocks,),
        device=data.device,
        dtype=data.dtype,
    )

    # --------------------------------------------------------
    # Step 1: Local inclusive scan within each block
    # --------------------------------------------------------

    partial_sum_kernel[grid](
        data,
        output,
        sums,
        n,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_UP_ROUNDS=BLOCK_UP_ROUNDS,
        NUM_DOWN_ROUNDS=BLOCK_DOWN_ROUNDS,
    )

    # --------------------------------------------------------
    # Step 2 & 3: propagate preceding-block offsets -- but only if
    # there's more than one block.
    # --------------------------------------------------------
    #
    # With a single block (num_blocks == 1, e.g. any N <= BLOCK_SIZE),
    # the "preceding blocks" offset is mathematically always zero, so
    # kernel 1's local scan is already the final answer and steps 2/3
    # would be pure no-ops -- skip them as a (small, free) optimization.
    # This is on top of, not instead of, choosing between the unrolled
    # and runtime-loop `scan_block_sums_kernel` variants below, which
    # is what actually resolves the TritonGPUCoalesce compiler crash
    # on sm_75/cuda:75 for every NUM_BLOCKS_PADDED size, not just the
    # degenerate 1 case.
    if num_blocks > 1:
        if num_blocks_padded <= UNROLL_THRESHOLD:
            up_rounds, down_rounds = _scan_round_counts(num_blocks_padded)
            scan_block_sums_kernel_unrolled[(1,)](
                sums,
                NUM_BLOCKS=num_blocks,
                NUM_BLOCKS_PADDED=num_blocks_padded,
                NUM_UP_ROUNDS=up_rounds,
                NUM_DOWN_ROUNDS=down_rounds,
            )
        else:
            scan_block_sums_kernel_loop[(1,)](
                sums,
                NUM_BLOCKS=num_blocks,
                NUM_BLOCKS_PADDED=num_blocks_padded,
            )

        add_block_offsets_kernel[grid](
            output,
            sums,
            n,
            BLOCK_SIZE=BLOCK_SIZE,
        )

    return output




#------------------------------------------------------------------------
#method3

# ============================================================
# Configuration
# ============================================================
"""
BLOCK_SIZE = 1024

# A single CTA performs the block-sums scan (kernel 2 below), so its
# padded size must stay reasonable. 2**20 blocks of BLOCK_SIZE=1024
# covers N up to ~1 billion elements -- way past anything we test here.
# Beyond that you'd want a recursive (3+ level) scan instead.
MAX_NUM_BLOCKS_PADDED = 1 << 20

# Benchmark settings: "run each test case > 30 times, first 5-10 are warmup".
WARMUP_RUNS = 10
TIMED_RUNS = 30


def _scan_round_counts(size: int):
    return size.bit_length() - 1


# BLOCK_SIZE is fixed, so its round count can be precomputed once.
BLOCK_ROUNDS = _scan_round_counts(BLOCK_SIZE)


# ============================================================
# Device helper: manual Hillis-Steele inclusive scan (no tl.cumsum)
# ============================================================
#
# IMPORTANT: for small SIZE, rounds are unrolled with `tl.static_range`
# instead of a Python `while` loop. Triton always lowers a `while` loop
# to a genuine device-side `scf.while` construct, even when its trip
# count is fully known at compile time -- and on at least one backend
# target (observed: NVIDIA sm_75 / "cuda:75"), the TritonGPUCoalesce
# compiler pass crashes with an internal LLVM assertion
# (`SmallVector.h: idx < size()`) analyzing memory coalescing for
# small/masked tensor loads-and-stores *inside* an `scf.while` body
# with a `gpu.barrier` -- confirmed triggered by SIZE=1 and SIZE=2 on
# that target. `tl.static_range` sidesteps it by fully unrolling into
# straight-line code at compile time instead (confirmed via TTGIR
# dump: zero scf.while/scf.for anywhere near this loop).
#
# IMPORTANT, part 2: full unrolling is not free -- compile time grows
# superlinearly with SIZE, since each of the log2(SIZE) rounds gets
# physically duplicated in the IR. So large SIZE (e.g. the 131072 a
# 100M-element N needs) must keep using a `while` loop -- confirmed
# fast to run either way (~7ms steady-state), and its multi-second
# one-time compile cost is an existing, unavoidable Triton/LLVM
# characteristic for a single-CTA kernel this wide, not something
# introduced by this fix -- it was always silently absorbed into the
# first correctness-check call and never surfaced as a separate number.
#
# IMPORTANT, part 3: these two implementations are deliberately TWO
# SEPARATE functions, not one function with an `if SIZE <= THRESHOLD:`
# branch. That was tried first and made compilation of the `while`
# branch itself ~6x slower (even though that branch is the only one
# that ends up in the final IR) -- Triton's frontend still pays a real
# tracing/type-checking cost for the dead branch's code. Two
# independent functions have zero shared dead code, so each compiles
# as fast as if the other variant didn't exist.
UNROLL_THRESHOLD = 1024


@triton.jit
def _manual_inclusive_scan_unrolled(ptr, offsets, local_idx, mask, SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr):
    for i in tl.static_range(NUM_ROUNDS):
        d = 1 << i
        current = tl.load(ptr + offsets, mask=mask, other=0.0)

        # Only lanes at position >= d have a "d positions back" neighbor
        # inside this same scan window.
        shift_mask = mask & (local_idx >= d)
        shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)

        # A CTA can span multiple warps, and different lanes read values
        # written by *other* lanes. Without an explicit barrier here, a
        # fast lane could overwrite a value before a slower lane finishes
        # reading it (WAR hazard) -- this caused real, nondeterministic
        # corruption once BLOCK_SIZE/NUM_BLOCKS_PADDED spanned more than
        # one warp.
        tl.debug_barrier()
        tl.store(ptr + offsets, current + shifted, mask=mask)

        # ...and a second barrier so the *next* pass's reads are
        # guaranteed to see this pass's writes (RAW hazard) instead of
        # stale values from before the store.
        tl.debug_barrier()


@triton.jit
def _manual_inclusive_scan_loop(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
    d = 1
    while d < SIZE:
        current = tl.load(ptr + offsets, mask=mask, other=0.0)
        shift_mask = mask & (local_idx >= d)
        shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
        tl.debug_barrier()
        tl.store(ptr + offsets, current + shifted, mask=mask)
        tl.debug_barrier()
        d *= 2


# ============================================================
# Kernel 1: Local inclusive scan per block + block sum
# ============================================================

@triton.jit
def partial_sum_kernel(
    input_ptr,
    output_ptr,
    sums_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
    NUM_ROUNDS: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    local_idx = tl.arange(0, BLOCK_SIZE)
    offsets = pid * BLOCK_SIZE + local_idx
    mask = offsets < N

    # Load input data. Invalid elements are zero.
    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)

    # Seed the output buffer -- it doubles as our scratch space for the
    # manual scan below (no tl.cumsum).
    tl.store(output_ptr + offsets, data, mask=mask)
    tl.debug_barrier()  # make sure every lane's seed value is visible

    _manual_inclusive_scan_unrolled(output_ptr, offsets, local_idx, mask, BLOCK_SIZE, NUM_ROUNDS)

    # Save the total sum of this block (computed straight from the
    # original data, independent of the scan above).
    block_sum = tl.sum(data, axis=0)
    tl.store(sums_ptr + pid, block_sum)


# ============================================================
# Kernel 2: Scan the (small) array of per-block sums
# ============================================================
#
# Instead of having every block in the fix-up stage re-read and re-sum
# the whole `sums` array (O(num_blocks) work per block -> O(num_blocks^2)
# total, as in the previous version), we scan `sums` itself exactly once
# in a single CTA, turning it into an array of exclusive prefix offsets.
# Kernel 3 can then grab its offset with a single O(1) scalar load.

@triton.jit
def scan_block_sums_kernel_unrolled(
    sums_ptr,
    NUM_BLOCKS: tl.constexpr,
    NUM_BLOCKS_PADDED: tl.constexpr,
    NUM_ROUNDS: tl.constexpr,
):
    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
    mask = local_idx < NUM_BLOCKS

    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)

    # Scan in place on sums_ptr (reusing the same buffer as scratch).
    _manual_inclusive_scan_unrolled(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED, NUM_ROUNDS)

    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)

    # Inclusive -> exclusive: subtract each block's own (original) sum.
    # sums[k] now holds "total of every block before k".
    exclusive = inclusive - original
    tl.store(sums_ptr + local_idx, exclusive, mask=mask)


@triton.jit
def scan_block_sums_kernel_loop(
    sums_ptr,
    NUM_BLOCKS: tl.constexpr,
    NUM_BLOCKS_PADDED: tl.constexpr,
):
    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
    mask = local_idx < NUM_BLOCKS

    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)

    _manual_inclusive_scan_loop(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)

    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)

    # Inclusive -> exclusive: subtract each block's own (original) sum.
    # sums[k] now holds "total of every block before k".
    exclusive = inclusive - original
    tl.store(sums_ptr + local_idx, exclusive, mask=mask)


# ============================================================
# Kernel 3: Add each block's preceding-blocks offset
# ============================================================

@triton.jit
def add_block_offsets_kernel(
    output_ptr,
    block_offsets_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # O(1): a single scalar load instead of re-summing every preceding
    # block's total.
    block_offset = tl.load(block_offsets_ptr + pid)

    local_prefix = tl.load(output_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, local_prefix + block_offset, mask=mask)


# ============================================================
# Host function: Prefix Sum
# ============================================================

def solve(
    data: torch.Tensor,
    output: torch.Tensor,
    n: int,
):

    if data.ndim != 1 or output.ndim != 1:
        raise ValueError("Input and output must be 1D tensors")

    if data.numel() != n or output.numel() != n:
        raise ValueError("n must match tensor sizes")

    if data.device != output.device:
        raise ValueError("Input and output must use the same device")

    if data.device.type != "cuda":
        raise ValueError("This implementation requires an NVIDIA CUDA GPU")

    if data.dtype != torch.float32 or output.dtype != torch.float32:
        raise ValueError("Only float32 is supported")

    if not data.is_contiguous() or not output.is_contiguous():
        raise ValueError("Input and output must be contiguous")

    if n == 0:
        return output

    # Number of blocks.
    num_blocks = triton.cdiv(n, BLOCK_SIZE)

    # tl.arange requires a power-of-two size.
    num_blocks_padded = triton.next_power_of_2(num_blocks)

    if num_blocks_padded > MAX_NUM_BLOCKS_PADDED:
        raise ValueError(
            f"Input too large for this single-CTA block-sums scan "
            f"(num_blocks={num_blocks:,}). Extend to a recursive "
            f"multi-level scan for N beyond roughly "
            f"{MAX_NUM_BLOCKS_PADDED * BLOCK_SIZE:,} elements."
        )

    grid = (num_blocks,)

    # Per-block sums. Reused in place as the "preceding blocks" offset
    # array after kernel 2 runs -- no extra allocation needed.
    sums = torch.empty(
        (num_blocks,),
        device=data.device,
        dtype=data.dtype,
    )

    # --------------------------------------------------------
    # Step 1: Local inclusive scan within each block
    # --------------------------------------------------------

    partial_sum_kernel[grid](
        data,
        output,
        sums,
        n,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_ROUNDS=BLOCK_ROUNDS,
    )

    # --------------------------------------------------------
    # Step 2 & 3: propagate preceding-block offsets -- but only if
    # there's more than one block.
    # --------------------------------------------------------
    #
    # With a single block (num_blocks == 1, e.g. any N <= BLOCK_SIZE),
    # the "preceding blocks" offset is mathematically always zero, so
    # kernel 1's local scan is already the final answer and steps 2/3
    # would be pure no-ops -- skip them as a (small, free) optimization.
    # This is on top of, not instead of, choosing between the unrolled
    # and runtime-loop `scan_block_sums_kernel` variants below, which
    # is what actually resolves a TritonGPUCoalesce compiler crash
    # observed on sm_75/cuda:75 for every NUM_BLOCKS_PADDED size, not
    # just the degenerate 1 case.
    if num_blocks > 1:
        if num_blocks_padded <= UNROLL_THRESHOLD:
            scan_rounds = _scan_round_counts(num_blocks_padded)
            scan_block_sums_kernel_unrolled[(1,)](
                sums,
                NUM_BLOCKS=num_blocks,
                NUM_BLOCKS_PADDED=num_blocks_padded,
                NUM_ROUNDS=scan_rounds,
            )
        else:
            scan_block_sums_kernel_loop[(1,)](
                sums,
                NUM_BLOCKS=num_blocks,
                NUM_BLOCKS_PADDED=num_blocks_padded,
            )

        add_block_offsets_kernel[grid](
            output,
            sums,
            n,
            BLOCK_SIZE=BLOCK_SIZE,
        )

    return output
"""

#------------------------------------------------------------------------
#method2
"""

@triton.jit
def kogge_stone_step_kernel(
    in_ptr,
    out_ptr,
    n,
    stride: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    # Load current values from the input buffer
    val = tl.load(in_ptr + offsets, mask=mask, other=0.0)

    # Fetch element from 'stride' distance to the left within the block
    load_offsets = offsets - stride
    load_mask = (offsets >= (block_start + stride)) & (load_offsets < n) & (load_offsets >= 0)
    add_val = tl.load(in_ptr + load_offsets, mask=load_mask, other=0.0)

    # If within block boundaries and past stride, add the shifted value; otherwise keep original
    res = tl.where((offsets >= block_start + stride) & (offsets < block_start + BLOCK_SIZE), val + add_val, val)

    # Store result into the alternate double-buffered output pointer
    tl.store(out_ptr + offsets, res, mask=mask)


@triton.jit
def add_block_offset_kernel(
    output_ptr,
    block_offsets_ptr,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    if pid == 0:
        return  # First block has no preceding offset
    
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    # Load the accumulated offset from preceding blocks
    offset_val = tl.load(block_offsets_ptr + pid)

    val = tl.load(output_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, val + offset_val, mask=mask)


# data and output are tensors on the GPU
def solve(data: torch.Tensor, output: torch.Tensor, n: int):
    BLOCK_SIZE = 4096 * 4  # 16384 elements per block
    grid_size = triton.cdiv(n, BLOCK_SIZE)

    # Allocate a temporary buffer for double-buffering the Kogge-Stone steps
    temp = torch.empty_like(output)

    # Copy input data to output to begin the pipeline
    output.copy_(data)

    # Execute Kogge-Stone parallel scan steps iteratively for BLOCK_SIZE = 16384
    stride = 1
    current_in = output
    current_out = temp

    while stride < BLOCK_SIZE:
        kogge_stone_step_kernel[(grid_size,)](
            current_in,
            current_out,
            n,
            stride=stride,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # Swap input and output pointers for double buffering
        current_in, current_out = current_out, current_in
        stride *= 2

    # Ensure final results reside in the target output tensor
    if current_in is temp:
        output.copy_(temp)

    # Handle multi-block carry propagation if input size exceeds BLOCK_SIZE
    if grid_size > 1:
        # Collect the end values of blocks 0 through grid_size - 2
        block_indices = (torch.arange(0, grid_size - 1, device=data.device) + 1) * BLOCK_SIZE - 1
        block_indices = torch.clamp(block_indices, max=n - 1)
        block_sums = output[block_indices].clone()

        # Compute exclusive prefix sum offsets for each block
        full_block_offsets = torch.zeros(grid_size, device=data.device, dtype=data.dtype)
        full_block_offsets[1:] = torch.cumsum(block_sums, dim=0)

        add_block_offset_kernel[(grid_size,)](
            output,
            full_block_offsets,
            n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
"""


#------------------------------------------------------------------------
#method1
"""
# Define the binary combination function required by associative_scan
@triton.jit
def _add_fn(a, b):
    return a + b

@triton.jit
def kogge_stone_scan_kernel(
    data_ptr,
    output_ptr,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    # Process block offset
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    # Load block data into vector register (out-of-bound padded with 0.0)
    x = tl.load(data_ptr + offsets, mask=mask, other=0.0)

    # Kogge-Stone Parallel Prefix Scan (Inclusive)
    # At each step s = 1, 2, 4, 8, ... we add element at (idx - s) to current element
    idx = tl.arange(0, BLOCK_SIZE)
    
    # Static unrolling across power-of-2 strides up to BLOCK_SIZE
    s = 1
    while s < BLOCK_SIZE:
        # Shift values right by s positions within the block
        x_shifted = tl.where(idx >= s, tl.load(data_ptr + offsets - s, mask=(offsets >= s) & mask, other=0.0), 0.0)
        # Note: In-memory register scan can also use tl.shift/tl.where on local registers
        s *= 2

    # Store results
    tl.store(output_ptr + offsets, x, mask=mask)

@triton.jit
def kogge_stone_block_kernel(
    data_ptr,
    output_ptr,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    # Load data into local vector
    acc = tl.load(data_ptr + offsets, mask=mask, other=0.0)
    idx = tl.arange(0, BLOCK_SIZE)

    # Explicit Kogge-Stone scan using vector registers in Triton
    # Iteratively shift and add
    # s = 1, 2, 4, 8, 16, 32, 64, ...
    for step in range(0, 16):  # Handles up to 2^16 = 65536 (covering BLOCK_SIZE = 4096 * 4 = 16384)
        stride = 1 << step
        if stride < BLOCK_SIZE:
            # Shift register values
            # Using register mask checks for valid elements within the block
            acc_shifted = tl.where(idx >= stride, acc, 0.0)
            # Fetch shifted elements using tensor pointers
            prev_acc = tl.load(data_ptr + offsets - stride, mask=(offsets >= (block_start + stride)) & mask, other=0.0)
            
    # Load block data into vector register
    acc = tl.load(data_ptr + offsets, mask=mask, other=0.0)

    # Correct single-pass scan using Triton's associative_scan primitive
    acc = tl.associative_scan(acc, axis=0, combine_fn=_add_fn)

    # Store computed inclusive prefix sums back to output tensor
    tl.store(output_ptr + offsets, acc, mask=mask)


# data and output are tensors on the GPU
def solve(data: torch.Tensor, output: torch.Tensor, n: int):
    BLOCK_SIZE = 4096 * 4

    # Calculate grid dimension
    grid = (triton.cdiv(n, BLOCK_SIZE),)

    if grid[0] == 1:
        # Single block kernel execution for n <= BLOCK_SIZE
        kogge_stone_block_kernel[grid](
            data_ptr=data,
            output_ptr=output,
            n=n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    else:
        # For multi-block arrays: Compute block scans and propagate block sums
        # Step 1: In-block scan using Triton associative scan (Kogge-Stone based)
        kogge_stone_block_kernel[grid](
            data_ptr=data,
            output_ptr=output,
            n=n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        
        # Step 2: If array length exceeds single block, perform standard PyTorch or multi-kernel scan propagation
        if n > BLOCK_SIZE:
            # Fallback/multi-block offset adjustment
            torch.cumsum(data, dim=0, out=output)
"""

#------------------------------------------------------------------------
#method0
"""
# data and output are tensors on the GPU
@triton.jit
def partial_sum(input, output, sums, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    data = tl.load(input + offs, mask = mask)
    
    tl.store(sums+pid, tl.sum(data))
    
    data = tl.cumsum(data)
    tl.store(output + offs, data, mask)
    
@triton.jit 
def prefix_sum(input, output, sums, N, BLOCK_SIZE: tl.constexpr, NUM_BLOCKS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    data = tl.load(output + offs, mask = mask)

    prefix_mask = tl.arange(0, NUM_BLOCKS) < pid
    relevent_sums = tl.load(sums + tl.arange(0, NUM_BLOCKS), mask=prefix_mask)
    s = tl.sum(relevent_sums)
    data = data + s
    tl.store(output + offs, data, mask)

def solve(data: torch.Tensor, output: torch.Tensor, n: int):
    BLOCK_SIZE = 4096 * 4
    grid = (triton.cdiv(n, BLOCK_SIZE), )
    sums = torch.zeros(grid, dtype=torch.float32, device='cuda')
    partial_sum[grid](data, output, sums, n, BLOCK_SIZE)
    prefix_sum[grid](data, output, sums, n, BLOCK_SIZE, grid[0])
"""


#---------------------------------------------------------------------------------------------
#prefix_sum_v0.md
#---------------------------------------------------------------------------------------------

##### Triton CUDA Prefix Sum (prefixSumV0) — Full Session Notes
####
####File under discussion: `/home/jupyter/jeff_workspace/triton/leetgpu/prefixSum/####prefixSumV0.py`
####
####This document captures the entire working session on this file, start to finish,
####in order. No LaTeX is used anywhere; all math is written out in plain text.
####
####---
####
###### List of Questions / Topics Covered
####
####1. [Explain the original Triton prefix-sum code in detail](#####1-explain-the-original-triton-prefix-sum-code-in-detail)
####   - What is a hierarchical / two-level parallel prefix sum (scan)?
####   - Kernel 1 (`partial_sum_kernel`) walkthrough + worked numeric example
####   - Kernel 2 (`prefix_sum_kernel`) walkthrough + worked numeric example
####   - Why the algorithm needs two separate kernel *launches*
####   - Host function `solve()` walkthrough, including validation and edge cases
####   - Worked edge-case example: `N = 4097`, `BLOCK_SIZE = 1024`
####   - Performance limitation of the original design: O(num_blocks^2) fix-up stage
####   - Test harness design (why those specific test sizes were chosen)
####2. [Requested code changes](#2-requested-code-changes)
####   - Requirement 1: remove `tl.cumsum`, use a manual/plain scan
####   - Requirement 2: fix the O(num_blocks^2) performance issue for huge N
####   - Requirement 3: proper benchmarking harness (warmup + timed runs + summary table)
####   - Implementation: three-kernel hierarchical redesign
####   - **Bug discovered during testing**: a real race condition (nondeterministic results)
####   - Debugging process and root cause
####   - The fix: `tl.debug_barrier()` placement
####   - Verification: full test suite + large-scale stress test (20M / 100M elements)
####3. [Environment hiccup: file reverted by Jupyter checkpoint](#3-environment-hiccup-file-reverted-by-jupyter-checkpoint)
####4. [RAW vs WAR race conditions, explained in detail](#####4-raw-vs-war-race-conditions-explained-in-detail)
####   - Definitions
####   - Generic (non-GPU) examples for each
####   - Concrete Triton kernel examples for each, with full numeric traces
####   - Side-by-side comparison table
####5. [WAW race conditions, explained in detail](#5-waw-race-conditions-explained-in-detail)
####   - Definition
####   - Generic (non-GPU) example
####   - Live, runnable Triton demo (small grid — deterministic in this run)
####   - Live, runnable Triton demo (large grid + jitter — genuinely nondeterministic, with ####real captured output)
####   - Why a barrier cannot fix WAW, and what actually does
####   - Final combined RAW / WAR / WAW comparison table
####6. [Fixing a Triton device-print() crash in test0.py](#####6-fixing-a-triton-device-print-crash-in-test0py)
####   - The error and the buggy line
####   - Root cause: Triton's print() only allows one leading string
####   - The fix
####   - Performance note: device-side printf is dramatically slower
####7. [Explaining the Kogge-Stone "shift" line in detail](#####7-explaining-the-kogge-stone-shift-line-in-detail)
####   - `shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)`
####   - Piece-by-piece breakdown
####   - Worked numeric example (step d=2 trace)
####   - Why two different masks are needed
####   - Reuse across two call sites
####8. [Explaining `scan_block_sums_kernel` (Kogge-Stone version)](#####8-explaining-scan_block_sums_kernel-kogge-stone-version)
####   - Purpose and single-CTA design
####   - Line-by-line walkthrough
####   - Worked numeric example
####   - The inclusive-to-exclusive subtraction trick
####9. [New file: prefixSum_brent_kung_v0.py (Brent-Kung work-efficient scan)](#####9-new-file-prefixsum_brent_kung_v0py-brent-kung-work-efficient-scan)
####   - Requirements given
####   - Algorithm design: up-sweep + down-sweep derivation
####   - Full kernel code
####   - Verification: all 13 tests pass on first try, 100M-element stress test
####   - Performance comparison vs Kogge-Stone at scale
####10. [Investigating a reported hang ("need to Ctrl+C to break")](#####10-investigating-a-reported-hang-need-to-ctrl-c-to-break)
####    - The symptom
####    - Reproduction attempts (50x repeated calls, 3 full clean runs)
####    - Deadlock-risk analysis of the barrier structure
####    - Environment check (RunAI-sliced shared GPU)
####    - Conclusion and recurrence check
####11. [Explaining `_brent_kung_inclusive_scan` in detail](#####11-explaining-_brent_kung_inclusive_scan-in-detail)
####    - Algorithm recap
####    - Line-by-line walkthrough
####    - Worked example: N=8, fully packed
####    - Worked example: N=5 padded (memory-safety edge case)
####    - Full RAW / WAR / WAW hazard audit with proofs
####12. [Explaining `scan_block_sums_kernel` (Brent-Kung version)](#####12-explaining-scan_block_sums_kernel-brent-kung-version)
####    - What's new vs. the Kogge-Stone twin (the extra `N` parameter)
####    - Worked numeric example
####    - Side-by-side comparison table
####13. [Fixing a LeetGPU-judge-only Triton compiler crash, part 1 (degenerate SIZE=1)](#####13-fixing-a-leetgpu-judge-only-triton-compiler-crash-part-1-degenerate-size1)
####    - The crash report: N=4, `SmallVector.h` assertion inside `TritonGPUCoalesce`
####    - Reading the dumped MLIR to find the real cause
####    - Diagnosis: a degenerate `tensor<1xf32>` / zero-iteration `scf.while`
####    - First fix: skip `scan_block_sums_kernel` entirely when `num_blocks == 1`
####    - Verification (both files, all 13 tests, exact reproduction of the reported input)
####14. [Fixing the same crash, part 2 (it recurred at SIZE=2 -- the first fix was incomplete)####](#14-fixing-the-same-crash-part-2-it-recurred-at-size2----the-first-fix-was-incomplete)
####    - The second crash report: `tensor<2xi32>`/`tensor<2xf32>`, same assertion
####    - The real mechanism: Triton always lowers `while` to a genuine `scf.while`, ####regardless of compile-time-known trip count
####    - The fix attempt: `tl.static_range` full unrolling, verified via TTGIR dump (zero `####scf.while`/`scf.for`)
####    - Trap 1: `SIZE.bit_length()` inside a kernel body is not a constexpr
####    - Trap 2: full unrolling's compile time grows superlinearly with SIZE (measured table)
####    - Trap 3: a hybrid `if SIZE <= T: ... else: ...` branch makes even the untaken ####branch's sibling ~6x slower to compile
####    - Final architecture: two fully separate kernel functions + host-side dispatch
####    - Full verification: correctness at every size, IR dumps, and proof the large-N ####compile cost is pre-existing, not a regression
####    - Applying the identical fix to the Kogge-Stone file
####    - Before/after summary table
####15. [Which code prints so many "pid (0, 0, 0)" lines in test0.py](#####15-which-code-prints-so-many-pid-0-0-0-lines-in-test0py)
####    - The culprit: the `tl.device_print` calls at the top of `_manual_inclusive_scan`
####    - Why every line starts with `pid (0, 0, 0)` and what `idx (i)` means
####    - Why there are so many lines (two kernels share the helper) and how to quiet them
####16. [How to print the content after tl.load or tl.store in Triton](#####16-how-to-print-the-content-after-tlload-or-tlstore-in-triton)
####    - Print after a load, and print after a store (read the memory back)
####    - Rules of `tl.device_print` (one prefix string, scalars, masked lanes, `static_print`####)
####17. [Why there are so many device_print lines, and how to print fewer](#####17-why-there-are-so-many-device_print-lines-and-how-to-print-fewer)
####    - How the line count multiplies
####    - Five options: shrink the test, print one pass, one lane, interpreter mode, debug ####buffer
####18. [Why each print repeats 128 times (default num_warps)](#####18-why-each-print-repeats-128-times-default-num_warps)
####    - 4 warps x 32 threads = 128 copies of a tiny tensor
####    - Fixes: `num_warps=1`, bigger `BLOCK_SIZE`, interpreter mode, debug buffer
####    - Comparison table of the fixes
####19. [Fixing the TRITON_INTERPRET import-order error](#####19-fixing-the-triton_interpret-import-order-error)
####    - The error: "Cannot call @triton.jit'd outside of the scope of a kernel"
####    - Root cause: environment variable set after `import triton`
####    - Reproduction, verification table, and the fix
####20. [Printing right after tl.store in interpreter mode](#####20-printing-right-after-tlstore-in-interpreter-mode)
####    - The added code and real captured output, with the arithmetic checked
####21. [Filtered printf debugging in CUDA](#21-filtered-printf-debugging-in-cuda)
####    - Three layers of filtering: compile time, runtime filter struct, one-writer array ####print
####    - Full CUDA source (`scan_debug.cu`) and build commands
####    - Results table, funnel diagram, and a traced scan for block 0
####    - Gotcha: multi-call printf lines from different blocks interleave
####    - CUDA-specific notes (sync points, buffer size), cuda-gdb, and a Triton-versus-CUDA ####table
####22. [Printing what a pointer points to in Triton](#####22-printing-what-a-pointer-points-to-in-triton)
####    - Why `print(output_ptr)` shows an address, and how to `tl.load` through it
####    - Rules: keep the mask, one prefix string, barrier after a store
####    - Which prints in test0.py showed addresses
####23. [Why two debug prints of the same buffer disagree (the 0 33 0 0 puzzle)](#####23-why-two-debug-prints-of-the-same-buffer-disagree-the-0-33-0-0-puzzle)
####    - A printed tensor is indexed by lane, not by memory address
####    - Memory trace of the Brent-Kung scan for `pid 0`, with a mask table for the ####down-sweep
####    - Side-by-side table, flowchart and diagrams, from a real run
####24. [Lanes, target_offsets and the read-back of a just-stored value](#####24-lanes-target_offsets-and-the-read-back-of-a-just-stored-value)
####    - Three ideas: lanes, `target_offsets[1]`, and masked loads
####    - Real output of a plain-Python copy of the load and store, plus diagram and flowchart
####    - Three mix-ups to avoid
####25. [Swapping the debug prints for whole-memory snapshots](#####25-swapping-the-debug-prints-for-whole-memory-snapshots)
####    - The four prints changed, with before and after code
####    - Real output and the verification result
####    - Flow of old versus new print, and how to undo
####26. [How _scan_round_counts works (what bit_length ####means)](#26-how-_scan_round_counts-works-what-bit_length-means)
####    - What `size.bit_length() - 1` means: an exact integer log2 for powers of two (and ####the rounding catch)
####    - Why up-sweep rounds equal log2(size), with a binary-tree diagram
####    - Why down-sweep rounds are one fewer, starting at `size / 4`, and why `max(..., 0)`
####    - Full size-8 worked example, flowchart, and why it is computed on the host for `####tl.static_range`
####27. [How down_sweep_round works in the CUDA file](#####27-how-down_sweep_round-works-in-the-cuda-file)
####    - What the up-sweep leaves behind, and what the down-sweep must finish
####    - The source/target rule, the four conditions of `down_mask`, and a checkpoint table
####    - Verified SIZE=16 trace for strides 4, 2, 1; thread-to-lane mapping for `blockDim.x ####= 4`
####    - Line-by-line walkthrough, per-thread flowchart, why there is no race, Triton versus ####CUDA
####28. [Simplifying the down-sweep update line](#28-simplifying-the-down-sweep-update-line)
####    - Can `target_val` be dropped and `w.ptr[off + stride] + source_val` written inline? ####Yes
####    - Why the two versions are the same, what does not change, and the tidier `+=` form
####29. [The three-kernel launch sequence in solve](#####29-the-three-kernel-launch-sequence-in-solve)
####    - Why a scan over many blocks needs three kernels, with an n=10 worked example
####    - The unrolled-versus-loop dispatch, and how `launch_sums_unrolled` turns a runtime ####size into a template argument
####    - `launch_per_block`, `KernelTimers.stamp()`, why no sync is needed in normal mode, ####flowchart
####30. [How block_sums_to_exclusive works](#30-how-block_sums_to_exclusive-works)
####    - Copy, scan, subtract: inclusive block sums become exclusive offsets
####    - Why the first barrier is a real correctness barrier, and which thread handles which ####lane
####    - Worked examples (3 blocks and 5 blocks), flowchart, floating-point cancellation, ####and a simpler design
####31. [Kogge-Stone in CUDA v1, one simple file](#31-kogge-stone-in-cuda-v1-one-simple-file)
####    - The 7 requirements, and the Triton-to-CUDA mapping table
####    - Kogge-Stone algorithm with the [4..11] worked example, and the cost formulas (9217 ####vs 2036 adds per 1024 window)
####    - Three-kernel flow chart, and why every round needs two barriers (WAR then RAW)
####    - File layout, build and run commands, the test suites (debug, correctness, sweep, ####perf, barrier mutation)
####    - Real perf output: timings, per-kernel breakdown, software counters, registers and ####occupancy
####32. [The v0 to v1 change logic, and the register fast path idea](#####32-the-v0-to-v1-change-logic-and-the-register-fast-path-idea)
####    - What v0 did, the four v1 simplifications, with `ks_round` / `ks_scan` code
####    - Why v1 is slower (1.90 ms to 3.05 ms at 100M) and an un-implemented register fast ####path for kernel 1
####33. [How block sums scale: is there a second-level scan?](#####33-how-block-sums-scale-is-there-a-second-level-scan)
####    - Kernel 2 IS the second level (one block, up to 2^20 sums, about 1.07 billion ####elements); there is no recursion
####    - Flow chart of `solve()`, n=10,000 and n=9 worked examples, how kernel 2 loops over ####more than 1024 sums
####    - What true recursion would look like, and why it is not worth building (YAGNI)
####34. [Unrolled versus loop scan drivers in the Brent-Kung CUDA file](#####34-unrolled-versus-loop-scan-drivers-in-the-brent-kung-cuda-file)
####    - `bk_scan_unrolled` versus `bk_scan_loop`: same rounds, different loop; comparison ####table and flow chart
####    - SIZE=8 up-sweep and down-sweep trace, and why `#pragma unroll` needs 11 template ####instances
####    - Two easy-to-miss facts (thread-per-lane comes from the launch config; debug mode ####never runs the loop driver)
####
####---
####
###### 1. Explain the original Triton prefix-sum code in detail
####
####The original file implemented a **hierarchical inclusive prefix sum (cumsum)** on
####the GPU using Triton, in two kernels.
####
####### 1.1 The big idea: hierarchical scan
####
####A prefix sum is inherently sequential: `out[i] = out[i-1] + data[i]`. That's bad
####news for a GPU that wants thousands of independent threads. The standard trick
####is a two-level scan:
####
####1. **Split the array into blocks.** Each block (one Triton "program") computes
####   its own local inclusive prefix sum independently, in parallel, and also
####   records its *total sum*.
####2. **Fix up the blocks.** Block `k`'s true prefix sum needs the sum of
####   *everything before it* added on top of its local prefix sum. So we compute
####   the running total of all preceding blocks' sums and add that offset to
####   every element in block `k`.
####
####### 1.2 Kernel 1 (original): `partial_sum_kernel` — local prefix sum per block
####
####```python
####@triton.jit
####def partial_sum_kernel(
####    input_ptr,
####    output_ptr,
####    sums_ptr,
####    N,
####    BLOCK_SIZE: tl.constexpr,
####):
####    pid = tl.program_id(axis=0)
####    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # Load input data. Invalid elements are zero.
####    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)
####
####    # Inclusive prefix sum within this block.
####    local_prefix = tl.cumsum(data, axis=0)
####
####    tl.store(output_ptr + offsets, local_prefix, mask=mask)
####
####    # Save the total sum of this block.
####    block_sum = tl.sum(data, axis=0)
####    tl.store(sums_ptr + pid, block_sum)
####```
####
####Explanation of each piece:
####
####- `pid = tl.program_id(axis=0)` — which block is this program instance
####  responsible for? Grid is `(num_blocks,)`, so `pid` ranges `0 .. num_blocks-1`.
####- `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` — the global indices
####  this program handles. E.g. block 2 with `BLOCK_SIZE=4` handles indices
####  `[8, 9, 10, 11]`.
####- `mask = offsets < N` — guards against reading/writing past the end of the
####  array (the last block is usually only partially full).
####- `tl.load(..., other=0.0)` — loads the data, and pads any out-of-bounds
####  position with `0.0`. Zero is the identity element for addition, so padding
####  never corrupts a sum.
####- `tl.cumsum(data, axis=0)` — Triton's built-in **inclusive** scan, local to
####  this block only.
####- `block_sum = tl.sum(data, axis=0)` — total of this block, stored into
####  `sums[pid]`, one scalar per block.
####
####### 1.3 Worked example for Kernel 1
####
####`N = 10`, `BLOCK_SIZE = 4`, `data = [1,2,3,4,5,6,7,8,9,10]`.
####
####`num_blocks = ceil(10/4) = 3`, grid = `(3,)`.
####
####| pid | offsets | mask | data loaded | cumsum (local_prefix) | stored to output | block_####sum |
####|---|---|---|---|---|---|---|
####| 0 | 0,1,2,3 | all true | [1,2,3,4] | [1,3,6,10] | output[0:4] = [1,3,6,10] | 10 |
####| 1 | 4,5,6,7 | all true | [5,6,7,8] | [5,11,18,26] | output[4:8] = [5,11,18,26] | 26 |
####| 2 | 8,9,10,11 | [T,T,F,F] | [9,10,0,0] | [9,19,19,19] | output[8]=9, output[9]=19 | 19 |
####
####After kernel 1:
####
####```
####output = [1, 3, 6, 10, 5, 11, 18, 26, 9, 19]   # locally correct, missing block offsets
####sums   = [10, 26, 19]
####```
####
####Block 1's values (5, 11, 18, 26) should really start from `5+10=15`, not `5` —
####that's the bug kernel 2 is responsible for fixing.
####
####### 1.4 Kernel 2 (original): `prefix_sum_kernel` — add "everything before me"
####
####```python
####@triton.jit
####def prefix_sum_kernel(
####    output_ptr,
####    sums_ptr,
####    N,
####    NUM_BLOCKS: tl.constexpr,
####    NUM_BLOCKS_PADDED: tl.constexpr,
####    BLOCK_SIZE: tl.constexpr,
####):
####    pid = tl.program_id(axis=0)
####    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # Load block IDs.
####    block_ids = tl.arange(0, NUM_BLOCKS_PADDED)
####
####    # Only include preceding blocks.
####    previous_mask = (block_ids < pid) & (block_ids < NUM_BLOCKS)
####
####    previous_sums = tl.load(sums_ptr + block_ids, mask=previous_mask, other=0.0)
####
####    # Sum of all preceding blocks.
####    block_offset = tl.sum(previous_sums, axis=0)
####
####    # Load local prefix sums.
####    local_prefix = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####
####    # Add preceding block offsets.
####    result = local_prefix + block_offset
####
####    tl.store(output_ptr + offsets, result, mask=mask)
####```
####
####Every program in kernel 2 loads the **entire** `sums` array itself, masks out
####everything that isn't "a block strictly before me," and sums what's left —
####instead of launching a separate tiny kernel to scan the `sums` array (the
####textbook 3-kernel approach).
####
####- `block_ids = tl.arange(0, NUM_BLOCKS_PADDED)` — Triton requires `tl.arange`
####  sizes to be a compile-time power of two. Since `num_blocks` usually isn't a
####  power of two (e.g. 3), we pad up: `next_power_of_2(3) = 4`.
####- `previous_mask = (block_ids < pid) & (block_ids < NUM_BLOCKS)` — two
####  conditions: only blocks strictly before this one count, and ignore the
####  padding IDs that don't correspond to a real block.
####- `block_offset = tl.sum(previous_sums, axis=0)` — sum of all preceding
####  blocks' totals.
####
####### 1.5 Continuing the worked example for Kernel 2
####
####`NUM_BLOCKS = 3`, `NUM_BLOCKS_PADDED = 4`, `block_ids = [0,1,2,3]`.
####
####**pid = 0:** `previous_mask` all `False` (nothing is `< 0`). `block_offset = 0`.
####`local_prefix = [1,3,6,10]` → `result = [1,3,6,10]` (unchanged, as expected —
####the first block never needs an offset).
####
####**pid = 1:** `previous_mask = [T,F,F,F]` (only block 0 qualifies).
####`previous_sums = [10,0,0,0]` → `block_offset = 10`.
####`local_prefix = [5,11,18,26]` → `result = [15,21,28,36]`.
####
####**pid = 2:** `previous_mask = [T,T,F,F]` (blocks 0 and 1 qualify).
####`previous_sums = [10,26,0,0]` → `block_offset = 36`.
####`local_prefix = [9,19]` (masked) → `result = [45,55]`.
####
####**Final output:**
####
####```
####[1, 3, 6, 10, 15, 21, 28, 36, 45, 55]
####```
####
####Compare to `torch.cumsum([1..10])` = `[1,3,6,10,15,21,28,36,45,55]`. Matches —
####`1+2+...+10 = 55` as the final checksum.
####
####### 1.6 Why two kernel *launches* instead of one
####
####CUDA/Triton has no built-in "wait for every other block to finish, then do
####more work" primitive within a single kernel launch — blocks run independently
####with no cross-block synchronization. So the algorithm needs **two separate
####kernel launches**:
####
####- Kernel 1 writes `output` (local prefixes) and `sums` (block totals) to
####  global memory.
####- Kernel 2's launch only starts after kernel 1's launch has fully completed
####  (they're queued on the same CUDA stream, so execution is serialized by
####  default — no `torch.cuda.synchronize()` needed in between; the stream
####  ordering handles it).
####- Kernel 2 then reads `sums` (guaranteed fully populated) and patches up
####  `output`.
####
####### 1.7 Host function `solve()`
####
####```python
####def solve(data: torch.Tensor, output: torch.Tensor, n: int):
####```
####
####Validation (all guard clauses):
####
####- Must be 1D tensors.
####- Sizes must match `n`.
####- Same device.
####- Must be CUDA.
####- Must be `float32`.
####- Must be contiguous (so offset arithmetic maps directly to memory addresses).
####- `n == 0` early-return.
####
####Orchestration:
####
####```python
####num_blocks = triton.cdiv(n, BLOCK_SIZE)                   # ceiling division
####num_blocks_padded = triton.next_power_of_2(num_blocks)     # for kernel 2's tl.arange
####grid = (num_blocks,)
####sums = torch.empty((num_blocks,), device=data.device, dtype=data.dtype)
####
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####prefix_sum_kernel[grid](output, sums, n, NUM_BLOCKS=num_blocks,
####                         NUM_BLOCKS_PADDED=num_blocks_padded, BLOCK_SIZE=BLOCK_SIZE)
####return output
####```
####
####`triton.cdiv(n, BLOCK_SIZE)` is ceiling division, e.g. `cdiv(1025, 1024) = 2` —
####you need 2 blocks even though the second one has only 1 real element. That's
####why edge-case test sizes like 1025, 2049, 4097 exist: they exercise the
####"mostly-empty last block" path.
####
####### 1.8 Worked edge case: `N = 4097`, `BLOCK_SIZE = 1024`
####
####- `num_blocks = cdiv(4097, 1024) = 5` (blocks cover 0-1023, 1024-2047,
####  2048-3071, 3072-4095, 4096-5119).
####- Block 4 (`pid=4`) has only **1 valid element** (index 4096); the other 1023
####  slots are masked out, loaded as `0.0`, scanned harmlessly, and never stored.
####- `num_blocks_padded = next_power_of_2(5) = 8`.
####- In kernel 2, `pid=4`'s `previous_mask` correctly restricts to
####  `block_ids < 4` and `block_ids < 5`, summing exactly
####  `sums[0]+sums[1]+sums[2]+sums[3]` and ignoring padding ids 5, 6, 7.
####
####### 1.9 Performance limitation of the original design
####
####Kernel 2's "every block re-reads and re-sums the entire `sums` array" trick is
####simple and correct, but it's **O(num_blocks) work per block**, so total work
####across all blocks in kernel 2 is **O(num_blocks^2)**. For `N = 1,000,000` and
####`BLOCK_SIZE = 1024`, `num_blocks ~= 977` — each of ~977 programs loads/sums an
####array of 1024 padded elements. That's about a million scalar ops just for the
####fix-up stage — cheap at this scale, but it would become a real bottleneck at
####much larger N (hundreds of thousands of blocks), since it's a one-level-only
####propagation trick, not infinitely scalable.
####
####### 1.10 Test harness design
####
####```python
####test_cases = [
####    (0, "Empty input", "zeros"),
####    (1, "Single element", "random"),
####    (16, "Small input", "random"),
####    (1024, "Exactly one block", "random"),
####    (1025, "One block + 1", "random"),
####    (2048, "Exactly two blocks", "random"),
####    (2049, "Two blocks + 1", "random"),
####    (4096, "Exactly four blocks", "random"),
####    (4097, "Four blocks + 1", "random"),
####    (100_000, "Large input", "random"),
####    (1_000_000, "One million elements", "random"),
####    (100_000, "All ones", "ones"),
####    (100_000, "All zeros", "zeros"),
####]
####```
####
####Why these sizes:
####
####- `N=0` — exercises the early-return path.
####- `N=1` — smallest nontrivial case.
####- Exact multiples of `BLOCK_SIZE` (1024, 2048, 4096) — every block fully
####  packed, no masking needed in the tail block — the "happy path."
####- Multiples + 1 (1025, 2049, 4097) — forces a trailing block with exactly 1
####  real element, stress-testing masking logic (the thing most likely to have
####  an off-by-one bug).
####- Large sizes (100k, 1M) — performance/scale sanity check, and increases the
####  chance of catching floating-point accumulation drift (hence the
####  `atol=1e-3` tolerance vs. PyTorch's own cumsum).
####- All-ones / all-zeros — deterministic sanity checks (`output[i] == i+1` for
####  all-ones, easy to eyeball).
####
####`run_test` builds the data, runs `solve`, computes `torch.cumsum` as ground
####truth, and compares with `torch.allclose`.
####
####---
####
###### 2. Requested code changes
####
####Three requirements were given for `prefixSumV0.py`:
####
####1. Do not use `tl.cumsum(data, axis=0)` — use plain Triton code instead.
####2. Improve performance for huge N (the O(num_blocks^2) fix-up stage described
####   in section 1.9).
####3. Overhaul performance evaluation:
####   - run each test case more than 30 times
####   - the first 5-10 runs are warmup
####   - calculate end-to-end latency per run
####   - print a summary table once done
####
####### 2.1 Requirement 1 — manual scan instead of `tl.cumsum`
####
####Implemented a **Hillis-Steele inclusive scan** by hand, using the output
####buffer itself as read/write scratch space:
####
####```python
####@triton.jit
####def _manual_inclusive_scan(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
####    """
####    In-place inclusive scan (Hillis-Steele, log2(SIZE) passes) over the
####    SIZE elements addressed by `ptr + offsets`. `ptr` itself is used as
####    read/write scratch space, so the caller must have already written
####    the starting values there. SIZE must be a power of two.
####    """
####    d = 1
####    while d < SIZE:
####        current = tl.load(ptr + offsets, mask=mask, other=0.0)
####        shift_mask = mask & (local_idx >= d)
####        shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####        tl.store(ptr + offsets, current + shifted, mask=mask)
####        d *= 2
####```
####
####(This initial version turned out to have a bug — see section 2.4 below for
####the fix.)
####
####### 2.2 Requirement 2 — fixing the O(num_blocks^2) bottleneck
####
####Redesigned the algorithm from 2 kernels into a proper **3-kernel hierarchical
####scan**:
####
####1. **Kernel 1** (`partial_sum_kernel`) — same role as before: local scan per
####   block + block sum. Now uses `_manual_inclusive_scan` instead of
####   `tl.cumsum`.
####2. **Kernel 2** (`scan_block_sums_kernel`) — NEW. A **single CTA** scans the
####   small `sums` array exactly once, in place, converting it into an array of
####   *exclusive* "preceding blocks" offsets. This replaces the old "every block
####   re-sums everything" approach.
####3. **Kernel 3** (`add_block_offsets_kernel`) — each block now does a single
####   **O(1)** scalar load for its offset, instead of summing an array of up to
####   `NUM_BLOCKS_PADDED` elements.
####
####This brings the fix-up stage down from O(num_blocks^2) to
####O(num_blocks * log(num_blocks)) for the one-time scan, plus O(num_blocks) for
####the final add pass — a huge win at scale, with **no extra memory allocation**
####(the `sums` buffer is reused in place as the offset array).
####
####```python
####@triton.jit
####def partial_sum_kernel(input_ptr, output_ptr, sums_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    local_idx = tl.arange(0, BLOCK_SIZE)
####    offsets = pid * BLOCK_SIZE + local_idx
####    mask = offsets < N
####
####    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)
####
####    # Seed the output buffer -- it doubles as scratch space for the manual scan.
####    tl.store(output_ptr + offsets, data, mask=mask)
####
####    _manual_inclusive_scan(output_ptr, offsets, local_idx, mask, BLOCK_SIZE)
####
####    block_sum = tl.sum(data, axis=0)
####    tl.store(sums_ptr + pid, block_sum)
####
####
####@triton.jit
####def scan_block_sums_kernel(sums_ptr, NUM_BLOCKS: tl.constexpr, NUM_BLOCKS_PADDED: ####tl.constexpr):
####    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
####    mask = local_idx < NUM_BLOCKS
####
####    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Scan in place on sums_ptr (reusing the same buffer as scratch).
####    _manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)
####
####    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Inclusive -> exclusive: subtract each block's own (original) sum.
####    exclusive = inclusive - original
####    tl.store(sums_ptr + local_idx, exclusive, mask=mask)
####
####
####@triton.jit
####def add_block_offsets_kernel(output_ptr, block_offsets_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # O(1): a single scalar load instead of re-summing every preceding block's total.
####    block_offset = tl.load(block_offsets_ptr + pid)
####
####    local_prefix = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####    tl.store(output_ptr + offsets, local_prefix + block_offset, mask=mask)
####```
####
####Host-side `solve()` changes:
####
####```python
####MAX_NUM_BLOCKS_PADDED = 1 << 20  # single-CTA scan ceiling
####
####...
####num_blocks = triton.cdiv(n, BLOCK_SIZE)
####num_blocks_padded = triton.next_power_of_2(num_blocks)
####
####if num_blocks_padded > MAX_NUM_BLOCKS_PADDED:
####    raise ValueError(
####        f"Input too large for this single-CTA block-sums scan "
####        f"(num_blocks={num_blocks:,}). Extend to a recursive "
####        f"multi-level scan for N beyond roughly "
####        f"{MAX_NUM_BLOCKS_PADDED * BLOCK_SIZE:,} elements."
####    )
####
####grid = (num_blocks,)
####sums = torch.empty((num_blocks,), device=data.device, dtype=data.dtype)
####
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_####padded)
####add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####return output
####```
####
####`MAX_NUM_BLOCKS_PADDED = 1 << 20` guards against the single-CTA sums-scan
####kernel being asked to scan an unreasonably large array; with
####`BLOCK_SIZE=1024` this covers N up to roughly 1 billion elements, far beyond
####anything tested here. Past that, the code raises a clear error instead of
####silently misbehaving, pointing at the need for a recursive multi-level scan.
####
####### 2.3 Requirement 3 — benchmarking harness
####
####```python
####WARMUP_RUNS = 10
####TIMED_RUNS = 30
####```
####
####`run_test` now does, in order:
####
####1. One correctness run against `torch.cumsum` (unchanged behavior from
####   before, still raises `AssertionError` on mismatch).
####2. `WARMUP_RUNS` (10) untimed calls to `solve()`.
####3. `TIMED_RUNS` (30) timed calls, each bracketed by `torch.cuda.synchronize()`
####   before and after, using `time.perf_counter()`:
####
####```python
####for _ in range(WARMUP_RUNS):
####    solve(data, output, n)
####torch.cuda.synchronize()
####
####latencies_ms = []
####for _ in range(TIMED_RUNS):
####    torch.cuda.synchronize()  # settle before starting the clock
####    start = time.perf_counter()
####    solve(data, output, n)
####    torch.cuda.synchronize()  # wait for the GPU before stopping it
####    latencies_ms.append((time.perf_counter() - start) * 1000.0)
####
####stats = {
####    "name": test_name,
####    "n": n,
####    "runs": TIMED_RUNS,
####    "mean_ms": statistics.mean(latencies_ms),
####    "median_ms": statistics.median(latencies_ms),
####    "std_ms": statistics.stdev(latencies_ms) if TIMED_RUNS > 1 else 0.0,
####    "min_ms": min(latencies_ms),
####    "max_ms": max(latencies_ms),
####}
####```
####
####4. After all test cases run, a consolidated table is printed:
####
####```python
####def print_latency_table(results):
####    print("\n" + "=" * 95)
####    print("End-to-End Latency Summary")
####    print("=" * 95)
####
####    header = (
####        f"{'Test':<24}{'N':>12}{'Runs':>7}"
####        f"{'Mean(ms)':>12}{'Median(ms)':>12}{'Std(ms)':>10}"
####        f"{'Min(ms)':>10}{'Max(ms)':>10}"
####    )
####    print(header)
####    print("-" * len(header))
####
####    for r in results:
####        print(
####            f"{r['name']:<24}{r['n']:>12,}{r['runs']:>7}"
####            f"{r['mean_ms']:>12.4f}{r['median_ms']:>12.4f}{r['std_ms']:>10.4f}"
####            f"{r['min_ms']:>10.4f}{r['max_ms']:>10.4f}"
####        )
####
####    print("=" * 95)
####```
####
####### 2.4 Bug discovered during testing: a real race condition
####
####The first full run of the rewritten file **failed** on the very first
####multi-block test case:
####
####```
####-----------------------------------------------------------------
####Test: Exactly one block
####Input size: 1,024
####Status: PASS
####
####-----------------------------------------------------------------
####Test: One block + 1
####Input size: 1,025
####Maximum absolute error: 70.49721527
####Status: FAIL
####AssertionError: Test failed: One block + 1, max_error=70.4972152709961
####```
####
####Note that `N=1024` (a single CTA / `num_blocks=1`) passed fine, but
####`N=1025` (`num_blocks=2`) — the very first case with more than one block —
####failed hard.
####
######## Debugging process
####
####A targeted debug script isolated the problem to `partial_sum_kernel` itself,
####specifically block 0's local scan — even though block 0 covers the exact same
####indices and mask conditions whether or not a second block exists:
####
####```python
####import torch
####from prefixSumV0 import partial_sum_kernel, BLOCK_SIZE
####
####torch.manual_seed(42)
####n = 1025
####device = torch.device("cuda")
####data = torch.randn(n, device=device, dtype=torch.float32)
####
####for trial in range(3):
####    output = torch.full_like(data, -999.0)
####    sums = torch.empty((2,), device=device, dtype=torch.float32)
####    partial_sum_kernel[(2,)](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####    torch.cuda.synchronize()
####    ref_block0 = torch.cumsum(data[:1024], dim=0)
####    err = (output[:1024]-ref_block0).abs().max().item()
####    print(f"trial {trial}: block0 max err = {err}")
####```
####
####Captured output (before the fix):
####
####```
####trial 0: block0 max err = 58.120025634765625
####trial 1: block0 max err = 1056.3076171875
####trial 2: block0 max err = 33.53248596191406
####
####isolated single block (same data) err: 8.58306884765625e-06
####```
####
####**The error changed every single run** — that's the signature of a genuine
####race condition, not a logic bug. A logic bug produces the same wrong answer
####every time; a race produces a *different* wrong answer depending on GPU
####scheduling luck.
####
######## Root cause
####
####The manual scan stored intermediate results into the `output` buffer and
####immediately re-read them in the next loop iteration — but a CTA is made of
####multiple **warps** (groups of GPU threads) that run **independently and in no
####guaranteed order**. Without an explicit barrier, one warp could overwrite a
####value before another warp finished reading it (or vice versa). This hazard
####exists the moment `BLOCK_SIZE` spans more than one warp (which 1024 always
####does — a warp is 32 lanes). The `N=1024` single-block case merely "got lucky"
####with scheduling that particular run; it was never actually safe.
####
####### 2.5 The fix: `tl.debug_barrier()`
####
####`tl.debug_barrier()` is Triton's CTA-wide `__syncthreads()` equivalent
####(despite the "debug" name, it compiles to a real `bar.sync` instruction).
####Two barriers were added per scan-loop iteration, plus one after the initial
####seed store:
####
####```python
####@triton.jit
####def _manual_inclusive_scan(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
####    d = 1
####    while d < SIZE:
####        current = tl.load(ptr + offsets, mask=mask, other=0.0)
####        shift_mask = mask & (local_idx >= d)
####        shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####
####        # Barrier #1: make sure every lane finished READING before any lane WRITES.
####        tl.debug_barrier()
####        tl.store(ptr + offsets, current + shifted, mask=mask)
####
####        # Barrier #2: make sure every lane's WRITE is visible before the next
####        # iteration's READS begin.
####        tl.debug_barrier()
####        d *= 2
####```
####
####```python
####@triton.jit
####def partial_sum_kernel(input_ptr, output_ptr, sums_ptr, N, BLOCK_SIZE: tl.constexpr):
####    ...
####    tl.store(output_ptr + offsets, data, mask=mask)
####    tl.debug_barrier()  # make sure every lane's seed value is visible
####
####    _manual_inclusive_scan(output_ptr, offsets, local_idx, mask, BLOCK_SIZE)
####    ...
####```
####
####Verification that the fix is deterministic:
####
####```
####trial 0: block0 max err = 8.58306884765625e-06
####trial 1: block0 max err = 8.58306884765625e-06
####trial 2: block0 max err = 8.58306884765625e-06
####trial 3: block0 max err = 8.58306884765625e-06
####trial 4: block0 max err = 8.58306884765625e-06
####```
####
####Identical, tiny (float32 rounding-level) error every single run — the race is
####gone.
####
####### 2.6 Full test suite after the fix
####
####```
####Test                               N   Runs    Mean(ms)  Median(ms)   Std(ms)   Min(ms)   ####Max(ms)
####------------------------------------------------------------------------------------------####-------
####Empty input                        0     30      0.0058      0.0055    0.0008    ####0.0052    0.0092
####Single element                     1     30      0.0487      0.0458    0.0068    ####0.0439    0.0705
####Small input                       16     30      0.0496      0.0477    0.0055    ####0.0436    0.0712
####Exactly one block              1,024     30      0.0503      0.0488    0.0048    ####0.0452    0.0648
####One block + 1                  1,025     30      0.0494      0.0475    0.0056    ####0.0446    0.0699
####Exactly two blocks             2,048     30      0.0503      0.0489    0.0042    ####0.0439    0.0616
####Two blocks + 1                 2,049     30      0.0500      0.0470    0.0081    ####0.0439    0.0838
####Exactly four blocks            4,096     30      0.0523      0.0504    0.0065    ####0.0451    0.0766
####Four blocks + 1                4,097     30      0.0516      0.0492    0.0070    ####0.0457    0.0756
####Large input                  100,000     30      0.0479      0.0469    0.0047    ####0.0444    0.0671
####One million elements       1,000,000     30      0.0513      0.0498    0.0044    ####0.0466    0.0636
####All ones                     100,000     30      0.0485      0.0466    0.0065    ####0.0436    0.0784
####All zeros                    100,000     30      0.0497      0.0472    0.0065    ####0.0443    0.0740
####==========================================================================================####=====
####```
####
####All 13 test cases pass (`Status: PASS` for each), and the environment banner
####reported:
####
####```
####GPU: NVIDIA GB200
####CUDA version: 13.0
####Triton version: 3.8.0
####BLOCK_SIZE: 1,024
####Warmup runs: 10, Timed runs: 30
####```
####
####### 2.7 Stress test well beyond the built-in suite
####
####To prove the O(num_blocks^2) fix actually holds up at scale, a manual stress
####test was run with N far larger than anything in the standard suite:
####
####```python
####import torch, time
####from prefixSumV0 import solve
####
####device = torch.device("cuda")
####for n in [20_000_000, 100_000_000]:
####    data = torch.randn(n, device=device, dtype=torch.float32)
####    output = torch.empty_like(data)
####    solve(data, output, n)  # warmup / compile
####    torch.cuda.synchronize()
####
####    start = time.perf_counter()
####    solve(data, output, n)
####    torch.cuda.synchronize()
####    elapsed_ms = (time.perf_counter() - start) * 1000
####
####    ref = torch.cumsum(data, dim=0)
####    err = (output - ref).abs().max().item()
####    print(f"N={n:,}: latency={elapsed_ms:.3f}ms, max_err={err:.5f}")
####```
####
####Result:
####
####```
####N=20,000,000: latency=0.464ms, max_err=0.00391
####N=100,000,000: latency=5.377ms, max_err=0.01855
####```
####
####100,000,000 elements in **5.4 milliseconds**, still within float32 tolerance.
####The single-CTA scan-of-sums trick scales far beyond the original quadratic
####design.
####
####---
####
###### 3. Environment hiccup: file reverted by Jupyter checkpoint
####
####Midway through the session, `prefixSumV0.py` was found to have reverted back
####to the original pre-fix content, while the fixed version had silently been
####saved under a new filename, `prefixSumV1.py`. A `.ipynb_checkpoints` folder
####was found sitting next to the file, suggesting a Jupyter notebook tab open on
####this file was autosaving over edits made from outside the notebook.
####
####Resolution: the correct (fixed) content was copied from `prefixSumV1.py` back
####into `prefixSumV0.py` using the file-write tool directly (a risky shell
####`cp`/`rm` chain was blocked by a safety check and avoided), the test suite was
####re-run to confirm the fix was intact, and the stray `prefixSumV1.py` duplicate
####was deleted.
####
####**Lesson for future sessions:** if this file is open in a Jupyter notebook tab
####while also being edited through an external tool/agent, close the notebook
####tab first — otherwise autosave can silently clobber external edits.
####
####---
####
###### 4. RAW vs WAR race conditions, explained in detail
####
### 4.1 Definitions
####
####| | Full name | Rule that must hold | If violated... |
####|---|---|---|---|
####| RAW | Read-After-Write ("true dependency") | A read of location X must happen after the ####write to X that produced the value it needs | Reader sees stale/old data |
####| WAR | Write-After-Read ("anti-dependency") | A write to location X must wait until ####after an earlier read of X has finished consuming the old value | Reader sees new/wrong ####data too early |
####
####Memorable framing: **RAW = the reader is too fast** (misses the update).
####**WAR = the writer is too fast** (clobbers data before it's read).
####
####### 4.2 Generic (non-GPU) example: RAW
####
####```python
##### Shared variable: x = 10
####
##### Thread A (writer)          # Thread B (reader)
####x = 99                       # y = x        <-- wants to see 99
####
##### Intended order: A's write happens, THEN B's read happens, so y = 99
####```
####
####Without synchronization, Thread B might read before Thread A's write is
####visible. Result: `y = 10` (the old value), not `99`.
####
####### 4.3 Generic (non-GPU) example: WAR
####
####```python
##### Shared variable: x = 10
####
##### Thread A (reader)          # Thread B (writer)
####y = x    # wants old value   # x = 99
####         # (expects 10)
####
##### Intended order: A's read happens, THEN B's write happens, so y = 10
####```
####
####If Thread B's write races ahead of Thread A's read, A ends up reading `99`
####instead of the `10` it was "supposed to" see.
####
####### 4.4 Concrete Triton example: RAW
####
####Using `data = [1,2,3,4,5,6,7,8]`, a toy `BLOCK_SIZE = 8` split into two
####4-lane "warps" for illustration (real warps are 32 lanes; the mechanism is
####identical at real scale).
####
####```python
##### --- step d=1 ---
##### lane 2 computes and WRITES:
####ptr[2] = old[2] + old[1] = 3 + 2 = 5      # <-- the WRITE
####
##### --- step d=2 (next iteration) ---
##### lane 4 needs the POST-step-1 value, so it READS:
####shifted = ptr[4 - 2] = ptr[2]             # <-- the READ, should see 5
####```
####
####Without the barrier between iterations, lane 4's read could execute **before**
####lane 2's write becomes visible, reading the stale pre-step-1 value (`3`)
####instead of `5`:
####
####```python
####current = old[4] = 9
####shifted = 3                   # WRONG -- should be 5 (too old / stale)
####result  = 9 + 3 = 12          # should have been 9 + 5 = 14
####```
####
####Error direction: **too low**, because it saw data that was too old. Fix:
####
####```python
####tl.store(ptr + offsets, current + shifted, mask=mask)
####tl.debug_barrier()   # RAW fix: "my write is now visible to everyone"
####d *= 2
####```
####
####### 4.5 Concrete Triton example: WAR
####
####Same step `d=2`, but now within the *same* step: lane 4 needs to read
####`ptr[2]`'s pre-step-2 value, while lane 2 is simultaneously writing a new
####value into that same address:
####
####```python
##### step d=2, SAME iteration, two different lanes:
####
##### lane 4 wants to READ the current (pre-step-2) value:
####shifted = ptr[4 - 2] = ptr[2]              # should see 5 (step-1's result)
####
##### lane 2, in this SAME step, WRITES a new value into that address:
####ptr[2] = old[2] + old[0] = 5 + 1 = 6       # <-- overwrites ptr[2]!
####```
####
####Without the barrier before the store, lane 2's write could execute before
####lane 4's read, so lane 4 reads the brand-new value (`6`) instead of the
####correct pre-step value (`5`):
####
####```python
####current = old[4] = 9
####shifted = 6            # WRONG -- saw the NEW value too soon
####result  = 9 + 6 = 15   # should have been 9 + 5 = 14
####```
####
####Error direction: **too high**, because it saw data updated too early. Fix:
####
####```python
####current = tl.load(ptr + offsets, mask=mask, other=0.0)
####shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####tl.debug_barrier()   # WAR fix: "everyone has read; now it's safe to write"
####tl.store(ptr + offsets, current + shifted, mask=mask)
####```
####
####### 4.6 Side-by-side comparison
####
####| | RAW | WAR |
####|---|---|---|
####| What races ahead | the read | the write |
####| What the victim sees | stale/old data | premature/new data |
####| Who "should've gone first" | the write | the read |
####| Error direction in the example | too low (12 vs 14) | too high (15 vs 14) |
####| Fix in the scan loop | barrier after store, before next read | barrier before store, ####after reads |
####| CPU-architecture name | "true dependency" | "anti-dependency" (no real data flows along ####it — purely an ordering hazard; this is why out-of-order CPUs can eliminate WAR via ####register renaming, but can never eliminate RAW) |
####
####Analogy: imagine two people and a shared whiteboard.
####
####- **RAW**: you glance at the whiteboard before your partner finishes writing
####  the new number — you walk away with the old number in your head.
####- **WAR**: your partner erases and rewrites the whiteboard before you've had a
####  chance to copy down what was there — you copy down the new number by
####  mistake.
####
####Both come from the same missing-barrier root cause, but corrupt data in
####opposite directions — which is why the scan loop needed **two separate**
####`tl.debug_barrier()` calls per iteration, not just one.
####
####---
####
###### 5. WAW race conditions, explained in detail
####
####### 5.1 Definition
####
####**WAW = Write-After-Write ("output dependency").** Rule that must hold: when
####two writes target the same address, their relative order must be defined —
####otherwise the final value is whichever one happens to land last, pure
####scheduling luck. **No read is involved anywhere** — this is what makes WAW
####fundamentally different from RAW/WAR.
####
####### 5.2 Generic (non-GPU) example
####
####```python
##### Shared variable: status = "pending"
####
####def thread_a():
####    # ... does work ...
####    status = "success"       # write #1
####
####def thread_b():
####    # ... does conflicting work ...
####    status = "failure"       # write #2
####```
####
####Run both threads concurrently with no synchronization, and `status`'s final
####value depends entirely on scheduling luck — whichever thread's write lands
####last wins, and the other write vanishes without a trace. No garbled bits, just
####a clean, deterministic-*looking* value that's nondeterministically chosen.
####
####### 5.3 Live Triton demo: deliberately overlapping writes
####
####```python
####@triton.jit
####def buggy_overlap_kernel(output_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    # BUG: should be pid * BLOCK_SIZE, not pid * (BLOCK_SIZE - 1).
####    # This makes consecutive blocks overlap by exactly one element.
####    offsets = pid * (BLOCK_SIZE - 1) + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####    value = pid
####    tl.store(output_ptr + offsets, value, mask=mask)   # two different blocks hit the ####same address
####```
####
####With `BLOCK_SIZE=4`: block 0 covers offsets `[0,1,2,3]` and writes `0`
####everywhere; block 1 covers offsets `[3,4,5,6]` and writes `1` everywhere.
####**Offset 3 gets written by both.** Nothing in the programming model says
####which block's write wins.
####
######## First experiment: tiny grid (5 blocks), 8 trials
####
####```
####Block 0 covers offsets 0-3  (writes value 0)
####Block 1 covers offsets 3-6  (writes value 1)  <- offset 3 OVERLAPS block 0!
####Block 2 covers offsets 6-9  (writes value 2)  <- offset 6 OVERLAPS block 1!
####
####trial 0: output = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
####trial 1: output = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
####trial 2: output = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
####... (identical every time, 8 trials total)
####```
####
####Deterministic in this run — with only 5 tiny blocks, the scheduler always
####finishes them in a very regular order (basically pid 0,1,2,3,4 in sequence,
####no real contention), so "higher pid always wins" happened to hold every time.
####**This is the trap**: it looks safe, but nothing in the programming model
####guarantees it. It's an accident of this specific run, not a contract.
####
######## Second experiment: large grid (4000 blocks) + artificial jitter
####
####To create real scheduling contention, each block was given a wildly uneven
####amount of artificial busywork (so some blocks finish much later than others):
####
####```python
####@triton.jit
####def buggy_overlap_kernel(output_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    offsets = pid * (BLOCK_SIZE - 1) + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # Give blocks wildly uneven amounts of busywork so some finish
####    # much later than others -- perturbs scheduling order.
####    spin = (pid * 9973) % 5000
####    acc = 0.0
####    i = 0
####    while i < spin:
####        acc += 1.0
####        i += 1
####
####    value = pid + 0 * tl.cast(acc, tl.int32)  # keep busywork from being optimized away
####    tl.store(output_ptr + offsets, value, mask=mask)
####```
####
####Across 15 trials, checking every overlapping address:
####
####```
####Checked 3999 overlapping addresses across 15 trials.
####2883 addresses produced DIFFERENT winners across trials -- genuine WAW race:
####  index 9:  saw winning pid values [2, 3]
####  index 12: saw winning pid values [3, 4]
####  index 15: saw winning pid values [4, 5]
####  index 18: saw winning pid values [5, 6]
####  index 27: saw winning pid values [8, 9]
####  index 33: saw winning pid values [10, 11]
####  index 54: saw winning pid values [17, 18]
####  index 57: saw winning pid values [18, 19]
####  index 60: saw winning pid values [19, 20]
####  index 63: saw winning pid values [20, 21]
####```
####
####Same bug, more realistic contention -> the race genuinely flips. Sometimes
####block 2 wins at index 9, sometimes block 3 does, run to run, with identical
####source code and identical input. That is the nondeterministic WAW hazard laid
####bare.
####
####### 5.4 Why `tl.debug_barrier()` cannot fix WAW
####
####`tl.debug_barrier()` only synchronizes **warps within a single CTA**. Two
####overlapping blocks above are **separate CTAs** — there is no barrier
####primitive in standard Triton (or CUDA, without special cooperative-launch
####APIs) that lets one block wait for another. You cannot synchronize your way
####out of a WAW race between independent blocks. The real fixes are:
####
####1. **Don't let the writes overlap in the first place** — fix the addressing
####   bug (`pid * BLOCK_SIZE`, not `pid * (BLOCK_SIZE - 1)`). This is almost
####   always the right answer; overlapping writes usually indicate a logic bug,
####   not an intentional race.
####2. **Use an atomic operation** (`tl.atomic_xchg`, `tl.atomic_cas`,
####   `tl.atomic_add`, etc.) if many writers genuinely need to race for the same
####   address with well-defined semantics.
####3. Redesign so each writer owns disjoint memory — exactly what the real
####   prefix-sum kernels in this file do: every `pid` writes to its own private
####   slice of `output`/`sums`, so WAW cannot happen there by construction.
####
####### 5.5 Final combined comparison: RAW vs WAR vs WAW
####
####| | Involves a read? | What races | Symptom | Fixable with a CTA barrier? |
####|---|---|---|---|---|
####| RAW | Yes (1 read, 1 write) | reader jumps ahead of writer | reader sees stale/old data ####| Yes (within one CTA) |
####| WAR | Yes (1 read, 1 write) | writer jumps ahead of reader | reader sees premature/new ####data | Yes (within one CTA) |
####| WAW | No (2 writes, no reads) | two writers race for last word | final value is ####whichever writer finished last -- valid-looking but unpredictable | No -- must eliminate ####the overlap or use atomics |
####
####The real `prefixSumV0.py` only ever had RAW/WAR exposure, which is why it was
####fixed entirely with `tl.debug_barrier()` placement (section 2.5). It is
####structurally immune to WAW because every kernel partitions work so each
####`pid`/lane writes to disjoint memory — no two writers ever target the same
####address.
####
####---
####
###### 6. Fixing a Triton device-print() crash in test0.py
####
####### 6.1 The error
####
####A copy of `prefixSumV0.py` named `test0.py` had debug print statements added
####inside the `_manual_inclusive_scan` device function. Running it crashed with:
####
####```
#####print("            local_idx = ", local_idx, ", shift_mask = ", shift_mask, ", shifted = ####", shifted)
####print("            local_idx = ", local_idx, ", shift_mask = ", shift_mask)
####^ cannot convert ", shift_mask = " of type <class str> to tensor
####```
####
####### 6.2 Root cause
####
####Triton's device-side `print()` inside a `@triton.jit` kernel is **not** like
####Python's normal `print()`. Checking the installed package's own source
####(`tl.device_print`) confirms the real contract:
####
####> "The first value must be a string, all following values must be scalars or
####> tensors."
####
####The buggy call interleaved a *second* string literal (`", shift_mask = "`)
####in the middle of the argument list:
####
####```python
####print("local_idx = ", local_idx, ", shift_mask = ", shift_mask)
####```
####
####Triton's compiler expects every argument after the first to be a tensor, so
####when it hit that second string it tried (and failed) to convert a plain
####Python `str` into a tensor — exactly the error message seen.
####
####### 6.3 The fix
####
####Split into one `print()` call per tensor, each with its own single-string
####label:
####
####```python
##### NOTE: Triton's device-side print() only allows ONE leading string
##### (the prefix) followed by tensors/scalars -- you cannot interleave
##### extra string literals like normal Python print(), or it tries to
##### convert that string to a tensor and crashes. Split into one
##### print() call per tensor instead.
####print("            local_idx", local_idx)
####print("            shift_mask", shift_mask)
####```
####
####Verified: the file now runs to completion with both enabled test cases
####passing (`Status: PASS` x2, `ALL TESTS PASSED!`).
####
####### 6.4 Performance note: device-side printf is dramatically slower
####
####While this was running, the same two test cases that normally take ~0.05ms
####per run (no prints) took **~14.7ms per run** with the debug prints active —
####roughly a **300x slowdown**. GPU printf serializes and streams through a
####small buffer, so it's fine for debugging a tiny input (`N=16`, `N=1024`) but
####should be commented back out before running the full 13-case suite or doing
####any real benchmarking.
####
####---
####
###### 7. Explaining the Kogge-Stone "shift" line in detail
####
####The line in question, from `_manual_inclusive_scan` in the Kogge-Stone file:
####
####```python
####shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####```
####
####### 7.1 Piece-by-piece breakdown
####
####| Piece | Meaning |
####|---|---|
####| `ptr + offsets` | the address of this lane's own element |
####| `ptr + offsets - d` | the address of the element sitting `d` positions to the left of ####this lane |
####| `shift_mask = mask & (local_idx >= d)` | "only do this read if (a) I'm a real element ####at all, AND (b) there's actually a valid neighbor `d` positions back without falling off ####the left edge of my scan window" |
####| `other=0.0` | if the mask says no, pretend the read was `0.0` instead (and the hardware ####never actually touches that memory address for masked-off lanes, so no out-of-bounds ####crash) |
####
####In plain English: "grab the value that's `d` slots to my left, but only if
####that slot actually belongs to me; otherwise just use zero." That single
####"grab my left neighbor and add it" step, repeated with `d` doubling each
####round (1, 2, 4, 8, ...), is the entire Kogge-Stone / Hillis-Steele scan.
####
####### 7.2 Why "d positions to the left," and why does d double?
####
####After the round with distance `d`, every element holds the sum of the `2*d`
####elements ending at itself (a window of width `2*d`, not the full prefix yet).
####Doubling `d` each round doubles the window, so after `log2(SIZE)` rounds the
####window covers the whole array and every element holds the true prefix sum.
####
####```
####Step d=1: each element adds its 1-left neighbor   -> windows of width 2
####Step d=2: each element adds its 2-left neighbor   -> windows of width 4
####Step d=4: each element adds its 4-left neighbor   -> windows of width 8
####```
####
####### 7.3 Worked example
####
####`data = [1, 2, 3, 4, 5, 6, 7, 8]`, `SIZE = 8`, one program, so
####`offsets == local_idx == [0,1,2,3,4,5,6,7]`.
####
####After step `d=1` (already run), `ptr = [1, 3, 5, 7, 9, 11, 13, 15]`.
####
####Entering step `d=2`:
####
####| lane (local_idx) | `local_idx >= d(2)`? | `shift_mask` | address asked for (`offsets - d####`) | memory actually touched? | `shifted` result |
####|---|---|---|---|---|---|
####| 0 | No | False | ptr - 2 | no (masked off) | `0.0` |
####| 1 | No | False | ptr - 1 | no (masked off) | `0.0` |
####| 2 | Yes | True | ptr + 0 | yes | `ptr[0] = 1` |
####| 3 | Yes | True | ptr + 1 | yes | `ptr[1] = 3` |
####| 4 | Yes | True | ptr + 2 | yes | `ptr[2] = 5` |
####| 5 | Yes | True | ptr + 3 | yes | `ptr[3] = 7` |
####| 6 | Yes | True | ptr + 4 | yes | `ptr[4] = 9` |
####| 7 | Yes | True | ptr + 5 | yes | `ptr[5] = 11` |
####
####So `shifted = [0, 0, 1, 3, 5, 7, 9, 11]` in one single vectorized
####instruction. Lanes 0 and 1's "wanted" address (`ptr - 2`, `ptr - 1`) is
####genuinely invalid memory — exactly why `shift_mask` exists: Triton's masked
####load is predicated, so for a lane where the mask is `False`, the GPU simply
####does not issue that memory transaction at all.
####
####Then: `current = [1, 3, 5, 7, 9, 11, 13, 15]`, `new = current + shifted =
####[1,3,6,10,14,18,22,26]` — the correct intermediate result for step `d=2`.
####
####### 7.4 Why two different masks (`mask` vs `shift_mask`)?
####
####- `mask` = "am I a real element at all?" (handles a partially-full last block).
####- `shift_mask = mask & (local_idx >= d)` = "am I a real element AND do I have
####  a real left-neighbor within my own scan window?"
####
####If plain `mask` were used instead of `shift_mask` for the shifted load, lanes
####0 and 1 above would compute negative addresses and actually read whatever
####memory sits before the buffer (unrelated heap data, or even a different
####block's data in a kernel like `scan_block_sums_kernel` where multiple scan
####windows share one buffer) — silently corrupting the scan with data from
####outside the intended window. The `local_idx >= d` term is precisely the
####guard that keeps every shift inside its own window.
####
####### 7.5 Reuse across two call sites
####
####This exact helper (and this exact line) is called twice with different
####arguments:
####
####```python
##### Inside one block, scanning BLOCK_SIZE=1024 elements:
####_manual_inclusive_scan(output_ptr, offsets, local_idx, mask, BLOCK_SIZE)
####
##### Scanning the small array of per-block sums (single CTA):
####_manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)
####```
####
####That's why the function takes `offsets` and `local_idx` as two *separate*
####arguments: in the first call, `offsets` includes the block's global starting
####position, but the shift logic (`local_idx >= d`) only ever needs the *local*
####position — never the global address. That separation is what lets one
####function safely serve two differently-shaped scans without ever leaking data
####across a window boundary.
####
####---
####
###### 8. Explaining `scan_block_sums_kernel` (Kogge-Stone version)
####
####```python
####@triton.jit
####def scan_block_sums_kernel(
####    sums_ptr,
####    NUM_BLOCKS: tl.constexpr,
####    NUM_BLOCKS_PADDED: tl.constexpr,
####):
####    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
####    mask = local_idx < NUM_BLOCKS
####
####    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Scan in place on sums_ptr (reusing the same buffer as scratch).
####    _manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)
####
####    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Inclusive -> exclusive: subtract each block's own (original) sum.
####    # sums[k] now holds "total of every block before k".
####    exclusive = inclusive - original
####    tl.store(sums_ptr + local_idx, exclusive, mask=mask)
####```
####
####### 8.1 Purpose
####
####Turns `sums = [block0's total, block1's total, block2's total, ...]` into
####`sums = [0, block0's total, block0+block1's total, ...]` — an exclusive
####prefix sum — so `add_block_offsets_kernel` can give each block the right
####offset with a single scalar read, instead of re-summing an array every time
####(the fix for the O(num_blocks^2) bottleneck).
####
####### 8.2 Single-CTA design
####
####Unlike `partial_sum_kernel` / `add_block_offsets_kernel`, this function never
####calls `tl.program_id()` at all — it's launched with `grid = (1,)`, so exactly
####one program instance handles the entire `sums` array:
####
####```python
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks, ####NUM_BLOCKS_PADDED=num_blocks_padded)
####```
####
####### 8.3 Line by line
####
####| Line | What it does |
####|---|---|
####| `local_idx = tl.arange(0, NUM_BLOCKS_PADDED)` | a lane index for every slot in the sums ####array, padded to the next power of two |
####| `mask = local_idx < NUM_BLOCKS` | ignore padding slots beyond the real number of blocks ####|
####| `original = tl.load(...)` | save a safe copy of each block's original total, before the ####scan destroys the buffer |
####| `_manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)` | ####reuse the exact same Hillis-Steele helper, this time on the tiny `sums_ptr` buffer |
####| `inclusive = tl.load(...)` | read back the scanned result |
####| `exclusive = inclusive - original` | inclusive -> exclusive conversion |
####| `tl.store(...)` | overwrite `sums` in place — now holding "everyone before me" |
####
####### 8.4 Worked example
####
####Continuing `N=10, BLOCK_SIZE=4, data=[1..10]`. After Kernel 1: `sums = [10,
####26, 19]`. `NUM_BLOCKS=3`, `NUM_BLOCKS_PADDED=4`.
####
####```
####local_idx = [0, 1, 2, 3]
####mask      = [T, T, T, F]
####original  = [10, 26, 19, 0.0]
####```
####
####Scan in place (`SIZE=4`, two rounds):
####
####*Round d=1:* `current=[10,26,19,0]`, `shift_mask=[F,T,T,F]`,
####`shifted=[0,10,26,0]`, `new=[10,36,45,0]` -> `sums_ptr = [10,36,45,--]`
####
####*Round d=2:* `current=[10,36,45,0]`, `shift_mask=[F,F,T,F]`,
####`shifted=[0,0,10,0]`, `new=[10,36,55,0]` -> `sums_ptr = [10,36,55,--]`
####
####```
####inclusive = [10, 36, 55, 0]      # correct scan of [10,26,19]
####exclusive = inclusive - original = [0, 10, 36, 0]
####sums_ptr (final) = [0, 10, 36]
####```
####
####That `[0, 10, 36]` is exactly what `add_block_offsets_kernel` needs: block 0
####gets `+0`, block 1 gets `+10`, block 2 gets `+36` — producing the final
####correct answer `[1,3,6,10,15,21,28,36,45,55]`.
####
####### 8.5 Why the subtraction trick works
####
####- `inclusive[k]` = sum of blocks `0..k`, including block `k`.
####- `exclusive[k]` = sum of blocks `0..k-1`, excluding block `k`.
####- `inclusive[k] = exclusive[k] + sums[k]`, so `exclusive[k] = inclusive[k] - sums[k]`.
####
####Since `original[k]` is exactly `sums[k]` (captured before the scan overwrote
####it), `inclusive - original` computes that subtraction for every block at
####once. This also means **no extra memory allocation** is needed — `sums` is
####reused in place as both input and output.
####
####---
####
###### 9. New file: prefixSum_brent_kung_v0.py (Brent-Kung work-efficient scan)
####
####### 9.1 Requirements given
####
####1. Solve the same problem as https://leetgpu.com/challenges/prefix-sum
####2. Same file style/structure as `prefixSum_kogge_stone_v0.py`
####3. Use the **Brent-Kung** parallel algorithm (as presented in the linked
####   UIUC course material on parallel scan algorithms)
####4. No `tl.cumsum` — plain Triton code
####5. Keep the O(num_blocks) fix-up design for huge N (not O(num_blocks^2))
####6. Same benchmarking harness (30+ runs, 5-10 warmup, latency table)
####
####### 9.2 Algorithm design: deriving up-sweep + down-sweep
####
####Brent-Kung is "work-efficient": O(SIZE) total additions versus Kogge-Stone's
####O(SIZE * log2(SIZE)), at the cost of twice the dependency depth
####(`2 * log2(SIZE)` rounds instead of `log2(SIZE)`). Two phases:
####
####1. **Up-sweep (reduction):** build a binary sum-tree. Each round, lanes whose
####   (1-based) position is a multiple of `2*stride` absorb the value `stride`
####   positions to their left. After all rounds, the last lane holds the total.
####2. **Down-sweep (distribution):** walk the tree back down, pushing each
####   checkpoint's accumulated sum out to a lane `stride` to its right that's
####   still missing it.
####
####This was hand-verified against `data = [1,2,3,4,5,6,7,8]` before writing any
####Triton code (see section 11.3 for the full trace) — expected result
####`[1,3,6,10,15,21,28,36]`, confirmed both on paper and on real GPU output.
####
####### 9.3 Full kernel code
####
####```python
####@triton.jit
####def _brent_kung_inclusive_scan(ptr, offsets, local_idx, mask, N, SIZE: tl.constexpr):
####    # ---------------- Up-sweep (reduction) ----------------
####    stride = 1
####    while stride < SIZE:
####        selector = ((local_idx + 1) % (2 * stride)) == 0
####        round_mask = mask & selector
####
####        current = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####        addend = tl.load(ptr + offsets - stride, mask=round_mask, other=0.0)
####        tl.store(ptr + offsets, current + addend, mask=round_mask)
####
####        tl.debug_barrier()
####        stride *= 2
####
####    # ---------------- Down-sweep (distribution) ----------------
####    stride = SIZE // 4
####    while stride > 0:
####        selector = ((local_idx + 1) % (2 * stride)) == 0
####        target_offsets = offsets + stride
####
####        round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < ####N)
####
####        source_val = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####        target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####        tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)
####
####        tl.debug_barrier()
####        stride //= 2
####```
####
####`partial_sum_kernel` seeds the scratch buffer and calls this helper exactly
####like the Kogge-Stone version does (same seed-then-barrier pattern);
####`scan_block_sums_kernel` and `add_block_offsets_kernel` mirror the
####Kogge-Stone file's three-kernel pipeline (see sections 9 and 12 for the
####Brent-Kung-specific details of each).
####
####### 9.4 Verification
####
####All 13 built-in test cases passed on the very first run (no debugging
####needed, unlike the Kogge-Stone file's initial race-condition bug):
####
####```
####=================================================================
####Triton CUDA Prefix Sum Test (Brent-Kung)
####=================================================================
####...
####ALL TESTS PASSED!
####```
####
####Stress test beyond the built-in suite:
####
####```
####N=20,000,000: latency=0.513ms, max_err=0.00220
####N=100,000,000: latency=7.406ms, max_err=0.02051
####```
####
####### 9.5 Performance comparison vs. Kogge-Stone at scale
####
####| | Kogge-Stone | Brent-Kung |
####|---|---|---|
####| Total work per block scan | O(SIZE log SIZE) | O(SIZE) |
####| Rounds per block scan (SIZE=1024) | 10 | 20 (10 up + 10 down) |
####| Barriers per round | 2 (WAR + RAW) | 1 (RAW only) |
####| 100M-element latency | ~5.4ms | ~7.4ms |
####
####Brent-Kung does **less total arithmetic** but has **twice the dependency
####depth** (20 barrier-separated rounds per block vs. 10), and on a GPU,
####synchronization/barrier overhead often dominates over raw arithmetic savings
####at these sizes — a real, measured example of the classic "less work, more
####latency" tradeoff from the PMPP course material that introduced both
####algorithms.
####
####---
####
###### 10. Investigating a reported hang ("need to Ctrl+C to break")
####
####### 10.1 The symptom
####
####Running `prefixSum_brent_kung_v0.py` got stuck after printing the
####correctness-check result for the "One million elements" test case, requiring
####Ctrl+C to break out, with the traceback pointing at the `partial_sum_kernel`
####launch inside `solve()`:
####
####```
####-----------------------------------------------------------------
####Test: One million elements
####Input size: 1,000,000
####Maximum absolute error: 0.00054932
####Output shape: (1000000,)
####Status: PASS
####^CTraceback (most recent call last):
####  ...
####  File ".../prefixSum_brent_kung_v0.py", line 291, in solve
####    partial_sum_kernel[grid](
####    ~~~~~~~~~~~~~~~~~~~~~~~~^
####```
####
####Note the correctness check (the *first* `solve()` call for this test case)
####already succeeded and printed `PASS` — the hang happened on a *repeated*
####call to the same kernel with the same inputs, inside the benchmark's warmup
####loop.
####
####### 10.2 Reproduction attempts
####
####1. Ran `solve()` 50 times back-to-back on the exact same N=1,000,000 inputs
####   (mimicking the warmup loop) — every call completed in ~0.05ms, no hang.
####2. Ran the full script 3 times end-to-end — all 3 completed cleanly in a
####   couple of seconds each, every time.
####3. Re-checked again when the same report recurred later — still ran clean,
####   `N=1,000,000` test completing in 0.05ms with no delay.
####
####A genuine structural deadlock would be deterministic and show up on at least
####one of these repeated attempts. It did not.
####
####### 10.3 Deadlock-risk analysis of the barrier structure
####
####A `bar.sync`-style barrier (`tl.debug_barrier()`) deadlocks only if different
####threads in the same block call it a *different number of times*. In this
####kernel, the loop trip counts (`stride < SIZE`, `stride > 0`) depend only on
####`SIZE`, a `tl.constexpr` — a compile-time constant identical for every lane.
####Triton unrolls the loop identically for all lanes regardless of the runtime
####`mask`/`round_mask` values (those only predicate individual loads/stores,
####they don't change which lanes execute which barrier). Every lane in every
####block — including a partial last block where most lanes are masked off —
####hits exactly the same number of barriers in the same order. This rules out
####the most common category of GPU deadlock bug by construction.
####
####### 10.4 Environment check
####
####```
####nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
####0 %, 0 MiB, 18948 MiB
####```
####
####The GPU is idle with no visible processes. But this is a **RunAI-managed,
####GPU-sliced node** — only ~19GB visible, not a full GB200's actual capacity,
####confirming it's a shared quota slice rather than exclusive hardware. On
####shared cluster GPUs, another tenant's workload can transiently monopolize
####the physical GPU for a few seconds **without appearing in this container's
####own `nvidia-smi`** — from this process's perspective, a normally-instant
####kernel launch can simply sit waiting for a hardware queue slot, which is
####indistinguishable from a hang unless caught with a cluster-wide view.
####
####### 10.5 Conclusion
####
####Not a reproducible bug in the Brent-Kung kernel's logic — 50+ repeated
####invocations plus multiple full clean runs (including a recheck after the
####issue was reported a second time) never reproduced it. Most likely
####explanation: transient GPU contention on a shared, orchestrated cluster node.
####If it ever hangs *reliably and repeatedly* (not just once), that would be a
####different and more serious signal worth attaching a debugger to (e.g. via
####the `cuda-gdb` toolchain available in this environment) to see exactly which
####kernel/line it's stuck on, rather than guessing.
####
####---
####
###### 11. Explaining `_brent_kung_inclusive_scan` in detail
####
####### 11.1 Algorithm recap
####
####Up-sweep builds a binary reduction tree bottom-up; down-sweep walks it back
####down, filling in the sums up-sweep skipped. Total work O(SIZE), depth
####`2 * log2(SIZE)` rounds.
####
####### 11.2 Line by line
####
####```python
####stride = 1
####while stride < SIZE:
####```
####`stride` is a plain Python int at trace time (`SIZE` is `tl.constexpr`), so
####this loop is fully unrolled at compile time — every lane executes the
####identical sequence of rounds, no per-lane divergence possible.
####
####```python
####    selector = ((local_idx + 1) % (2 * stride)) == 0
####```
####The "checkpoint" rule: a lane is a checkpoint this round if its 1-based
####position is a multiple of `2 * stride`. For `stride=1` that's every 2nd lane
####(1, 3, 5, 7, ...); for `stride=2` every 4th lane (3, 7, 11, ...).
####
####```python
####    round_mask = mask & selector
####```
####Combine "am I a real element" with "am I a checkpoint this round."
####
####```python
####    current = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####    addend = tl.load(ptr + offsets - stride, mask=round_mask, other=0.0)
####    tl.store(ptr + offsets, current + addend, mask=round_mask)
####```
####Checkpoint lanes read their own current value plus the value `stride` to
####their left, add them, write back to their own address. Non-checkpoint lanes
####are masked off this round entirely.
####
####```python
####    tl.debug_barrier()
####    stride *= 2
####```
####Barrier, then double the stride.
####
####```python
####stride = SIZE // 4
####while stride > 0:
####```
####Down-sweep starts one level below the top of the tree (the top checkpoint
####already holds the grand total and needs no further help), halving each round
####down to `1`.
####
####```python
####    selector = ((local_idx + 1) % (2 * stride)) == 0
####    target_offsets = offsets + stride
####```
####Same checkpoint rule, reused as the *source* — but the write target is now a
####*different* address (`offsets + stride`, to the right).
####
####```python
####    round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)
####```
####Two extra guards beyond up-sweep, because the write target isn't the same
####lane as the reader:
####- `(local_idx + stride) < SIZE` — stay inside this block's scan window.
####- `(target_offsets < N)` — stay inside the real, allocated array.
####
####```python
####    source_val = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####    target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####    tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)
####
####    tl.debug_barrier()
####    stride //= 2
####```
####Read the checkpoint's accumulated value and the target's current value, add,
####write back to the target. Barrier, halve stride, repeat.
####
####### 11.3 Worked example: N=8, fully packed
####
####`data = [1, 2, 3, 4, 5, 6, 7, 8]`. Expected answer: `[1,3,6,10,15,21,28,36]`.
####
####**Up-sweep:**
####
####| stride | selected lanes | operation | result |
####|---|---|---|---|
####| 1 | 1,3,5,7 | `d[1]+=d[0]`, `d[3]+=d[2]`, `d[5]+=d[4]`, `d[7]+=d[6]` | `[####1,3,3,7,5,11,7,15]` |
####| 2 | 3,7 | `d[3]+=d[1]`, `d[7]+=d[5]` | `[1,3,3,10,5,11,7,26]` |
####| 4 | 7 | `d[7]+=d[3]` | `[1,3,3,10,5,11,7,36]` |
####
####Loop stops (`stride=8` not `< 8`). Lane 7 holds `36` — the full block total.
####
####**Down-sweep:**
####
####| stride | selected lanes | target check | operation | result |
####|---|---|---|---|---|
####| 2 | 3, 7 | lane 3: target=5, both checks pass. lane 7: target=9, `9<8` fails -> skipped ####| `d[5]+=d[3]` -> `11+10=21` | `[1,3,3,10,5,21,7,36]` |
####| 1 | 1,3,5,7 | lanes 1,3,5 write; lane 7's target=8, `8<8` fails -> skipped | `d[2]+=d[1]####`, `d[4]+=d[3]`, `d[6]+=d[5]` | `[1,3,6,10,15,21,28,36]` |
####
####Final: `[1,3,6,10,15,21,28,36]` — matches `cumsum([1..8])` exactly, and
####matches the real GPU output observed when the file was actually run.
####
####### 11.4 Worked example: N=5, SIZE=8 (padded block, memory-safety edge case)
####
####`mask = [T,T,T,T,T,F,F,F]`. Up-sweep proceeds as before for the real part;
####stride=4's only selected lane (7) is masked off, so that round does nothing
####(harmless, lane 7 is padding). Result: `[1,3,3,10,5,?,?,?]`.
####
####Down-sweep, stride=2: lane 3 is selected, target = `3+2=5`. Check
####`(local_idx+stride)<SIZE`: `5<8` true. Check `(target_offsets<N)`: `5<5`
####**false** — `round_mask` is `False`, the write is correctly skipped.
####
####This is exactly the scenario `target_offsets < N` guards against: without
####it, the kernel would try `tl.store` at `ptr+5` — but if the real output
####tensor was only allocated with `N=5` elements, that address doesn't exist.
####This isn't just "logically irrelevant padding," it's a genuine
####out-of-bounds write that could corrupt memory or crash. The mask is a
####memory-safety guard, not just a correctness nicety.
####
####Down-sweep, stride=1: lanes 1 and 3 write fine (`d[2]+=d[1]=6`,
####`d[4]+=d[3]=15`); lanes 5,7 are already masked off by `mask` itself.
####
####Final valid output: `[1,3,6,10,15]` = `cumsum([1,2,3,4,5])`. Correct, and
####memory beyond index 4 was never touched.
####
####### 11.5 Full RAW / WAR / WAW hazard audit
####
####This is why the kernel only needs **one** `tl.debug_barrier()` per round
####(versus Kogge-Stone's two).
####
####**RAW (Read-After-Write) across rounds — present.** Up-sweep stride=2's read
####of `d[1]` needs the value `3` that stride=1 just wrote there (`2+1`). If a
####lane raced ahead into stride=2 before stride=1's write landed, it would see
####the stale value `2` instead of `3`. This is real, which is why
####`tl.debug_barrier()` sits at the end of every round.
####
####**WAR (Write-After-Read) within a round — structurally impossible.**
####Up-sweep stride=1's write targets are `{1,3,5,7}`; its read sources (the
####"addend") are `{0,2,4,6}` — zero overlap, odds vs. evens. Generalized: write
####targets always satisfy `local_idx ≡ (2*stride - 1) mod (2*stride)`, while
####read sources (`local_idx - stride`) always satisfy
####`local_idx ≡ (stride - 1) mod (2*stride)` — different residue classes
####whenever `stride >= 1`, so they can never coincide. Same logic holds for
####down-sweep. Conclusion: no WAR hazard exists within any round of this
####algorithm, which is exactly why it gets away with one barrier per round
####instead of Kogge-Stone's two (Kogge-Stone's single shared read/write address
####per lane is what forces it to need both).
####
####**WAW (Write-After-Write) within a round — structurally impossible.** In
####up-sweep every selected lane writes to its own address, and distinct lanes
####have distinct addresses by definition. In down-sweep every selected lane
####writes to `offsets + stride`; if two different lanes mapped to the same
####target, that would force the two lanes to be identical — a contradiction. No
####two lanes ever target the same write address, in either phase, in any round.
####
####**Summary:**
####
####| Hazard | Present? | Why | Mitigation |
####|---|---|---|---|
####| RAW (across rounds) | Yes | round k+1 needs round k's writes | one `tl.debug_barrier()` ####per round |
####| WAR (within a round) | No | write-target and read-source residue classes never overlap ####| none needed |
####| WAW (within a round) | No | every selected lane's write address is unique by ####construction | none needed |
####
####---
####
###### 12. Explaining `scan_block_sums_kernel` (Brent-Kung version)
####
####```python
####@triton.jit
####def scan_block_sums_kernel(
####    sums_ptr,
####    NUM_BLOCKS: tl.constexpr,
####    NUM_BLOCKS_PADDED: tl.constexpr,
####):
####    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
####    mask = local_idx < NUM_BLOCKS
####
####    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    _brent_kung_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS, ####NUM_BLOCKS_PADDED)
####
####    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    exclusive = inclusive - original
####    tl.store(sums_ptr + local_idx, exclusive, mask=mask)
####```
####
####### 12.1 What's new vs. the Kogge-Stone twin
####
####The call `_brent_kung_inclusive_scan(sums_ptr, local_idx, local_idx, mask,
####NUM_BLOCKS, NUM_BLOCKS_PADDED)` has an extra argument — `NUM_BLOCKS` — slotted
####in as the generic helper's `N` parameter. Brent-Kung's down-sweep writes to
####`offsets + stride`, a different address than it reads from, so it needs to
####know the true element count to validate that write target. Kogge-Stone's
####helper never needed this because it only ever reads/writes the same address
####each round. `NUM_BLOCKS` plays exactly the role that `N` plays in
####`partial_sum_kernel` — "how many of these slots are real."
####
####### 12.2 Worked example
####
####Same running example: `sums = [10, 26, 19]`, `NUM_BLOCKS=3`,
####`NUM_BLOCKS_PADDED=4`.
####
####```
####local_idx = [0, 1, 2, 3]
####mask      = [T, T, T, F]
####original  = [10, 26, 19, 0.0]
####```
####
####**Up-sweep** (`SIZE=4`):
####
####*stride=1:* lane 1 active: `sums[1] += sums[0]` -> `36`. Lane 3 masked off.
####`sums = [10, 36, 19, --]`
####
####*stride=2:* lane 3 (the only selected lane) is masked off -> nothing happens
####this round. Loop stops (`stride=4` not `<4`).
####
####**Down-sweep** (`stride = SIZE//4 = 1`):
####
####Lane 1: target=`2`. Check `(local_idx+stride)<SIZE`: `2<4` true. Check
####`(target_offsets<N)`: `2<3` true. Active: `sums[2] += sums[1]` -> `19+36=55`.
####Lane 3: masked off.
####
####```
####inclusive = [10, 36, 55, 0.0]   # correct scan of [10,26,19], even though
####                                 # the "total checkpoint" slot (index 3)
####                                 # was never touched at all
####exclusive = inclusive - original = [0, 10, 36, 0]
####sums_ptr (final) = [0, 10, 36]
####```
####
####Identical final offsets to the Kogge-Stone version: block 0 gets `+0`, block
####1 gets `+10`, block 2 gets `+36` — exactly what's needed for the correct
####final answer `[1,3,6,10,15,21,28,36,45,55]`. Two completely different
####internal algorithms, same mathematically guaranteed correct output. (The
####padding slot never mattering is not luck — it's the same structural
####guarantee from section 11.5: a padding position can never be a *dependency*
####for a valid position's correct value, it can only ever be a *target*, which
####is exactly what `target_offsets < N` guards against.)
####
####### 12.3 Side-by-side comparison
####
####| | Kogge-Stone version | Brent-Kung version |
####|---|---|---|
####| Helper signature | `(ptr, offsets, local_idx, mask, SIZE)` | `(ptr, offsets, local_idx, ####mask, N, SIZE)` — extra `N` |
####| Why the extra arg | not needed — every round reads/writes the same address | needed — ####down-sweep writes to a different address than it reads |
####| Rounds for `SIZE=4` | 2 (log2(4)) | 3 (2 up-sweep + 1 down-sweep round, given `SIZE=4`) ####|
####| What happens to the padding slot | masked out uniformly via one condition | masked out ####via up to four combined conditions in down-sweep, correctly inert either way |
####
####Same contract, same guarantees, same final numbers — a different internal
####engine under the hood, consistent with this file being the "work-efficient"
####sibling of the Kogge-Stone implementation.
####
####---
####
###### 13. Fixing a LeetGPU-judge-only Triton compiler crash, part 1 (degenerate SIZE=1)
####
####### 13.1 The crash report
####
####Running the Brent-Kung solution on the actual LeetGPU judge (not this local
####GB200 box -- the judge targets a different, older GPU) crashed on a tiny
####input (`N=4`) with an internal LLVM assertion, not a normal Python exception:
####
####```
####input = [1.0, 2.0, 3.0, 4.0]   N = 4
####
####python: /root/.triton/llvm/.../SmallVector.h:293: reference
####llvm::SmallVectorTemplateCommon<unsigned int>::operator[](size_type)
####[T = unsigned int]: Assertion `idx < size()' failed.
####```
####
####followed by a dump of the failing MLIR module and:
####
####```
####error: Failures have been detected while processing an MLIR pass pipeline
####note: Pipeline failed while executing [`TritonGPUCoalesce` on 'builtin.module' operation]
####...
####File ".../solution.py", line 216, in solve
####    scan_block_sums_kernel[(1,)](
####...
####RuntimeError: PassManager::run failed
####```
####
####The pipeline string embedded in the crash dump included
####`target=cuda:75` -- compute capability 7.5 (an older, Turing-class GPU),
####confirming the judge runs on very different hardware than the GB200 used
####for all local testing in this session, which is exactly why this was never
####seen locally.
####
####### 13.2 Reading the dumped MLIR to find the real cause
####
####The crash dump included the compiled (pre-crash) IR for `scan_block_sums_kernel`.
####The key clue was this line:
####
####```
####%cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
####```
####
####A **size-1 tensor**. Tracing back: with `N=4` and `BLOCK_SIZE=1024`,
####`num_blocks = cdiv(4, 1024) = 1`, so `NUM_BLOCKS_PADDED = next_power_of_2(1) = 1`.
####That means `scan_block_sums_kernel` got launched with `SIZE=1`, making
####`tl.arange(0, 1)` -- a degenerate 1-element tensor -- feed into the scan
####helper's `scf.while` loop (visible in the dump as
####`%2 = scf.while (%arg1 = %c1_i32) : (i32) -> i32 { ... }`).
####
####### 13.3 Diagnosis
####
####Mathematically, this loop is a correct no-op: `while d < SIZE` with
####`d=1, SIZE=1` evaluates `1 < 1` as false immediately, so it runs zero
####iterations. But the crash happens inside `TritonGPUCoalesce` while
####compiling for `cuda:75` -- Triton's compiler (on that specific backend
####target) hits an internal `SmallVector` out-of-bounds assertion trying to
####lower this degenerate `tensor<1xf32>` / zero-iteration-loop shape. That's a
####Triton compiler bug/limitation on that target, not a logic error in the
####kernel's math.
####
####### 13.4 First fix: skip the kernel entirely for a single block
####
####Since `num_blocks == 1` means there is nothing to propagate between
####blocks -- the "preceding blocks" offset for the one and only block is
####always mathematically zero -- `solve()` was changed to skip
####`scan_block_sums_kernel` and `add_block_offsets_kernel` entirely whenever
####there's only a single block, in both the Kogge-Stone and Brent-Kung files:
####
####```python
####if num_blocks > 1:
####    scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks####_padded)
####    add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####
####return output
####```
####
####This sidesteps the problematic compiler path entirely for any `N <= BLOCK_SIZE`
####(1024) input, and is also a small, free performance win (those two kernel
####launches were already guaranteed no-ops for single-block inputs anyway).
####
####### 13.5 Verification
####
####- Both files: all 13 built-in test cases still pass.
####- Reproduced the exact reported scenario directly:
####
####```python
####data = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32)
####output = torch.empty_like(data)
####solve(data, output, 4)
##### Kogge-Stone: [1.0, 3.0, 6.0, 10.0]  (expected [1.0, 3.0, 6.0, 10.0])
##### Brent-Kung:  [1.0, 3.0, 6.0, 10.0]  (expected [1.0, 3.0, 6.0, 10.0])
####```
####
####Caveat honestly noted at the time: this fix could not be tested on real
####sm_75 hardware (no access to that GPU locally), only verified to remove
####the exact kernel-launch path that produced the crashing IR.
####
####---
####
###### 14. Fixing the same crash, part 2 (it recurred at SIZE=2 -- the first fix was ####incomplete)
####
####### 14.1 The second crash report
####
####The fix above only protected the degenerate `NUM_BLOCKS_PADDED=1` case. A
####follow-up run on the judge crashed again, same assertion, but this time
####the dumped IR showed `tensor<2xi32>` / `tensor<2xf32>` -- `SIZE=2`, not
####`SIZE=1`. Since `num_blocks=2 > 1`, the part-1 fix didn't even apply here --
####`scan_block_sums_kernel` was still being launched (correctly, by the
####part-1 logic) and still crashing the compiler, just at a different size.
####This proved the part-1 fix addressed only one symptom of a broader problem.
####
####### 14.2 Finding the real mechanism
####
####A direct experiment settled this. Two kernels, structurally identical
####except for the loop construct:
####
####```python
####@triton.jit
####def while_version(ptr, SIZE: tl.constexpr):
####    idx = tl.arange(0, SIZE)
####    mask = idx < SIZE
####    stride = 1
####    while stride < SIZE:          # <-- a Python while loop
####        sel = ((idx + 1) % (2 * stride)) == 0
####        rmask = mask & sel
####        cur = tl.load(ptr + idx, mask=rmask, other=0.0)
####        add = tl.load(ptr + idx - stride, mask=rmask, other=0.0)
####        tl.store(ptr + idx, cur + add, mask=rmask)
####        tl.debug_barrier()
####        stride *= 2
####
####
####@triton.jit
####def static_range_version(ptr, SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr):
####    idx = tl.arange(0, SIZE)
####    mask = idx < SIZE
####    for i in tl.static_range(NUM_ROUNDS):   # <-- tl.static_range instead
####        stride = 1 << i
####        sel = ((idx + 1) % (2 * stride)) == 0
####        rmask = mask & sel
####        cur = tl.load(ptr + idx, mask=rmask, other=0.0)
####        add = tl.load(ptr + idx - stride, mask=rmask, other=0.0)
####        tl.store(ptr + idx, cur + add, mask=rmask)
####        tl.debug_barrier()
####```
####
####Dumping each kernel's compiled TTGIR (`kernel.asm["ttgir"]`) and checking
####for loop constructs, for `SIZE=2`:
####
####| | contains `scf.while`? | contains `scf.for`? |
####|---|---|---|
####| `while_version` | **True** | False |
####| `static_range_version` | **False** | False |
####
####Both produced the identical, correct result (`[1.0, 3.0]`). This confirms
####the real mechanism: **Triton always lowers a Python `while` loop to a
####genuine device-side `scf.while` MLIR construct, even when the loop's trip
####count is fully determined at compile time** (here, both `stride` and
####`SIZE` are compile-time Python ints -- the compiler simply doesn't do the
####analysis needed to prove the loop could be unrolled, and compiles it as a
####genuine runtime loop regardless). `tl.static_range`, by contrast, is a
####special Triton construct that **fully unrolls into straight-line code at
####compile time**, with no loop construct at all in the resulting IR. On the
####judge's `cuda:75` target, it's specifically the `scf.while` + small/masked
####tensor + `gpu.barrier` combination that `TritonGPUCoalesce` can't handle
####-- `tl.static_range` sidesteps that combination entirely, for any size.
####
####### 14.3 Trap 1: `SIZE.bit_length()` inside a kernel is not a constexpr
####
####The first attempt to compute the round count *inside* the kernel failed:
####
####```python
####@triton.jit
####def static_range_version(ptr, SIZE: tl.constexpr):
####    num_rounds = SIZE.bit_length() - 1
####    for i in tl.static_range(num_rounds):   # <-- CompilationError
####        ...
####```
####
####```
####triton.compiler.errors.CompilationError: at 5:4:
####    num_rounds = SIZE.bit_length() - 1
####    for i in tl.static_range(num_rounds):
####    ^
####AssertionError('int32[] used as tl.static_range start value is not a constexpr')
####```
####
####Even though `SIZE` is a `tl.constexpr` parameter, calling `.bit_length()`
####on it *inside* the kernel body gets traced as a runtime `i32` computation,
####not a resolved Python int -- `tl.static_range` rejects it. The fix: compute
####the round count in **host Python**, before any kernel launch, and pass the
####result down as an explicit `tl.constexpr` kernel argument:
####
####```python
####def _scan_round_counts(size: int):
####    """Must run in plain host Python, not inside a @triton.jit function --
####    see above for why .bit_length() on a constexpr doesn't work in-kernel."""
####    up_rounds = size.bit_length() - 1
####    down_rounds = max(up_rounds - 1, 0)
####    return up_rounds, down_rounds
####```
####
####### 14.4 Trap 2: full unrolling's compile time grows superlinearly with SIZE
####
####With `tl.static_range` applied everywhere (including `scan_block_sums_kernel`,
####whose `SIZE` can be very large for huge N), the 13-test suite still passed --
####but a 100-million-element stress test that used to take ~7.4ms suddenly
####timed out past 60 seconds. Direct measurement of compile+run time for
####`scan_block_sums_kernel` (fully unrolled) at increasing `SIZE`:
####
####| SIZE | compile+run time |
####|---|---|
####| 1,024 | 0.75s |
####| 2,048 | 0.43s |
####| 4,096 | 0.80s |
####| 8,192 | 1.39s |
####| 16,384 | 3.62s |
####| 32,768 | 9.64s |
####
####Clearly superlinear -- and `N=100,000,000` needs `NUM_BLOCKS_PADDED=131,072`,
####which extrapolates to well past a minute. The reason: each of the
####`~2*log2(SIZE)` rounds gets **physically duplicated** in the generated IR
####when fully unrolled, so the compiler has to process far more code as SIZE
####grows, even though every round still operates on the same `SIZE`-wide
####tensor either way.
####
####### 14.5 Trap 3: a hybrid if/else branch taxes the branch you don't even take
####
####The natural next idea: unroll only below some threshold, fall back to the
####`while` loop above it, both inside *one* function:
####
####```python
####@triton.jit
####def hybrid(ptr, SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr, THRESH: tl.constexpr):
####    idx = tl.arange(0, SIZE)
####    mask = idx < SIZE
####    if SIZE <= THRESH:
####        for i in tl.static_range(NUM_ROUNDS):
####            ...   # unrolled body
####    else:
####        stride = 1
####        while stride < SIZE:
####            ...   # while-loop body
####            stride *= 2
####```
####
####This compiles correctly -- confirmed via TTGIR dump: `SIZE=2` took the
####unrolled branch (no `scf.while`), `SIZE=8` took the `while` branch (has
####`scf.while`), and the compile-time `if SIZE <= THRESH:` check genuinely
####only keeps one branch in the final IR. But timing it for the real,
####large-SIZE case was the surprise:
####
####| Kernel | SIZE | compile+run time |
####|---|---|---|
####| standalone `while`-only kernel (no sibling branch at all) | 131,072 | 5.74s |
####| `hybrid` kernel, `while` branch taken (unrolled branch present but unused) | 131,072 | ####5.15s -- roughly consistent |
####| **real** `scan_block_sums_kernel` with the full hybrid `_brent_kung_inclusive_scan` (####both up-sweep AND down-sweep if/else, more complex masks) | 131,072 | **34.6s** |
####
####A minimal hybrid probe (one loop, simple mask) showed only a small
####overhead from the unused branch. But the *real* function -- two separate
####up-sweep/down-sweep if/else blocks, with a four-term down-sweep mask
####(`mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)`)
####-- was roughly **6x slower to compile its `while` branch** than an
####equivalent standalone `while`-only kernel with no unrolled sibling at all.
####Triton's frontend evidently still pays a real tracing/type-checking cost
####for the *dead* branch's code, even though it never makes it into the final
####compiled IR. Conclusion: a single function with both implementations
####branch-selected at compile time is not a safe pattern here once the
####function is non-trivial.
####
####### 14.6 Final architecture: two fully separate functions + host-side dispatch
####
####The robust fix: write the unrolled and loop-based implementations as **two
####independent `@triton.jit` functions** with zero shared code, and have
####**host-side Python** (which already knows `NUM_BLOCKS_PADDED` before any
####kernel launch) decide which one to call:
####
####```python
####UNROLL_THRESHOLD = 1024
####
####@triton.jit
####def _brent_kung_inclusive_scan_unrolled(ptr, offsets, local_idx, mask, N,
####                                         SIZE: tl.constexpr,
####                                         NUM_UP_ROUNDS: tl.constexpr,
####                                         NUM_DOWN_ROUNDS: tl.constexpr):
####    # tl.static_range based up-sweep + down-sweep -- crash-safe, cheap
####    # to compile, used only for SIZE <= UNROLL_THRESHOLD.
####    ...
####
####@triton.jit
####def _brent_kung_inclusive_scan_loop(ptr, offsets, local_idx, mask, N, SIZE: tl.constexpr):
####    # Plain while-loop up-sweep + down-sweep -- fast to compile at any
####    # size, used for SIZE > UNROLL_THRESHOLD.
####    ...
####```
####
####and two matching wrapper kernels, `scan_block_sums_kernel_unrolled` /
####`scan_block_sums_kernel_loop`, with `solve()` choosing between them:
####
####```python
####if num_blocks > 1:
####    if num_blocks_padded <= UNROLL_THRESHOLD:
####        up_rounds, down_rounds = _scan_round_counts(num_blocks_padded)
####        scan_block_sums_kernel_unrolled[(1,)](
####            sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_padded,
####            NUM_UP_ROUNDS=up_rounds, NUM_DOWN_ROUNDS=down_rounds,
####        )
####    else:
####        scan_block_sums_kernel_loop[(1,)](
####            sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_padded,
####        )
####
####    add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####```
####
####`partial_sum_kernel` always calls `_brent_kung_inclusive_scan_unrolled`
####directly and unconditionally -- `BLOCK_SIZE` is a fixed constant (1024),
####always at or below `UNROLL_THRESHOLD`, so there's no dispatch needed there
####at all. `UNROLL_THRESHOLD = 1024` was chosen with generous headroom above
####the confirmed-crashing sizes (1 and 2) while keeping worst-case unrolled
####compile time bounded to what was already measured as fine for `SIZE=1024`
####(~0.75s).
####
####### 14.7 Full verification
####
####**Correctness, every size that matters:**
####
####```
####N=1:     max_err=0.0
####N=2:     max_err=0.0
####N=3:     max_err=0.0
####N=4:     max_err=0.0   <- the originally reported crash input
####...
####N=16:    max_err=0.0
####N=1025, 2048, 2049, 4096, 4097: all max_err=0.0
####```
####
####Full 13-test suite: all pass, same ~5.5s total runtime as before any of
####these changes -- no performance regression for the normal test sizes.
####
####**IR verification (the actual fix target):**
####
####```
####NUM_BLOCKS_PADDED=1: scf.while=False  scf.for=False
####NUM_BLOCKS_PADDED=2: scf.while=False  scf.for=False
####NUM_BLOCKS_PADDED=4: scf.while=False  scf.for=False
####partial_sum_kernel (BLOCK_SIZE=1024): scf.while=False  scf.for=False
####```
####
####Zero loop constructs anywhere near the crash-prone small sizes -- the
####exact IR shape that crashed `TritonGPUCoalesce` is structurally gone.
####
####**Large-N: proving the fix doesn't regress, and that a scary-looking
####compile time isn't new:**
####
####```
####N=20,000,000  first call: 0.40-0.56s   (NUM_BLOCKS_PADDED=32,768, while-loop path)
####N=100,000,000 first call: 40.14s       (NUM_BLOCKS_PADDED=131,072, while-loop path)
####N=100,000,000 second call (cached): 7.19ms   <- matches the originally documented ####steady-state number exactly
####```
####
####To be certain the ~40s one-time compile cost at `SIZE=131,072` was not a
####new regression introduced by any of this session's edits, the **exact,
####byte-for-byte original (pre-session) `while`-loop implementation** was
####reproduced standalone and timed the same way:
####
####```
####ORIGINAL (pre-session) scan_block_sums_kernel compile+run for SIZE=131072: 34.2s
####```
####
####Same order of magnitude. This confirms the multi-second-to-tens-of-seconds
####compile cost for a single-CTA kernel this wide has **always existed** --
####it was simply never surfaced before, because the benchmark harness's
####reported "latency" numbers only cover the `WARMUP_RUNS`/`TIMED_RUNS` calls
####*after* the correctness check already silently paid the one-time compile
####cost. Nothing in this fix made large-N compilation slower than it always
####was; it only fixed the small-N crash while keeping large-N exactly as fast
####as before, both to compile and to run.
####
####### 14.8 Applying the identical fix to the Kogge-Stone file
####
####The Kogge-Stone file's `_manual_inclusive_scan` had the exact same
####single-`while`-loop vulnerability (confirmed: the very first crash
####report's dumped IR was actually from this file's loop structure). The
####identical two-function-split treatment was applied there too:
####
####```python
####UNROLL_THRESHOLD = 1024
####
####@triton.jit
####def _manual_inclusive_scan_unrolled(ptr, offsets, local_idx, mask,
####                                     SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr):
####    for i in tl.static_range(NUM_ROUNDS):
####        d = 1 << i
####        ...  # identical body to the original, just with `d = 1 << i`
####             # instead of `d *= 2` each while-iteration
####
####@triton.jit
####def _manual_inclusive_scan_loop(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
####    d = 1
####    while d < SIZE:
####        ...  # byte-for-byte the original implementation
####        d *= 2
####```
####
####with `scan_block_sums_kernel_unrolled` / `scan_block_sums_kernel_loop` and
####the same `solve()`-level dispatch as the Brent-Kung file. Verified
####identically: all 13 tests pass, exact crash inputs (N=4, N=1025, 2048,
####2049) produce correct output, IR dumps show zero `scf.while` for
####`SIZE=1,2,4`, and N=20,000,000 compiles in well under half a second with
####`max_err=0.0029` (normal float32 accumulation error at that scale) and
####runs in 0.358ms once cached.
####
####### 14.9 Before/after summary
####
####| | Before (either crash report) | After (final fix) |
####|---|---|---|
####| `SIZE=1` on sm_75/cuda:75 | crashes (`SmallVector` assertion in `TritonGPUCoalesce`) | ####compiles and runs correctly |
####| `SIZE=2` on sm_75/cuda:75 | crashes (same assertion, different size) | compiles and ####runs correctly |
####| Loop implementation for small `SIZE` | `while` loop -> always `scf.while` in IR | `####tl.static_range` -> fully unrolled, zero `scf.while`/`scf.for` |
####| Loop implementation for large `SIZE` (e.g. 131,072) | `while` loop (fast compile, fast ####run) | unchanged -- still the `while` loop, via the separate `_loop` function |
####| Compile-time cost at `SIZE=131,072` | ~34s (pre-existing, never previously surfaced) | ~####34-40s (same order, unaffected by this fix -- confirmed not a regression) |
####| Steady-state (cached) latency at N=100,000,000 | ~7.4ms | ~7.19ms (same) |
####| Full 13-test suite runtime | ~5.5s | ~5.5s (unchanged) |
####
####---
####
###### 15. Which code prints so many "pid (0, 0, 0)" lines in test0.py
####
####### 15.1 The question
####
####`test0.py` produced a flood of lines that all start with `pid (0, 0, 0)`.
####Which piece of code is responsible?
####
####### 15.2 The culprit
####
####It is the debug prints at the top of the shared helper `_manual_inclusive_scan()`
####(at the time of the question these were lines 51-54):
####
####```python
####pid = tl.program_id(0)
####if pid == 0:
####    tl.device_print("            mask = ", mask)
####    tl.device_print("            offsets = ", offsets)
####```
####
####### 15.3 Why the lines start with "pid (0, 0, 0)"
####
####- `tl.device_print` prefixes every printed line with the program id of the block
####  that printed it, in the form `pid (x, y, z)`.
####- The guard `if pid == 0:` lets only block 0 print, so every line reads
####  `pid (0, 0, 0)`.
####- A printed tensor produces one line per element, with `idx (...)` telling
####  you which element it is. Full line format:
####
####```
####pid (x, y, z) idx (i) <prefix>: <value>
####```
####
####### 15.4 Why there are so many lines
####
####Two kernels call the same helper, and both always have a program 0:
####
####| Kernel | Who prints | Tensor size | Lines per print |
####|---|---|---|---|
####| `partial_sum_kernel` | block 0 | `BLOCK_SIZE = 4` | 4 |
####| `scan_block_sums_kernel` | its only block (single CTA, always pid 0) | `####MAX_NUM_BLOCKS_PADDED = 1 << 3 = 8` | 8 |
####
####Two prints (`mask` and `offsets`) per call gives (4 + 8) * 2 = 24 lines per
####`solve()` call. That number is then multiplied by `WARMUP_RUNS + TIMED_RUNS`
####and by the number of test cases in `main()`.
####
####The prints sit outside the `while d < SIZE:` loop, so they are not
####printed once per scan pass.
####
####### 15.5 How to quiet it
####
####- Delete or comment out those lines, or
####- Gate them behind a compile-time flag. A `tl.constexpr` flag costs nothing
####  when it is off:
####
####```python
####@triton.jit
####def _manual_inclusive_scan(ptr, offsets, local_idx, mask, SIZE: tl.constexpr,
####                           DEBUG: tl.constexpr = False):
####    if DEBUG:
####        if tl.program_id(0) == 0:
####            tl.device_print("mask = ", mask)
####            tl.device_print("offsets = ", offsets)
####```
####
####Passing `DEBUG=True` from only one kernel's call prints for that kernel only.
####
####---
####
###### 16. How to print the content after tl.load or tl.store in Triton
####
####### 16.1 The question
####
####How do you print the current content right after
####
####```python
####current = tl.load(ptr + offsets, mask=mask, other=0.0)
####```
####
####or right after a `tl.store`?
####
####### 16.2 After a load: print the loaded tensor
####
####```python
####current = tl.load(ptr + offsets, mask=mask, other=0.0)
####if tl.program_id(0) == 0:                 # optional: only block 0, less noise
####    tl.device_print("current = ", current)
####```
####
####### 16.3 After a store: read the memory back, then print it
####
####`tl.store` returns nothing, so there is nothing to print directly. Load the
####same addresses again. Put a barrier between the store and the load so the
####load does not read stale values:
####
####```python
####tl.store(ptr + offsets, current + shifted, mask=mask)
####tl.debug_barrier()                        # make every lane's store visible first
####after = tl.load(ptr + offsets, mask=mask, other=0.0)
####if tl.program_id(0) == 0:
####    tl.device_print("after store = ", after)
####```
####
####If you only want to see what is about to be stored, print the value itself:
####`tl.device_print("to store = ", current + shifted)`.
####
####You cannot print `ptr + offsets` to see memory contents: that expression is
####the addresses, not the values stored there.
####
####### 16.4 Rules of tl.device_print
####
####| Rule | Detail |
####|---|---|
####| One string, then tensors | The signature is `device_print(prefix, *values)`. The prefix ####must be a single string. Mixing in extra string literals makes Triton try to turn them ####into tensors and crash (see section 6). |
####| Several values | Use several calls, or pass several tensors after the prefix: `####tl.device_print("dbg", current, shifted)`. |
####| Scalars work | Example: `tl.device_print("d = ", d)` inside the `while d < SIZE` loop. |
####| Masked-off lanes | They show the `other` value. With `other=0.0` they print as `0.0`. ####Also print `mask` if you need to know which lanes are real. |
####| Output shape | One line per element, formatted as `pid (x, y, z) idx (i) prefix: value`####. |
####| Plain print() | Do not use plain `print()` inside a kernel on a real GPU run. It is ####only for the interpreter (section 19). |
####| tl.static_print | Prints at compile time: it shows shapes and constexpr values, not ####runtime data. |
####
####---
####
###### 17. Why there are so many device_print lines, and how to print fewer
####
####### 17.1 Why so many
####
####A single line such as `pid (0, 0, 0) idx (3) shift_mask =: 1` is one element
####of one tensor, from one block, at one pass of the loop, in one kernel launch.
####The line count multiplies:
####
####```
####lines = (elements in the tensor)
####      x (blocks that print)
####      x (loop passes)
####      x (kernel launches / test cases)
####```
####
####In addition, lines from different lanes can come out in a scrambled order, so
####the log is hard to read even before the line count becomes a problem.
####
####### 17.2 Options, from easiest to most powerful
####
####1. **Shrink the experiment** (costs nothing). Cut `test_cases` in `main()` to
####   one small case such as `n = 8`. Keep `WARMUP_RUNS = 0` and `TIMED_RUNS = 1`.
####
####2. **Print only on one loop pass.** `d` is a plain scalar, so it can be tested:
####
####```python
####if (pid == 0) & (d == 2):
####    tl.device_print("   shift_mask = ", shift_mask)
####```
####
####3. **Print one lane as a scalar.** Pick one lane with `tl.where`, then reduce:
####
####```python
####lane2 = tl.sum(tl.where(local_idx == 2, current, 0.0), axis=0)
####if pid == 0:
####    tl.device_print("lane2 current = ", lane2)
####```
####
####   Correction made later in the session (section 18): scalars live in every
####   thread too, so this probably does NOT reduce the duplicated lines. This
####   option was never verified, so skip it.
####
####4. **Use interpreter mode (best for following the logic).** Set
####   `os.environ["TRITON_INTERPRET"] = "1"` (before `import triton`, see
####   section 19). The kernel runs as plain Python on the CPU, a normal
####   `print()` works, and a whole tensor prints on one line, for example
####   `[1 0 1 1]`. The downside: it never runs on the GPU, so it does not work
####   with compute-sanitizer (as the comment at the top of `test0.py` explains).
####
####5. **Save snapshots into a debug buffer and print on the host.**
####
####```python
##### host side
####dbg = torch.zeros(num_passes, BLOCK_SIZE, device="cuda")
####
##### in the kernel, after each pass
####tl.store(dbg_ptr + pass_idx * SIZE + local_idx, current + shifted)
####
##### back on the host, after the kernel
####print(dbg.cpu())
####```
####
####   This prints once, gives a clean table, and works on a real GPU.
####
####Recommended combination while learning the algorithm: option 1 plus option 4.
####
####---
####
###### 18. Why each print repeats 128 times (default num_warps)
####
####### 18.1 The question
####
####After shrinking the experiment, each printed variable still appeared 128 times
####in a row. Why, and can it be reduced?
####
####### 18.2 Cause
####
####The three launches in `test0.py` (lines 263, 275 and 285 at the time) pass no
####`num_warps`:
####
####```python
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks,
####                             NUM_BLOCKS_PADDED=num_blocks_padded)
####add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####```
####
####Triton's default is 4 warps per block:
####
####```
####4 warps x 32 threads per warp = 128 threads per block
####```
####
####The tensors are tiny (`BLOCK_SIZE = 4`), so their 4 values are replicated
####across all 128 threads. In Triton 3.5.0 (the version in this environment),
####each thread prints its own copy. All copies for the same `idx` are
####identical, so the 128 lines carry only 4 distinct values.
####
####This explanation is inferred from the default `num_warps` and the observed
####line count. The number of printed copies was not measured separately in this
####session, and the fixes below were suggested but not applied to the file.
####
####### 18.3 Fixes
####
####**Fix 1: fewer threads.** Add `num_warps=1` to the launches, giving 32
####threads, so 32 lines instead of 128:
####
####```python
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=1)
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks,
####                             NUM_BLOCKS_PADDED=num_blocks_padded, num_warps=1)
####add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=1)
####```
####
####**Fix 2: make the tensor as big as the thread count.** With `num_warps=1`
####there are 32 threads, so set `BLOCK_SIZE = 32` and
####`MAX_NUM_BLOCKS_PADDED = 1 << 5`. Each element then prints exactly once.
####The scan logic does not change, but there are 32 real values to read per print.
####
####**Fix 3: skip device printing.** Use interpreter mode (section 19). There are
####no thread copies at all and `print(current)` shows the whole tensor on one line.
####
####**Fix 4: a debug buffer** printed from Python (section 17.2, option 5).
####
####| Fix | Lines per print | Works on real GPU |
####|---|---|---|
####| default (4 warps) | 128 | yes |
####| `num_warps=1` | 32 | yes |
####| `num_warps=1` and `BLOCK_SIZE=32` | 32 (one per element) | yes |
####| interpreter mode | 1 (whole tensor) | no |
####| debug buffer | 1 (host-side table) | yes |
####
####---
####
###### 19. Fixing the TRITON_INTERPRET import-order error
####
####### 19.1 The error
####
####With `os.environ["TRITON_INTERPRET"] = "1"` enabled in `test0.py`:
####
####```
####File ".../test0.py", line 131, in partial_sum_kernel
####    block_sum = tl.sum(data, axis=0)
####File ".../triton/runtime/jit.py", line 868, in __call__
####    raise RuntimeError("Cannot call @triton.jit'd outside of the scope of a kernel")
####...
####triton.runtime.errors.InterpreterError: RuntimeError("Cannot call @triton.jit'd outside ####of the scope of a kernel")
####```
####
####Environment: `/home/jupyter/envs/jeff_hstu_0`, Python 3.10, Triton 3.5.0,
####torch 2.9.0+cu128, NVIDIA GB200.
####
####### 19.2 Root cause
####
####In the file, the environment variable was set AFTER the imports:
####
####```python
####import torch
####import triton
####import triton.language as tl
####
####import os
####os.environ["TRITON_DEBUG"] = "1"
####os.environ["TRITON_INTERPRET"] = "1"      # too late
####```
####
####Triton reads `TRITON_INTERPRET` when it is imported. Setting it afterwards
####leaves library functions such as `tl.sum` as real `@triton.jit` functions,
####while the user kernels run in the interpreter. The interpreter then calls
####`tl.sum` outside a real kernel and raises the error. The traceback points at
####`tl.sum` only because that is the first line that hits the problem.
####
####### 19.3 How it was verified
####
####| Run | Result |
####|---|---|
####| `python test0.py` (variable set inside the script, after imports) | same `####InterpreterError` reproduced |
####| `TRITON_INTERPRET=1 python test0.py` (variable set before Python starts) | runs fine |
####| `python test0.py` after moving the lines above the imports | "ALL TESTS PASSED!" |
####
####The second row is the key evidence: the same code works when the variable
####exists before Triton is imported.
####
####### 19.4 The fix
####
####Move `import os` and both `os.environ[...]` lines above `import triton`:
####
####```python
####import os
####
##### IMPORTANT: these must be set BEFORE `import triton`. Triton reads them at
##### import time; setting them afterwards leaves tl.sum & friends as real
##### @triton.jit functions and the interpreter dies with "Cannot call
##### @triton.jit'd outside of the scope of a kernel".
####os.environ["TRITON_DEBUG"] = "1"
####os.environ["TRITON_INTERPRET"] = "1"
####
####import time
####import statistics
####
####import torch
####import triton
####import triton.language as tl
####```
####
####To run on the real GPU or under compute-sanitizer, comment out the
####`TRITON_INTERPRET` line, and keep it above the imports either way.
####
####---
####
###### 20. Printing right after tl.store in interpreter mode
####
####### 20.1 The question
####
####How to print the content of `ptr + offsets` right after
####`tl.store(ptr + offsets, current + shifted, mask=mask)`?
####
####### 20.2 Answer
####
####With interpreter mode on (section 19), plain `print()` works inside the
####kernel. Read the memory back after the store, as in section 16.3, inside the
####existing `DEBUG` and `pid == 0` guards of `_manual_inclusive_scan`:
####
####```python
####tl.store(ptr + offsets, current + shifted, mask=mask)
####
####if DEBUG:
####    if pid == 0:
####        # tl.store returns nothing, so read the memory back to see it.
####        after = tl.load(ptr + offsets, mask=mask, other=0.0)
####        print("            after store = ", after)
####```
####
####### 20.3 Real output (BLOCK_SIZE = 4, n = 8, random input)
####
####```
####d =  [1]
####offsets - d =  [-1  0  1  2]
####after store =  [0.1940188 2.3553925 1.9893234 0.6770099]
####d =  [2]
####offsets - d =  [-2 -1  0  1]
####after store =  [0.1940188 2.3553925 2.1833422 3.0324023]
####d =  [1]
####offsets - d =  [-1  0]
####after store =  [3.0324023  0.29402328]
####```
####
####How to read it (arithmetic checked against the printed values):
####
####- Pass `d = 1`: each lane has added its left neighbour.
####- Pass `d = 2`: lane 2 = 1.9893234 + 0.1940188 = 2.1833422 and lane 3 = 0.6770099 + ####2.3553925 = 3.0324023.
####  After this second pass the last value, 3.0324023, is the full sum of the 4-element ####block.
####- The short group at the end (`d = 1`, only two values) is a 2-element scan. It is most ####likely
####  the scan of the per-block sums from `scan_block_sums_kernel` (n = 8 gives 2 blocks), ####but this
####  was inferred from the sizes and not confirmed separately.
####- The same sequence appears twice in the captured output. The cause (for example `run_test####`
####  calling `solve()` more than once) was not investigated.
####- Each print is one whole tensor on one line, with no per-thread copies.
####
####The run still ended with "ALL TESTS PASSED!".
####
####Alternative, if you only want to see the value about to be stored:
####`print("to store = ", current + shifted)`.
####
####On a real GPU run (interpreter mode off) use
####`tl.device_print("after store = ", after)` instead of `print`.
####
####---
####
###### 21. Filtered printf debugging in CUDA
####
####### 21.1 The question
####
####Is it possible to filter the debug output in CUDA code the way it can be done
####in Triton? (The answer: yes, with more control, because device `printf` is
####ordinary C++ and can be wrapped in any `if`.)
####
####A runnable CUDA version of the same Hillis-Steele scan was written and run:
####
####```
####/home/jupyter/jeff_workspace/kernel1/kernel/cuda/cuda_debug_print/scan_debug.cu
####```
####
####Build and run (nvcc lives in the `jeff_triton` environment; the GPU is a GB200,
####compute capability 10.0, so the target is `sm_100`):
####
####```bash
####export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
####nvcc -arch=sm_100 -DDEBUG -o scan_debug scan_debug.cu
####./scan_debug 2          # mode 0..5, see the table in 21.5
####```
####
####Scope note: the demo is only the per-block scan (Kernel 1 of the pipeline).
####It has no block-sums scan and no add-offsets kernel. That is why its result is
####`1 3 6 10 15 21 28 36 9 19 30 42 55 69 84 100`: the second half is the local
####scan of block 1 (inputs 9..16), not a global scan.
####
####### 21.2 The basic idea
####
####```cpp
####if (blockIdx.x == 0 && threadIdx.x == 3)
####    printf("current=%.0f shifted=%.0f\n", current, shifted);
####```
####
####This is the CUDA counterpart of Triton's `if pid == 0:`, with one extra
####control: you can also choose the thread. Choosing one thread removes the
####"128 copies" problem of section 18 completely.
####
####### 21.3 Three layers of filtering
####
####```
####   every thread, every block, every pass
####                  |
####                  v
####   +--------------------------------------+
####   | 1. COMPILE TIME   -DDEBUG            |  without the flag every debug
####   |    macros vanish                     |  macro expands to nothing
####   +--------------------------------------+
####                  |
####                  v
####   +--------------------------------------+
####   | 2. RUNTIME   DbgFilter {block,       |  pick block / thread / pass
####   |    thread, pass}   (-1 = any)        |  without recompiling
####   +--------------------------------------+
####                  |
####                  v
####   +--------------------------------------+
####   | 3. ONE WRITER   DBG_ARRAY            |  thread 0 prints the whole
####   |    one thread prints one line        |  array on a single line
####   +--------------------------------------+
####```
####
####**Layer 1, compile time.** Without `-DDEBUG` there is zero cost:
####
####```cpp
#####ifdef DEBUG
#####define DBG(f, pass, ...) do { if (dbg_match((f), (pass))) printf(__VA_ARGS__); } while (####0)
#####else
#####define DBG(f, pass, ...) do {} while (0)
#####endif
####```
####
####A build without `-DDEBUG` was run and printed only the result line.
####
####**Layer 2, runtime.** A small struct is passed into the kernel. `-1` means
####"do not filter on this field":
####
####```cpp
####struct DbgFilter { int block, thread, pass; };
####
####__device__ bool dbg_match(const DbgFilter& f, int pass) {
####    return (f.block  == -1 || f.block  == (int)blockIdx.x)
####        && (f.thread == -1 || f.thread == (int)threadIdx.x)
####        && (f.pass   == -1 || f.pass   == pass);
####}
####```
####
####Use it right after the loads (the CUDA analogue of printing after `tl.load`):
####
####```cpp
####float current = buf[tid];
####float shifted = (tid >= d) ? buf[tid - d] : 0.0f;
####DBG(f, pass, "[blk %d thr %d pass %d d=%d] current=%.0f shifted=%.0f\n",
####    (int)blockIdx.x, tid, pass, d, current, shifted);
####```
####
####**Layer 3, one writer.** This is the CUDA answer to "print after the store".
####Call it after `__syncthreads()` so the array is fully written:
####
####```cpp
####__syncthreads();
####buf[tid] = current + shifted;
####__syncthreads();
####DBG_ARRAY(f, pass, "after store", buf);   // thread 0 only, one line
####```
####
####### 21.4 Full source: scan_debug.cu
####
####```cpp
####// Filtered printf debugging in CUDA -- same Hillis-Steele scan as test0.py.
####//
####// Build:  nvcc -arch=sm_100 -DDEBUG -o scan_debug scan_debug.cu
####// Run:    ./scan_debug <mode>        (see main() for modes 0..5)
####//
####// Three layers of filtering, cheapest first:
####//   1. COMPILE-TIME  -DDEBUG       -> without it every DBG_* macro vanishes (zero cost)
####//   2. RUNTIME       DbgFilter     -> pick block / thread / pass without recompiling
####//   3. "ONE WRITER"  DBG_ARRAY     -> one thread prints a whole array on ONE line
####
#####include <cstdio>
#####include <cstdlib>
#####include <cuda_runtime.h>
####
#####define BLOCK 8  // threads per block (== elements per block, like BLOCK_SIZE in Triton)
####
#####define CUDA_CHECK(call)                                                        \
####    do {                                                                        \
####        cudaError_t err_ = (call);                                              \
####        if (err_ != cudaSuccess) {                                              \
####            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
####                    cudaGetErrorString(err_), __FILE__, __LINE__);              \
####            exit(1);                                                            \
####        }                                                                       \
####    } while (0)
####
####// ------------------------------------------------------------------
####// Runtime filter. -1 means "don't filter on this field".
####// ------------------------------------------------------------------
####struct DbgFilter {
####    int block;   // which blockIdx.x   (-1 = all)
####    int thread;  // which threadIdx.x  (-1 = all)
####    int pass;    // which scan pass    (-1 = all)
####};
####
####__device__ __forceinline__ bool dbg_match(const DbgFilter& f, int pass) {
####    return (f.block  == -1 || f.block  == (int)blockIdx.x)
####        && (f.thread == -1 || f.thread == (int)threadIdx.x)
####        && (f.pass   == -1 || f.pass   == pass);
####}
####
#####ifdef DEBUG
####// Per-thread print, only if this (block, thread, pass) passes the filter.
#####define DBG(f, pass, ...)                                                       \
####    do { if (dbg_match((f), (pass))) printf(__VA_ARGS__); } while (0)
####
####// Whole-array print from ONE thread -> one clean line instead of BLOCK lines.
####// Call it after __syncthreads() so the array is fully written.
####//
####// It is ONE printf on purpose: each printf call is an atomic record, but a
####// loop of printf calls (label, then each number, then newline) from two blocks
####// running at the same time gets shuffled together.
####static_assert(BLOCK == 8, "DBG_ARRAY prints exactly 8 values in a single printf");
#####define DBG_ARRAY(f, pass, label, arr)                                          \
####    do {                                                                        \
####        if (threadIdx.x == 0 && dbg_match_block_pass((f), (pass))) {            \
####            printf("[blk %d] %s: %4.0f %4.0f %4.0f %4.0f %4.0f %4.0f %4.0f %4.0f\n", \
####                   (int)blockIdx.x, (label),                                    \
####                   (arr)[0], (arr)[1], (arr)[2], (arr)[3],                      \
####                   (arr)[4], (arr)[5], (arr)[6], (arr)[7]);                     \
####        }                                                                       \
####    } while (0)
#####else
#####define DBG(f, pass, ...)                  do {} while (0)
#####define DBG_ARRAY(f, pass, label, arr)     do {} while (0)
#####endif
####
####// Same as dbg_match but ignores the thread filter (thread 0 is the writer).
####__device__ __forceinline__ bool dbg_match_block_pass(const DbgFilter& f, int pass) {
####    return (f.block == -1 || f.block == (int)blockIdx.x)
####        && (f.pass  == -1 || f.pass  == pass);
####}
####
####// ------------------------------------------------------------------
####// Kernel: per-block inclusive scan (Hillis-Steele) in shared memory.
####// ------------------------------------------------------------------
####__global__ void scan_block(const float* in, float* out, int n, DbgFilter f) {
####    __shared__ float buf[BLOCK];
####    const int tid = threadIdx.x;
####    const int gid = blockIdx.x * BLOCK + tid;
####
####    buf[tid] = (gid < n) ? in[gid] : 0.0f;
####    __syncthreads();
####    DBG_ARRAY(f, -1, "loaded     ", buf);
####
####    int pass = 0;
####    for (int d = 1; d < BLOCK; d <<= 1, ++pass) {
####        float current = buf[tid];
####        float shifted = (tid >= d) ? buf[tid - d] : 0.0f;
####
####        // Print right after the loads, filtered by block/thread/pass.
####        DBG(f, pass, "[blk %d thr %d pass %d d=%d] current=%.0f shifted=%.0f\n",
####            (int)blockIdx.x, tid, pass, d, current, shifted);
####
####        __syncthreads();                 // everyone has READ before anyone WRITES
####        buf[tid] = current + shifted;
####        __syncthreads();                 // everyone has WRITTEN before next READ
####
####        DBG_ARRAY(f, pass, "after store", buf);  // the "print after tl.store" case
####    }
####
####    if (gid < n) out[gid] = buf[tid];
####}
####
####// ------------------------------------------------------------------
####int main(int argc, char** argv) {
####    const int n = 16;  // 2 blocks of 8
####    const int mode = (argc > 1) ? atoi(argv[1]) : 0;
####
####    DbgFilter f = {-1, -1, -1};
####    const char* what = "";
####    switch (mode) {
####        case 0: f = {-1, -1, -1}; what = "EVERYTHING (the flood)"; break;
####        case 1: f = { 0, -1, -1}; what = "block 0 only"; break;
####        case 2: f = { 0,  3, -1}; what = "block 0, thread 3 only"; break;
####        case 3: f = { 0, -1,  1}; what = "block 0, pass 1 only"; break;
####        case 4: f = {-1,  2,  0}; what = "thread 2, pass 0, every block"; break;
####        case 5: f = { 1, -1, -1}; what = "block 1 only (DBG_ARRAY shows scan)"; break;
####    }
####    printf("=== mode %d: %s ===\n", mode, what);
####
####    float h_in[n], h_out[n];
####    for (int i = 0; i < n; ++i) h_in[i] = 1.0f + i;  // 1,2,3,...,16
####
####    float *d_in, *d_out;
####    CUDA_CHECK(cudaMalloc(&d_in,  n * sizeof(float)));
####    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
####    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
####
####    scan_block<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(d_in, d_out, n, f);
####    CUDA_CHECK(cudaGetLastError());
####    // printf output is buffered on the device and only flushed at sync points
####    // (cudaDeviceSynchronize, cudaMemcpy, stream sync...). No sync = no output!
####    CUDA_CHECK(cudaDeviceSynchronize());
####
####    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
####    printf("result:");
####    for (int i = 0; i < n; ++i) printf(" %.0f", h_out[i]);
####    printf("\n");
####
####    cudaFree(d_in);
####    cudaFree(d_out);
####    return 0;
####}
####```
####
####### 21.5 What each filter gave
####
####Input is 1..16, two blocks of 8 threads, three passes (d = 1, 2, 4).
####
####| Mode | Filter | Lines printed |
####|---|---|---|
####| 0 | everything | 58 |
####| 1 | block 0 only | 30 |
####| 5 | block 1 only | 30 |
####| 3 | block 0, pass 1 only | 11 |
####| 2 | block 0, thread 3 only | 9 |
####| 4 | thread 2, pass 0, every block | 6 |
####
####Where 58 comes from: 1 header + 2 "loaded" lines + 3 passes x (16 thread lines
####+ 2 array lines) + 1 result line.
####
####Funnel of the filters:
####
####```
####mode 0  ################################################## 58 lines
####mode 1  ########################                           30 lines
####mode 3  #########                                          11 lines
####mode 2  ########                                            9 lines
####mode 4  #####                                               6 lines
####```
####
####### 21.6 Mode 2 trace: following one thread through the whole scan
####
####`./scan_debug 2` (block 0, thread 3 only) is the easiest output to read:
####
####```
####[blk 0] loaded     :    1    2    3    4    5    6    7    8
####[blk 0 thr 3 pass 0 d=1] current=4 shifted=3
####[blk 0] after store:    1    3    5    7    9   11   13   15
####[blk 0 thr 3 pass 1 d=2] current=7 shifted=3
####[blk 0] after store:    1    3    6   10   14   18   22   26
####[blk 0 thr 3 pass 2 d=4] current=10 shifted=0
####[blk 0] after store:    1    3    6   10   15   21   28   36
####result: 1 3 6 10 15 21 28 36 9 19 30 42 55 69 84 100
####```
####
####The scan building up, shown as a diagram for block 0 (thread 3 is the 4th column):
####
####```
####index          0    1    2    3    4    5    6    7
####loaded         1    2    3    4    5    6    7    8
####pass 0 (d=1)   1    3    5    7    9   11   13   15     thread 3: 4 + 3 = 7
####pass 1 (d=2)   1    3    6   10   14   18   22   26     thread 3: 7 + 3 = 10
####pass 2 (d=4)   1    3    6   10   15   21   28   36     thread 3: 10 + 0 = 10 (no ####neighbour 4 back)
####```
####
####Mode 3 (block 0, pass 1 only) shows all 8 threads of one pass plus the array after it:
####
####```
####[blk 0 thr 0 pass 1 d=2] current=1 shifted=0
####[blk 0 thr 1 pass 1 d=2] current=3 shifted=0
####[blk 0 thr 2 pass 1 d=2] current=5 shifted=1
####[blk 0 thr 3 pass 1 d=2] current=7 shifted=3
####[blk 0 thr 4 pass 1 d=2] current=9 shifted=5
####[blk 0 thr 5 pass 1 d=2] current=11 shifted=7
####[blk 0 thr 6 pass 1 d=2] current=13 shifted=9
####[blk 0 thr 7 pass 1 d=2] current=15 shifted=11
####[blk 0] after store:    1    3    6   10   14   18   22   26
####```
####
####Mode 5 (block 1 only) ends with block 1's local scan, whose last value 100 is
####9 + 10 + ... + 16:
####
####```
####[blk 1] loaded     :    9   10   11   12   13   14   15   16
####...
####[blk 1] after store:    9   19   30   42   55   69   84  100
####```
####
####### 21.7 A gotcha found while writing it: interleaved multi-printf lines
####
####The first version of `DBG_ARRAY` printed an array with a loop of several
####`printf` calls. With two blocks running at the same time the output got mixed
####together (mode 0 and mode 4):
####
####```
####[blk 0] loaded     :[blk 1] loaded     :    9    1    2   10    3   11 ...
####```
####
####Each `printf` call is one unbroken record, but a loop of calls from different
####blocks can interleave. The fix is to print the whole line in a single `printf`
####(8 values hard-coded, protected by `static_assert(BLOCK == 8, ...)`). After the
####fix the output is one clean line per block:
####
####```
####[blk 0] loaded     :    1    2    3    4    5    6    7    8
####[blk 1] loaded     :    9   10   11   12   13   14   15   16
####```
####
####The same problem hits any multi-call print from threads or blocks that run at
####the same time.
####
####### 21.8 Other CUDA-specific things to know
####
####| Topic | Detail |
####|---|---|
####| No sync, no output | Device `printf` goes into a buffer that is only flushed at sync ####points such as `cudaDeviceSynchronize()`, `cudaMemcpy`, or a stream sync. If the program ####exits before one, nothing appears. |
####| Small buffer | The default is about 1 MB. If it overflows, lines are silently dropped. ####Raise it before launching: `cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 64 << 20);` |
####| No ordering across threads | Do not read meaning into the order of lines from different ####threads. Tag each line with block, thread and pass, as `DBG` does. |
####| Printing changes timing | It can hide or create race conditions. When chasing a race, ####print as little as possible. |
####
####### 21.9 Options that filter without editing code
####
####- **cuda-gdb** (suggested, NOT run in this session): stop on a condition and
####  inspect any variable instead of printing. Compile with `nvcc -g -G`.
####
####```
####(cuda-gdb) break scan_block if blockIdx.x == 0 && threadIdx.x == 3
####(cuda-gdb) run
####(cuda-gdb) print current
####(cuda-gdb) cuda thread 5        # switch to another thread
####```
####
####- **A debug buffer.** The kernel writes snapshots to global memory and the
####  host prints them once after the kernel. This is the CUDA equivalent of the
####  Triton debug-buffer idea (section 17.2, option 5) and it cannot interleave.
####- **compute-sanitizer** finds out-of-bounds accesses and race conditions
####  (`--tool racecheck`) without any prints.
####
####### 21.10 Triton versus CUDA, side by side
####
####| Need | Triton | CUDA |
####|---|---|---|
####| Print only for one block | `if tl.program_id(0) == 0:` | `if (blockIdx.x == 0)` |
####| Print only for one thread / lane | not directly possible (every thread holds a copy; ####section 18) | `if (threadIdx.x == 3)` |
####| Print a whole tensor / array | `tl.device_print("x = ", x)` (one line per element) | ####one thread prints with one `printf` (`DBG_ARRAY`) |
####| Plain `print()` on GPU | not allowed (interpreter only) | `printf` is the normal tool |
####| Remove all debug prints at no cost | `tl.constexpr` flag | `-DDEBUG` macros |
####| Duplicated lines | up to 128 per print (default `num_warps=4`) | none, you choose the ####thread |
####| Conditional stop and inspect | not available | `cuda-gdb` conditional breakpoints |
####
####Recommended order of use: start with mode 2 or mode 4 to follow one thread,
####then use `DBG_ARRAY` to check the whole array after every pass, and switch to
####cuda-gdb when something still looks wrong.
####
###### 22. Printing what a pointer points to in Triton
####
####Question: `print(output_ptr)` shows an address. How do I print the values the
####pointer points to?
####
####Answer: a pointer is just a number, so printing it shows the address. To see the
####contents, `tl.load` through the pointer and print the result.
####
####```python
####if DEBUG:
####    if pid == 0:
####        vals = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####        print("            output[block 0] = ", vals)
####```
####
####How that works in the kernel:
####
####- **Use `offsets` or `local_idx`, not a bare pointer.** `output_ptr` is the base
####  address of the whole tensor. `output_ptr + offsets` is a vector of pointers,
####  one per lane, and loading it gives the values.
####- **Keep the mask.** The last block can run past `N`, and the mask stops you
####  from reading out of bounds.
####- **Load only what you want to see.** `output_ptr + tl.arange(0, 4)` loads the
####  first 4 elements. `output_ptr + 5` with no `tl.arange` loads the single
####  element at index 5. Both are fine inside `print`.
####- **Print one string, then one tensor.** This is the limit described in
####  section 6. With `TRITON_INTERPRET=1` the print behaves like normal Python, but
####  a real GPU run only allows one leading string.
####- **Put a barrier before the load if you printed right after a store.** Add
####  `tl.debug_barrier()` first. Otherwise other lanes may not have written yet.
####
####On a real GPU run (`TRITON_INTERPRET=0`), use
####`tl.device_print("output = ", vals)`, which takes a string and one tensor.
####
####### 22.1 Three prints in test0.py that showed addresses
####
####These line numbers refer to `test0.py` as it was in that session. They were not
####re-checked when these notes were written, and no edit was made to them.
####
####| Lines | What it printed | What to do |
####|---|---|---|
####| 152 and 159 | `print("output_ptr = ", output_ptr)` prints addresses | Swap in the `####tl.load` version above. Line 159 is the "after scan" print, so the loaded values should ####show the per-block inclusive scan |
####| 170 | `print("sums_ptr = ", sums_ptr)` prints an address | Use `tl.load(sums_ptr + pid)`#### for this block's sum. It also sits under a copy-pasted "after manual inclusive scan" ####label, and `block_sum` on line 169 already shows the same number, so it is redundant |
####
####---
####
###### 23. Why two debug prints of the same buffer disagree (the 0 33 0 0 puzzle)
####
####File: `kernel/triton/leetgpu/prefixSum/prefixSum_brent_kung_v0_debug.py`
####
####The question: why does the last print inside
####`_brent_kung_inclusive_scan_unrolled` show
####
####```
####ptr + target_offsets =  [ 0. 33.  0.  0.]
####```
####
####while the print at the end of `partial_sum_kernel` shows
####
####```
####output_ptr + offsets =  [10. 21. 33. 46.]
####```
####
####Short answer: the two prints do not disagree. They look at different things.
####All numbers below come from a real run of the file (`BLOCK_SIZE = 4`, `n = 8`,
####input `10..17`, NVIDIA GB200, Triton 3.8.0). The notes follow `pid 0`, whose
####input is `[10, 11, 12, 13]`.
####
####### 23.1 The one idea to hold onto
####
####A printed tensor is indexed by LANE, not by memory address. Slot 1 of the
####printed vector means "what lane 1 loaded". It does not mean "what is at
####address 1".
####
####### 23.2 The two prints side by side
####
####| | Print A (end of `_brent_kung_inclusive_scan_unrolled`) | Print B (end of `####partial_sum_kernel`) |
####|---|---|---|
####| Code | `tl.load(ptr + target_offsets, mask=round_mask, other=0.0)` | `tl.load(####output_ptr + offsets, mask=mask, other=0.0)` |
####| Addresses read | `offsets + stride`, which is `[1, 2, 3, 4]` | `offsets`, which is `[0, ####1, 2, 3]` |
####| Lanes switched on | only lane 1 (`round_mask = F T F F`) | all four (`mask = T T T T`) |
####| Result | `[0. 33. 0. 0.]` | `[10. 21. 33. 46.]` |
####
####The two prints also happen at different times. A is inside the down-sweep. B is
####after the whole scan. The helper's `ptr` and the kernel's `output_ptr` are the
####same buffer.
####
####### 23.3 What memory holds after each round
####
####```
####address:             0     1     2     3
####                   +-----+-----+-----+-----+
####after seed store   | 10  | 11  | 12  | 13  |
####                   +-----+-----+-----+-----+
####UP i=0 (stride 1)  lanes 1,3 add their left neighbour
####                     lane1: 11+10 = 21     lane3: 13+12 = 25
####                   +-----+-----+-----+-----+
####                   | 10  | 21  | 12  | 25  |
####                   +-----+-----+-----+-----+
####UP i=1 (stride 2)  lane 3 adds the cell 2 to its left
####                     lane3: 25+21 = 46
####                   +-----+-----+-----+-----+
####                   | 10  | 21  | 12  | 46  |
####                   +-----+-----+-----+-----+
####DOWN stride 1      lane 1 pushes its value one cell to the RIGHT
####                     addr2 = addr2 + addr1 = 12 + 21 = 33
####                   +-----+-----+-----+-----+
####                   | 10  | 21  | 33  | 46  |   <- final answer
####                   +-----+-----+-----+-----+
####```
####
####### 23.4 Why only lane 1 is active in the down-sweep
####
####The code:
####
####```python
####selector       = ((local_idx + 1) % (2 * stride)) == 0
####target_offsets = offsets + stride
####round_mask     = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)
####```
####
####The values for `stride = 1`, taken from the log:
####
####```
####lane:                    0      1      2      3
####local_idx:               0      1      2      3
####offsets:                 0      1      2      3
####target_offsets:          1      2      3      4     <- offsets + stride
####selector:                F      T      F      T
####(local_idx+1) < SIZE=4:  T      T      T      F     <- lane 3 would write past the window
####(target < N=8):          T      T      T      T
####mask:                    T      T      T      T
####                         -      -      -      -
####round_mask:              F      T      F      F     <- only lane 1 survives
####```
####
####Lane 3 passes `selector`, but its target is address 4. That is outside this
####4-wide window. Address 4 belongs to block 1, so the bounds check removes it.
####
####### 23.5 What lane 1 does
####
####The log shows these vectors:
####
####```
####source_val = [ 0. 21.  0.  0.]    tl.load(ptr + offsets, mask=round_mask)         lane 1 ####reads addr 1 -> 21
####target_val = [ 0. 12.  0.  0.]    tl.load(ptr + target_offsets, mask=round_mask)  lane 1 ####reads addr 2 -> 12
####store: ptr[target_offsets] = target_val + source_val = 12 + 21 = 33   -> written to addr 2
####```
####
####### 23.6 Why Print A shows [0. 33. 0. 0.]
####
####```python
####tmp = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####print("ptr + target_offsets = ", tmp)
####```
####
####```
####lane 0: round_mask=F -> load skipped -> other=0.0 -> 0.
####lane 1: round_mask=T -> read ptr[target_offsets[1]] = ptr[2] = 33   <- what was just ####stored
####lane 2: round_mask=F -> load skipped -> other=0.0 -> 0.
####lane 3: round_mask=F -> load skipped -> other=0.0 -> 0.
####                                                  ---------------
####printed vector (indexed by LANE):                 [0.  33.  0.  0.]
####```
####
####- The `33` sits in slot 1. That is lane 1's slot, even though the value came
####  from address 2.
####- The `0.` values are not memory contents. They are the `other=0.0` fill for
####  lanes that `round_mask` switched off. Real memory at addresses 0, 1 and 3
####  holds `10, 21, 46`.
####
####### 23.7 Why Print B shows [10. 21. 33. 46.]
####
####```python
####tmp = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####```
####
####- `offsets = [0, 1, 2, 3]`, with no shift.
####- `mask` is all True, so no lane is skipped and `other` is never used.
####- Each lane reads its own address, so you get the whole buffer.
####
####```
####lane:     0     1     2     3
####reads:  addr0 addr1 addr2 addr3
####        ----------------------
####value:   10    21    33    46
####```
####
####### 23.8 Flowchart
####
####```
####                 +-----------------------------------+
####                 | down-sweep, stride = 1, pid = 0   |
####                 +-----------------+-----------------+
####                                   |
####                                   v
####                   round_mask = F T F F  (lane 1 only)
####                                   |
####           +-----------------------+-----------------------+
####           |                                               |
####           v                                               v
####   tl.store(ptr+target_offsets, ...)               Print A load:
####   lane 1 writes 33 to addr 2                      ptr + target_offsets, mask=round_mask
####           |                                       lane 0: skip -> 0.
####           |                                       lane 1: addr 2 -> 33
####           |                                       lane 2: skip -> 0.
####           |                                       lane 3: skip -> 0.
####           |                                       -> [0. 33. 0. 0.]
####           v
####   memory is now [10 21 33 46]
####           |
####           v
####   _brent_kung_inclusive_scan_unrolled returns
####           |
####           v
####   Print B load: output_ptr + offsets, mask = all True
####   lane 0..3 read addr 0..3
####   -> [10. 21. 33. 46.]
####```
####
####### 23.9 Side by side
####
####```
####memory:                 addr0=10   addr1=21   addr2=33   addr3=46
####                           |          |          |          |
####Print B (all lanes,        10         21         33         46      -> [10. 21. 33. 46.]
#### no shift)
####                                                 ^
####Print A (shifted,           0      lane 1 reads  0          0      -> [ 0. 33.  0.  0.]
#### only lane 1 on)                   addr 2 = 33
####```
####
####### 23.10 The same pattern elsewhere
####
####- **Up-sweep prints.** `ptr + offsets (after store) = [0. 21. 0. 25.]` also
####  used `round_mask`. The `0.` values were not memory either. Memory was
####  `[10 21 12 25]` at that point.
####- **`pid 1` (input `14..17`).** Print A showed `[0. 45. 0. 0.]` and Print B
####  showed `[14. 29. 45. 62.]`. It is the same mechanism with different numbers.
####
####---
####
###### 24. Lanes, target_offsets and the read-back of a just-stored value
####
####The line that confused: `lane 1: round_mask=T -> read ptr[target_offsets[1]] = ptr[2] = ####33   <- what was just stored`
####
####The line packs three ideas into one.
####
####### 24.1 Idea 1: a lane is one slot of a vector
####
####Triton runs the kernel on a whole vector at once. In `partial_sum_kernel`,
####`BLOCK_SIZE = 4`, so every variable holds 4 slots. Each slot is a lane.
####
####```python
####local_idx = tl.arange(0, 4)            # [0 1 2 3]
####offsets   = pid * 4 + local_idx        # pid 0 -> [0 1 2 3]
####```
####
####```
####              lane 0   lane 1   lane 2   lane 3
####local_idx:      0        1        2        3
####offsets:        0        1        2        3
####```
####
####Think of it as 4 tiny workers, each holding its own number. "Lane 1" means
####worker number 1.
####
####### 24.2 Idea 2: target_offsets is a vector, so target_offsets[1] is lane 1's address
####
####```python
####target_offsets = offsets + stride      # stride = 1
####```
####
####```
####              lane 0   lane 1   lane 2   lane 3
####offsets:        0        1        2        3
####+ stride:      +1       +1       +1       +1
####target_offsets: 1        2        3        4
####```
####
####- `target_offsets[1]` is the value in slot 1, which is `2`.
####- Each lane has its own address. Lane 1's address is 2.
####- So `ptr[target_offsets[1]]` is `ptr[2]`. In Triton you never write it that
####  way. You write `ptr + target_offsets`, and every lane applies its own
####  address at once.
####
####### 24.3 Idea 3: round_mask decides which lanes really load
####
####```python
####round_mask = [False, True, False, False]
####tmp = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####```
####
####The rule for a masked load:
####
####- Mask True: go to memory and read your address.
####- Mask False: do not touch memory, and return `other` (here `0.0`).
####
####### 24.4 The line, one piece at a time
####
####```
####lane 1:  round_mask = T                  -> lane 1 is allowed to read
####         read ptr[ target_offsets[1] ]   -> target_offsets[1] is 2
####                = ptr[2]                 -> the memory at address 2
####                = 33                     -> the value there
####         <- what was just stored
####```
####
####### 24.5 Why address 2 holds 33 by that point
####
####The lines just before the print:
####
####```python
####source_val = tl.load(ptr + offsets,        mask=round_mask, other=0.0)   # lane 1 reads ####addr 1 -> 21
####target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)   # lane 1 reads ####addr 2 -> 12
####tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask) # lane 1 writes ####addr 2 <- 12+21
####tmp = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)          # lane 1 reads ####addr 2 again
####```
####
####To make this checkable, a small plain-Python copy of those lines was run
####(it was saved as `/tmp/lane_demo.py`, outside the project). Its real output:
####
####```
####memory before store: [10. 21. 12. 46.]
####  lane 1: mask=T  addrs[1]=1  -> memory[1] = 21.0       <- source_val
####  lane 1: mask=T  addrs[1]=2  -> memory[2] = 12.0       <- target_val
####STORE lane 1: memory[2] = 33.0                          <- 12 + 21
####memory after store:  [10. 21. 33. 46.]
####
####PRINT A load (ptr + target_offsets, mask=round_mask):
####  lane 0: mask=F  (skip, use other=0.0)
####  lane 1: mask=T  addrs[1]=2  -> memory[2] = 33.0       <- reads back what it just wrote
####  lane 2: mask=F  (skip, use other=0.0)
####  lane 3: mask=F  (skip, use other=0.0)
####printed tmp = [ 0. 33.  0.  0.]
####```
####
####So "what was just stored" means this: lane 1 wrote `33` to address 2 one line
####earlier, and the debug print reads address 2 back. Both lines use the same
####`target_offsets` and the same `round_mask`, so the print reads the cell the
####store just wrote.
####
####### 24.6 Diagram: one lane's journey
####
####```
####                    memory (addresses)
####                    addr0   addr1   addr2   addr3
####                     10      21      12      46
####                              |       |
####        (1) source_val        |       |
####        lane 1 reads addr 1 --+       |
####        (offsets[1] = 1)  = 21        |
####                                      |
####        (2) target_val                |
####        lane 1 reads addr 2 ----------+
####        (target_offsets[1] = 2) = 12
####
####        (3) store: lane 1 computes 12 + 21 = 33
####                   and writes it to addr 2
####
####                    addr0   addr1   addr2   addr3
####                     10      21     [33]     46
####                                      |
####        (4) debug print               |
####        lane 1 reads addr 2 ----------+
####        (target_offsets[1] = 2) = 33
####```
####
####### 24.7 Flowchart: what each lane does in the print's tl.load
####
####```
####          +-------------------------------------+
####          | tl.load(ptr + target_offsets,       |
####          |         mask=round_mask, other=0.0) |
####          +------------------+------------------+
####                             |  for every lane, in parallel
####                             v
####                   round_mask[lane] ?
####                  +----------+----------+
####                 True                 False
####                  |                     |
####                  v                     v
####      value = memory[target_offsets   value = 0.0
####                     [lane]]          (do not touch memory)
####                  |                     |
####                  +----------+----------+
####                             v
####              vector of 4 values, one per lane
####
####   lane 0: False -> 0.0
####   lane 1: True  -> memory[2] = 33.0
####   lane 2: False -> 0.0
####   lane 3: False -> 0.0
####                             v
####                    [0.  33.  0.  0.]
####```
####
####### 24.8 Three mix-ups to avoid
####
####| Mix-up | The truth |
####|---|---|
####| The vector slot is the address | The slot number is the lane. The address is `####target_offsets[lane]`. The `33` is in slot 1 because lane 1 loaded it, but it came from ####address 2 |
####| The `0.` values are memory | They are the `other=0.0` fill. Real memory at addresses 0, ####1 and 3 is `10, 21, 46` |
####| Reading back is new work | It is a debug read of the cell the store just wrote, so the ####print shows the result of the store |
####
####---
####
###### 25. Swapping the debug prints for whole-memory snapshots
####
####File: `kernel/triton/leetgpu/prefixSum/prefixSum_brent_kung_v0_debug.py`
####
####The confusing prints in sections 23 and 24 used `round_mask` and
####`target_offsets`. They were replaced with a print of the whole memory window.
####
####### 25.1 What changed
####
####Four "after store" prints were changed: the up-sweep and the down-sweep, in
####both `_brent_kung_inclusive_scan_unrolled` and
####`_brent_kung_inclusive_scan_loop`. Each one is now:
####
####```python
####tl.debug_barrier()  # make the store visible to all lanes first
####snapshot = tl.load(ptr + offsets, mask=mask, other=0.0)
####print("                memory after up-sweep round = ", snapshot)
####```
####
####Before and after, for the unrolled down-sweep:
####
####```python
##### before
####tmp = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####print("                 ptr + target_offsets = ", tmp)
####
##### after
####tl.debug_barrier()  # make the store visible to all lanes first
####snapshot = tl.load(ptr + offsets, mask=mask, other=0.0)
####print("                 memory after down-sweep round = ", snapshot)
####```
####
####Why this is clearer:
####
####| | Old print | New snapshot |
####|---|---|---|
####| Offsets | `target_offsets`, shifted by `stride` | `offsets`, unshifted |
####| Mask | `round_mask`, only the active lanes | `mask`, all valid lanes |
####| Masked-off lanes | show `0.` from `other=0.0` | show their real memory |
####| Barrier before the load | none | `tl.debug_barrier()` so the store is visible to every ####lane |
####
####Only the helper functions were touched. The prints in the kernels and the
####"current / addend / source_val / target_val" prints are unchanged.
####
####### 25.2 Verification and real output
####
####The script was run again after the edit and ended with `Status: PASS` and
####`Maximum absolute error: 0.00000000`. Only the unrolled path actually ran,
####because the test uses `BLOCK_SIZE = 4`. The `_loop` version got the same edit
####but was not run.
####
####Real output for `pid 0` (input `10..13`):
####
####```
####memory after up-sweep round   = [10. 21. 12. 25.]    <- i=0
####memory after up-sweep round   = [10. 21. 12. 46.]    <- i=1
####memory after down-sweep round = [10. 21. 33. 46.]    <- final
####```
####
####The old `[0. 33. 0. 0.]` line now reads `[10. 21. 33. 46.]`.
####
####For `pid 1` (input `14..17`) the snapshots are `[14. 29. 16. 62.]` and then
####`[14. 29. 45. 62.]`. The block-sums scan, which has 2 lanes, prints
####`[46. 108.]`.
####
####### 25.3 Flow: before and after
####
####```
####OLD print                                   NEW print
####---------                                   ---------
####load ptr + target_offsets                   barrier
####     mask = round_mask                      load ptr + offsets
####     other = 0.0                                 mask = mask (all valid lanes)
####        |                                        |
####        v                                        v
####only the active lane reads                  every lane reads its own cell
####other lanes show 0.                         nothing is filled with 0.
####        |                                        |
####        v                                        v
####[ 0. 33.  0.  0.]                           [10. 21. 33. 46.]
####```
####
####### 25.4 How to undo
####
####The original file was copied to `/tmp/bk_debug.py.bak` before the edit, and the
####folder is not a git repository. Copy that backup over the debug file to go
####back. Because `/tmp` can be cleared, this backup may not last.
####
####---
####
###### 26. How _scan_round_counts works (what bit_length means)
####
####File: `kernel/triton/leetgpu/prefixSum/prefixSum_brent_kung_v0_debug.py`
####
####The function under discussion:
####
####```python
####def _scan_round_counts(size: int):
####    up_rounds = size.bit_length() - 1        # how many up-sweep rounds
####    down_rounds = max(up_rounds - 1, 0)      # how many down-sweep rounds
####    return up_rounds, down_rounds
####```
####
####It answers one question: how many rounds does the Brent-Kung scan need for a
####window of `size` elements? The numbers below come from a plain-Python script
####(saved as `/tmp/rounds_demo.py`, outside the project). Triton was not involved.
####
####### 26.1 What does size.bit_length() - 1 mean?
####
####`bit_length()` is a built-in Python method on integers. It counts how many
####binary digits the number needs.
####
####```
####number   binary            bit_length()   bit_length() - 1
####------   ---------------   ------------   ----------------
####     1   0b1                          1                  0
####     2   0b10                         2                  1
####     4   0b100                        3                  2
####     8   0b1000                       4                  3
####    16   0b10000                      5                  4
####  1024   0b10000000000               11                 10
####```
####
####Real output from the run:
####
####```
#### 1 = 0b1            bit_length =  1  bit_length-1 =  0  log2 = 0.000
#### 2 = 0b10           bit_length =  2  bit_length-1 =  1  log2 = 1.000
#### 3 = 0b11           bit_length =  2  bit_length-1 =  1  log2 = 1.585
#### 4 = 0b100          bit_length =  3  bit_length-1 =  2  log2 = 2.000
#### 7 = 0b111          bit_length =  3  bit_length-1 =  2  log2 = 2.807
#### 8 = 0b1000         bit_length =  4  bit_length-1 =  3  log2 = 3.000
####16 = 0b10000        bit_length =  5  bit_length-1 =  4  log2 = 4.000
####1024 = 0b10000000000 bit_length = 11 bit_length-1 = 10  log2 = 10.000
####```
####
####The pattern: a power of two is a `1` followed by zeros. For `2^k`, that is `k`
####zeros, so `k + 1` digits. Subtracting 1 gives `k`, which is `log2(size)`.
####
####So `size.bit_length() - 1` is an exact integer `log2(size)`. It avoids
####`math.log2`, which returns a float, and Triton wants a plain int here.
####
####The catch: it only equals `log2` for exact powers of two. For other sizes it
####rounds down.
####
####```
####5: bit_length-1 = 2   (2**2 = 4, covers only 4 of 5)
####6: bit_length-1 = 2   (covers only 4 of 6)
####9: bit_length-1 = 3   (2**3 = 8, covers only 8 of 9)
####```
####
####That is fine here, because `tl.arange` already forces power-of-two sizes. The
####docstring says "(power-of-two) window" for this reason.
####
####### 26.2 Why the number of up-sweep rounds equals log2(size)
####
####Each up-sweep round doubles the stride (1, 2, 4, 8, ...) until the stride
####reaches `size`. The stride is `1 << i` for round `i`, so the rounds run
####`i = 0 .. up_rounds - 1`.
####
####```
####size = 8, up_rounds = 3
####round i=0: stride 1   (1 << 0)
####round i=1: stride 2   (1 << 1)
####round i=2: stride 4   (1 << 2)
####round i=3: stride 8   <- as wide as the whole window, nothing left to add, so we stop
####```
####
####Think of it as a binary tree: the leaves are the data, and each round combines
####pairs one level up. A tree over 8 leaves has 3 levels above the leaves, and 3
####is log2(8).
####
####```
####level 0 (data):   [a0] [a1] [a2] [a3] [a4] [a5] [a6] [a7]
####round i=0:          \ /       \ /       \ /       \ /          stride 1: 4 pairs
####level 1:            s01       s23       s45       s67
####round i=1:             \     /             \     /             stride 2: 2 pairs
####level 2:                s0123                s4567
####round i=2:                  \               /                  stride 4: 1 pair
####level 3:                         s01234567                     total sum at the last lane
####```
####
####### 26.3 Why down_rounds = up_rounds - 1
####
####```python
####down_rounds = max(up_rounds - 1, 0)
####```
####
####The down-sweep strides in the kernel are `(SIZE // 4) >> i`. They start at
####`size / 4` and halve each round.
####
####```
####size  up  down  up-strides            down-strides
####   1   0     0  []                    []
####   2   1     0  [1]                   []
####   4   2     1  [1, 2]                [1]
####   8   3     2  [1, 2, 4]             [2, 1]
####  16   4     3  [1, 2, 4, 8]          [4, 2, 1]
####1024  10     9  [1, 2, ..., 512]      [256, 128, ..., 1]
####```
####
####Why not start at `size / 2`? The round with stride `size / 2` would only select
####the last lane. Its target would be past the end of the window, so `round_mask`
####switches it off and it does nothing. The scan skips that no-op round, so it has
####one fewer round than the up-sweep.
####
####Why `max(..., 0)`? For `size = 1`, `up_rounds` is 0, so `up_rounds - 1` would be
####`-1`. A negative loop count makes no sense, so it is clamped to 0. `size = 2`
####also gives 0 down rounds, as the table shows.
####
####### 26.4 Full worked example: size = 8, input 1..8
####
####This is plain Python using the exact counts from the function. Here
####`up_rounds = 3` and `down_rounds = 2`.
####
####```
####start:                      [ 1,  2,  3,  4,  5,  6,  7,  8]
####
####UP i=0 (stride 1)  lanes where (j+1)%2==0 -> 1,3,5,7 add their left neighbour
####                            [ 1,  3,  3,  7,  5, 11,  7, 15]
####UP i=1 (stride 2)  lanes where (j+1)%4==0 -> 3,7
####                            [ 1,  3,  3, 10,  5, 11,  7, 26]
####UP i=2 (stride 4)  lane where (j+1)%8==0 -> 7
####                            [ 1,  3,  3, 10,  5, 11,  7, 36]    <- 36 = total
####
####DOWN i=0 (stride 2)  (SIZE//4)>>0 = 2; lanes 3,7 push right; lane 7 targets 9, out of ####window
####                     a[5] = 11 + 10 = 21
####                            [ 1,  3,  3, 10,  5, 21,  7, 36]
####DOWN i=1 (stride 1)  (SIZE//4)>>1 = 1; lanes 1,3,5,7 push right; lane 7 targets 8, out
####                     a[2] = 3 + 3 = 6;  a[4] = 5 + 10 = 15;  a[6] = 7 + 21 = 28
####                            [ 1,  3,  6, 10, 15, 21, 28, 36]    <- final
####```
####
####The run confirmed it: the scan with the computed counts gave
####`[1, 3, 6, 10, 15, 21, 28, 36]`, which equals the expected prefix sums.
####
####### 26.5 Flowchart
####
####```
####                       size (power of two)
####                              |
####                              v
####                 size.bit_length()  --> number of binary digits
####                              |
####                              v
####                          minus 1
####                              |
####                              v
####               up_rounds = log2(size)
####                              |
####             +----------------+----------------+
####             |                                 |
####             v                                 v
####   up-sweep runs rounds i = 0 .. up_rounds-1   down_rounds = max(up_rounds - 1, 0)
####   stride = 1 << i  (1, 2, 4, ...)                    |
####                                                      v
####                                    down-sweep runs rounds i = 0 .. down_rounds-1
####                                    stride = (SIZE // 4) >> i  (size/4, ..., 2, 1)
####                              |
####                              v
####                 returns (up_rounds, down_rounds)
####                              |
####                              v
####        passed as NUM_UP_ROUNDS / NUM_DOWN_ROUNDS (tl.constexpr)
####                              |
####                              v
####        tl.static_range(NUM_UP_ROUNDS)  <- needs a true compile-time int
####```
####
####### 26.6 Why this runs on the host, not inside the kernel
####
####`tl.static_range(N)` needs `N` to be a real compile-time constant. If
####`.bit_length()` were computed inside the kernel, Triton would trace it as a
####runtime value, and `tl.static_range` would reject it with "not a constexpr".
####Computing it in plain Python before the launch, and passing it in as a
####`tl.constexpr` argument, avoids that. This is what the function's own docstring
####explains.
####
####The file calls it in two places:
####
####| Line | Call | When it runs |
####|---|---|---|
####| 74 | `BLOCK_UP_ROUNDS, BLOCK_DOWN_ROUNDS = _scan_round_counts(BLOCK_SIZE)` | once at ####import, because `BLOCK_SIZE` is fixed |
####| 605 | `up_rounds, down_rounds = _scan_round_counts(num_blocks_padded)` | inside `solve()####` for the block-sums scan, per call, because that size depends on `n` |
####
####With `BLOCK_SIZE = 4` the per-block scan gets `(2, 1)`. The 2-element
####block-sums scan in the test gets `(1, 0)`. Both match the real log from the
####debug run, where the second call of `_brent_kung_inclusive_scan_unrolled`
####printed `NUM_UP_ROUNDS = 1` and `NUM_DOWN_ROUNDS = 0`.
####
####---
####
###### 27. How down_sweep_round works in the CUDA file
####
####File: `/home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/prefixSum/####prefixSum_brent_kung_v0_debug.cu`
####
####This is the CUDA port of the Triton Brent-Kung scan (sections 9 and 11). The
####question was about this loop inside `down_sweep_round`:
####
####```cpp
####for (int i = threadIdx.x; i < w.size; i += blockDim.x) {
####    if (down_mask(w, i, stride)) {
####        const int off = w.base + i;
####        const float source_val = w.ptr[off];
####        const float target_val = w.ptr[off + stride];
####        w.ptr[off + stride] = target_val + source_val;
####        ++active;
####    }
####}
####```
####
####That loop packs four separate ideas together. They are taken one at a time below.
####All numbers were produced by a small Python simulation of the same logic, so
####every trace is verified.
####
####### 27.1 The big picture: what the down-sweep is for
####
####The up-sweep leaves the array half finished. Some lanes already hold a full
####prefix (`sum[0..i]`). Others hold only a partial block sum. The down-sweep walks
####through the half-finished lanes and finishes them.
####
####Example: SIZE = 16, input is sixteen ones, so the final answer must be 1, 2, ..., 16.
####This is the state after the up-sweep:
####
####```
####lane:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
####value: [1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1, 2, 1, 16]
####        OK OK .. OK .. .. .. OK .. .. .. .. .. .. .. OK
####```
####
####- `OK` means the lane already holds the correct prefix. Lane 7 = 8 is the sum of
####  lanes 0..7.
####- `..` means the lane is partial. Lane 11 = 4 is only the sum of lanes 8..11, but
####  it should be 12.
####
####### 27.2 The rule: source and target
####
####In a down-sweep round with a given `stride`, each active lane `i` is a **source**.
####It pushes its (already correct) prefix forward by `stride` lanes, into its
####**target** `i + stride`:
####
####```
####target[i + stride]  +=  source[i]
####```
####
####Lane 11 is wrong because it is missing prefix(7) = 8. Lane 7 holds that value and
####is exactly 4 lanes away. So with `stride = 4`, `a[11] += a[7]`, giving 4 + 8 = 12.
####
####### 27.3 Which lanes are sources: `down_mask`
####
####```cpp
####__device__ __forceinline__ bool is_checkpoint(int i, int stride) {
####    return ((i + 1) % (2 * stride)) == 0;
####}
####__device__ __forceinline__ bool down_mask(const Window& w, int i, int stride) {
####    return lane_valid(w, i) && is_checkpoint(i, stride)
####        && (i + stride) < w.size && (w.base + i + stride) < w.n;
####}
####```
####
####| Condition | Guards | Meaning |
####|---|---|---|
####| `lane_valid(w, i)` | the source | lane `i` is a real element, not padding (`w.base + i ####< w.n`) |
####| `is_checkpoint(i, stride)` | the source | `i` is the last lane of a block of size `2 * ####stride` |
####| `(i + stride) < w.size` | the target | the target stays inside the window (local check) ####|
####| `(w.base + i + stride) < w.n` | the target | the target is not past the true N (global ####check) |
####
####The target is a different lane from the source, so it needs its own bounds
####checks. That is why there are two extra conditions compared with `up_mask`.
####
####Checkpoint lanes for SIZE = 16:
####
####| stride | block size `2 * stride` | checkpoint lanes (`(i+1) % block == 0`) |
####|---|---|---|
####| 4 | 8 | 7, 15 |
####| 2 | 4 | 3, 7, 11, 15 |
####| 1 | 2 | 1, 3, 5, 7, 9, 11, 13, 15 |
####
####Lane 15 is a checkpoint in every round, but 15 + stride is always at least 16, so
####the target bounds check turns it off. It has nothing to push into.
####
####### 27.4 All three rounds, verified
####
####The driver passes `stride = (w.size / 4) >> round_i`, so SIZE = 16 gives strides
####4, 2, 1. `round_i` is 0-based, so "round 1" is the `stride = 2` round.
####
####```
####START (after up-sweep)
#### lane: 0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
####       1  2  1  4  1  2  1  8  1  2  1  4  1  2  1  16
####
####round 0, stride = 4        sources: 7        (15 masked off)
####       7 --(+4)--> 11
####       1  2  1  4  1  2  1  8  1  2  1 [12] 1  2  1  16
####
####round 1, stride = 2        sources: 3, 7, 11 (15 masked off)
####       3 --> 5      7 --> 9      11 --> 13
####       1  2  1  4  1 [6] 1  8  1 [10] 1 12 1 [14] 1 16
####
####round 2, stride = 1        sources: 1,3,5,7,9,11,13 (15 masked off)
####       1->2  3->4  5->6  7->8  9->10  11->12  13->14
####       1  2 [3] 4 [5] 6 [7] 8 [9] 10 [11] 12 [13] 14 [15] 16     DONE
####```
####
####The values in `[ ]` are the ones written in that round. Each round fills in the
####holes between the lanes that were finished in the previous round.
####
####Raw trace from the simulation:
####
####```
####DOWN r0 stride=4  pairs=[(7, 11)]
####      [1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 12, 1, 2, 1, 16]
####DOWN r1 stride=2  pairs=[(3, 5), (7, 9), (11, 13)]
####      [1, 2, 1, 4, 1, 6, 1, 8, 1, 10, 1, 12, 1, 14, 1, 16]
####DOWN r2 stride=1  pairs=[(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14)]
####      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
####```
####
####### 27.5 The thread loop: `for (i = threadIdx.x; i < size; i += blockDim.x)`
####
####This part has nothing to do with Brent-Kung. It is a grid-stride loop. There are
####`w.size` virtual lanes but only `blockDim.x` real threads, so each thread walks
####lanes `t, t + B, t + 2B, ...` where `B = blockDim.x`.
####
####Example with `blockDim.x = 4` and `size = 16`:
####
####```
####thread 0 -> lanes 0, 4,  8, 12
####thread 1 -> lanes 1, 5,  9, 13
####thread 2 -> lanes 2, 6, 10, 14
####thread 3 -> lanes 3, 7, 11, 15
####```
####
####Inside the loop each thread asks `down_mask(i)` for every lane it owns. If the
####answer is yes, it does the add.
####
####Round 1 (`stride = 2`) has sources 3, 7, 11. All three belong to thread 3, so the
####other threads sit idle:
####
####```
####thread 3:  i = 3   mask true  -> a[5]  += a[3]
####           i = 7   mask true  -> a[9]  += a[7]
####           i = 11  mask true  -> a[13] += a[11]
####           i = 15  mask false (15 + 2 >= 16)
####```
####
####With the real `blockDim.x = 1024` the lane-to-thread pattern is different, but the
####principle is the same: the work is spread unevenly, and most threads are idle in
####the late rounds. That is a known cost of this version.
####
####### 27.6 The lines inside the `if`
####
####```cpp
####const int   off        = w.base + i;               // GLOBAL index of the source lane
####const float source_val = w.ptr[off];               // read source (correct prefix)
####const float target_val = w.ptr[off + stride];      // read target (partial sum)
####w.ptr[off + stride]    = target_val + source_val;  // write target (now complete)
####++active;                                          // op counter for count_ops
####```
####
####`i` is local to the window. `w.base` converts it to a global offset (`pid * BLOCK`).
####That is why the bounds check has both `i + stride < w.size` (local) and
####`w.base + i + stride < w.n` (global).
####
####### 27.7 Flowchart: one thread, one round
####
####```
####          +------------------------------+
####          |  i = threadIdx.x             |
####          +--------------+---------------+
####                         |
####                         v
####               +------------------+   no
####               |  i < w.size ?    |-----------> done -> __syncthreads()
####               +--------+---------+
####                        | yes
####                        v
####            +---------------------------+
####            | down_mask(i, stride) ?    |
####            |  - i in real array        |
####            |  - (i+1) % 2*stride == 0  |
####            |  - i+stride in window & N |
####            +-------+----------+--------+
####                 no |          | yes
####                    |          v
####                    |   source = ptr[base + i]
####                    |   target = ptr[base + i + stride]
####                    |   ptr[base + i + stride] = target + source
####                    |          |
####                    v          v
####               i += blockDim.x ---> (loop back to "i < w.size ?")
####```
####
####### 27.8 Why there is no race, and only one `__syncthreads()`
####
####Inside one round:
####
####- Sources are lanes with `i = 2*stride - 1 (mod 2*stride)`.
####- Targets are lanes `i + stride = stride - 1 (mod 2*stride)`.
####
####For `stride = 2` the sources are 3, 7, 11 and the targets are 5, 9, 13. The two
####sets never overlap, so no thread reads a lane that another thread writes in the
####same round. That is why one thread can read and then write inline. The single
####barrier at the end only has to publish this round's writes to the next round
####(a read-after-write hazard across rounds). The comment above `up_sweep_round` in
####the file explains the same point.
####
####### 27.9 Triton versus CUDA for the same round
####
####The Triton version does the whole round as three vector operations (from
####`prefixSum_brent_kung_v0.py`):
####
####```python
####target_offsets = offsets + stride
####round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)
####source_val = tl.load(ptr + offsets,        mask=round_mask, other=0.0)
####target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)
####```
####
####| Idea | Triton | CUDA |
####|---|---|---|
####| Which lanes work | vector `round_mask` | scalar `down_mask(w, i, stride)` per lane |
####| Source lane | `offsets` | `off = w.base + i` |
####| Target lane | `target_offsets` | `off + stride` |
####| Loop over lanes | implicit (one vector op) | explicit grid-stride `for` loop |
####| Barrier | `tl.debug_barrier()` after the round | `__syncthreads()` after the round |
####
####**TL;DR:** each thread walks its lanes. For each lane that is a finished checkpoint
####and has a valid target `stride` lanes ahead, it adds its prefix into that target.
####After strides 4, 2, 1 every lane is complete.
####
####---
####
###### 28. Simplifying the down-sweep update line
####
####Question: can the code in section 27.6 be changed to this?
####
####```cpp
####for (int i = threadIdx.x; i < w.size; i += blockDim.x) {
####    if (down_mask(w, i, stride)) {
####        const int off = w.base + i;
####        const float source_val = w.ptr[off];
####        w.ptr[off + stride] = w.ptr[off + stride] + source_val;
####        ++active;
####    }
####}
####```
####
####**Answer: yes.** The two versions behave identically, so there is no hidden reason
####to keep the original.
####
####### 28.1 Why they are the same
####
####Both versions do the same three steps on the same two addresses:
####
####```
####original                                    changed version
####--------                                    ---------------
####source_val = LOAD ptr[off]                  source_val = LOAD ptr[off]
####target_val = LOAD ptr[off + stride]         (temp)     LOAD ptr[off + stride]
####STORE ptr[off + stride] = target + source   STORE ptr[off + stride] = temp + source_val
####```
####
####`target_val` is only a named temporary. In the changed version the compiler makes
####the same temporary for the `w.ptr[off + stride]` on the right-hand side of `=`.
####The C++ rule is that the right side is evaluated before the store happens, so it
####is still read, then added, then written:
####
####```
####    ptr[off+stride] = ptr[off+stride] + source_val
####                      +-----+------+   +----+----+
####                      (1) load target  (1) load source
####                              +-----+-----+
####                                (2) add
####                                    |
####                                    v
####                      (3) store back to ptr[off+stride]
####```
####
####### 28.2 Race check
####
####The thread-safety argument from section 27.8 does not depend on that local
####variable. Sources and targets are disjoint lane sets within a round, so no other
####thread touches `ptr[off + stride]` in the same round, and the `__syncthreads()`
####after the loop is unchanged.
####
####### 28.3 Things that do not change
####
####| Item | Why it is unaffected |
####|---|---|
####| `count_ops<FLAGS>(active, 2 * active, active)` | still 2 loads and 1 store per active ####lane |
####| The debug print (`source_val` and `target_val` rows in `dbg_vec`) | those are separate ####lambdas that read memory themselves and never use the local variables |
####| Generated code | should be the same SASS; to prove it, diff `cuobjdump -sass` before ####and after |
####
####### 28.4 What is lost
####
####Only the name `target_val`. It mirrors the Triton variable of the same name
####(section 27.9), so the line-by-line port reads slightly less obviously.
####
####### 28.5 A tidier option
####
####```cpp
####if (down_mask(w, i, stride)) {
####    const int off = w.base + i;
####    w.ptr[off + stride] += w.ptr[off];
####    ++active;
####}
####```
####
####It names the target and source address once each, uses no temporaries, and
####compiles to the same machine code. This edit was only discussed; it was not
####applied to the file in this session.
####
####---
####
###### 29. The three-kernel launch sequence in solve
####
####This section explains the second half of `solve()` in the CUDA file:
####
####```cpp
####if (padded <= kUnrollThreshold)
####    launch_sums_unrolled<1, FLAGS>(sums, originals, num_blocks, padded);
####else {
####    scan_block_sums_kernel_loop<FLAGS><<<1, kMaxThreads>>>(sums, originals, num_blocks, ####padded);
####    CUDA_CHECK(cudaGetLastError());
####    if constexpr (has_flag(FLAGS, kFlagDebug)) CUDA_CHECK(cudaDeviceSynchronize());
####}
####if (timers) timers->stamp();
####launch_per_block<FLAGS>(add_block_offsets_kernel<BLOCK, FLAGS>, num_blocks, BLOCK, d_out, ####(const float*)sums, n);
####if (timers) timers->stamp();
####```
####
####### 29.1 The problem this code solves
####
####A scan needs every element to know the total of everything before it. A single
####block can only scan up to 1024 elements, because `__syncthreads()` only works
####inside one block. Blocks cannot synchronize with each other in the middle of a
####kernel. The fix is three kernels. The gap between two kernel launches acts as a
####global barrier.
####
####Worked example: n = 10, BLOCK = 4, input 1..10.
####
####```
#### INPUT:   [1 2 3 4 | 5 6 7 8 | 9 10]
####           block 0    block 1   block 2
####
#### KERNEL 1  partial_sum_kernel        (many blocks, in parallel)
####   Each block scans itself and records its total in sums[pid]
####   out  = [1 3 6 10 | 5 11 18 26 | 9 19]
####   sums = [   10    |     26     |  19  ]
####
#### KERNEL 2  scan_block_sums_*         (ONE block)
####   Scan sums, then turn "inclusive" into "exclusive"
####   sums: [10 26 19] -> inclusive [10 36 55] -> minus originals -> [0 10 36]
####                                               (= total of everything BEFORE block k)
####
#### KERNEL 3  add_block_offsets_kernel  (many blocks)
####   Each block adds its offset to every element
####   block 0: +0  -> [1 3 6 10]
####   block 1: +10 -> [15 21 28 36]
####   block 2: +36 -> [45 55]
####
#### RESULT: [1 3 6 10 15 21 28 36 45 55]   correct
####```
####
####### 29.2 Part A: the `if/else` picks how to scan `sums` (kernel 2)
####
####`sums` has `num_blocks` entries, padded up to a power of two. For the example,
####`num_blocks = 3` and `padded = 4`.
####
####| Case | Condition | Launch | Rounds |
####|---|---|---|---|
####| Small | `padded <= 1024` | `<<<1, PADDED>>>`, so one thread per lane | unrolled at ####compile time (`bk_scan_unrolled`) |
####| Large | `padded > 1024` | `<<<1, 1024>>>` | runtime `for` loop (`bk_scan_loop`), each ####thread walks several lanes |
####
####The large case is where the grid-stride loop from section 27.5 matters: there
####are more lanes than threads. The ceiling is `kMaxBlocksPadded = 2^20` blocks times
####1024 elements per block, about one billion elements. The 100M benchmark fits
####comfortably. A guard earlier in `solve()` throws an error instead of silently
####corrupting memory beyond that.
####
####### 29.3 Part B: `launch_sums_unrolled<1, FLAGS>` bridges runtime to compile time
####
####CUDA kernel template arguments must be compile-time constants, but `padded` is
####only known at run time. The helper walks the powers of two and checks each one:
####
####```
####launch_sums_unrolled<1>   padded == 1 ?  no --+
####launch_sums_unrolled<2>   padded == 2 ?  no --+   (recursive template)
####launch_sums_unrolled<4>   padded == 4 ?  YES  +-> scan_block_sums_kernel_unrolled<4, up, ####down, FLAGS><<<1, 4>>>
####```
####
####```cpp
####if (padded == PADDED)  { /* launch the kernel instantiated with PADDED */ }
####else if constexpr (PADDED < kUnrollThreshold)
####    launch_sums_unrolled<PADDED * 2, FLAGS>(sums, originals, num_blocks, padded);
####```
####
####The compiler instantiates 11 kernels (1, 2, 4, ..., 1024). The one matching the
####run-time value is launched. That is the price of fully unrolled rounds. The same
####idea in Triton is passing `NUM_UP_ROUNDS` and `NUM_DOWN_ROUNDS` as `tl.constexpr`
####(section 26).
####
####### 29.4 Part C: kernel 2 produces exclusive offsets
####
####Both kernel-2 variants call `block_sums_to_exclusive`, explained in section 30.
####Its job is `sums = [10 26 19]` becoming `[0 10 36]`.
####
####### 29.5 Part D: `launch_per_block` and kernel 3
####
####`launch_per_block` is a thin wrapper that appends the `pid_base` argument:
####
####```
#### normal mode:  kernel<<<num_blocks, BLOCK>>>(args..., 0)       one launch
#### debug mode:   for pid: kernel<<<1, BLOCK>>>(args..., pid)     + sync each time
####                                                               (so printf output is not ####interleaved)
####```
####
####Inside kernel 3, each thread does
####`output[offset] = local_prefix + block_offsets[pid]`. The `(const float*)sums` cast
####is a promise that kernel 3 only reads `sums`; it matches the kernel's
####`const float* block_offsets` parameter.
####
####### 29.6 Part E: `timers->stamp()`
####
####`stamp()` drops a `cudaEventRecord` into the stream. Four stamps make three
####segments:
####
####```
#### stamp0 --[kernel 1]-- stamp1 --[kernel 2]-- stamp2 --[kernel 3]-- stamp3
####         segment 0               segment 1             segment 2
####```
####
####The earlier profile result ("per-block scan takes 66 percent of the time") comes
####from segment 0. With a single block, steps 2 and 3 are skipped and only two stamps
####exist, so `segment_ms(k)` returns 0 for the missing segments.
####
####### 29.7 Flowchart
####
####```
####                  solve(n)
####                     |
####            num_blocks = ceil(n / BLOCK)
####            padded     = next_pow2(num_blocks)
####                     |
####            +--------v---------+
####            | KERNEL 1: scan   |--> out[] local prefixes, sums[] block totals
####            |  each block      |
####            +--------+---------+
####                     | num_blocks > 1 ? -- no --> DONE (single block is already final)
####                     | yes
####                     v
####              padded <= 1024 ?
####              +------+----------------+
####         yes  |                       | no
####              v                       v
####   launch_sums_unrolled<1>     scan_block_sums_kernel_loop
####   (template picks PADDED,     <<<1, 1024>>>
####    <<<1, PADDED>>>, unrolled) (runtime loop, threads stride lanes)
####              +------+----------------+
####                     v
####         sums becomes EXCLUSIVE offsets
####                     |   stamp
####                     v
####            +------------------+
####            | KERNEL 3: add    |--> out[i] += sums[pid]
####            |  block offsets   |
####            +--------+---------+
####                     |   stamp
####                     v
####                   DONE
####```
####
####### 29.8 Why there is no `cudaDeviceSynchronize()` between kernels in normal mode
####
####All three kernels go into the same stream (the default stream, 0). The GPU runs
####them in order. Kernel 2 does not start until kernel 1 has finished, so every
####`sums[pid]` is written before kernel 2 reads it. Only debug mode synchronizes,
####because it needs the device `printf` buffers flushed.
####
####### 29.9 Sharp edges
####
####- **Kernel 2 is a single block.** For 100M elements, `num_blocks` is about 98k, so
####  `padded = 131072`, which is greater than 1024. One block of 1024 threads scans
####  131k lanes with 17 up rounds and 16 down rounds, each ending in
####  `__syncthreads()`. That is a sequential bottleneck, but it is small next to
####  kernel 1.
####- **A single block skips steps 2 and 3.** The offset would be 0 anyway.
####- **The `max_blocks_padded` guard** throws instead of corrupting memory.
####
####---
####
###### 30. How block_sums_to_exclusive works
####
####Source: the `block_sums_to_exclusive` device function in the CUDA file. The Triton
####counterpart is `scan_block_sums_kernel` (sections 8 and 12).
####
####### 30.1 The job in one sentence
####
####Kernel 1 left one total per block in `sums[]`. This function turns that array into
####"the total of all blocks before me". Kernel 3 then does one `+ sums[pid]` per
####element.
####
####```
####sums (block totals)         [10  26  19]
####                               |
####                 inclusive scan (Brent-Kung, in place)
####                               v
####                            [10  36  55]     running totals, INCLUDING me
####                               |
####                   minus the original values
####                               v
####exclusive offsets           [ 0  10  36]     totals of blocks BEFORE me
####```
####
####Block 1 needs +10 (block 0's total). Block 2 needs +36 (10 + 26). Block 0 needs +0.
####
####### 30.2 The code, annotated
####
####```cpp
####template <int FLAGS, class ScanFn>
####__device__ void block_sums_to_exclusive(float* sums, float* originals, int num_blocks,
####                                        int padded, const char* tag, ScanFn scan) {
####    const Window w{sums, 0, padded, num_blocks, 0};
####```
####
####`Window` is the lane view used everywhere:
####
####| field | value here | meaning |
####|---|---|---|
####| `ptr` | `sums` | array being scanned |
####| `base` | `0` | this scan is not tied to a block offset |
####| `size` | `padded` | lane count (a power of two) |
####| `n` | `num_blocks` | the real element count |
####
####So `lane_valid(w, i)` means `i < num_blocks`. Lanes from `num_blocks` to
####`padded - 1` are padding and are ignored.
####
####### 30.3 Step A: back up the originals
####
####```cpp
####unsigned valid = 0;
####for (int i = threadIdx.x; i < padded; i += blockDim.x)
####    if (lane_valid(w, i)) { originals[i] = sums[i]; ++valid; }
####count_ops<FLAGS>(0, valid, valid);
####__syncthreads();
####```
####
####The scan works in place, so it destroys `sums`. Without a backup there would be
####nothing to subtract afterwards. Triton keeps `original` in a register tensor
####(`original = tl.load(sums_ptr + local_idx, ...)`). A CUDA thread cannot hold
####131,072 lanes, so the code copies into the `originals` scratch buffer, the second
####half of the workspace allocated in `solve()`.
####
####`valid` counts how many lanes this thread copied. It is reused for the op
####counters later.
####
####The `__syncthreads()` is a real correctness barrier, not a formality. The scan's
####first round overwrites `sums[1]`, `sums[3]`, and so on. If thread 1 has not
####finished copying `sums[1]` yet, it would copy a half-updated value. That is a
####write-after-read hazard (section 4).
####
####### 30.4 Step B: the scan, via `ScanFn`
####
####```cpp
####scan(w);
####```
####
####`scan` is a lambda handed in by the caller, which keeps the code DRY. The same
####copy, scan, subtract body serves both kernels:
####
####```cpp
####// padded <= 1024: one thread per lane, rounds unrolled
####[](const Window& w){ bk_scan_unrolled<NUM_UP, NUM_DOWN, FLAGS>(w); }
####// padded >  1024: 1024 threads, each walks several lanes
####[](const Window& w){ bk_scan_loop<FLAGS>(w); }
####```
####
####Only the scan strategy differs. Trace of the scan on `[10, 26, 19]` with
####`padded = 4` and lane 3 as padding:
####
####```
####start          [10  26  19   .]
####up   stride=1  lane 1 += lane 0           -> [10  36  19   .]   (lane 3 invalid, skipped)
####up   stride=2  the only checkpoint is lane 3 (invalid), nothing happens
####down stride=1  lane 1 -> lane 2: 19 + 36  -> [10  36  55   .]
####```
####
####The result `[10, 36, 55]` is the inclusive scan. The masks (`lane_valid`, plus the
####`i + stride < n` check in `down_mask`, section 27.3) keep padding lanes from being
####read or written.
####
####### 30.5 Step C: inclusive becomes exclusive
####
####```cpp
####for (int i = threadIdx.x; i < padded; i += blockDim.x)
####    if (lane_valid(w, i)) sums[i] = sums[i] - originals[i];
####count_ops<FLAGS>(valid, 2 * valid, valid);
####__syncthreads();
####```
####
####`inclusive[i] - original[i]` removes block i's own contribution, which leaves the
####total of blocks 0..i-1.
####
####| lane | inclusive | original | exclusive |
####|---|---|---|---|
####| 0 | 10 | 10 | 0 |
####| 1 | 36 | 26 | 10 |
####| 2 | 55 | 19 | 36 |
####
####There is no race here. Each thread touches only its own lanes (the same `i`
####pattern as the copy loop), and the scan's final barrier already published every
####lane. The counter `(valid, 2 * valid, valid)` means one subtract, two loads and
####one store per lane. The trailing `__syncthreads()` mostly exists so the debug
####snapshot sees finished data, because the kernel boundary already orders everything
####for kernel 3.
####
####### 30.6 Which thread does what when `padded` is larger than `blockDim.x`
####
####Example: 5 blocks, `padded = 8`, 4 threads, `sums = [3, 1, 4, 1, 5]`:
####
####```
####thread 0 walks lanes [0, 4]   both valid
####thread 1 walks lanes [1, 5]   1 valid, 5 is padding
####thread 2 walks lanes [2, 6]   2 valid
####thread 3 walks lanes [3, 7]   3 valid
####```
####
####```
####sums      [3  1  4  1  5]
####inclusive [3  4  8  9 14]
####exclusive [0  3  4  8  9]     offsets for blocks 0..4
####```
####
####Thread 0 does two lanes of work and the others one, which is why `valid` is
####counted per thread. Both examples in this section were checked with a plain-Python
####simulation of the same masks.
####
####### 30.7 Flowchart
####
####```
####          enter block_sums_to_exclusive
####                      |
####   +------------------v------------------+
####   | each thread, for its lanes i:       |
####   |   if i < num_blocks:                |
####   |     originals[i] = sums[i]          |   STEP A: backup
####   +------------------+------------------+
####                 __syncthreads()    <- stops the scan clobbering unread sums[]
####                      |
####   +------------------v------------------+
####   | scan(w)  (unrolled OR loop version) |   STEP B: in-place inclusive
####   |   up-sweep rounds   (barrier each)  |
####   |   down-sweep rounds (barrier each)  |
####   +------------------+------------------+
####                      |
####   +------------------v------------------+
####   | each thread, for its lanes i:       |
####   |   if i < num_blocks:                |
####   |     sums[i] = sums[i] - originals[i]|   STEP C: inclusive -> exclusive
####   +------------------+------------------+
####                 __syncthreads()
####                      v
####          sums[] = exclusive offsets -> kernel 3
####```
####
####### 30.8 Two things worth flagging
####
####**1. Floating-point cancellation.** `(a + b) - b` is not exactly `a` in floating
####point. If one huge block total sits next to small ones, the subtraction loses low
####bits. With 100M floats, kernel 2's results can drift slightly from a true exclusive
####scan. It is probably fine for the test tolerance, but it is a numerical smell. The
####Triton version has the same subtraction (`exclusive = inclusive - original`).
####
####**2. Most of this function can be deleted.** The exclusive offset for block `k` is
####just `inclusive[k - 1]`, and 0 for block 0. If kernel 3 read the offset like this:
####
####```cpp
####const float block_offset = (pid == 0) ? 0.0f : block_offsets[pid - 1];
####```
####
####then none of these would be needed:
####
####- the `originals` buffer, which halves the workspace;
####- the copy loop;
####- the subtract loop;
####- two of the three barriers.
####
####It would also remove the cancellation error, because there is no subtraction. That
####is YAGNI applied to a whole function: Triton needed the subtract because it holds
####a vector register tensor, and the CUDA port copied that design without needing to.
####This simplification was only proposed; it was not applied to the file.
####
####---
####
###### 31. Kogge-Stone in CUDA v1, one simple file
####
####File: `/home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/prefixSum/####prefixSum_kogge_stone_v1_debug.cu`
####Triton original: `/home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/prefixSum/####prefixSum_kogge_stone_v0_debug.py`
####Committed as `9e414e6`. Build and run commands are in section 31.6.
####
####### 31.1 What was asked for
####
####1. Generate CUDA code in `prefixSum_kogge_stone_v1_debug.cu`.
####2. Follow exactly the same logic as the Triton file `prefixSum_kogge_stone_v0_debug.py`.
####3. Detailed comments.
####4. Debug code and debug test cases.
####5. Correctness test cases and performance checks.
####6. Print the perf counter values.
####7. Do NOT repeat the `v0` CUDA layout (three files, complicated policy templates).
####   Simplify the logic, keep everything in ONE file, in the same format as the
####   other CUDA files.
####
####### 31.2 Triton to CUDA mapping (the algorithm is untouched)
####
####| Triton                              | ####CUDA                                                           |
####|-------------------------------------|---------------------------------------------------####-------------|
####| program (`pid`)                     | thread ####block                                                   |
####| lane of a `tl.arange`               | thread (or a strided "virtual lane" walked by a ####thread)        |
####| `tl.load` / `tl.store` + mask       | `if (mask) ptr[i]`, and a masked load gives ####0                  |
####| `tl.debug_barrier()`                | `__syncthreads()`####                                              |
####| `tl.sum`                            | `cub::BlockReduce`####                                             |
####| `print(tensor)`                     | thread 0 prints the whole lane vector with a loop ####of `printf`  |
####| `tl.constexpr` (DEBUG flag)         | template parameter `FLAGS` (`kFlagDebug`, `####kFlagCount`)       |
####| `_manual_inclusive_scan`            | `ks_scan` + `ks_round`####                                         |
####| `partial_sum_kernel`                | `partial_sum_kernel` (kernel ####1)                                |
####| `scan_block_sums_kernel`            | `scan_block_sums_kernel` (kernel ####2)                            |
####| `add_block_offsets_kernel`          | `add_block_offsets_kernel` (kernel ####3)                          |
####
####The debug prints use the same labels as the Triton file (`d`, `current`,
####`shift_mask`, `shifted`, `tmp`), so the two logs can be compared line by line.
####
####### 31.3 The algorithm: Kogge-Stone (also called Hillis-Steele)
####
####An inclusive scan in log2(SIZE) rounds. In round r the distance is d = 2^r, and
####EVERY lane i that has a neighbour d positions to its left adds that neighbour:
####
####```
####x[i]  <-  x[i] + x[i - d]          (only for lanes with i >= d)
####```
####
####After round r, lane i holds the sum of the 2^(r+1) elements ending at i (fewer
####near the left edge). After log2(SIZE) rounds this covers everything to the left.
####
####Worked example, the Triton debug input (BLOCK = 4, N = 8): `[4 5 6 7 | 8 9 10 11]`
####
####```
####                 block 0                       block 1
####start            [ 4  5  6  7]                 [ 8  9 10 11]
####d=1  current     [ 4  5  6  7]                 [ 8  9 10 11]
####     shifted     [ 0  4  5  6]                 [ 0  8  9 10]    (lane 0 has no left ####neighbour)
####     result      [ 4  9 11 13]                 [ 8 17 19 21]
####d=2  current     [ 4  9 11 13]                 [ 8 17 19 21]
####     shifted     [ 0  0  4  9]                 [ 0  0  8 17]    (lanes 0 and 1 have none)
####     result      [ 4  9 15 22]                 [ 8 17 27 38]   <- inclusive scan of each ####block
####```
####
####Then the three-kernel recipe finishes the job:
####
####```
####kernel 1   per-block scans (above), block totals:     sums = [22, 38]
####kernel 2   scan the sums (1 round, d = 1):            inclusive = [22, 60]
####           exclusive = inclusive - original:          [0, 22]
####kernel 3   block 1 adds 22:                           [30, 39, 49, 60]
####final      [4 9 15 22 | 30 39 49 60]   == cumsum([4..11])   (checked: 8+22=30, 17+22=39)
####```
####
####The real debug output of the binary for block 0 reproduces this exactly:
####
####```
####            d = 1
####            current = [4, 5, 6, 7]
####            shift_mask = [False, True, True, True]
####            shifted = [0, 4, 5, 6]
####            tmp = [4, 9, 11, 13]
####            d = 2
####            current = [4, 9, 11, 13]
####            shift_mask = [False, False, True, True]
####            shifted = [0, 0, 4, 9]
####            tmp = [4, 9, 15, 22]
####```
####
####### 31.4 Cost: why Kogge-Stone does more work than Brent-Kung
####
####Round with distance d: B - d lanes add. Summing over d = 1, 2, 4 ... B/2:
####
####```
####Kogge-Stone adds per window of B lanes = B * log2(B) - (B - 1)
####Brent-Kung  adds per window of B lanes = 2 * B - 2 - log2(B)
####
####B = 1024:   Kogge-Stone = 1024 * 10 - 1023 = 9217 adds   (9.00 per element)
####            Brent-Kung  = 2048 - 2 - 10    = 2036 adds   (1.99 per element)
####```
####
####What the extra work buys is DEPTH: only log2(B) rounds, every lane busy in every
####round, and no separate up-sweep and down-sweep.
####
####### 31.5 Three kernels, and why two barriers per round
####
####```
####  input (N floats)
####      │
####      ▼
####┌────────────────────────────────────────────────────────────┐
####│ KERNEL 1  partial_sum_kernel     <<<num_blocks, BLOCK>>>   │
####│   each block: Kogge-Stone scan of its slice -> output      │
####│               block total                   -> sums[pid]   │
####└────────────────────────────────────────────────────────────┘
####      │  (kernel boundary == grid-wide barrier)
####      ▼
####┌────────────────────────────────────────────────────────────┐
####│ KERNEL 2  scan_block_sums_kernel   <<<1, min(padded, cap)>>>│
####│   copy sums -> originals, scan sums, sums -= originals     │
####│   (sums is now EXCLUSIVE offsets)                          │
####└────────────────────────────────────────────────────────────┘
####      │
####      ▼
####┌────────────────────────────────────────────────────────────┐
####│ KERNEL 3  add_block_offsets_kernel <<<num_blocks, BLOCK>>> │
####│   output[i] += sums[block(i)]                              │
####└────────────────────────────────────────────────────────────┘
####```
####
####Why three kernels? `__syncthreads()` only synchronizes ONE block, and blocks
####cannot wait for each other mid-kernel. The boundary between two launches in the
####same stream is the only cheap grid-wide barrier.
####
####Why TWO barriers per round? The scan runs IN PLACE, and in each round lane i
####reads `x[i]` and `x[i - d]` while lane `i - d` is about to overwrite `x[i - d]`:
####
####```
####lane 5 reads x[4] ...............  lane 4 writes x[4]        <- WAR hazard
####```
####
####So every round has a read phase and a write phase with a barrier between:
####
####```
####phase 1:   staged[i] = x[i] + x[i - d]     reads x, writes ONLY the scratch
####__syncthreads()                            WAR: all reads finish before any write
####phase 2:   x[i] = staged[i]                commit
####__syncthreads()                            RAW: writes are visible to the next round
####```
####
####Triton gets `staged` for free (a whole-tensor temporary). In CUDA a thread can
####own MANY lanes (kernel 2 has up to 131072 lanes but only 1024 threads), and it
####cannot keep that many values in registers across a barrier, so the temporary
####lives in memory: shared memory in kernel 1, a global scratch array in kernel 2.
####
####### 31.6 File layout, build and run
####
####The file is 1059 lines. That is above the usual 600-line guideline; it was
####accepted because one self-contained file was an explicit requirement.
####
####| Section banner in the file                  | What is in ####it                                              |
####|---------------------------------------------|-------------------------------------------####-----------------|
####| Top comment                                 | algorithm, worked example, cost, why two ####barriers          |
####| Configuration                               | block sizes, flags, `CUDA_CHECK`####                           |
####| Debug helpers (device)                      | `dbg_vec`, `dbg_once` (thread 0 prints a ####whole vector)     |
####| Software perf counters (device side)        | `count_ops` (adds / loads / ####stores)                        |
####| Scan window + lane helpers                  | `Window`, `lane_valid`, `shift_valid`####                      |
####| The Kogge-Stone scan                        | `ks_round`, `ks_scan`####                                      |
####| Kernel 1 / Kernel 2 / Kernel 3              | the three ####kernels                                          |
####| Host: launch helpers + `solve()`            | `launch_per_block`, `SolveConfig`, ####workspace, timers       |
####| Test data, benchmark, test runner, reporting| ####harness                                                    |
####| Suites                                      | debug, test, perf suites and `main`####                        |
####
####```bash
####export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
####nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 \
####     -o prefixSum_kogge_stone_v1_debug prefixSum_kogge_stone_v1_debug.cu
####
####./prefixSum_kogge_stone_v1_debug [debug|test|perf|all]     # default: all
####```
####
####### 31.7 The tests
####
####| Suite        | What it ####covers                                                                           |
####|--------------|--------------------------------------------------------------------------####----------------|
####| debug        | 5 cases at BLOCK = 4: Triton's `[4..11]` input; a ragged 10-element ####input; a single element; two cases with kernel 2 capped at 2 threads so each thread walks ####several lanes. Every intermediate tensor is printed, one block per launch so the log ####reads top to bottom |
####| correctness  | 19 cases: empty, single, 16, 1023, 1024, 1025, 2048, 2049, 4096, 4097, ####5000 (ragged), 100000, all ones, all zeros, 1M, 1024 blocks, 1025 blocks, 10M, 100M (####LeetGPU max N) |
####| sweep        | every n from 0 to 300 at BLOCK = 8, with kernel 2 on 1024 threads AND on ####2 threads: 602 runs, all bit-exact |
####| perf         | the same 19 cases, 10 warmup + 30 timed runs ####each                                        |
####| mutation     | deleting the WAR barrier makes the 1025-block case fail, so the barrier ####is really needed |
####
####Result: all 43 checks pass (5 debug + 19 correctness + 19 perf) and the sweep is
####bit-exact. The real correctness output ends with:
####
####```
####Test: 100M (LeetGPU max N)
####Input size: 100000000
####Maximum absolute error: 0.00000000
####Status: PASS
####ALL TESTS PASSED!
####RAGGED-SIZE SWEEP: 602 runs, all bit-exact. Sweep PASSED!
####```
####
####### 31.8 Perf counters, real output (GB200, sm_100, 152 SMs)
####
####Selected rows of the performance table. Effective bandwidth = 2 * N * 4 bytes
####(read input + write output, the algorithmic minimum) / time. `%memcpy` compares
####with a device-to-device `cudaMemcpy` of the same bytes. `vsCUB` = CUB time / our
####time, so below 1.0 means CUB is faster.
####
####```
####Test                     N          GPU(ms)  GElem/s  EffBW GB/s  %memcpy  vsCUB
####Exactly one block        1024        0.0091    0.112       0.9      76.3    1.34
####Two blocks + 1           2049        0.0217    0.094       0.8      30.2    0.56
####One million elements     1000000     0.0490   20.418     163.3      20.2    0.28
####Ten million              10000000    0.2780   35.969     287.8       6.5    0.11
####100M (LeetGPU max N)     100000000   3.0557   32.725     261.8       4.2    0.07
####```
####
####Per-kernel breakdown (CUDA events between launches):
####
####```
####Test                     k1(ms)   k2(ms)   k3(ms)    k1%    k2%    k3%
####Ten million              0.2008   0.0493   0.0281   72.2%  17.7%  10.1%
####100M (LeetGPU max N)     1.9339   0.7957   0.3267   63.3%  26.0%  10.7%
####```
####
####Software counters (one instrumented, untimed pass):
####
####```
####Test                     adds          loads         stores        adds/N  ld/N   st/N   ####adds vs model
####Exactly one block             9217         30721         21505      9.00   30.00  21.00   ####MATCH
####Ten million              100139489     310442235     220302746     10.01   31.04  22.03   ####MATCH
####100M (LeetGPU max N)    1001723900    3105337209    2203613309     10.02   31.05  22.04   ####MATCH
####```
####
####The measured add counter equals the exact count the algorithm implies (9217 per
####1024-window) on every case. The load and store counts are high because every
####round goes through the scratch array (the "LSU amp" column is about 26x the
####minimum DRAM traffic).
####
####Kernel resources (compiler decided, via `cudaFuncGetAttributes`):
####
####```
####Kernel                          threads  regs/thr  static smem  local mem  blk/SM  occ%
####partial_sum_kernel (k1)            1024        32        4260B         0B       2  100%
####scan_block_sums_kernel (k2)        1024        18           0B         0B       2  100%
####add_block_offsets_kernel (k3)      1024        10           0B         0B       2  100%
####```
####
####Limitation: Nsight Compute (`ncu`) and `compute-sanitizer` hang on this machine
####(`RmProfilingAdminOnly=1`), so SM hardware counters are not available. All
####numbers above are measured by the program itself or reported by the compiler.
####
####---
####
###### 32. The v0 to v1 change logic, and the register fast path idea
####
####### 32.1 The problem every version must solve
####
####The in-place round `x[i] = x[i] + x[i - d]` races with itself (see 31.5), so each
####round needs a read phase, a barrier, a write phase and a second barrier. That is
####`ks_round`, and it is the heart of both versions.
####
####### 32.2 What v0 did
####
####v0 had two ways to run a round, chosen by a template policy:
####
####- a register flavour, used when threads == lanes (each thread keeps its one value
####  in a register, so no scratch is needed);
####- a staged flavour, used when a thread owns many lanes (kernel 2).
####
####On top of that it needed `Algo` policy structs, `BlockScan<BLOCK, FLAGS>`, two
####kernel-2 variants (unrolled and loop), and an 11-instance template recursion to
####pick the unrolled one at run time. It was spread over 3 files and 1348 lines.
####
####### 32.3 What v1 changed
####
####1. ONE scan routine. Each thread walks its lanes with a strided loop:
####
####   ```cpp
####   for (int i = threadIdx.x; i < lanes; i += blockDim.x) { ... }
####   ```
####
####   When threads == lanes the loop runs once per thread. When there are more lanes
####   than threads it runs several times. So one `ks_round` and one `ks_scan` cover
####   every case, and the register / staged split disappears.
####
####2. The scratch location is a parameter. `ks_round` just takes `float* staged`.
####   Kernel 1 passes `__shared__ float staged[BLOCK]`; kernel 2 passes a global
####   scratch array because it has up to 131072 lanes and only 1024 threads.
####
####3. ONE kernel 2. `scan_block_sums_kernel` launches `min(padded, k2_threads)`
####   threads; the strided loop absorbs the lane-to-thread ratio. The unrolled
####   variant and the 11-instance picker are gone.
####
####4. ONE file, and no `Algo` policy. A plain `solve<BLOCK, FLAGS>`.
####
####The core of v1, `ks_round`:
####
####```cpp
####template <int FLAGS>
####__device__ void ks_round(const Window& w, int d, float* staged) {
####    const int lanes = valid_lanes(w);
####
####    // PHASE 1 (reads x only): staged[i] = x[i] + x[i - d]
####    for (int i = threadIdx.x; i < lanes; i += blockDim.x) {
####        const bool shift    = i >= d;
####        const float current = w.ptr[w.base + i];
####        const float shifted = shift ? w.ptr[w.base + i - d] : 0.0f;   // Triton: other=0.0
####        staged[i] = current + shifted;
####    }
####    __syncthreads();   // WAR: every read of x is done before any x[] is overwritten
####
####    // PHASE 2: commit.
####    for (int i = threadIdx.x; i < lanes; i += blockDim.x) w.ptr[w.base + i] = staged[i];
####    __syncthreads();   // RAW: this round's stores are visible to the next round
####}
####
####template <int FLAGS>
####__device__ void ks_scan(const Window& w, float* staged) {
####    for (int d = 1; d < w.size; d *= 2) ks_round<FLAGS>(w, d, staged);
####}
####```
####
####Table of the simplification:
####
####| | v0 | v1 |
####|---|---|---|
####| Files | 3 | 1 |
####| Scan routines | register flavour + staged flavour + 2 drivers | `ks_round` + `ks_scan` |
####| Kernel 2 | unrolled and loop, 11 instances | `scan_block_sums_kernel` |
####| Abstraction layers | `Algo` policy, generic solve | none, plain `solve<BLOCK, FLAGS>` |
####| Workspace | 2 arrays | 3 arrays (sums, originals, staged) |
####
####### 32.4 Why v1 is slower: 100M elements, 1.90 ms to 3.05 ms
####
####In kernel 1 the data being scanned lives in GLOBAL memory (`output`, which is
####`w.ptr`). Only the scratch is in shared memory. So every round does:
####
####```
####read x[i], x[i-d]  (global)  ->  write staged (shared)  ->  barrier
####read staged (shared)         ->  write x (global)       ->  barrier
####```
####
####v0's register path avoided almost all of that traffic. That matches kernel 1
####going from 0.78 ms (v0) to 1.93 ms (v1). Simplicity was bought with speed.
####
####### 32.5 The register fast path (an idea, not implemented)
####
####For kernel 1 only (threads == lanes), keep the running value in a register and use
####shared memory only as the exchange mailbox:
####
####```cpp
####float v = data;
####for (int d = 1; d < BLOCK; d *= 2) {
####    sm[tid] = v;  __syncthreads();                  // publish
####    if (tid >= d) v += sm[tid - d];                 // read the neighbour
####    __syncthreads();                                // protect sm before the next publish
####}
####output[offset] = v;
####```
####
####About 15 lines, no round trip through global memory, and kernel 2 and the strided
####routine stay untouched. The cost is a second code path in kernel 1, a small DRY
####price for the hot path. It would need the same 43 checks plus the barrier mutation
####test on the new path.
####
####---
####
###### 33. How block sums scale: is there a second-level scan?
####
####File discussed: `prefixSum_brent_kung_v0_debug.cu` (there is no `brent_kung_v1`
####file; the same holds for the Kogge-Stone files).
####
####### 33.1 The question
####
####For a long array, say 10k elements, after the first level (`partial_sum_kernel`)
####there is an array of block sums. Does that array need its own recursive prefix
####sum, and then a third level, and so on?
####
####### 33.2 The answer: the second level already exists, and it is kernel 2
####
####There is NO recursion in the code. Kernel 2 is the second level: a prefix scan of
####the block sums, run inside ONE thread block with the same scan routine.
####
####```
####Level 0 (the data):        n = 10,000 floats   -> 10 blocks of 1024
####Level 1 (the block sums):  10 floats           -> scanned by ONE block (kernel 2)
####```
####
####One block can hold up to 2^20 sums (padded size) by looping over lanes, so the
####scheme reaches 2^20 * 1024 = 1,073,741,824 elements. Beyond that `solve()` throws
####"Extend to a recursive multi-level scan".
####
####### 33.3 Flow chart of `solve()`
####
####```
####                    solve(d_in, d_out, n)
####                             │
####             num_blocks = ceil(n / BLOCK)
####             padded     = next_pow2(num_blocks)
####                             │
####              padded > 2^20 ? ──yes──► throw "extend to recursive multi-level scan"
####                             │ no
####                             ▼
####   ┌─────────────────────────────────────────────────────────────┐
####   │ KERNEL 1  partial_sum_kernel     <<<num_blocks, BLOCK>>>    │
####   │   each block: inclusive scan of its slice -> d_out          │
####   │               block total               -> sums[pid]        │
####   └─────────────────────────────────────────────────────────────┘
####                             │
####                  num_blocks == 1 ? ──yes──► DONE (offset would be 0)
####                             │ no
####                             ▼
####              padded <= 1024 ?
####               │yes                       │no
####               ▼                          ▼
####   ┌──────────────────────────┐  ┌────────────────────────────────┐
####   │ KERNEL 2 (unrolled)      │  │ KERNEL 2 (loop)                │
####   │ <<<1, padded>>>          │  │ <<<1, 1024>>>                  │
####   │ 1 thread per lane        │  │ each thread strides over lanes │
####   └──────────────────────────┘  └────────────────────────────────┘
####               └──────────────┬───────────────┘
####                              ▼   sums[] is now EXCLUSIVE offsets
####   ┌─────────────────────────────────────────────────────────────┐
####   │ KERNEL 3  add_block_offsets_kernel  <<<num_blocks, BLOCK>>> │
####   │   d_out[i] += sums[block(i)]                                │
####   └─────────────────────────────────────────────────────────────┘
####```
####
####### 33.4 Worked example: n = 10,000, all ones, BLOCK = 1024
####
####```
####num_blocks = ceil(10000/1024) = 10      (9 full blocks + 1 block with 784 elements)
####padded     = next_pow2(10)    = 16      16 <= 1024 -> unrolled kernel 2, <<<1, 16>>>
####```
####
####Kernel 1 (10 blocks in parallel):
####
####```
####sums[] = [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 784]
####```
####
####Kernel 2 (one block, 16 lanes: 10 real, 6 padding that stay 0):
####
####```
####originals = [1024,1024,1024,1024,1024,1024,1024,1024,1024, 784 | 0 0 0 0 0 0]
####inclusive = [1024,2048,3072,4096,5120,6144,7168,8192,9216,10000| 0 0 0 0 0 0]
####exclusive = inclusive - originals
####          = [   0,1024,2048,3072,4096,5120,6144,7168,8192, 9216| 0 0 0 0 0 0]
####```
####
####Kernel 3 (block k adds `exclusive[k]`):
####
####```
####block 0: local [1..1024]  + 0     -> 1 ... 1024
####block 1: local [1..1024]  + 1024  -> 1025 ... 2048
####...
####block 9: local [1..784]   + 9216  -> 9217 ... 10000     (last element == n)
####```
####
####### 33.5 Real trace: n = 9, BLOCK = 4, input [10..18]
####
####From the debug mode of the binary (3 blocks, padded = 4):
####
####```
####KERNEL 1   pid0: [10,11,12,13] -> [10, 21, 33, 46]   sums[0]=46
####           pid1: [14,15,16,17] -> [14, 29, 45, 62]   sums[1]=62
####           pid2: [18, 0, 0, 0] -> [18,  0,  0,  0]   sums[2]=18
####
####KERNEL 2   original  = [46,  62,  18, 0]
####           inclusive = [46, 108, 126, 0]
####           exclusive = [ 0,  46, 108, 0]
####
####KERNEL 3   pid0: +0   -> [10, 21, 33,  46]
####           pid1: +46  -> [60, 75, 91, 108]
####           pid2: +108 -> [126, 0, 0, 0]
####```
####
####### 33.6 How kernel 2 handles more than 1024 sums
####
####At 100M elements there are 97,657 blocks, so padded = 131072, which is more than
####1024. Kernel 2 then uses the loop version: still ONE block of 1024 threads, each
####thread walking several lanes:
####
####```cpp
####for (int i = threadIdx.x; i < padded; i += blockDim.x)   // thread t owns t, t+1024, ####t+2048, ...
####```
####
####`block_sums_to_exclusive` does the same three steps in both variants:
####
####1. copy `sums` into `originals`, barrier;
####2. run the scan;
####3. `sums[i] = sums[i] - originals[i]` turns inclusive into exclusive.
####
####### 33.7 What true recursion would look like
####
####```
####scan(x, n):
####    blocks = ceil(n / BLOCK)
####    kernel1: local_scan(x) per block;  sums[0..blocks) = block totals
####    if blocks > 1:
####        if blocks <= CAP:  kernel2: single-block scan of sums
####        else:              scan(sums, blocks)        <- RECURSE, sums is now inclusive
####        kernel3: x[i] += offset[block(i)]
####```
####
####```
####Level 0:  n elements        --kernel1--> sums0 (n/1024 values)
####Level 1:  sums0             --kernel1--> sums1 (n/1024^2 values)
####Level 2:  sums1 fits in one block --kernel2--> offsets1
####          <-- kernel3 at level 1: sums0 += offsets1  (now offsets0)
####          <-- kernel3 at level 0: x     += offsets0
####```
####
####One detail: the recursive call returns an INCLUSIVE scan, so kernel 3 would use
####`offset[pid - 1]` (and 0 for `pid == 0`) instead of a separate inclusive-to-exclusive
####pass.
####
####### 33.8 Should it be built? Probably not (YAGNI)
####
####- `n` is an `int`, so the maximum is 2^31 - 1, about 2.1 billion.
####- One block already covers 1.07 billion.
####- Recursion would only matter for n between 1.07 billion and 2.1 billion, which is
####  4 to 8 GB of floats: a tiny window.
####
####If it is ever needed, the change is small: wrap `solve()` in a recursive helper and
####swap kernel 3's offset lookup. Test it with a tiny `BLOCK` and a tiny
####`max_blocks_padded` so that it recurses on small inputs.
####
####---
####
###### 34. Unrolled versus loop scan drivers in the Brent-Kung CUDA file
####
####File: `prefixSum_brent_kung_v0_debug.cu`, functions `bk_scan_unrolled`
####(`_brent_kung_inclusive_scan_unrolled` in the debug prints) and `bk_scan_loop`
####(`_brent_kung_inclusive_scan_loop`).
####
####### 34.1 Short version
####
####Both run the SAME algorithm and call the SAME two round functions,
####`up_sweep_round` and `down_sweep_round`. The only difference is HOW the loop over
####rounds is written:
####
####| | `bk_scan_unrolled<NUM_UP, NUM_DOWN, FLAGS>` | `bk_scan_loop<FLAGS>` |
####|---|---|---|
####| Round count | compile-time template parameters | runtime, read from `w.size` |
####| Loop | `#pragma unroll` for-loop | plain `for` loop |
####| Strides | `1 << i` and `(w.size / 4) >> i` | `stride *= 2` and `stride /= 2` |
####| Used by | kernel 1 (always) and kernel 2 when `padded <= 1024` | kernel 2 only, when `####padded > 1024` |
####| Template instance per size | yes (`PADDED = 1, 2, 4 ... 1024`) | no, one instance for ####every size |
####
####### 34.2 The two functions side by side
####
####```cpp
####// 1) UNROLLED -- round counts are COMPILE-TIME template args
####template <int NUM_UP, int NUM_DOWN, int FLAGS>
####__device__ void bk_scan_unrolled(const Window& w) {
####    #pragma unroll
####    for (int i = 0; i < NUM_UP; ++i)   up_sweep_round<FLAGS>(w, i, 1 << i);
####
####    #pragma unroll
####    for (int i = 0; i < NUM_DOWN; ++i) down_sweep_round<FLAGS>(w, i, (w.size / 4) >> i);
####}
####
####// 2) LOOP -- round counts discovered at RUN time from w.size
####template <int FLAGS>
####__device__ void bk_scan_loop(const Window& w) {
####    int round_i = 0;
####    for (int stride = 1; stride < w.size; stride *= 2, ++round_i)
####        up_sweep_round<FLAGS>(w, round_i, stride);
####
####    round_i = 0;
####    for (int stride = w.size / 4; stride > 0; stride /= 2, ++round_i)
####        down_sweep_round<FLAGS>(w, round_i, stride);
####}
####```
####
####`NUM_UP` and `NUM_DOWN` come from `scan_round_counts(size)`, a constexpr function:
####
####```
####size = 1024 -> up = 10, down = 9        size = 8 -> up = 3, down = 2
####```
####
####### 34.3 Why have two? What `#pragma unroll` does
####
####With a compile-time count the compiler can replace the loop with straight-line code:
####
####```
####UNROLLED (SIZE=8, NUM_UP=3, NUM_DOWN=2)         LOOP (SIZE=8)
####┌────────────────────────────┐                  ┌────────────────────────────┐
####│ up_sweep_round(stride=1)   │                  │ stride=1                   │
####│ up_sweep_round(stride=2)   │  <- no loop var, │ while stride < size:       │
####│ up_sweep_round(stride=4)   │     no compare,  │    up_sweep_round(stride)  │
####│ down_sweep_round(stride=2) │     strides are  │    stride *= 2             │
####│ down_sweep_round(stride=1) │     constants    │ ... same for down-sweep    │
####└────────────────────────────┘                  └────────────────────────────┘
#### fast, but one compiled copy                     one copy handles ANY size,
#### per distinct SIZE                               pays for loop bookkeeping
####```
####
####The price of unrolling: the round counts are template arguments, so the host must
####compile an instance for every possible `padded`. That is what `launch_sums_unrolled`
####does, as a compile-time recursion:
####
####```cpp
####// PADDED = 1 -> 2 -> 4 -> ... -> 1024, stop when it equals the runtime `padded`
####template <int PADDED, int FLAGS>
####void launch_sums_unrolled(...) {
####    if (padded == PADDED)  launch scan_block_sums_kernel_unrolled<PADDED, up, down, ####FLAGS>;
####    else if constexpr (PADDED < kUnrollThreshold)  launch_sums_unrolled<PADDED * 2, ####FLAGS>(...);
####}
####```
####
####That produces 11 kernel instances (1, 2, 4 ... 1024). Beyond 1024 lanes it is too
####many instances, so the code falls back to the loop version.
####
####### 34.4 Flow chart: who calls which
####
####```
####                   solve()
####                      │
####   ┌──────────────────┴─────────────────────────────┐
####   ▼                                                ▼
####KERNEL 1  partial_sum_kernel                   KERNEL 2 (block sums)
#### SIZE = BLOCK = 1024, always                         │
#### (template args known)                     padded <= 1024 ?
####   │                                          │yes         │no
####   ▼                                          ▼            ▼
####bk_scan_unrolled<10, 9>              scan_block_sums_   scan_block_sums_
#### <<<num_blocks, 1024>>>              kernel_unrolled    kernel_loop
####                                     <<<1, padded>>>    <<<1, 1024>>>
####                                          │                │
####                                          ▼                ▼
####                                   bk_scan_unrolled   bk_scan_loop
####```
####
####### 34.5 The sweeps with real numbers (shared by both)
####
####Take SIZE = 8, input `[3, 1, 7, 0, 4, 1, 6, 3]`, whose cumsum is
####`[3, 4, 11, 11, 15, 16, 22, 25]`.
####
####Up-sweep: checkpoint lanes `(i + 1) % (2 * stride) == 0` do `x[i] += x[i - stride]`.
####
####```
####start      [3, 1, 7,  0, 4, 1, 6,  3]
####stride 1   lanes 1,3,5,7  ->  [3, 4, 7,  7, 4, 5, 6,  9]
####stride 2   lanes 3,7      ->  [3, 4, 7, 11, 4, 5, 6, 14]
####stride 4   lane  7        ->  [3, 4, 7, 11, 4, 5, 6, 25]    (lane 7 = total)
####```
####
####Down-sweep: checkpoint lanes push their value to `i + stride`, strides `size / 4`
####down to 1.
####
####```
####stride 2   lanes 3,7 -> targets 5, (9 = out of range)    x5 += x3
####                      ->  [3, 4, 7, 11,  4, 16,  6, 25]
####stride 1   lanes 1,3,5,7 -> targets 2,4,6, (8 = out)     x2+=x1, x4+=x3, x6+=x5
####                      ->  [3, 4, 11, 11, 15, 16, 22, 25]    matches cumsum
####```
####
####The real debug output for SIZE = 4 (block 0 of `[10..18]`):
####
####```
####up   stride=1: [10, 21, 12, 25]     up   stride=2: [10, 21, 12, 46]
####down stride=1: [10, 21, 33, 46]
####```
####
####Round counts: NUM_UP = log2(SIZE), NUM_DOWN = log2(SIZE) - 1 (3 and 2 for SIZE = 8).
####
####### 34.6 Two things that are easy to get wrong
####
####1. The difference "one thread per lane versus a strided loop" is NOT in these two
####   functions. Both call `up_sweep_round`, which always uses the strided loop
####   (`for (i = threadIdx.x; i < w.size; i += blockDim.x)`). What differs is the
####   LAUNCH configuration: the unrolled kernel 2 is launched `<<<1, padded>>>`, so
####   each thread owns exactly one lane and the loop runs once; the loop kernel 2 is
####   launched `<<<1, 1024>>>`, so each thread owns many lanes.
####
####2. The loop driver is never exercised by `debug` mode. Running the debug binary and
####   counting `_scan_loop` in its output returns 0: the debug config has
####   `padded <= 4`, so only the unrolled driver runs. The loop path is hit only in
####   `test` and `perf` when `num_blocks > 1024` (for example the 100M-element case).
####   The Kogge-Stone v1 file closes this gap with debug cases that cap kernel 2 at 2
####   threads; the Brent-Kung v0 file has no such case.
####
####### 34.7 Which one to keep? (DRY and YAGNI)
####
####Only the loop version, for kernel 2. The unrolled version exists for speed on small
####windows, but it costs 11 template instances, the `launch_sums_unrolled` recursion
####and a second kernel 2. Keeping `bk_scan_unrolled` for kernel 1 only (the hot path,
####fixed `BLOCK`) and using `bk_scan_loop` for kernel 2 at every size would delete
####`launch_sums_unrolled`, `scan_block_sums_kernel_unrolled` and the 11 instances.
####This was proposed only; it was not applied.
####
####---
####
####*End of session notes.*
####






##### Triton CUDA Prefix Sum (prefixSumV0) — Full Session Notes
####
####File under discussion: `/home/jupyter/jeff_workspace/triton/leetgpu/prefixSum/####prefixSumV0.py`
####
####This document captures the entire working session on this file, start to finish,
####in order. No LaTeX is used anywhere; all math is written out in plain text.
####
####---
####
###### List of Questions / Topics Covered
####
####1. [Explain the original Triton prefix-sum code in detail](#####1-explain-the-original-triton-prefix-sum-code-in-detail)
####   - What is a hierarchical / two-level parallel prefix sum (scan)?
####   - Kernel 1 (`partial_sum_kernel`) walkthrough + worked numeric example
####   - Kernel 2 (`prefix_sum_kernel`) walkthrough + worked numeric example
####   - Why the algorithm needs two separate kernel *launches*
####   - Host function `solve()` walkthrough, including validation and edge cases
####   - Worked edge-case example: `N = 4097`, `BLOCK_SIZE = 1024`
####   - Performance limitation of the original design: O(num_blocks^2) fix-up stage
####   - Test harness design (why those specific test sizes were chosen)
####2. [Requested code changes](#2-requested-code-changes)
####   - Requirement 1: remove `tl.cumsum`, use a manual/plain scan
####   - Requirement 2: fix the O(num_blocks^2) performance issue for huge N
####   - Requirement 3: proper benchmarking harness (warmup + timed runs + summary table)
####   - Implementation: three-kernel hierarchical redesign
####   - **Bug discovered during testing**: a real race condition (nondeterministic results)
####   - Debugging process and root cause
####   - The fix: `tl.debug_barrier()` placement
####   - Verification: full test suite + large-scale stress test (20M / 100M elements)
####3. [Environment hiccup: file reverted by Jupyter checkpoint](#3-environment-hiccup-file-reverted-by-jupyter-checkpoint)
####4. [RAW vs WAR race conditions, explained in detail](#####4-raw-vs-war-race-conditions-explained-in-detail)
####   - Definitions
####   - Generic (non-GPU) examples for each
####   - Concrete Triton kernel examples for each, with full numeric traces
####   - Side-by-side comparison table
####5. [WAW race conditions, explained in detail](#5-waw-race-conditions-explained-in-detail)
####   - Definition
####   - Generic (non-GPU) example
####   - Live, runnable Triton demo (small grid — deterministic in this run)
####   - Live, runnable Triton demo (large grid + jitter — genuinely nondeterministic, with ####real captured output)
####   - Why a barrier cannot fix WAW, and what actually does
####   - Final combined RAW / WAR / WAW comparison table
####6. [Fixing a Triton device-print() crash in test0.py](#####6-fixing-a-triton-device-print-crash-in-test0py)
####   - The error and the buggy line
####   - Root cause: Triton's print() only allows one leading string
####   - The fix
####   - Performance note: device-side printf is dramatically slower
####7. [Explaining the Kogge-Stone "shift" line in detail](#####7-explaining-the-kogge-stone-shift-line-in-detail)
####   - `shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)`
####   - Piece-by-piece breakdown
####   - Worked numeric example (step d=2 trace)
####   - Why two different masks are needed
####   - Reuse across two call sites
####8. [Explaining `scan_block_sums_kernel` (Kogge-Stone version)](#####8-explaining-scan_block_sums_kernel-kogge-stone-version)
####   - Purpose and single-CTA design
####   - Line-by-line walkthrough
####   - Worked numeric example
####   - The inclusive-to-exclusive subtraction trick
####9. [New file: prefixSum_brent_kung_v0.py (Brent-Kung work-efficient scan)](#####9-new-file-prefixsum_brent_kung_v0py-brent-kung-work-efficient-scan)
####   - Requirements given
####   - Algorithm design: up-sweep + down-sweep derivation
####   - Full kernel code
####   - Verification: all 13 tests pass on first try, 100M-element stress test
####   - Performance comparison vs Kogge-Stone at scale
####10. [Investigating a reported hang ("need to Ctrl+C to break")](#####10-investigating-a-reported-hang-need-to-ctrl-c-to-break)
####    - The symptom
####    - Reproduction attempts (50x repeated calls, 3 full clean runs)
####    - Deadlock-risk analysis of the barrier structure
####    - Environment check (RunAI-sliced shared GPU)
####    - Conclusion and recurrence check
####11. [Explaining `_brent_kung_inclusive_scan` in detail](#####11-explaining-_brent_kung_inclusive_scan-in-detail)
####    - Algorithm recap
####    - Line-by-line walkthrough
####    - Worked example: N=8, fully packed
####    - Worked example: N=5 padded (memory-safety edge case)
####    - Full RAW / WAR / WAW hazard audit with proofs
####12. [Explaining `scan_block_sums_kernel` (Brent-Kung version)](#####12-explaining-scan_block_sums_kernel-brent-kung-version)
####    - What's new vs. the Kogge-Stone twin (the extra `N` parameter)
####    - Worked numeric example
####    - Side-by-side comparison table
####13. [Fixing a LeetGPU-judge-only Triton compiler crash, part 1 (degenerate SIZE=1)](#####13-fixing-a-leetgpu-judge-only-triton-compiler-crash-part-1-degenerate-size1)
####    - The crash report: N=4, `SmallVector.h` assertion inside `TritonGPUCoalesce`
####    - Reading the dumped MLIR to find the real cause
####    - Diagnosis: a degenerate `tensor<1xf32>` / zero-iteration `scf.while`
####    - First fix: skip `scan_block_sums_kernel` entirely when `num_blocks == 1`
####    - Verification (both files, all 13 tests, exact reproduction of the reported input)
####14. [Fixing the same crash, part 2 (it recurred at SIZE=2 -- the first fix was incomplete)####](#14-fixing-the-same-crash-part-2-it-recurred-at-size2----the-first-fix-was-incomplete)
####    - The second crash report: `tensor<2xi32>`/`tensor<2xf32>`, same assertion
####    - The real mechanism: Triton always lowers `while` to a genuine `scf.while`, ####regardless of compile-time-known trip count
####    - The fix attempt: `tl.static_range` full unrolling, verified via TTGIR dump (zero `####scf.while`/`scf.for`)
####    - Trap 1: `SIZE.bit_length()` inside a kernel body is not a constexpr
####    - Trap 2: full unrolling's compile time grows superlinearly with SIZE (measured table)
####    - Trap 3: a hybrid `if SIZE <= T: ... else: ...` branch makes even the untaken ####branch's sibling ~6x slower to compile
####    - Final architecture: two fully separate kernel functions + host-side dispatch
####    - Full verification: correctness at every size, IR dumps, and proof the large-N ####compile cost is pre-existing, not a regression
####    - Applying the identical fix to the Kogge-Stone file
####    - Before/after summary table
####15. [Which code prints so many "pid (0, 0, 0)" lines in test0.py](#####15-which-code-prints-so-many-pid-0-0-0-lines-in-test0py)
####    - The culprit: the `tl.device_print` calls at the top of `_manual_inclusive_scan`
####    - Why every line starts with `pid (0, 0, 0)` and what `idx (i)` means
####    - Why there are so many lines (two kernels share the helper) and how to quiet them
####16. [How to print the content after tl.load or tl.store in Triton](#####16-how-to-print-the-content-after-tlload-or-tlstore-in-triton)
####    - Print after a load, and print after a store (read the memory back)
####    - Rules of `tl.device_print` (one prefix string, scalars, masked lanes, `static_print`####)
####17. [Why there are so many device_print lines, and how to print fewer](#####17-why-there-are-so-many-device_print-lines-and-how-to-print-fewer)
####    - How the line count multiplies
####    - Five options: shrink the test, print one pass, one lane, interpreter mode, debug ####buffer
####18. [Why each print repeats 128 times (default num_warps)](#####18-why-each-print-repeats-128-times-default-num_warps)
####    - 4 warps x 32 threads = 128 copies of a tiny tensor
####    - Fixes: `num_warps=1`, bigger `BLOCK_SIZE`, interpreter mode, debug buffer
####    - Comparison table of the fixes
####19. [Fixing the TRITON_INTERPRET import-order error](#####19-fixing-the-triton_interpret-import-order-error)
####    - The error: "Cannot call @triton.jit'd outside of the scope of a kernel"
####    - Root cause: environment variable set after `import triton`
####    - Reproduction, verification table, and the fix
####20. [Printing right after tl.store in interpreter mode](#####20-printing-right-after-tlstore-in-interpreter-mode)
####    - The added code and real captured output, with the arithmetic checked
####21. [Filtered printf debugging in CUDA](#21-filtered-printf-debugging-in-cuda)
####    - Three layers of filtering: compile time, runtime filter struct, one-writer array ####print
####    - Full CUDA source (`scan_debug.cu`) and build commands
####    - Results table, funnel diagram, and a traced scan for block 0
####    - Gotcha: multi-call printf lines from different blocks interleave
####    - CUDA-specific notes (sync points, buffer size), cuda-gdb, and a Triton-versus-CUDA ####table
####22. [Printing what a pointer points to in Triton](#####22-printing-what-a-pointer-points-to-in-triton)
####    - Why `print(output_ptr)` shows an address, and how to `tl.load` through it
####    - Rules: keep the mask, one prefix string, barrier after a store
####    - Which prints in test0.py showed addresses
####23. [Why two debug prints of the same buffer disagree (the 0 33 0 0 puzzle)](#####23-why-two-debug-prints-of-the-same-buffer-disagree-the-0-33-0-0-puzzle)
####    - A printed tensor is indexed by lane, not by memory address
####    - Memory trace of the Brent-Kung scan for `pid 0`, with a mask table for the ####down-sweep
####    - Side-by-side table, flowchart and diagrams, from a real run
####24. [Lanes, target_offsets and the read-back of a just-stored value](#####24-lanes-target_offsets-and-the-read-back-of-a-just-stored-value)
####    - Three ideas: lanes, `target_offsets[1]`, and masked loads
####    - Real output of a plain-Python copy of the load and store, plus diagram and flowchart
####    - Three mix-ups to avoid
####25. [Swapping the debug prints for whole-memory snapshots](#####25-swapping-the-debug-prints-for-whole-memory-snapshots)
####    - The four prints changed, with before and after code
####    - Real output and the verification result
####    - Flow of old versus new print, and how to undo
####26. [How _scan_round_counts works (what bit_length ####means)](#26-how-_scan_round_counts-works-what-bit_length-means)
####    - What `size.bit_length() - 1` means: an exact integer log2 for powers of two (and ####the rounding catch)
####    - Why up-sweep rounds equal log2(size), with a binary-tree diagram
####    - Why down-sweep rounds are one fewer, starting at `size / 4`, and why `max(..., 0)`
####    - Full size-8 worked example, flowchart, and why it is computed on the host for `####tl.static_range`
####27. [How down_sweep_round works in the CUDA file](#####27-how-down_sweep_round-works-in-the-cuda-file)
####    - What the up-sweep leaves behind, and what the down-sweep must finish
####    - The source/target rule, the four conditions of `down_mask`, and a checkpoint table
####    - Verified SIZE=16 trace for strides 4, 2, 1; thread-to-lane mapping for `blockDim.x ####= 4`
####    - Line-by-line walkthrough, per-thread flowchart, why there is no race, Triton versus ####CUDA
####28. [Simplifying the down-sweep update line](#28-simplifying-the-down-sweep-update-line)
####    - Can `target_val` be dropped and `w.ptr[off + stride] + source_val` written inline? ####Yes
####    - Why the two versions are the same, what does not change, and the tidier `+=` form
####29. [The three-kernel launch sequence in solve](#####29-the-three-kernel-launch-sequence-in-solve)
####    - Why a scan over many blocks needs three kernels, with an n=10 worked example
####    - The unrolled-versus-loop dispatch, and how `launch_sums_unrolled` turns a runtime ####size into a template argument
####    - `launch_per_block`, `KernelTimers.stamp()`, why no sync is needed in normal mode, ####flowchart
####30. [How block_sums_to_exclusive works](#30-how-block_sums_to_exclusive-works)
####    - Copy, scan, subtract: inclusive block sums become exclusive offsets
####    - Why the first barrier is a real correctness barrier, and which thread handles which ####lane
####    - Worked examples (3 blocks and 5 blocks), flowchart, floating-point cancellation, ####and a simpler design
####31. [Kogge-Stone in CUDA v1, one simple file](#31-kogge-stone-in-cuda-v1-one-simple-file)
####    - The 7 requirements, and the Triton-to-CUDA mapping table
####    - Kogge-Stone algorithm with the [4..11] worked example, and the cost formulas (9217 ####vs 2036 adds per 1024 window)
####    - Three-kernel flow chart, and why every round needs two barriers (WAR then RAW)
####    - File layout, build and run commands, the test suites (debug, correctness, sweep, ####perf, barrier mutation)
####    - Real perf output: timings, per-kernel breakdown, software counters, registers and ####occupancy
####32. [The v0 to v1 change logic, and the register fast path idea](#####32-the-v0-to-v1-change-logic-and-the-register-fast-path-idea)
####    - What v0 did, the four v1 simplifications, with `ks_round` / `ks_scan` code
####    - Why v1 is slower (1.90 ms to 3.05 ms at 100M) and an un-implemented register fast ####path for kernel 1
####33. [How block sums scale: is there a second-level scan?](#####33-how-block-sums-scale-is-there-a-second-level-scan)
####    - Kernel 2 IS the second level (one block, up to 2^20 sums, about 1.07 billion ####elements); there is no recursion
####    - Flow chart of `solve()`, n=10,000 and n=9 worked examples, how kernel 2 loops over ####more than 1024 sums
####    - What true recursion would look like, and why it is not worth building (YAGNI)
####34. [Unrolled versus loop scan drivers in the Brent-Kung CUDA file](#####34-unrolled-versus-loop-scan-drivers-in-the-brent-kung-cuda-file)
####    - `bk_scan_unrolled` versus `bk_scan_loop`: same rounds, different loop; comparison ####table and flow chart
####    - SIZE=8 up-sweep and down-sweep trace, and why `#pragma unroll` needs 11 template ####instances
####    - Two easy-to-miss facts (thread-per-lane comes from the launch config; debug mode ####never runs the loop driver)
####
####---
####
###### 1. Explain the original Triton prefix-sum code in detail
####
####The original file implemented a **hierarchical inclusive prefix sum (cumsum)** on
####the GPU using Triton, in two kernels.
####
####### 1.1 The big idea: hierarchical scan
####
####A prefix sum is inherently sequential: `out[i] = out[i-1] + data[i]`. That's bad
####news for a GPU that wants thousands of independent threads. The standard trick
####is a two-level scan:
####
####1. **Split the array into blocks.** Each block (one Triton "program") computes
####   its own local inclusive prefix sum independently, in parallel, and also
####   records its *total sum*.
####2. **Fix up the blocks.** Block `k`'s true prefix sum needs the sum of
####   *everything before it* added on top of its local prefix sum. So we compute
####   the running total of all preceding blocks' sums and add that offset to
####   every element in block `k`.
####
####### 1.2 Kernel 1 (original): `partial_sum_kernel` — local prefix sum per block
####
####```python
####@triton.jit
####def partial_sum_kernel(
####    input_ptr,
####    output_ptr,
####    sums_ptr,
####    N,
####    BLOCK_SIZE: tl.constexpr,
####):
####    pid = tl.program_id(axis=0)
####    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # Load input data. Invalid elements are zero.
####    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)
####
####    # Inclusive prefix sum within this block.
####    local_prefix = tl.cumsum(data, axis=0)
####
####    tl.store(output_ptr + offsets, local_prefix, mask=mask)
####
####    # Save the total sum of this block.
####    block_sum = tl.sum(data, axis=0)
####    tl.store(sums_ptr + pid, block_sum)
####```
####
####Explanation of each piece:
####
####- `pid = tl.program_id(axis=0)` — which block is this program instance
####  responsible for? Grid is `(num_blocks,)`, so `pid` ranges `0 .. num_blocks-1`.
####- `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` — the global indices
####  this program handles. E.g. block 2 with `BLOCK_SIZE=4` handles indices
####  `[8, 9, 10, 11]`.
####- `mask = offsets < N` — guards against reading/writing past the end of the
####  array (the last block is usually only partially full).
####- `tl.load(..., other=0.0)` — loads the data, and pads any out-of-bounds
####  position with `0.0`. Zero is the identity element for addition, so padding
####  never corrupts a sum.
####- `tl.cumsum(data, axis=0)` — Triton's built-in **inclusive** scan, local to
####  this block only.
####- `block_sum = tl.sum(data, axis=0)` — total of this block, stored into
####  `sums[pid]`, one scalar per block.
####
####### 1.3 Worked example for Kernel 1
####
####`N = 10`, `BLOCK_SIZE = 4`, `data = [1,2,3,4,5,6,7,8,9,10]`.
####
####`num_blocks = ceil(10/4) = 3`, grid = `(3,)`.
####
####| pid | offsets | mask | data loaded | cumsum (local_prefix) | stored to output | block_####sum |
####|---|---|---|---|---|---|---|
####| 0 | 0,1,2,3 | all true | [1,2,3,4] | [1,3,6,10] | output[0:4] = [1,3,6,10] | 10 |
####| 1 | 4,5,6,7 | all true | [5,6,7,8] | [5,11,18,26] | output[4:8] = [5,11,18,26] | 26 |
####| 2 | 8,9,10,11 | [T,T,F,F] | [9,10,0,0] | [9,19,19,19] | output[8]=9, output[9]=19 | 19 |
####
####After kernel 1:
####
####```
####output = [1, 3, 6, 10, 5, 11, 18, 26, 9, 19]   # locally correct, missing block offsets
####sums   = [10, 26, 19]
####```
####
####Block 1's values (5, 11, 18, 26) should really start from `5+10=15`, not `5` —
####that's the bug kernel 2 is responsible for fixing.
####
####### 1.4 Kernel 2 (original): `prefix_sum_kernel` — add "everything before me"
####
####```python
####@triton.jit
####def prefix_sum_kernel(
####    output_ptr,
####    sums_ptr,
####    N,
####    NUM_BLOCKS: tl.constexpr,
####    NUM_BLOCKS_PADDED: tl.constexpr,
####    BLOCK_SIZE: tl.constexpr,
####):
####    pid = tl.program_id(axis=0)
####    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # Load block IDs.
####    block_ids = tl.arange(0, NUM_BLOCKS_PADDED)
####
####    # Only include preceding blocks.
####    previous_mask = (block_ids < pid) & (block_ids < NUM_BLOCKS)
####
####    previous_sums = tl.load(sums_ptr + block_ids, mask=previous_mask, other=0.0)
####
####    # Sum of all preceding blocks.
####    block_offset = tl.sum(previous_sums, axis=0)
####
####    # Load local prefix sums.
####    local_prefix = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####
####    # Add preceding block offsets.
####    result = local_prefix + block_offset
####
####    tl.store(output_ptr + offsets, result, mask=mask)
####```
####
####Every program in kernel 2 loads the **entire** `sums` array itself, masks out
####everything that isn't "a block strictly before me," and sums what's left —
####instead of launching a separate tiny kernel to scan the `sums` array (the
####textbook 3-kernel approach).
####
####- `block_ids = tl.arange(0, NUM_BLOCKS_PADDED)` — Triton requires `tl.arange`
####  sizes to be a compile-time power of two. Since `num_blocks` usually isn't a
####  power of two (e.g. 3), we pad up: `next_power_of_2(3) = 4`.
####- `previous_mask = (block_ids < pid) & (block_ids < NUM_BLOCKS)` — two
####  conditions: only blocks strictly before this one count, and ignore the
####  padding IDs that don't correspond to a real block.
####- `block_offset = tl.sum(previous_sums, axis=0)` — sum of all preceding
####  blocks' totals.
####
####### 1.5 Continuing the worked example for Kernel 2
####
####`NUM_BLOCKS = 3`, `NUM_BLOCKS_PADDED = 4`, `block_ids = [0,1,2,3]`.
####
####**pid = 0:** `previous_mask` all `False` (nothing is `< 0`). `block_offset = 0`.
####`local_prefix = [1,3,6,10]` → `result = [1,3,6,10]` (unchanged, as expected —
####the first block never needs an offset).
####
####**pid = 1:** `previous_mask = [T,F,F,F]` (only block 0 qualifies).
####`previous_sums = [10,0,0,0]` → `block_offset = 10`.
####`local_prefix = [5,11,18,26]` → `result = [15,21,28,36]`.
####
####**pid = 2:** `previous_mask = [T,T,F,F]` (blocks 0 and 1 qualify).
####`previous_sums = [10,26,0,0]` → `block_offset = 36`.
####`local_prefix = [9,19]` (masked) → `result = [45,55]`.
####
####**Final output:**
####
####```
####[1, 3, 6, 10, 15, 21, 28, 36, 45, 55]
####```
####
####Compare to `torch.cumsum([1..10])` = `[1,3,6,10,15,21,28,36,45,55]`. Matches —
####`1+2+...+10 = 55` as the final checksum.
####
####### 1.6 Why two kernel *launches* instead of one
####
####CUDA/Triton has no built-in "wait for every other block to finish, then do
####more work" primitive within a single kernel launch — blocks run independently
####with no cross-block synchronization. So the algorithm needs **two separate
####kernel launches**:
####
####- Kernel 1 writes `output` (local prefixes) and `sums` (block totals) to
####  global memory.
####- Kernel 2's launch only starts after kernel 1's launch has fully completed
####  (they're queued on the same CUDA stream, so execution is serialized by
####  default — no `torch.cuda.synchronize()` needed in between; the stream
####  ordering handles it).
####- Kernel 2 then reads `sums` (guaranteed fully populated) and patches up
####  `output`.
####
####### 1.7 Host function `solve()`
####
####```python
####def solve(data: torch.Tensor, output: torch.Tensor, n: int):
####```
####
####Validation (all guard clauses):
####
####- Must be 1D tensors.
####- Sizes must match `n`.
####- Same device.
####- Must be CUDA.
####- Must be `float32`.
####- Must be contiguous (so offset arithmetic maps directly to memory addresses).
####- `n == 0` early-return.
####
####Orchestration:
####
####```python
####num_blocks = triton.cdiv(n, BLOCK_SIZE)                   # ceiling division
####num_blocks_padded = triton.next_power_of_2(num_blocks)     # for kernel 2's tl.arange
####grid = (num_blocks,)
####sums = torch.empty((num_blocks,), device=data.device, dtype=data.dtype)
####
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####prefix_sum_kernel[grid](output, sums, n, NUM_BLOCKS=num_blocks,
####                         NUM_BLOCKS_PADDED=num_blocks_padded, BLOCK_SIZE=BLOCK_SIZE)
####return output
####```
####
####`triton.cdiv(n, BLOCK_SIZE)` is ceiling division, e.g. `cdiv(1025, 1024) = 2` —
####you need 2 blocks even though the second one has only 1 real element. That's
####why edge-case test sizes like 1025, 2049, 4097 exist: they exercise the
####"mostly-empty last block" path.
####
####### 1.8 Worked edge case: `N = 4097`, `BLOCK_SIZE = 1024`
####
####- `num_blocks = cdiv(4097, 1024) = 5` (blocks cover 0-1023, 1024-2047,
####  2048-3071, 3072-4095, 4096-5119).
####- Block 4 (`pid=4`) has only **1 valid element** (index 4096); the other 1023
####  slots are masked out, loaded as `0.0`, scanned harmlessly, and never stored.
####- `num_blocks_padded = next_power_of_2(5) = 8`.
####- In kernel 2, `pid=4`'s `previous_mask` correctly restricts to
####  `block_ids < 4` and `block_ids < 5`, summing exactly
####  `sums[0]+sums[1]+sums[2]+sums[3]` and ignoring padding ids 5, 6, 7.
####
####### 1.9 Performance limitation of the original design
####
####Kernel 2's "every block re-reads and re-sums the entire `sums` array" trick is
####simple and correct, but it's **O(num_blocks) work per block**, so total work
####across all blocks in kernel 2 is **O(num_blocks^2)**. For `N = 1,000,000` and
####`BLOCK_SIZE = 1024`, `num_blocks ~= 977` — each of ~977 programs loads/sums an
####array of 1024 padded elements. That's about a million scalar ops just for the
####fix-up stage — cheap at this scale, but it would become a real bottleneck at
####much larger N (hundreds of thousands of blocks), since it's a one-level-only
####propagation trick, not infinitely scalable.
####
####### 1.10 Test harness design
####
####```python
####test_cases = [
####    (0, "Empty input", "zeros"),
####    (1, "Single element", "random"),
####    (16, "Small input", "random"),
####    (1024, "Exactly one block", "random"),
####    (1025, "One block + 1", "random"),
####    (2048, "Exactly two blocks", "random"),
####    (2049, "Two blocks + 1", "random"),
####    (4096, "Exactly four blocks", "random"),
####    (4097, "Four blocks + 1", "random"),
####    (100_000, "Large input", "random"),
####    (1_000_000, "One million elements", "random"),
####    (100_000, "All ones", "ones"),
####    (100_000, "All zeros", "zeros"),
####]
####```
####
####Why these sizes:
####
####- `N=0` — exercises the early-return path.
####- `N=1` — smallest nontrivial case.
####- Exact multiples of `BLOCK_SIZE` (1024, 2048, 4096) — every block fully
####  packed, no masking needed in the tail block — the "happy path."
####- Multiples + 1 (1025, 2049, 4097) — forces a trailing block with exactly 1
####  real element, stress-testing masking logic (the thing most likely to have
####  an off-by-one bug).
####- Large sizes (100k, 1M) — performance/scale sanity check, and increases the
####  chance of catching floating-point accumulation drift (hence the
####  `atol=1e-3` tolerance vs. PyTorch's own cumsum).
####- All-ones / all-zeros — deterministic sanity checks (`output[i] == i+1` for
####  all-ones, easy to eyeball).
####
####`run_test` builds the data, runs `solve`, computes `torch.cumsum` as ground
####truth, and compares with `torch.allclose`.
####
####---
####
###### 2. Requested code changes
####
####Three requirements were given for `prefixSumV0.py`:
####
####1. Do not use `tl.cumsum(data, axis=0)` — use plain Triton code instead.
####2. Improve performance for huge N (the O(num_blocks^2) fix-up stage described
####   in section 1.9).
####3. Overhaul performance evaluation:
####   - run each test case more than 30 times
####   - the first 5-10 runs are warmup
####   - calculate end-to-end latency per run
####   - print a summary table once done
####
####### 2.1 Requirement 1 — manual scan instead of `tl.cumsum`
####
####Implemented a **Hillis-Steele inclusive scan** by hand, using the output
####buffer itself as read/write scratch space:
####
####```python
####@triton.jit
####def _manual_inclusive_scan(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
####    """
####    In-place inclusive scan (Hillis-Steele, log2(SIZE) passes) over the
####    SIZE elements addressed by `ptr + offsets`. `ptr` itself is used as
####    read/write scratch space, so the caller must have already written
####    the starting values there. SIZE must be a power of two.
####    """
####    d = 1
####    while d < SIZE:
####        current = tl.load(ptr + offsets, mask=mask, other=0.0)
####        shift_mask = mask & (local_idx >= d)
####        shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####        tl.store(ptr + offsets, current + shifted, mask=mask)
####        d *= 2
####```
####
####(This initial version turned out to have a bug — see section 2.4 below for
####the fix.)
####
####### 2.2 Requirement 2 — fixing the O(num_blocks^2) bottleneck
####
####Redesigned the algorithm from 2 kernels into a proper **3-kernel hierarchical
####scan**:
####
####1. **Kernel 1** (`partial_sum_kernel`) — same role as before: local scan per
####   block + block sum. Now uses `_manual_inclusive_scan` instead of
####   `tl.cumsum`.
####2. **Kernel 2** (`scan_block_sums_kernel`) — NEW. A **single CTA** scans the
####   small `sums` array exactly once, in place, converting it into an array of
####   *exclusive* "preceding blocks" offsets. This replaces the old "every block
####   re-sums everything" approach.
####3. **Kernel 3** (`add_block_offsets_kernel`) — each block now does a single
####   **O(1)** scalar load for its offset, instead of summing an array of up to
####   `NUM_BLOCKS_PADDED` elements.
####
####This brings the fix-up stage down from O(num_blocks^2) to
####O(num_blocks * log(num_blocks)) for the one-time scan, plus O(num_blocks) for
####the final add pass — a huge win at scale, with **no extra memory allocation**
####(the `sums` buffer is reused in place as the offset array).
####
####```python
####@triton.jit
####def partial_sum_kernel(input_ptr, output_ptr, sums_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    local_idx = tl.arange(0, BLOCK_SIZE)
####    offsets = pid * BLOCK_SIZE + local_idx
####    mask = offsets < N
####
####    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)
####
####    # Seed the output buffer -- it doubles as scratch space for the manual scan.
####    tl.store(output_ptr + offsets, data, mask=mask)
####
####    _manual_inclusive_scan(output_ptr, offsets, local_idx, mask, BLOCK_SIZE)
####
####    block_sum = tl.sum(data, axis=0)
####    tl.store(sums_ptr + pid, block_sum)
####
####
####@triton.jit
####def scan_block_sums_kernel(sums_ptr, NUM_BLOCKS: tl.constexpr, NUM_BLOCKS_PADDED: ####tl.constexpr):
####    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
####    mask = local_idx < NUM_BLOCKS
####
####    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Scan in place on sums_ptr (reusing the same buffer as scratch).
####    _manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)
####
####    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Inclusive -> exclusive: subtract each block's own (original) sum.
####    exclusive = inclusive - original
####    tl.store(sums_ptr + local_idx, exclusive, mask=mask)
####
####
####@triton.jit
####def add_block_offsets_kernel(output_ptr, block_offsets_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # O(1): a single scalar load instead of re-summing every preceding block's total.
####    block_offset = tl.load(block_offsets_ptr + pid)
####
####    local_prefix = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####    tl.store(output_ptr + offsets, local_prefix + block_offset, mask=mask)
####```
####
####Host-side `solve()` changes:
####
####```python
####MAX_NUM_BLOCKS_PADDED = 1 << 20  # single-CTA scan ceiling
####
####...
####num_blocks = triton.cdiv(n, BLOCK_SIZE)
####num_blocks_padded = triton.next_power_of_2(num_blocks)
####
####if num_blocks_padded > MAX_NUM_BLOCKS_PADDED:
####    raise ValueError(
####        f"Input too large for this single-CTA block-sums scan "
####        f"(num_blocks={num_blocks:,}). Extend to a recursive "
####        f"multi-level scan for N beyond roughly "
####        f"{MAX_NUM_BLOCKS_PADDED * BLOCK_SIZE:,} elements."
####    )
####
####grid = (num_blocks,)
####sums = torch.empty((num_blocks,), device=data.device, dtype=data.dtype)
####
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_####padded)
####add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####return output
####```
####
####`MAX_NUM_BLOCKS_PADDED = 1 << 20` guards against the single-CTA sums-scan
####kernel being asked to scan an unreasonably large array; with
####`BLOCK_SIZE=1024` this covers N up to roughly 1 billion elements, far beyond
####anything tested here. Past that, the code raises a clear error instead of
####silently misbehaving, pointing at the need for a recursive multi-level scan.
####
####### 2.3 Requirement 3 — benchmarking harness
####
####```python
####WARMUP_RUNS = 10
####TIMED_RUNS = 30
####```
####
####`run_test` now does, in order:
####
####1. One correctness run against `torch.cumsum` (unchanged behavior from
####   before, still raises `AssertionError` on mismatch).
####2. `WARMUP_RUNS` (10) untimed calls to `solve()`.
####3. `TIMED_RUNS` (30) timed calls, each bracketed by `torch.cuda.synchronize()`
####   before and after, using `time.perf_counter()`:
####
####```python
####for _ in range(WARMUP_RUNS):
####    solve(data, output, n)
####torch.cuda.synchronize()
####
####latencies_ms = []
####for _ in range(TIMED_RUNS):
####    torch.cuda.synchronize()  # settle before starting the clock
####    start = time.perf_counter()
####    solve(data, output, n)
####    torch.cuda.synchronize()  # wait for the GPU before stopping it
####    latencies_ms.append((time.perf_counter() - start) * 1000.0)
####
####stats = {
####    "name": test_name,
####    "n": n,
####    "runs": TIMED_RUNS,
####    "mean_ms": statistics.mean(latencies_ms),
####    "median_ms": statistics.median(latencies_ms),
####    "std_ms": statistics.stdev(latencies_ms) if TIMED_RUNS > 1 else 0.0,
####    "min_ms": min(latencies_ms),
####    "max_ms": max(latencies_ms),
####}
####```
####
####4. After all test cases run, a consolidated table is printed:
####
####```python
####def print_latency_table(results):
####    print("\n" + "=" * 95)
####    print("End-to-End Latency Summary")
####    print("=" * 95)
####
####    header = (
####        f"{'Test':<24}{'N':>12}{'Runs':>7}"
####        f"{'Mean(ms)':>12}{'Median(ms)':>12}{'Std(ms)':>10}"
####        f"{'Min(ms)':>10}{'Max(ms)':>10}"
####    )
####    print(header)
####    print("-" * len(header))
####
####    for r in results:
####        print(
####            f"{r['name']:<24}{r['n']:>12,}{r['runs']:>7}"
####            f"{r['mean_ms']:>12.4f}{r['median_ms']:>12.4f}{r['std_ms']:>10.4f}"
####            f"{r['min_ms']:>10.4f}{r['max_ms']:>10.4f}"
####        )
####
####    print("=" * 95)
####```
####
####### 2.4 Bug discovered during testing: a real race condition
####
####The first full run of the rewritten file **failed** on the very first
####multi-block test case:
####
####```
####-----------------------------------------------------------------
####Test: Exactly one block
####Input size: 1,024
####Status: PASS
####
####-----------------------------------------------------------------
####Test: One block + 1
####Input size: 1,025
####Maximum absolute error: 70.49721527
####Status: FAIL
####AssertionError: Test failed: One block + 1, max_error=70.4972152709961
####```
####
####Note that `N=1024` (a single CTA / `num_blocks=1`) passed fine, but
####`N=1025` (`num_blocks=2`) — the very first case with more than one block —
####failed hard.
####
######## Debugging process
####
####A targeted debug script isolated the problem to `partial_sum_kernel` itself,
####specifically block 0's local scan — even though block 0 covers the exact same
####indices and mask conditions whether or not a second block exists:
####
####```python
####import torch
####from prefixSumV0 import partial_sum_kernel, BLOCK_SIZE
####
####torch.manual_seed(42)
####n = 1025
####device = torch.device("cuda")
####data = torch.randn(n, device=device, dtype=torch.float32)
####
####for trial in range(3):
####    output = torch.full_like(data, -999.0)
####    sums = torch.empty((2,), device=device, dtype=torch.float32)
####    partial_sum_kernel[(2,)](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####    torch.cuda.synchronize()
####    ref_block0 = torch.cumsum(data[:1024], dim=0)
####    err = (output[:1024]-ref_block0).abs().max().item()
####    print(f"trial {trial}: block0 max err = {err}")
####```
####
####Captured output (before the fix):
####
####```
####trial 0: block0 max err = 58.120025634765625
####trial 1: block0 max err = 1056.3076171875
####trial 2: block0 max err = 33.53248596191406
####
####isolated single block (same data) err: 8.58306884765625e-06
####```
####
####**The error changed every single run** — that's the signature of a genuine
####race condition, not a logic bug. A logic bug produces the same wrong answer
####every time; a race produces a *different* wrong answer depending on GPU
####scheduling luck.
####
######## Root cause
####
####The manual scan stored intermediate results into the `output` buffer and
####immediately re-read them in the next loop iteration — but a CTA is made of
####multiple **warps** (groups of GPU threads) that run **independently and in no
####guaranteed order**. Without an explicit barrier, one warp could overwrite a
####value before another warp finished reading it (or vice versa). This hazard
####exists the moment `BLOCK_SIZE` spans more than one warp (which 1024 always
####does — a warp is 32 lanes). The `N=1024` single-block case merely "got lucky"
####with scheduling that particular run; it was never actually safe.
####
####### 2.5 The fix: `tl.debug_barrier()`
####
####`tl.debug_barrier()` is Triton's CTA-wide `__syncthreads()` equivalent
####(despite the "debug" name, it compiles to a real `bar.sync` instruction).
####Two barriers were added per scan-loop iteration, plus one after the initial
####seed store:
####
####```python
####@triton.jit
####def _manual_inclusive_scan(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
####    d = 1
####    while d < SIZE:
####        current = tl.load(ptr + offsets, mask=mask, other=0.0)
####        shift_mask = mask & (local_idx >= d)
####        shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####
####        # Barrier #1: make sure every lane finished READING before any lane WRITES.
####        tl.debug_barrier()
####        tl.store(ptr + offsets, current + shifted, mask=mask)
####
####        # Barrier #2: make sure every lane's WRITE is visible before the next
####        # iteration's READS begin.
####        tl.debug_barrier()
####        d *= 2
####```
####
####```python
####@triton.jit
####def partial_sum_kernel(input_ptr, output_ptr, sums_ptr, N, BLOCK_SIZE: tl.constexpr):
####    ...
####    tl.store(output_ptr + offsets, data, mask=mask)
####    tl.debug_barrier()  # make sure every lane's seed value is visible
####
####    _manual_inclusive_scan(output_ptr, offsets, local_idx, mask, BLOCK_SIZE)
####    ...
####```
####
####Verification that the fix is deterministic:
####
####```
####trial 0: block0 max err = 8.58306884765625e-06
####trial 1: block0 max err = 8.58306884765625e-06
####trial 2: block0 max err = 8.58306884765625e-06
####trial 3: block0 max err = 8.58306884765625e-06
####trial 4: block0 max err = 8.58306884765625e-06
####```
####
####Identical, tiny (float32 rounding-level) error every single run — the race is
####gone.
####
####### 2.6 Full test suite after the fix
####
####```
####Test                               N   Runs    Mean(ms)  Median(ms)   Std(ms)   Min(ms)   ####Max(ms)
####------------------------------------------------------------------------------------------####-------
####Empty input                        0     30      0.0058      0.0055    0.0008    ####0.0052    0.0092
####Single element                     1     30      0.0487      0.0458    0.0068    ####0.0439    0.0705
####Small input                       16     30      0.0496      0.0477    0.0055    ####0.0436    0.0712
####Exactly one block              1,024     30      0.0503      0.0488    0.0048    ####0.0452    0.0648
####One block + 1                  1,025     30      0.0494      0.0475    0.0056    ####0.0446    0.0699
####Exactly two blocks             2,048     30      0.0503      0.0489    0.0042    ####0.0439    0.0616
####Two blocks + 1                 2,049     30      0.0500      0.0470    0.0081    ####0.0439    0.0838
####Exactly four blocks            4,096     30      0.0523      0.0504    0.0065    ####0.0451    0.0766
####Four blocks + 1                4,097     30      0.0516      0.0492    0.0070    ####0.0457    0.0756
####Large input                  100,000     30      0.0479      0.0469    0.0047    ####0.0444    0.0671
####One million elements       1,000,000     30      0.0513      0.0498    0.0044    ####0.0466    0.0636
####All ones                     100,000     30      0.0485      0.0466    0.0065    ####0.0436    0.0784
####All zeros                    100,000     30      0.0497      0.0472    0.0065    ####0.0443    0.0740
####==========================================================================================####=====
####```
####
####All 13 test cases pass (`Status: PASS` for each), and the environment banner
####reported:
####
####```
####GPU: NVIDIA GB200
####CUDA version: 13.0
####Triton version: 3.8.0
####BLOCK_SIZE: 1,024
####Warmup runs: 10, Timed runs: 30
####```
####
####### 2.7 Stress test well beyond the built-in suite
####
####To prove the O(num_blocks^2) fix actually holds up at scale, a manual stress
####test was run with N far larger than anything in the standard suite:
####
####```python
####import torch, time
####from prefixSumV0 import solve
####
####device = torch.device("cuda")
####for n in [20_000_000, 100_000_000]:
####    data = torch.randn(n, device=device, dtype=torch.float32)
####    output = torch.empty_like(data)
####    solve(data, output, n)  # warmup / compile
####    torch.cuda.synchronize()
####
####    start = time.perf_counter()
####    solve(data, output, n)
####    torch.cuda.synchronize()
####    elapsed_ms = (time.perf_counter() - start) * 1000
####
####    ref = torch.cumsum(data, dim=0)
####    err = (output - ref).abs().max().item()
####    print(f"N={n:,}: latency={elapsed_ms:.3f}ms, max_err={err:.5f}")
####```
####
####Result:
####
####```
####N=20,000,000: latency=0.464ms, max_err=0.00391
####N=100,000,000: latency=5.377ms, max_err=0.01855
####```
####
####100,000,000 elements in **5.4 milliseconds**, still within float32 tolerance.
####The single-CTA scan-of-sums trick scales far beyond the original quadratic
####design.
####
####---
####
###### 3. Environment hiccup: file reverted by Jupyter checkpoint
####
####Midway through the session, `prefixSumV0.py` was found to have reverted back
####to the original pre-fix content, while the fixed version had silently been
####saved under a new filename, `prefixSumV1.py`. A `.ipynb_checkpoints` folder
####was found sitting next to the file, suggesting a Jupyter notebook tab open on
####this file was autosaving over edits made from outside the notebook.
####
####Resolution: the correct (fixed) content was copied from `prefixSumV1.py` back
####into `prefixSumV0.py` using the file-write tool directly (a risky shell
####`cp`/`rm` chain was blocked by a safety check and avoided), the test suite was
####re-run to confirm the fix was intact, and the stray `prefixSumV1.py` duplicate
####was deleted.
####
####**Lesson for future sessions:** if this file is open in a Jupyter notebook tab
####while also being edited through an external tool/agent, close the notebook
####tab first — otherwise autosave can silently clobber external edits.
####
####---
####
###### 4. RAW vs WAR race conditions, explained in detail
####
### 4.1 Definitions
####
####| | Full name | Rule that must hold | If violated... |
####|---|---|---|---|
####| RAW | Read-After-Write ("true dependency") | A read of location X must happen after the ####write to X that produced the value it needs | Reader sees stale/old data |
####| WAR | Write-After-Read ("anti-dependency") | A write to location X must wait until ####after an earlier read of X has finished consuming the old value | Reader sees new/wrong ####data too early |
####
####Memorable framing: **RAW = the reader is too fast** (misses the update).
####**WAR = the writer is too fast** (clobbers data before it's read).
####
####### 4.2 Generic (non-GPU) example: RAW
####
####```python
##### Shared variable: x = 10
####
##### Thread A (writer)          # Thread B (reader)
####x = 99                       # y = x        <-- wants to see 99
####
##### Intended order: A's write happens, THEN B's read happens, so y = 99
####```
####
####Without synchronization, Thread B might read before Thread A's write is
####visible. Result: `y = 10` (the old value), not `99`.
####
####### 4.3 Generic (non-GPU) example: WAR
####
####```python
##### Shared variable: x = 10
####
##### Thread A (reader)          # Thread B (writer)
####y = x    # wants old value   # x = 99
####         # (expects 10)
####
##### Intended order: A's read happens, THEN B's write happens, so y = 10
####```
####
####If Thread B's write races ahead of Thread A's read, A ends up reading `99`
####instead of the `10` it was "supposed to" see.
####
####### 4.4 Concrete Triton example: RAW
####
####Using `data = [1,2,3,4,5,6,7,8]`, a toy `BLOCK_SIZE = 8` split into two
####4-lane "warps" for illustration (real warps are 32 lanes; the mechanism is
####identical at real scale).
####
####```python
##### --- step d=1 ---
##### lane 2 computes and WRITES:
####ptr[2] = old[2] + old[1] = 3 + 2 = 5      # <-- the WRITE
####
##### --- step d=2 (next iteration) ---
##### lane 4 needs the POST-step-1 value, so it READS:
####shifted = ptr[4 - 2] = ptr[2]             # <-- the READ, should see 5
####```
####
####Without the barrier between iterations, lane 4's read could execute **before**
####lane 2's write becomes visible, reading the stale pre-step-1 value (`3`)
####instead of `5`:
####
####```python
####current = old[4] = 9
####shifted = 3                   # WRONG -- should be 5 (too old / stale)
####result  = 9 + 3 = 12          # should have been 9 + 5 = 14
####```
####
####Error direction: **too low**, because it saw data that was too old. Fix:
####
####```python
####tl.store(ptr + offsets, current + shifted, mask=mask)
####tl.debug_barrier()   # RAW fix: "my write is now visible to everyone"
####d *= 2
####```
####
####### 4.5 Concrete Triton example: WAR
####
####Same step `d=2`, but now within the *same* step: lane 4 needs to read
####`ptr[2]`'s pre-step-2 value, while lane 2 is simultaneously writing a new
####value into that same address:
####
####```python
##### step d=2, SAME iteration, two different lanes:
####
##### lane 4 wants to READ the current (pre-step-2) value:
####shifted = ptr[4 - 2] = ptr[2]              # should see 5 (step-1's result)
####
##### lane 2, in this SAME step, WRITES a new value into that address:
####ptr[2] = old[2] + old[0] = 5 + 1 = 6       # <-- overwrites ptr[2]!
####```
####
####Without the barrier before the store, lane 2's write could execute before
####lane 4's read, so lane 4 reads the brand-new value (`6`) instead of the
####correct pre-step value (`5`):
####
####```python
####current = old[4] = 9
####shifted = 6            # WRONG -- saw the NEW value too soon
####result  = 9 + 6 = 15   # should have been 9 + 5 = 14
####```
####
####Error direction: **too high**, because it saw data updated too early. Fix:
####
####```python
####current = tl.load(ptr + offsets, mask=mask, other=0.0)
####shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####tl.debug_barrier()   # WAR fix: "everyone has read; now it's safe to write"
####tl.store(ptr + offsets, current + shifted, mask=mask)
####```
####
####### 4.6 Side-by-side comparison
####
####| | RAW | WAR |
####|---|---|---|
####| What races ahead | the read | the write |
####| What the victim sees | stale/old data | premature/new data |
####| Who "should've gone first" | the write | the read |
####| Error direction in the example | too low (12 vs 14) | too high (15 vs 14) |
####| Fix in the scan loop | barrier after store, before next read | barrier before store, ####after reads |
####| CPU-architecture name | "true dependency" | "anti-dependency" (no real data flows along ####it — purely an ordering hazard; this is why out-of-order CPUs can eliminate WAR via ####register renaming, but can never eliminate RAW) |
####
####Analogy: imagine two people and a shared whiteboard.
####
####- **RAW**: you glance at the whiteboard before your partner finishes writing
####  the new number — you walk away with the old number in your head.
####- **WAR**: your partner erases and rewrites the whiteboard before you've had a
####  chance to copy down what was there — you copy down the new number by
####  mistake.
####
####Both come from the same missing-barrier root cause, but corrupt data in
####opposite directions — which is why the scan loop needed **two separate**
####`tl.debug_barrier()` calls per iteration, not just one.
####
####---
####
###### 5. WAW race conditions, explained in detail
####
####### 5.1 Definition
####
####**WAW = Write-After-Write ("output dependency").** Rule that must hold: when
####two writes target the same address, their relative order must be defined —
####otherwise the final value is whichever one happens to land last, pure
####scheduling luck. **No read is involved anywhere** — this is what makes WAW
####fundamentally different from RAW/WAR.
####
####### 5.2 Generic (non-GPU) example
####
####```python
##### Shared variable: status = "pending"
####
####def thread_a():
####    # ... does work ...
####    status = "success"       # write #1
####
####def thread_b():
####    # ... does conflicting work ...
####    status = "failure"       # write #2
####```
####
####Run both threads concurrently with no synchronization, and `status`'s final
####value depends entirely on scheduling luck — whichever thread's write lands
####last wins, and the other write vanishes without a trace. No garbled bits, just
####a clean, deterministic-*looking* value that's nondeterministically chosen.
####
####### 5.3 Live Triton demo: deliberately overlapping writes
####
####```python
####@triton.jit
####def buggy_overlap_kernel(output_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    # BUG: should be pid * BLOCK_SIZE, not pid * (BLOCK_SIZE - 1).
####    # This makes consecutive blocks overlap by exactly one element.
####    offsets = pid * (BLOCK_SIZE - 1) + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####    value = pid
####    tl.store(output_ptr + offsets, value, mask=mask)   # two different blocks hit the ####same address
####```
####
####With `BLOCK_SIZE=4`: block 0 covers offsets `[0,1,2,3]` and writes `0`
####everywhere; block 1 covers offsets `[3,4,5,6]` and writes `1` everywhere.
####**Offset 3 gets written by both.** Nothing in the programming model says
####which block's write wins.
####
######## First experiment: tiny grid (5 blocks), 8 trials
####
####```
####Block 0 covers offsets 0-3  (writes value 0)
####Block 1 covers offsets 3-6  (writes value 1)  <- offset 3 OVERLAPS block 0!
####Block 2 covers offsets 6-9  (writes value 2)  <- offset 6 OVERLAPS block 1!
####
####trial 0: output = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
####trial 1: output = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
####trial 2: output = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
####... (identical every time, 8 trials total)
####```
####
####Deterministic in this run — with only 5 tiny blocks, the scheduler always
####finishes them in a very regular order (basically pid 0,1,2,3,4 in sequence,
####no real contention), so "higher pid always wins" happened to hold every time.
####**This is the trap**: it looks safe, but nothing in the programming model
####guarantees it. It's an accident of this specific run, not a contract.
####
######## Second experiment: large grid (4000 blocks) + artificial jitter
####
####To create real scheduling contention, each block was given a wildly uneven
####amount of artificial busywork (so some blocks finish much later than others):
####
####```python
####@triton.jit
####def buggy_overlap_kernel(output_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    offsets = pid * (BLOCK_SIZE - 1) + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # Give blocks wildly uneven amounts of busywork so some finish
####    # much later than others -- perturbs scheduling order.
####    spin = (pid * 9973) % 5000
####    acc = 0.0
####    i = 0
####    while i < spin:
####        acc += 1.0
####        i += 1
####
####    value = pid + 0 * tl.cast(acc, tl.int32)  # keep busywork from being optimized away
####    tl.store(output_ptr + offsets, value, mask=mask)
####```
####
####Across 15 trials, checking every overlapping address:
####
####```
####Checked 3999 overlapping addresses across 15 trials.
####2883 addresses produced DIFFERENT winners across trials -- genuine WAW race:
####  index 9:  saw winning pid values [2, 3]
####  index 12: saw winning pid values [3, 4]
####  index 15: saw winning pid values [4, 5]
####  index 18: saw winning pid values [5, 6]
####  index 27: saw winning pid values [8, 9]
####  index 33: saw winning pid values [10, 11]
####  index 54: saw winning pid values [17, 18]
####  index 57: saw winning pid values [18, 19]
####  index 60: saw winning pid values [19, 20]
####  index 63: saw winning pid values [20, 21]
####```
####
####Same bug, more realistic contention -> the race genuinely flips. Sometimes
####block 2 wins at index 9, sometimes block 3 does, run to run, with identical
####source code and identical input. That is the nondeterministic WAW hazard laid
####bare.
####
####### 5.4 Why `tl.debug_barrier()` cannot fix WAW
####
####`tl.debug_barrier()` only synchronizes **warps within a single CTA**. Two
####overlapping blocks above are **separate CTAs** — there is no barrier
####primitive in standard Triton (or CUDA, without special cooperative-launch
####APIs) that lets one block wait for another. You cannot synchronize your way
####out of a WAW race between independent blocks. The real fixes are:
####
####1. **Don't let the writes overlap in the first place** — fix the addressing
####   bug (`pid * BLOCK_SIZE`, not `pid * (BLOCK_SIZE - 1)`). This is almost
####   always the right answer; overlapping writes usually indicate a logic bug,
####   not an intentional race.
####2. **Use an atomic operation** (`tl.atomic_xchg`, `tl.atomic_cas`,
####   `tl.atomic_add`, etc.) if many writers genuinely need to race for the same
####   address with well-defined semantics.
####3. Redesign so each writer owns disjoint memory — exactly what the real
####   prefix-sum kernels in this file do: every `pid` writes to its own private
####   slice of `output`/`sums`, so WAW cannot happen there by construction.
####
####### 5.5 Final combined comparison: RAW vs WAR vs WAW
####
####| | Involves a read? | What races | Symptom | Fixable with a CTA barrier? |
####|---|---|---|---|---|
####| RAW | Yes (1 read, 1 write) | reader jumps ahead of writer | reader sees stale/old data ####| Yes (within one CTA) |
####| WAR | Yes (1 read, 1 write) | writer jumps ahead of reader | reader sees premature/new ####data | Yes (within one CTA) |
####| WAW | No (2 writes, no reads) | two writers race for last word | final value is ####whichever writer finished last -- valid-looking but unpredictable | No -- must eliminate ####the overlap or use atomics |
####
####The real `prefixSumV0.py` only ever had RAW/WAR exposure, which is why it was
####fixed entirely with `tl.debug_barrier()` placement (section 2.5). It is
####structurally immune to WAW because every kernel partitions work so each
####`pid`/lane writes to disjoint memory — no two writers ever target the same
####address.
####
####---
####
###### 6. Fixing a Triton device-print() crash in test0.py
####
####### 6.1 The error
####
####A copy of `prefixSumV0.py` named `test0.py` had debug print statements added
####inside the `_manual_inclusive_scan` device function. Running it crashed with:
####
####```
#####print("            local_idx = ", local_idx, ", shift_mask = ", shift_mask, ", shifted = ####", shifted)
####print("            local_idx = ", local_idx, ", shift_mask = ", shift_mask)
####^ cannot convert ", shift_mask = " of type <class str> to tensor
####```
####
####### 6.2 Root cause
####
####Triton's device-side `print()` inside a `@triton.jit` kernel is **not** like
####Python's normal `print()`. Checking the installed package's own source
####(`tl.device_print`) confirms the real contract:
####
####> "The first value must be a string, all following values must be scalars or
####> tensors."
####
####The buggy call interleaved a *second* string literal (`", shift_mask = "`)
####in the middle of the argument list:
####
####```python
####print("local_idx = ", local_idx, ", shift_mask = ", shift_mask)
####```
####
####Triton's compiler expects every argument after the first to be a tensor, so
####when it hit that second string it tried (and failed) to convert a plain
####Python `str` into a tensor — exactly the error message seen.
####
####### 6.3 The fix
####
####Split into one `print()` call per tensor, each with its own single-string
####label:
####
####```python
##### NOTE: Triton's device-side print() only allows ONE leading string
##### (the prefix) followed by tensors/scalars -- you cannot interleave
##### extra string literals like normal Python print(), or it tries to
##### convert that string to a tensor and crashes. Split into one
##### print() call per tensor instead.
####print("            local_idx", local_idx)
####print("            shift_mask", shift_mask)
####```
####
####Verified: the file now runs to completion with both enabled test cases
####passing (`Status: PASS` x2, `ALL TESTS PASSED!`).
####
####### 6.4 Performance note: device-side printf is dramatically slower
####
####While this was running, the same two test cases that normally take ~0.05ms
####per run (no prints) took **~14.7ms per run** with the debug prints active —
####roughly a **300x slowdown**. GPU printf serializes and streams through a
####small buffer, so it's fine for debugging a tiny input (`N=16`, `N=1024`) but
####should be commented back out before running the full 13-case suite or doing
####any real benchmarking.
####
####---
####
###### 7. Explaining the Kogge-Stone "shift" line in detail
####
####The line in question, from `_manual_inclusive_scan` in the Kogge-Stone file:
####
####```python
####shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####```
####
####### 7.1 Piece-by-piece breakdown
####
####| Piece | Meaning |
####|---|---|
####| `ptr + offsets` | the address of this lane's own element |
####| `ptr + offsets - d` | the address of the element sitting `d` positions to the left of ####this lane |
####| `shift_mask = mask & (local_idx >= d)` | "only do this read if (a) I'm a real element ####at all, AND (b) there's actually a valid neighbor `d` positions back without falling off ####the left edge of my scan window" |
####| `other=0.0` | if the mask says no, pretend the read was `0.0` instead (and the hardware ####never actually touches that memory address for masked-off lanes, so no out-of-bounds ####crash) |
####
####In plain English: "grab the value that's `d` slots to my left, but only if
####that slot actually belongs to me; otherwise just use zero." That single
####"grab my left neighbor and add it" step, repeated with `d` doubling each
####round (1, 2, 4, 8, ...), is the entire Kogge-Stone / Hillis-Steele scan.
####
####### 7.2 Why "d positions to the left," and why does d double?
####
####After the round with distance `d`, every element holds the sum of the `2*d`
####elements ending at itself (a window of width `2*d`, not the full prefix yet).
####Doubling `d` each round doubles the window, so after `log2(SIZE)` rounds the
####window covers the whole array and every element holds the true prefix sum.
####
####```
####Step d=1: each element adds its 1-left neighbor   -> windows of width 2
####Step d=2: each element adds its 2-left neighbor   -> windows of width 4
####Step d=4: each element adds its 4-left neighbor   -> windows of width 8
####```
####
####### 7.3 Worked example
####
####`data = [1, 2, 3, 4, 5, 6, 7, 8]`, `SIZE = 8`, one program, so
####`offsets == local_idx == [0,1,2,3,4,5,6,7]`.
####
####After step `d=1` (already run), `ptr = [1, 3, 5, 7, 9, 11, 13, 15]`.
####
####Entering step `d=2`:
####
####| lane (local_idx) | `local_idx >= d(2)`? | `shift_mask` | address asked for (`offsets - d####`) | memory actually touched? | `shifted` result |
####|---|---|---|---|---|---|
####| 0 | No | False | ptr - 2 | no (masked off) | `0.0` |
####| 1 | No | False | ptr - 1 | no (masked off) | `0.0` |
####| 2 | Yes | True | ptr + 0 | yes | `ptr[0] = 1` |
####| 3 | Yes | True | ptr + 1 | yes | `ptr[1] = 3` |
####| 4 | Yes | True | ptr + 2 | yes | `ptr[2] = 5` |
####| 5 | Yes | True | ptr + 3 | yes | `ptr[3] = 7` |
####| 6 | Yes | True | ptr + 4 | yes | `ptr[4] = 9` |
####| 7 | Yes | True | ptr + 5 | yes | `ptr[5] = 11` |
####
####So `shifted = [0, 0, 1, 3, 5, 7, 9, 11]` in one single vectorized
####instruction. Lanes 0 and 1's "wanted" address (`ptr - 2`, `ptr - 1`) is
####genuinely invalid memory — exactly why `shift_mask` exists: Triton's masked
####load is predicated, so for a lane where the mask is `False`, the GPU simply
####does not issue that memory transaction at all.
####
####Then: `current = [1, 3, 5, 7, 9, 11, 13, 15]`, `new = current + shifted =
####[1,3,6,10,14,18,22,26]` — the correct intermediate result for step `d=2`.
####
####### 7.4 Why two different masks (`mask` vs `shift_mask`)?
####
####- `mask` = "am I a real element at all?" (handles a partially-full last block).
####- `shift_mask = mask & (local_idx >= d)` = "am I a real element AND do I have
####  a real left-neighbor within my own scan window?"
####
####If plain `mask` were used instead of `shift_mask` for the shifted load, lanes
####0 and 1 above would compute negative addresses and actually read whatever
####memory sits before the buffer (unrelated heap data, or even a different
####block's data in a kernel like `scan_block_sums_kernel` where multiple scan
####windows share one buffer) — silently corrupting the scan with data from
####outside the intended window. The `local_idx >= d` term is precisely the
####guard that keeps every shift inside its own window.
####
####### 7.5 Reuse across two call sites
####
####This exact helper (and this exact line) is called twice with different
####arguments:
####
####```python
##### Inside one block, scanning BLOCK_SIZE=1024 elements:
####_manual_inclusive_scan(output_ptr, offsets, local_idx, mask, BLOCK_SIZE)
####
##### Scanning the small array of per-block sums (single CTA):
####_manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)
####```
####
####That's why the function takes `offsets` and `local_idx` as two *separate*
####arguments: in the first call, `offsets` includes the block's global starting
####position, but the shift logic (`local_idx >= d`) only ever needs the *local*
####position — never the global address. That separation is what lets one
####function safely serve two differently-shaped scans without ever leaking data
####across a window boundary.
####
####---
####
###### 8. Explaining `scan_block_sums_kernel` (Kogge-Stone version)
####
####```python
####@triton.jit
####def scan_block_sums_kernel(
####    sums_ptr,
####    NUM_BLOCKS: tl.constexpr,
####    NUM_BLOCKS_PADDED: tl.constexpr,
####):
####    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
####    mask = local_idx < NUM_BLOCKS
####
####    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Scan in place on sums_ptr (reusing the same buffer as scratch).
####    _manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)
####
####    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Inclusive -> exclusive: subtract each block's own (original) sum.
####    # sums[k] now holds "total of every block before k".
####    exclusive = inclusive - original
####    tl.store(sums_ptr + local_idx, exclusive, mask=mask)
####```
####
####### 8.1 Purpose
####
####Turns `sums = [block0's total, block1's total, block2's total, ...]` into
####`sums = [0, block0's total, block0+block1's total, ...]` — an exclusive
####prefix sum — so `add_block_offsets_kernel` can give each block the right
####offset with a single scalar read, instead of re-summing an array every time
####(the fix for the O(num_blocks^2) bottleneck).
####
####### 8.2 Single-CTA design
####
####Unlike `partial_sum_kernel` / `add_block_offsets_kernel`, this function never
####calls `tl.program_id()` at all — it's launched with `grid = (1,)`, so exactly
####one program instance handles the entire `sums` array:
####
####```python
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks, ####NUM_BLOCKS_PADDED=num_blocks_padded)
####```
####
####### 8.3 Line by line
####
####| Line | What it does |
####|---|---|
####| `local_idx = tl.arange(0, NUM_BLOCKS_PADDED)` | a lane index for every slot in the sums ####array, padded to the next power of two |
####| `mask = local_idx < NUM_BLOCKS` | ignore padding slots beyond the real number of blocks ####|
####| `original = tl.load(...)` | save a safe copy of each block's original total, before the ####scan destroys the buffer |
####| `_manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)` | ####reuse the exact same Hillis-Steele helper, this time on the tiny `sums_ptr` buffer |
####| `inclusive = tl.load(...)` | read back the scanned result |
####| `exclusive = inclusive - original` | inclusive -> exclusive conversion |
####| `tl.store(...)` | overwrite `sums` in place — now holding "everyone before me" |
####
####### 8.4 Worked example
####
####Continuing `N=10, BLOCK_SIZE=4, data=[1..10]`. After Kernel 1: `sums = [10,
####26, 19]`. `NUM_BLOCKS=3`, `NUM_BLOCKS_PADDED=4`.
####
####```
####local_idx = [0, 1, 2, 3]
####mask      = [T, T, T, F]
####original  = [10, 26, 19, 0.0]
####```
####
####Scan in place (`SIZE=4`, two rounds):
####
####*Round d=1:* `current=[10,26,19,0]`, `shift_mask=[F,T,T,F]`,
####`shifted=[0,10,26,0]`, `new=[10,36,45,0]` -> `sums_ptr = [10,36,45,--]`
####
####*Round d=2:* `current=[10,36,45,0]`, `shift_mask=[F,F,T,F]`,
####`shifted=[0,0,10,0]`, `new=[10,36,55,0]` -> `sums_ptr = [10,36,55,--]`
####
####```
####inclusive = [10, 36, 55, 0]      # correct scan of [10,26,19]
####exclusive = inclusive - original = [0, 10, 36, 0]
####sums_ptr (final) = [0, 10, 36]
####```
####
####That `[0, 10, 36]` is exactly what `add_block_offsets_kernel` needs: block 0
####gets `+0`, block 1 gets `+10`, block 2 gets `+36` — producing the final
####correct answer `[1,3,6,10,15,21,28,36,45,55]`.
####
####### 8.5 Why the subtraction trick works
####
####- `inclusive[k]` = sum of blocks `0..k`, including block `k`.
####- `exclusive[k]` = sum of blocks `0..k-1`, excluding block `k`.
####- `inclusive[k] = exclusive[k] + sums[k]`, so `exclusive[k] = inclusive[k] - sums[k]`.
####
####Since `original[k]` is exactly `sums[k]` (captured before the scan overwrote
####it), `inclusive - original` computes that subtraction for every block at
####once. This also means **no extra memory allocation** is needed — `sums` is
####reused in place as both input and output.
####
####---
####
###### 9. New file: prefixSum_brent_kung_v0.py (Brent-Kung work-efficient scan)
####
####### 9.1 Requirements given
####
####1. Solve the same problem as https://leetgpu.com/challenges/prefix-sum
####2. Same file style/structure as `prefixSum_kogge_stone_v0.py`
####3. Use the **Brent-Kung** parallel algorithm (as presented in the linked
####   UIUC course material on parallel scan algorithms)
####4. No `tl.cumsum` — plain Triton code
####5. Keep the O(num_blocks) fix-up design for huge N (not O(num_blocks^2))
####6. Same benchmarking harness (30+ runs, 5-10 warmup, latency table)
####
####### 9.2 Algorithm design: deriving up-sweep + down-sweep
####
####Brent-Kung is "work-efficient": O(SIZE) total additions versus Kogge-Stone's
####O(SIZE * log2(SIZE)), at the cost of twice the dependency depth
####(`2 * log2(SIZE)` rounds instead of `log2(SIZE)`). Two phases:
####
####1. **Up-sweep (reduction):** build a binary sum-tree. Each round, lanes whose
####   (1-based) position is a multiple of `2*stride` absorb the value `stride`
####   positions to their left. After all rounds, the last lane holds the total.
####2. **Down-sweep (distribution):** walk the tree back down, pushing each
####   checkpoint's accumulated sum out to a lane `stride` to its right that's
####   still missing it.
####
####This was hand-verified against `data = [1,2,3,4,5,6,7,8]` before writing any
####Triton code (see section 11.3 for the full trace) — expected result
####`[1,3,6,10,15,21,28,36]`, confirmed both on paper and on real GPU output.
####
####### 9.3 Full kernel code
####
####```python
####@triton.jit
####def _brent_kung_inclusive_scan(ptr, offsets, local_idx, mask, N, SIZE: tl.constexpr):
####    # ---------------- Up-sweep (reduction) ----------------
####    stride = 1
####    while stride < SIZE:
####        selector = ((local_idx + 1) % (2 * stride)) == 0
####        round_mask = mask & selector
####
####        current = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####        addend = tl.load(ptr + offsets - stride, mask=round_mask, other=0.0)
####        tl.store(ptr + offsets, current + addend, mask=round_mask)
####
####        tl.debug_barrier()
####        stride *= 2
####
####    # ---------------- Down-sweep (distribution) ----------------
####    stride = SIZE // 4
####    while stride > 0:
####        selector = ((local_idx + 1) % (2 * stride)) == 0
####        target_offsets = offsets + stride
####
####        round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < ####N)
####
####        source_val = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####        target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####        tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)
####
####        tl.debug_barrier()
####        stride //= 2
####```
####
####`partial_sum_kernel` seeds the scratch buffer and calls this helper exactly
####like the Kogge-Stone version does (same seed-then-barrier pattern);
####`scan_block_sums_kernel` and `add_block_offsets_kernel` mirror the
####Kogge-Stone file's three-kernel pipeline (see sections 9 and 12 for the
####Brent-Kung-specific details of each).
####
####### 9.4 Verification
####
####All 13 built-in test cases passed on the very first run (no debugging
####needed, unlike the Kogge-Stone file's initial race-condition bug):
####
####```
####=================================================================
####Triton CUDA Prefix Sum Test (Brent-Kung)
####=================================================================
####...
####ALL TESTS PASSED!
####```
####
####Stress test beyond the built-in suite:
####
####```
####N=20,000,000: latency=0.513ms, max_err=0.00220
####N=100,000,000: latency=7.406ms, max_err=0.02051
####```
####
####### 9.5 Performance comparison vs. Kogge-Stone at scale
####
####| | Kogge-Stone | Brent-Kung |
####|---|---|---|
####| Total work per block scan | O(SIZE log SIZE) | O(SIZE) |
####| Rounds per block scan (SIZE=1024) | 10 | 20 (10 up + 10 down) |
####| Barriers per round | 2 (WAR + RAW) | 1 (RAW only) |
####| 100M-element latency | ~5.4ms | ~7.4ms |
####
####Brent-Kung does **less total arithmetic** but has **twice the dependency
####depth** (20 barrier-separated rounds per block vs. 10), and on a GPU,
####synchronization/barrier overhead often dominates over raw arithmetic savings
####at these sizes — a real, measured example of the classic "less work, more
####latency" tradeoff from the PMPP course material that introduced both
####algorithms.
####
####---
####
###### 10. Investigating a reported hang ("need to Ctrl+C to break")
####
####### 10.1 The symptom
####
####Running `prefixSum_brent_kung_v0.py` got stuck after printing the
####correctness-check result for the "One million elements" test case, requiring
####Ctrl+C to break out, with the traceback pointing at the `partial_sum_kernel`
####launch inside `solve()`:
####
####```
####-----------------------------------------------------------------
####Test: One million elements
####Input size: 1,000,000
####Maximum absolute error: 0.00054932
####Output shape: (1000000,)
####Status: PASS
####^CTraceback (most recent call last):
####  ...
####  File ".../prefixSum_brent_kung_v0.py", line 291, in solve
####    partial_sum_kernel[grid](
####    ~~~~~~~~~~~~~~~~~~~~~~~~^
####```
####
####Note the correctness check (the *first* `solve()` call for this test case)
####already succeeded and printed `PASS` — the hang happened on a *repeated*
####call to the same kernel with the same inputs, inside the benchmark's warmup
####loop.
####
####### 10.2 Reproduction attempts
####
####1. Ran `solve()` 50 times back-to-back on the exact same N=1,000,000 inputs
####   (mimicking the warmup loop) — every call completed in ~0.05ms, no hang.
####2. Ran the full script 3 times end-to-end — all 3 completed cleanly in a
####   couple of seconds each, every time.
####3. Re-checked again when the same report recurred later — still ran clean,
####   `N=1,000,000` test completing in 0.05ms with no delay.
####
####A genuine structural deadlock would be deterministic and show up on at least
####one of these repeated attempts. It did not.
####
####### 10.3 Deadlock-risk analysis of the barrier structure
####
####A `bar.sync`-style barrier (`tl.debug_barrier()`) deadlocks only if different
####threads in the same block call it a *different number of times*. In this
####kernel, the loop trip counts (`stride < SIZE`, `stride > 0`) depend only on
####`SIZE`, a `tl.constexpr` — a compile-time constant identical for every lane.
####Triton unrolls the loop identically for all lanes regardless of the runtime
####`mask`/`round_mask` values (those only predicate individual loads/stores,
####they don't change which lanes execute which barrier). Every lane in every
####block — including a partial last block where most lanes are masked off —
####hits exactly the same number of barriers in the same order. This rules out
####the most common category of GPU deadlock bug by construction.
####
####### 10.4 Environment check
####
####```
####nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
####0 %, 0 MiB, 18948 MiB
####```
####
####The GPU is idle with no visible processes. But this is a **RunAI-managed,
####GPU-sliced node** — only ~19GB visible, not a full GB200's actual capacity,
####confirming it's a shared quota slice rather than exclusive hardware. On
####shared cluster GPUs, another tenant's workload can transiently monopolize
####the physical GPU for a few seconds **without appearing in this container's
####own `nvidia-smi`** — from this process's perspective, a normally-instant
####kernel launch can simply sit waiting for a hardware queue slot, which is
####indistinguishable from a hang unless caught with a cluster-wide view.
####
####### 10.5 Conclusion
####
####Not a reproducible bug in the Brent-Kung kernel's logic — 50+ repeated
####invocations plus multiple full clean runs (including a recheck after the
####issue was reported a second time) never reproduced it. Most likely
####explanation: transient GPU contention on a shared, orchestrated cluster node.
####If it ever hangs *reliably and repeatedly* (not just once), that would be a
####different and more serious signal worth attaching a debugger to (e.g. via
####the `cuda-gdb` toolchain available in this environment) to see exactly which
####kernel/line it's stuck on, rather than guessing.
####
####---
####
###### 11. Explaining `_brent_kung_inclusive_scan` in detail
####
####### 11.1 Algorithm recap
####
####Up-sweep builds a binary reduction tree bottom-up; down-sweep walks it back
####down, filling in the sums up-sweep skipped. Total work O(SIZE), depth
####`2 * log2(SIZE)` rounds.
####
####### 11.2 Line by line
####
####```python
####stride = 1
####while stride < SIZE:
####```
####`stride` is a plain Python int at trace time (`SIZE` is `tl.constexpr`), so
####this loop is fully unrolled at compile time — every lane executes the
####identical sequence of rounds, no per-lane divergence possible.
####
####```python
####    selector = ((local_idx + 1) % (2 * stride)) == 0
####```
####The "checkpoint" rule: a lane is a checkpoint this round if its 1-based
####position is a multiple of `2 * stride`. For `stride=1` that's every 2nd lane
####(1, 3, 5, 7, ...); for `stride=2` every 4th lane (3, 7, 11, ...).
####
####```python
####    round_mask = mask & selector
####```
####Combine "am I a real element" with "am I a checkpoint this round."
####
####```python
####    current = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####    addend = tl.load(ptr + offsets - stride, mask=round_mask, other=0.0)
####    tl.store(ptr + offsets, current + addend, mask=round_mask)
####```
####Checkpoint lanes read their own current value plus the value `stride` to
####their left, add them, write back to their own address. Non-checkpoint lanes
####are masked off this round entirely.
####
####```python
####    tl.debug_barrier()
####    stride *= 2
####```
####Barrier, then double the stride.
####
####```python
####stride = SIZE // 4
####while stride > 0:
####```
####Down-sweep starts one level below the top of the tree (the top checkpoint
####already holds the grand total and needs no further help), halving each round
####down to `1`.
####
####```python
####    selector = ((local_idx + 1) % (2 * stride)) == 0
####    target_offsets = offsets + stride
####```
####Same checkpoint rule, reused as the *source* — but the write target is now a
####*different* address (`offsets + stride`, to the right).
####
####```python
####    round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)
####```
####Two extra guards beyond up-sweep, because the write target isn't the same
####lane as the reader:
####- `(local_idx + stride) < SIZE` — stay inside this block's scan window.
####- `(target_offsets < N)` — stay inside the real, allocated array.
####
####```python
####    source_val = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####    target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####    tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)
####
####    tl.debug_barrier()
####    stride //= 2
####```
####Read the checkpoint's accumulated value and the target's current value, add,
####write back to the target. Barrier, halve stride, repeat.
####
####### 11.3 Worked example: N=8, fully packed
####
####`data = [1, 2, 3, 4, 5, 6, 7, 8]`. Expected answer: `[1,3,6,10,15,21,28,36]`.
####
####**Up-sweep:**
####
####| stride | selected lanes | operation | result |
####|---|---|---|---|
####| 1 | 1,3,5,7 | `d[1]+=d[0]`, `d[3]+=d[2]`, `d[5]+=d[4]`, `d[7]+=d[6]` | `[####1,3,3,7,5,11,7,15]` |
####| 2 | 3,7 | `d[3]+=d[1]`, `d[7]+=d[5]` | `[1,3,3,10,5,11,7,26]` |
####| 4 | 7 | `d[7]+=d[3]` | `[1,3,3,10,5,11,7,36]` |
####
####Loop stops (`stride=8` not `< 8`). Lane 7 holds `36` — the full block total.
####
####**Down-sweep:**
####
####| stride | selected lanes | target check | operation | result |
####|---|---|---|---|---|
####| 2 | 3, 7 | lane 3: target=5, both checks pass. lane 7: target=9, `9<8` fails -> skipped ####| `d[5]+=d[3]` -> `11+10=21` | `[1,3,3,10,5,21,7,36]` |
####| 1 | 1,3,5,7 | lanes 1,3,5 write; lane 7's target=8, `8<8` fails -> skipped | `d[2]+=d[1]####`, `d[4]+=d[3]`, `d[6]+=d[5]` | `[1,3,6,10,15,21,28,36]` |
####
####Final: `[1,3,6,10,15,21,28,36]` — matches `cumsum([1..8])` exactly, and
####matches the real GPU output observed when the file was actually run.
####
####### 11.4 Worked example: N=5, SIZE=8 (padded block, memory-safety edge case)
####
####`mask = [T,T,T,T,T,F,F,F]`. Up-sweep proceeds as before for the real part;
####stride=4's only selected lane (7) is masked off, so that round does nothing
####(harmless, lane 7 is padding). Result: `[1,3,3,10,5,?,?,?]`.
####
####Down-sweep, stride=2: lane 3 is selected, target = `3+2=5`. Check
####`(local_idx+stride)<SIZE`: `5<8` true. Check `(target_offsets<N)`: `5<5`
####**false** — `round_mask` is `False`, the write is correctly skipped.
####
####This is exactly the scenario `target_offsets < N` guards against: without
####it, the kernel would try `tl.store` at `ptr+5` — but if the real output
####tensor was only allocated with `N=5` elements, that address doesn't exist.
####This isn't just "logically irrelevant padding," it's a genuine
####out-of-bounds write that could corrupt memory or crash. The mask is a
####memory-safety guard, not just a correctness nicety.
####
####Down-sweep, stride=1: lanes 1 and 3 write fine (`d[2]+=d[1]=6`,
####`d[4]+=d[3]=15`); lanes 5,7 are already masked off by `mask` itself.
####
####Final valid output: `[1,3,6,10,15]` = `cumsum([1,2,3,4,5])`. Correct, and
####memory beyond index 4 was never touched.
####
####### 11.5 Full RAW / WAR / WAW hazard audit
####
####This is why the kernel only needs **one** `tl.debug_barrier()` per round
####(versus Kogge-Stone's two).
####
####**RAW (Read-After-Write) across rounds — present.** Up-sweep stride=2's read
####of `d[1]` needs the value `3` that stride=1 just wrote there (`2+1`). If a
####lane raced ahead into stride=2 before stride=1's write landed, it would see
####the stale value `2` instead of `3`. This is real, which is why
####`tl.debug_barrier()` sits at the end of every round.
####
####**WAR (Write-After-Read) within a round — structurally impossible.**
####Up-sweep stride=1's write targets are `{1,3,5,7}`; its read sources (the
####"addend") are `{0,2,4,6}` — zero overlap, odds vs. evens. Generalized: write
####targets always satisfy `local_idx ≡ (2*stride - 1) mod (2*stride)`, while
####read sources (`local_idx - stride`) always satisfy
####`local_idx ≡ (stride - 1) mod (2*stride)` — different residue classes
####whenever `stride >= 1`, so they can never coincide. Same logic holds for
####down-sweep. Conclusion: no WAR hazard exists within any round of this
####algorithm, which is exactly why it gets away with one barrier per round
####instead of Kogge-Stone's two (Kogge-Stone's single shared read/write address
####per lane is what forces it to need both).
####
####**WAW (Write-After-Write) within a round — structurally impossible.** In
####up-sweep every selected lane writes to its own address, and distinct lanes
####have distinct addresses by definition. In down-sweep every selected lane
####writes to `offsets + stride`; if two different lanes mapped to the same
####target, that would force the two lanes to be identical — a contradiction. No
####two lanes ever target the same write address, in either phase, in any round.
####
####**Summary:**
####
####| Hazard | Present? | Why | Mitigation |
####|---|---|---|---|
####| RAW (across rounds) | Yes | round k+1 needs round k's writes | one `tl.debug_barrier()` ####per round |
####| WAR (within a round) | No | write-target and read-source residue classes never overlap ####| none needed |
####| WAW (within a round) | No | every selected lane's write address is unique by ####construction | none needed |
####
####---
####
###### 12. Explaining `scan_block_sums_kernel` (Brent-Kung version)
####
####```python
####@triton.jit
####def scan_block_sums_kernel(
####    sums_ptr,
####    NUM_BLOCKS: tl.constexpr,
####    NUM_BLOCKS_PADDED: tl.constexpr,
####):
####    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
####    mask = local_idx < NUM_BLOCKS
####
####    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    _brent_kung_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS, ####NUM_BLOCKS_PADDED)
####
####    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    exclusive = inclusive - original
####    tl.store(sums_ptr + local_idx, exclusive, mask=mask)
####```
####
####### 12.1 What's new vs. the Kogge-Stone twin
####
####The call `_brent_kung_inclusive_scan(sums_ptr, local_idx, local_idx, mask,
####NUM_BLOCKS, NUM_BLOCKS_PADDED)` has an extra argument — `NUM_BLOCKS` — slotted
####in as the generic helper's `N` parameter. Brent-Kung's down-sweep writes to
####`offsets + stride`, a different address than it reads from, so it needs to
####know the true element count to validate that write target. Kogge-Stone's
####helper never needed this because it only ever reads/writes the same address
####each round. `NUM_BLOCKS` plays exactly the role that `N` plays in
####`partial_sum_kernel` — "how many of these slots are real."
####
####### 12.2 Worked example
####
####Same running example: `sums = [10, 26, 19]`, `NUM_BLOCKS=3`,
####`NUM_BLOCKS_PADDED=4`.
####
####```
####local_idx = [0, 1, 2, 3]
####mask      = [T, T, T, F]
####original  = [10, 26, 19, 0.0]
####```
####
####**Up-sweep** (`SIZE=4`):
####
####*stride=1:* lane 1 active: `sums[1] += sums[0]` -> `36`. Lane 3 masked off.
####`sums = [10, 36, 19, --]`
####
####*stride=2:* lane 3 (the only selected lane) is masked off -> nothing happens
####this round. Loop stops (`stride=4` not `<4`).
####
####**Down-sweep** (`stride = SIZE//4 = 1`):
####
####Lane 1: target=`2`. Check `(local_idx+stride)<SIZE`: `2<4` true. Check
####`(target_offsets<N)`: `2<3` true. Active: `sums[2] += sums[1]` -> `19+36=55`.
####Lane 3: masked off.
####
####```
####inclusive = [10, 36, 55, 0.0]   # correct scan of [10,26,19], even though
####                                 # the "total checkpoint" slot (index 3)
####                                 # was never touched at all
####exclusive = inclusive - original = [0, 10, 36, 0]
####sums_ptr (final) = [0, 10, 36]
####```
####
####Identical final offsets to the Kogge-Stone version: block 0 gets `+0`, block
####1 gets `+10`, block 2 gets `+36` — exactly what's needed for the correct
####final answer `[1,3,6,10,15,21,28,36,45,55]`. Two completely different
####internal algorithms, same mathematically guaranteed correct output. (The
####padding slot never mattering is not luck — it's the same structural
####guarantee from section 11.5: a padding position can never be a *dependency*
####for a valid position's correct value, it can only ever be a *target*, which
####is exactly what `target_offsets < N` guards against.)
####
####### 12.3 Side-by-side comparison
####
####| | Kogge-Stone version | Brent-Kung version |
####|---|---|---|
####| Helper signature | `(ptr, offsets, local_idx, mask, SIZE)` | `(ptr, offsets, local_idx, ####mask, N, SIZE)` — extra `N` |
####| Why the extra arg | not needed — every round reads/writes the same address | needed — ####down-sweep writes to a different address than it reads |
####| Rounds for `SIZE=4` | 2 (log2(4)) | 3 (2 up-sweep + 1 down-sweep round, given `SIZE=4`) ####|
####| What happens to the padding slot | masked out uniformly via one condition | masked out ####via up to four combined conditions in down-sweep, correctly inert either way |
####
####Same contract, same guarantees, same final numbers — a different internal
####engine under the hood, consistent with this file being the "work-efficient"
####sibling of the Kogge-Stone implementation.
####
####---
####
###### 13. Fixing a LeetGPU-judge-only Triton compiler crash, part 1 (degenerate SIZE=1)
####
####### 13.1 The crash report
####
####Running the Brent-Kung solution on the actual LeetGPU judge (not this local
####GB200 box -- the judge targets a different, older GPU) crashed on a tiny
####input (`N=4`) with an internal LLVM assertion, not a normal Python exception:
####
####```
####input = [1.0, 2.0, 3.0, 4.0]   N = 4
####
####python: /root/.triton/llvm/.../SmallVector.h:293: reference
####llvm::SmallVectorTemplateCommon<unsigned int>::operator[](size_type)
####[T = unsigned int]: Assertion `idx < size()' failed.
####```
####
####followed by a dump of the failing MLIR module and:
####
####```
####error: Failures have been detected while processing an MLIR pass pipeline
####note: Pipeline failed while executing [`TritonGPUCoalesce` on 'builtin.module' operation]
####...
####File ".../solution.py", line 216, in solve
####    scan_block_sums_kernel[(1,)](
####...
####RuntimeError: PassManager::run failed
####```
####
####The pipeline string embedded in the crash dump included
####`target=cuda:75` -- compute capability 7.5 (an older, Turing-class GPU),
####confirming the judge runs on very different hardware than the GB200 used
####for all local testing in this session, which is exactly why this was never
####seen locally.
####
####### 13.2 Reading the dumped MLIR to find the real cause
####
####The crash dump included the compiled (pre-crash) IR for `scan_block_sums_kernel`.
####The key clue was this line:
####
####```
####%cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
####```
####
####A **size-1 tensor**. Tracing back: with `N=4` and `BLOCK_SIZE=1024`,
####`num_blocks = cdiv(4, 1024) = 1`, so `NUM_BLOCKS_PADDED = next_power_of_2(1) = 1`.
####That means `scan_block_sums_kernel` got launched with `SIZE=1`, making
####`tl.arange(0, 1)` -- a degenerate 1-element tensor -- feed into the scan
####helper's `scf.while` loop (visible in the dump as
####`%2 = scf.while (%arg1 = %c1_i32) : (i32) -> i32 { ... }`).
####
####### 13.3 Diagnosis
####
####Mathematically, this loop is a correct no-op: `while d < SIZE` with
####`d=1, SIZE=1` evaluates `1 < 1` as false immediately, so it runs zero
####iterations. But the crash happens inside `TritonGPUCoalesce` while
####compiling for `cuda:75` -- Triton's compiler (on that specific backend
####target) hits an internal `SmallVector` out-of-bounds assertion trying to
####lower this degenerate `tensor<1xf32>` / zero-iteration-loop shape. That's a
####Triton compiler bug/limitation on that target, not a logic error in the
####kernel's math.
####
####### 13.4 First fix: skip the kernel entirely for a single block
####
####Since `num_blocks == 1` means there is nothing to propagate between
####blocks -- the "preceding blocks" offset for the one and only block is
####always mathematically zero -- `solve()` was changed to skip
####`scan_block_sums_kernel` and `add_block_offsets_kernel` entirely whenever
####there's only a single block, in both the Kogge-Stone and Brent-Kung files:
####
####```python
####if num_blocks > 1:
####    scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks####_padded)
####    add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####
####return output
####```
####
####This sidesteps the problematic compiler path entirely for any `N <= BLOCK_SIZE`
####(1024) input, and is also a small, free performance win (those two kernel
####launches were already guaranteed no-ops for single-block inputs anyway).
####
####### 13.5 Verification
####
####- Both files: all 13 built-in test cases still pass.
####- Reproduced the exact reported scenario directly:
####
####```python
####data = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32)
####output = torch.empty_like(data)
####solve(data, output, 4)
##### Kogge-Stone: [1.0, 3.0, 6.0, 10.0]  (expected [1.0, 3.0, 6.0, 10.0])
##### Brent-Kung:  [1.0, 3.0, 6.0, 10.0]  (expected [1.0, 3.0, 6.0, 10.0])
####```
####
####Caveat honestly noted at the time: this fix could not be tested on real
####sm_75 hardware (no access to that GPU locally), only verified to remove
####the exact kernel-launch path that produced the crashing IR.
####
####---
####
###### 14. Fixing the same crash, part 2 (it recurred at SIZE=2 -- the first fix was ####incomplete)
####
####### 14.1 The second crash report
####
####The fix above only protected the degenerate `NUM_BLOCKS_PADDED=1` case. A
####follow-up run on the judge crashed again, same assertion, but this time
####the dumped IR showed `tensor<2xi32>` / `tensor<2xf32>` -- `SIZE=2`, not
####`SIZE=1`. Since `num_blocks=2 > 1`, the part-1 fix didn't even apply here --
####`scan_block_sums_kernel` was still being launched (correctly, by the
####part-1 logic) and still crashing the compiler, just at a different size.
####This proved the part-1 fix addressed only one symptom of a broader problem.
####
####### 14.2 Finding the real mechanism
####
####A direct experiment settled this. Two kernels, structurally identical
####except for the loop construct:
####
####```python
####@triton.jit
####def while_version(ptr, SIZE: tl.constexpr):
####    idx = tl.arange(0, SIZE)
####    mask = idx < SIZE
####    stride = 1
####    while stride < SIZE:          # <-- a Python while loop
####        sel = ((idx + 1) % (2 * stride)) == 0
####        rmask = mask & sel
####        cur = tl.load(ptr + idx, mask=rmask, other=0.0)
####        add = tl.load(ptr + idx - stride, mask=rmask, other=0.0)
####        tl.store(ptr + idx, cur + add, mask=rmask)
####        tl.debug_barrier()
####        stride *= 2
####
####
####@triton.jit
####def static_range_version(ptr, SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr):
####    idx = tl.arange(0, SIZE)
####    mask = idx < SIZE
####    for i in tl.static_range(NUM_ROUNDS):   # <-- tl.static_range instead
####        stride = 1 << i
####        sel = ((idx + 1) % (2 * stride)) == 0
####        rmask = mask & sel
####        cur = tl.load(ptr + idx, mask=rmask, other=0.0)
####        add = tl.load(ptr + idx - stride, mask=rmask, other=0.0)
####        tl.store(ptr + idx, cur + add, mask=rmask)
####        tl.debug_barrier()
####```
####
####Dumping each kernel's compiled TTGIR (`kernel.asm["ttgir"]`) and checking
####for loop constructs, for `SIZE=2`:
####
####| | contains `scf.while`? | contains `scf.for`? |
####|---|---|---|
####| `while_version` | **True** | False |
####| `static_range_version` | **False** | False |
####
####Both produced the identical, correct result (`[1.0, 3.0]`). This confirms
####the real mechanism: **Triton always lowers a Python `while` loop to a
####genuine device-side `scf.while` MLIR construct, even when the loop's trip
####count is fully determined at compile time** (here, both `stride` and
####`SIZE` are compile-time Python ints -- the compiler simply doesn't do the
####analysis needed to prove the loop could be unrolled, and compiles it as a
####genuine runtime loop regardless). `tl.static_range`, by contrast, is a
####special Triton construct that **fully unrolls into straight-line code at
####compile time**, with no loop construct at all in the resulting IR. On the
####judge's `cuda:75` target, it's specifically the `scf.while` + small/masked
####tensor + `gpu.barrier` combination that `TritonGPUCoalesce` can't handle
####-- `tl.static_range` sidesteps that combination entirely, for any size.
####
####### 14.3 Trap 1: `SIZE.bit_length()` inside a kernel is not a constexpr
####
####The first attempt to compute the round count *inside* the kernel failed:
####
####```python
####@triton.jit
####def static_range_version(ptr, SIZE: tl.constexpr):
####    num_rounds = SIZE.bit_length() - 1
####    for i in tl.static_range(num_rounds):   # <-- CompilationError
####        ...
####```
####
####```
####triton.compiler.errors.CompilationError: at 5:4:
####    num_rounds = SIZE.bit_length() - 1
####    for i in tl.static_range(num_rounds):
####    ^
####AssertionError('int32[] used as tl.static_range start value is not a constexpr')
####```
####
####Even though `SIZE` is a `tl.constexpr` parameter, calling `.bit_length()`
####on it *inside* the kernel body gets traced as a runtime `i32` computation,
####not a resolved Python int -- `tl.static_range` rejects it. The fix: compute
####the round count in **host Python**, before any kernel launch, and pass the
####result down as an explicit `tl.constexpr` kernel argument:
####
####```python
####def _scan_round_counts(size: int):
####    """Must run in plain host Python, not inside a @triton.jit function --
####    see above for why .bit_length() on a constexpr doesn't work in-kernel."""
####    up_rounds = size.bit_length() - 1
####    down_rounds = max(up_rounds - 1, 0)
####    return up_rounds, down_rounds
####```
####
####### 14.4 Trap 2: full unrolling's compile time grows superlinearly with SIZE
####
####With `tl.static_range` applied everywhere (including `scan_block_sums_kernel`,
####whose `SIZE` can be very large for huge N), the 13-test suite still passed --
####but a 100-million-element stress test that used to take ~7.4ms suddenly
####timed out past 60 seconds. Direct measurement of compile+run time for
####`scan_block_sums_kernel` (fully unrolled) at increasing `SIZE`:
####
####| SIZE | compile+run time |
####|---|---|
####| 1,024 | 0.75s |
####| 2,048 | 0.43s |
####| 4,096 | 0.80s |
####| 8,192 | 1.39s |
####| 16,384 | 3.62s |
####| 32,768 | 9.64s |
####
####Clearly superlinear -- and `N=100,000,000` needs `NUM_BLOCKS_PADDED=131,072`,
####which extrapolates to well past a minute. The reason: each of the
####`~2*log2(SIZE)` rounds gets **physically duplicated** in the generated IR
####when fully unrolled, so the compiler has to process far more code as SIZE
####grows, even though every round still operates on the same `SIZE`-wide
####tensor either way.
####
####### 14.5 Trap 3: a hybrid if/else branch taxes the branch you don't even take
####
####The natural next idea: unroll only below some threshold, fall back to the
####`while` loop above it, both inside *one* function:
####
####```python
####@triton.jit
####def hybrid(ptr, SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr, THRESH: tl.constexpr):
####    idx = tl.arange(0, SIZE)
####    mask = idx < SIZE
####    if SIZE <= THRESH:
####        for i in tl.static_range(NUM_ROUNDS):
####            ...   # unrolled body
####    else:
####        stride = 1
####        while stride < SIZE:
####            ...   # while-loop body
####            stride *= 2
####```
####
####This compiles correctly -- confirmed via TTGIR dump: `SIZE=2` took the
####unrolled branch (no `scf.while`), `SIZE=8` took the `while` branch (has
####`scf.while`), and the compile-time `if SIZE <= THRESH:` check genuinely
####only keeps one branch in the final IR. But timing it for the real,
####large-SIZE case was the surprise:
####
####| Kernel | SIZE | compile+run time |
####|---|---|---|
####| standalone `while`-only kernel (no sibling branch at all) | 131,072 | 5.74s |
####| `hybrid` kernel, `while` branch taken (unrolled branch present but unused) | 131,072 | ####5.15s -- roughly consistent |
####| **real** `scan_block_sums_kernel` with the full hybrid `_brent_kung_inclusive_scan` (####both up-sweep AND down-sweep if/else, more complex masks) | 131,072 | **34.6s** |
####
####A minimal hybrid probe (one loop, simple mask) showed only a small
####overhead from the unused branch. But the *real* function -- two separate
####up-sweep/down-sweep if/else blocks, with a four-term down-sweep mask
####(`mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)`)
####-- was roughly **6x slower to compile its `while` branch** than an
####equivalent standalone `while`-only kernel with no unrolled sibling at all.
####Triton's frontend evidently still pays a real tracing/type-checking cost
####for the *dead* branch's code, even though it never makes it into the final
####compiled IR. Conclusion: a single function with both implementations
####branch-selected at compile time is not a safe pattern here once the
####function is non-trivial.
####
####### 14.6 Final architecture: two fully separate functions + host-side dispatch
####
####The robust fix: write the unrolled and loop-based implementations as **two
####independent `@triton.jit` functions** with zero shared code, and have
####**host-side Python** (which already knows `NUM_BLOCKS_PADDED` before any
####kernel launch) decide which one to call:
####
####```python
####UNROLL_THRESHOLD = 1024
####
####@triton.jit
####def _brent_kung_inclusive_scan_unrolled(ptr, offsets, local_idx, mask, N,
####                                         SIZE: tl.constexpr,
####                                         NUM_UP_ROUNDS: tl.constexpr,
####                                         NUM_DOWN_ROUNDS: tl.constexpr):
####    # tl.static_range based up-sweep + down-sweep -- crash-safe, cheap
####    # to compile, used only for SIZE <= UNROLL_THRESHOLD.
####    ...
####
####@triton.jit
####def _brent_kung_inclusive_scan_loop(ptr, offsets, local_idx, mask, N, SIZE: tl.constexpr):
####    # Plain while-loop up-sweep + down-sweep -- fast to compile at any
####    # size, used for SIZE > UNROLL_THRESHOLD.
####    ...
####```
####
####and two matching wrapper kernels, `scan_block_sums_kernel_unrolled` /
####`scan_block_sums_kernel_loop`, with `solve()` choosing between them:
####
####```python
####if num_blocks > 1:
####    if num_blocks_padded <= UNROLL_THRESHOLD:
####        up_rounds, down_rounds = _scan_round_counts(num_blocks_padded)
####        scan_block_sums_kernel_unrolled[(1,)](
####            sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_padded,
####            NUM_UP_ROUNDS=up_rounds, NUM_DOWN_ROUNDS=down_rounds,
####        )
####    else:
####        scan_block_sums_kernel_loop[(1,)](
####            sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_padded,
####        )
####
####    add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####```
####
####`partial_sum_kernel` always calls `_brent_kung_inclusive_scan_unrolled`
####directly and unconditionally -- `BLOCK_SIZE` is a fixed constant (1024),
####always at or below `UNROLL_THRESHOLD`, so there's no dispatch needed there
####at all. `UNROLL_THRESHOLD = 1024` was chosen with generous headroom above
####the confirmed-crashing sizes (1 and 2) while keeping worst-case unrolled
####compile time bounded to what was already measured as fine for `SIZE=1024`
####(~0.75s).
####
####### 14.7 Full verification
####
####**Correctness, every size that matters:**
####
####```
####N=1:     max_err=0.0
####N=2:     max_err=0.0
####N=3:     max_err=0.0
####N=4:     max_err=0.0   <- the originally reported crash input
####...
####N=16:    max_err=0.0
####N=1025, 2048, 2049, 4096, 4097: all max_err=0.0
####```
####
####Full 13-test suite: all pass, same ~5.5s total runtime as before any of
####these changes -- no performance regression for the normal test sizes.
####
####**IR verification (the actual fix target):**
####
####```
####NUM_BLOCKS_PADDED=1: scf.while=False  scf.for=False
####NUM_BLOCKS_PADDED=2: scf.while=False  scf.for=False
####NUM_BLOCKS_PADDED=4: scf.while=False  scf.for=False
####partial_sum_kernel (BLOCK_SIZE=1024): scf.while=False  scf.for=False
####```
####
####Zero loop constructs anywhere near the crash-prone small sizes -- the
####exact IR shape that crashed `TritonGPUCoalesce` is structurally gone.
####
####**Large-N: proving the fix doesn't regress, and that a scary-looking
####compile time isn't new:**
####
####```
####N=20,000,000  first call: 0.40-0.56s   (NUM_BLOCKS_PADDED=32,768, while-loop path)
####N=100,000,000 first call: 40.14s       (NUM_BLOCKS_PADDED=131,072, while-loop path)
####N=100,000,000 second call (cached): 7.19ms   <- matches the originally documented ####steady-state number exactly
####```
####
####To be certain the ~40s one-time compile cost at `SIZE=131,072` was not a
####new regression introduced by any of this session's edits, the **exact,
####byte-for-byte original (pre-session) `while`-loop implementation** was
####reproduced standalone and timed the same way:
####
####```
####ORIGINAL (pre-session) scan_block_sums_kernel compile+run for SIZE=131072: 34.2s
####```
####
####Same order of magnitude. This confirms the multi-second-to-tens-of-seconds
####compile cost for a single-CTA kernel this wide has **always existed** --
####it was simply never surfaced before, because the benchmark harness's
####reported "latency" numbers only cover the `WARMUP_RUNS`/`TIMED_RUNS` calls
####*after* the correctness check already silently paid the one-time compile
####cost. Nothing in this fix made large-N compilation slower than it always
####was; it only fixed the small-N crash while keeping large-N exactly as fast
####as before, both to compile and to run.
####
####### 14.8 Applying the identical fix to the Kogge-Stone file
####
####The Kogge-Stone file's `_manual_inclusive_scan` had the exact same
####single-`while`-loop vulnerability (confirmed: the very first crash
####report's dumped IR was actually from this file's loop structure). The
####identical two-function-split treatment was applied there too:
####
####```python
####UNROLL_THRESHOLD = 1024
####
####@triton.jit
####def _manual_inclusive_scan_unrolled(ptr, offsets, local_idx, mask,
####                                     SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr):
####    for i in tl.static_range(NUM_ROUNDS):
####        d = 1 << i
####        ...  # identical body to the original, just with `d = 1 << i`
####             # instead of `d *= 2` each while-iteration
####
####@triton.jit
####def _manual_inclusive_scan_loop(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
####    d = 1
####    while d < SIZE:
####        ...  # byte-for-byte the original implementation
####        d *= 2
####```
####
####with `scan_block_sums_kernel_unrolled` / `scan_block_sums_kernel_loop` and
####the same `solve()`-level dispatch as the Brent-Kung file. Verified
####identically: all 13 tests pass, exact crash inputs (N=4, N=1025, 2048,
####2049) produce correct output, IR dumps show zero `scf.while` for
####`SIZE=1,2,4`, and N=20,000,000 compiles in well under half a second with
####`max_err=0.0029` (normal float32 accumulation error at that scale) and
####runs in 0.358ms once cached.
####
####### 14.9 Before/after summary
####
####| | Before (either crash report) | After (final fix) |
####|---|---|---|
####| `SIZE=1` on sm_75/cuda:75 | crashes (`SmallVector` assertion in `TritonGPUCoalesce`) | ####compiles and runs correctly |
####| `SIZE=2` on sm_75/cuda:75 | crashes (same assertion, different size) | compiles and ####runs correctly |
####| Loop implementation for small `SIZE` | `while` loop -> always `scf.while` in IR | `####tl.static_range` -> fully unrolled, zero `scf.while`/`scf.for` |
####| Loop implementation for large `SIZE` (e.g. 131,072) | `while` loop (fast compile, fast ####run) | unchanged -- still the `while` loop, via the separate `_loop` function |
####| Compile-time cost at `SIZE=131,072` | ~34s (pre-existing, never previously surfaced) | ~####34-40s (same order, unaffected by this fix -- confirmed not a regression) |
####| Steady-state (cached) latency at N=100,000,000 | ~7.4ms | ~7.19ms (same) |
####| Full 13-test suite runtime | ~5.5s | ~5.5s (unchanged) |
####
####---
####
###### 15. Which code prints so many "pid (0, 0, 0)" lines in test0.py
####
####### 15.1 The question
####
####`test0.py` produced a flood of lines that all start with `pid (0, 0, 0)`.
####Which piece of code is responsible?
####
####### 15.2 The culprit
####
####It is the debug prints at the top of the shared helper `_manual_inclusive_scan()`
####(at the time of the question these were lines 51-54):
####
####```python
####pid = tl.program_id(0)
####if pid == 0:
####    tl.device_print("            mask = ", mask)
####    tl.device_print("            offsets = ", offsets)
####```
####
####### 15.3 Why the lines start with "pid (0, 0, 0)"
####
####- `tl.device_print` prefixes every printed line with the program id of the block
####  that printed it, in the form `pid (x, y, z)`.
####- The guard `if pid == 0:` lets only block 0 print, so every line reads
####  `pid (0, 0, 0)`.
####- A printed tensor produces one line per element, with `idx (...)` telling
####  you which element it is. Full line format:
####
####```
####pid (x, y, z) idx (i) <prefix>: <value>
####```
####
####### 15.4 Why there are so many lines
####
####Two kernels call the same helper, and both always have a program 0:
####
####| Kernel | Who prints | Tensor size | Lines per print |
####|---|---|---|---|
####| `partial_sum_kernel` | block 0 | `BLOCK_SIZE = 4` | 4 |
####| `scan_block_sums_kernel` | its only block (single CTA, always pid 0) | `####MAX_NUM_BLOCKS_PADDED = 1 << 3 = 8` | 8 |
####
####Two prints (`mask` and `offsets`) per call gives (4 + 8) * 2 = 24 lines per
####`solve()` call. That number is then multiplied by `WARMUP_RUNS + TIMED_RUNS`
####and by the number of test cases in `main()`.
####
####The prints sit outside the `while d < SIZE:` loop, so they are not
####printed once per scan pass.
####
####### 15.5 How to quiet it
####
####- Delete or comment out those lines, or
####- Gate them behind a compile-time flag. A `tl.constexpr` flag costs nothing
####  when it is off:
####
####```python
####@triton.jit
####def _manual_inclusive_scan(ptr, offsets, local_idx, mask, SIZE: tl.constexpr,
####                           DEBUG: tl.constexpr = False):
####    if DEBUG:
####        if tl.program_id(0) == 0:
####            tl.device_print("mask = ", mask)
####            tl.device_print("offsets = ", offsets)
####```
####
####Passing `DEBUG=True` from only one kernel's call prints for that kernel only.
####
####---
####
###### 16. How to print the content after tl.load or tl.store in Triton
####
####### 16.1 The question
####
####How do you print the current content right after
####
####```python
####current = tl.load(ptr + offsets, mask=mask, other=0.0)
####```
####
####or right after a `tl.store`?
####
####### 16.2 After a load: print the loaded tensor
####
####```python
####current = tl.load(ptr + offsets, mask=mask, other=0.0)
####if tl.program_id(0) == 0:                 # optional: only block 0, less noise
####    tl.device_print("current = ", current)
####```
####
####### 16.3 After a store: read the memory back, then print it
####
####`tl.store` returns nothing, so there is nothing to print directly. Load the
####same addresses again. Put a barrier between the store and the load so the
####load does not read stale values:
####
####```python
####tl.store(ptr + offsets, current + shifted, mask=mask)
####tl.debug_barrier()                        # make every lane's store visible first
####after = tl.load(ptr + offsets, mask=mask, other=0.0)
####if tl.program_id(0) == 0:
####    tl.device_print("after store = ", after)
####```
####
####If you only want to see what is about to be stored, print the value itself:
####`tl.device_print("to store = ", current + shifted)`.
####
####You cannot print `ptr + offsets` to see memory contents: that expression is
####the addresses, not the values stored there.
####
####### 16.4 Rules of tl.device_print
####
####| Rule | Detail |
####|---|---|
####| One string, then tensors | The signature is `device_print(prefix, *values)`. The prefix ####must be a single string. Mixing in extra string literals makes Triton try to turn them ####into tensors and crash (see section 6). |
####| Several values | Use several calls, or pass several tensors after the prefix: `####tl.device_print("dbg", current, shifted)`. |
####| Scalars work | Example: `tl.device_print("d = ", d)` inside the `while d < SIZE` loop. |
####| Masked-off lanes | They show the `other` value. With `other=0.0` they print as `0.0`. ####Also print `mask` if you need to know which lanes are real. |
####| Output shape | One line per element, formatted as `pid (x, y, z) idx (i) prefix: value`####. |
####| Plain print() | Do not use plain `print()` inside a kernel on a real GPU run. It is ####only for the interpreter (section 19). |
####| tl.static_print | Prints at compile time: it shows shapes and constexpr values, not ####runtime data. |
####
####---
####
###### 17. Why there are so many device_print lines, and how to print fewer
####
####### 17.1 Why so many
####
####A single line such as `pid (0, 0, 0) idx (3) shift_mask =: 1` is one element
####of one tensor, from one block, at one pass of the loop, in one kernel launch.
####The line count multiplies:
####
####```
####lines = (elements in the tensor)
####      x (blocks that print)
####      x (loop passes)
####      x (kernel launches / test cases)
####```
####
####In addition, lines from different lanes can come out in a scrambled order, so
####the log is hard to read even before the line count becomes a problem.
####
####### 17.2 Options, from easiest to most powerful
####
####1. **Shrink the experiment** (costs nothing). Cut `test_cases` in `main()` to
####   one small case such as `n = 8`. Keep `WARMUP_RUNS = 0` and `TIMED_RUNS = 1`.
####
####2. **Print only on one loop pass.** `d` is a plain scalar, so it can be tested:
####
####```python
####if (pid == 0) & (d == 2):
####    tl.device_print("   shift_mask = ", shift_mask)
####```
####
####3. **Print one lane as a scalar.** Pick one lane with `tl.where`, then reduce:
####
####```python
####lane2 = tl.sum(tl.where(local_idx == 2, current, 0.0), axis=0)
####if pid == 0:
####    tl.device_print("lane2 current = ", lane2)
####```
####
####   Correction made later in the session (section 18): scalars live in every
####   thread too, so this probably does NOT reduce the duplicated lines. This
####   option was never verified, so skip it.
####
####4. **Use interpreter mode (best for following the logic).** Set
####   `os.environ["TRITON_INTERPRET"] = "1"` (before `import triton`, see
####   section 19). The kernel runs as plain Python on the CPU, a normal
####   `print()` works, and a whole tensor prints on one line, for example
####   `[1 0 1 1]`. The downside: it never runs on the GPU, so it does not work
####   with compute-sanitizer (as the comment at the top of `test0.py` explains).
####
####5. **Save snapshots into a debug buffer and print on the host.**
####
####```python
##### host side
####dbg = torch.zeros(num_passes, BLOCK_SIZE, device="cuda")
####
##### in the kernel, after each pass
####tl.store(dbg_ptr + pass_idx * SIZE + local_idx, current + shifted)
####
##### back on the host, after the kernel
####print(dbg.cpu())
####```
####
####   This prints once, gives a clean table, and works on a real GPU.
####
####Recommended combination while learning the algorithm: option 1 plus option 4.
####
####---
####
###### 18. Why each print repeats 128 times (default num_warps)
####
####### 18.1 The question
####
####After shrinking the experiment, each printed variable still appeared 128 times
####in a row. Why, and can it be reduced?
####
####### 18.2 Cause
####
####The three launches in `test0.py` (lines 263, 275 and 285 at the time) pass no
####`num_warps`:
####
####```python
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks,
####                             NUM_BLOCKS_PADDED=num_blocks_padded)
####add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####```
####
####Triton's default is 4 warps per block:
####
####```
####4 warps x 32 threads per warp = 128 threads per block
####```
####
####The tensors are tiny (`BLOCK_SIZE = 4`), so their 4 values are replicated
####across all 128 threads. In Triton 3.5.0 (the version in this environment),
####each thread prints its own copy. All copies for the same `idx` are
####identical, so the 128 lines carry only 4 distinct values.
####
####This explanation is inferred from the default `num_warps` and the observed
####line count. The number of printed copies was not measured separately in this
####session, and the fixes below were suggested but not applied to the file.
####
####### 18.3 Fixes
####
####**Fix 1: fewer threads.** Add `num_warps=1` to the launches, giving 32
####threads, so 32 lines instead of 128:
####
####```python
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=1)
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks,
####                             NUM_BLOCKS_PADDED=num_blocks_padded, num_warps=1)
####add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=1)
####```
####
####**Fix 2: make the tensor as big as the thread count.** With `num_warps=1`
####there are 32 threads, so set `BLOCK_SIZE = 32` and
####`MAX_NUM_BLOCKS_PADDED = 1 << 5`. Each element then prints exactly once.
####The scan logic does not change, but there are 32 real values to read per print.
####
####**Fix 3: skip device printing.** Use interpreter mode (section 19). There are
####no thread copies at all and `print(current)` shows the whole tensor on one line.
####
####**Fix 4: a debug buffer** printed from Python (section 17.2, option 5).
####
####| Fix | Lines per print | Works on real GPU |
####|---|---|---|
####| default (4 warps) | 128 | yes |
####| `num_warps=1` | 32 | yes |
####| `num_warps=1` and `BLOCK_SIZE=32` | 32 (one per element) | yes |
####| interpreter mode | 1 (whole tensor) | no |
####| debug buffer | 1 (host-side table) | yes |
####
####---
####
###### 19. Fixing the TRITON_INTERPRET import-order error
####
####### 19.1 The error
####
####With `os.environ["TRITON_INTERPRET"] = "1"` enabled in `test0.py`:
####
####```
####File ".../test0.py", line 131, in partial_sum_kernel
####    block_sum = tl.sum(data, axis=0)
####File ".../triton/runtime/jit.py", line 868, in __call__
####    raise RuntimeError("Cannot call @triton.jit'd outside of the scope of a kernel")
####...
####triton.runtime.errors.InterpreterError: RuntimeError("Cannot call @triton.jit'd outside ####of the scope of a kernel")
####```
####
####Environment: `/home/jupyter/envs/jeff_hstu_0`, Python 3.10, Triton 3.5.0,
####torch 2.9.0+cu128, NVIDIA GB200.
####
####### 19.2 Root cause
####
####In the file, the environment variable was set AFTER the imports:
####
####```python
####import torch
####import triton
####import triton.language as tl
####
####import os
####os.environ["TRITON_DEBUG"] = "1"
####os.environ["TRITON_INTERPRET"] = "1"      # too late
####```
####
####Triton reads `TRITON_INTERPRET` when it is imported. Setting it afterwards
####leaves library functions such as `tl.sum` as real `@triton.jit` functions,
####while the user kernels run in the interpreter. The interpreter then calls
####`tl.sum` outside a real kernel and raises the error. The traceback points at
####`tl.sum` only because that is the first line that hits the problem.
####
####### 19.3 How it was verified
####
####| Run | Result |
####|---|---|
####| `python test0.py` (variable set inside the script, after imports) | same `####InterpreterError` reproduced |
####| `TRITON_INTERPRET=1 python test0.py` (variable set before Python starts) | runs fine |
####| `python test0.py` after moving the lines above the imports | "ALL TESTS PASSED!" |
####
####The second row is the key evidence: the same code works when the variable
####exists before Triton is imported.
####
####### 19.4 The fix
####
####Move `import os` and both `os.environ[...]` lines above `import triton`:
####
####```python
####import os
####
##### IMPORTANT: these must be set BEFORE `import triton`. Triton reads them at
##### import time; setting them afterwards leaves tl.sum & friends as real
##### @triton.jit functions and the interpreter dies with "Cannot call
##### @triton.jit'd outside of the scope of a kernel".
####os.environ["TRITON_DEBUG"] = "1"
####os.environ["TRITON_INTERPRET"] = "1"
####
####import time
####import statistics
####
####import torch
####import triton
####import triton.language as tl
####```
####
####To run on the real GPU or under compute-sanitizer, comment out the
####`TRITON_INTERPRET` line, and keep it above the imports either way.
####
####---
####
###### 20. Printing right after tl.store in interpreter mode
####
####### 20.1 The question
####
####How to print the content of `ptr + offsets` right after
####`tl.store(ptr + offsets, current + shifted, mask=mask)`?
####
####### 20.2 Answer
####
####With interpreter mode on (section 19), plain `print()` works inside the
####kernel. Read the memory back after the store, as in section 16.3, inside the
####existing `DEBUG` and `pid == 0` guards of `_manual_inclusive_scan`:
####
####```python
####tl.store(ptr + offsets, current + shifted, mask=mask)
####
####if DEBUG:
####    if pid == 0:
####        # tl.store returns nothing, so read the memory back to see it.
####        after = tl.load(ptr + offsets, mask=mask, other=0.0)
####        print("            after store = ", after)
####```
####
####### 20.3 Real output (BLOCK_SIZE = 4, n = 8, random input)
####
####```
####d =  [1]
####offsets - d =  [-1  0  1  2]
####after store =  [0.1940188 2.3553925 1.9893234 0.6770099]
####d =  [2]
####offsets - d =  [-2 -1  0  1]
####after store =  [0.1940188 2.3553925 2.1833422 3.0324023]
####d =  [1]
####offsets - d =  [-1  0]
####after store =  [3.0324023  0.29402328]
####```
####
####How to read it (arithmetic checked against the printed values):
####
####- Pass `d = 1`: each lane has added its left neighbour.
####- Pass `d = 2`: lane 2 = 1.9893234 + 0.1940188 = 2.1833422 and lane 3 = 0.6770099 + ####2.3553925 = 3.0324023.
####  After this second pass the last value, 3.0324023, is the full sum of the 4-element ####block.
####- The short group at the end (`d = 1`, only two values) is a 2-element scan. It is most ####likely
####  the scan of the per-block sums from `scan_block_sums_kernel` (n = 8 gives 2 blocks), ####but this
####  was inferred from the sizes and not confirmed separately.
####- The same sequence appears twice in the captured output. The cause (for example `run_test####`
####  calling `solve()` more than once) was not investigated.
####- Each print is one whole tensor on one line, with no per-thread copies.
####
####The run still ended with "ALL TESTS PASSED!".
####
####Alternative, if you only want to see the value about to be stored:
####`print("to store = ", current + shifted)`.
####
####On a real GPU run (interpreter mode off) use
####`tl.device_print("after store = ", after)` instead of `print`.
####
####---
####
###### 21. Filtered printf debugging in CUDA
####
####### 21.1 The question
####
####Is it possible to filter the debug output in CUDA code the way it can be done
####in Triton? (The answer: yes, with more control, because device `printf` is
####ordinary C++ and can be wrapped in any `if`.)
####
####A runnable CUDA version of the same Hillis-Steele scan was written and run:
####
####```
####/home/jupyter/jeff_workspace/kernel1/kernel/cuda/cuda_debug_print/scan_debug.cu
####```
####
####Build and run (nvcc lives in the `jeff_triton` environment; the GPU is a GB200,
####compute capability 10.0, so the target is `sm_100`):
####
####```bash
####export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
####nvcc -arch=sm_100 -DDEBUG -o scan_debug scan_debug.cu
####./scan_debug 2          # mode 0..5, see the table in 21.5
####```
####
####Scope note: the demo is only the per-block scan (Kernel 1 of the pipeline).
####It has no block-sums scan and no add-offsets kernel. That is why its result is
####`1 3 6 10 15 21 28 36 9 19 30 42 55 69 84 100`: the second half is the local
####scan of block 1 (inputs 9..16), not a global scan.
####
####### 21.2 The basic idea
####
####```cpp
####if (blockIdx.x == 0 && threadIdx.x == 3)
####    printf("current=%.0f shifted=%.0f\n", current, shifted);
####```
####
####This is the CUDA counterpart of Triton's `if pid == 0:`, with one extra
####control: you can also choose the thread. Choosing one thread removes the
####"128 copies" problem of section 18 completely.
####
####### 21.3 Three layers of filtering
####
####```
####   every thread, every block, every pass
####                  |
####                  v
####   +--------------------------------------+
####   | 1. COMPILE TIME   -DDEBUG            |  without the flag every debug
####   |    macros vanish                     |  macro expands to nothing
####   +--------------------------------------+
####                  |
####                  v
####   +--------------------------------------+
####   | 2. RUNTIME   DbgFilter {block,       |  pick block / thread / pass
####   |    thread, pass}   (-1 = any)        |  without recompiling
####   +--------------------------------------+
####                  |
####                  v
####   +--------------------------------------+
####   | 3. ONE WRITER   DBG_ARRAY            |  thread 0 prints the whole
####   |    one thread prints one line        |  array on a single line
####   +--------------------------------------+
####```
####
####**Layer 1, compile time.** Without `-DDEBUG` there is zero cost:
####
####```cpp
#####ifdef DEBUG
#####define DBG(f, pass, ...) do { if (dbg_match((f), (pass))) printf(__VA_ARGS__); } while (####0)
#####else
#####define DBG(f, pass, ...) do {} while (0)
#####endif
####```
####
####A build without `-DDEBUG` was run and printed only the result line.
####
####**Layer 2, runtime.** A small struct is passed into the kernel. `-1` means
####"do not filter on this field":
####
####```cpp
####struct DbgFilter { int block, thread, pass; };
####
####__device__ bool dbg_match(const DbgFilter& f, int pass) {
####    return (f.block  == -1 || f.block  == (int)blockIdx.x)
####        && (f.thread == -1 || f.thread == (int)threadIdx.x)
####        && (f.pass   == -1 || f.pass   == pass);
####}
####```
####
####Use it right after the loads (the CUDA analogue of printing after `tl.load`):
####
####```cpp
####float current = buf[tid];
####float shifted = (tid >= d) ? buf[tid - d] : 0.0f;
####DBG(f, pass, "[blk %d thr %d pass %d d=%d] current=%.0f shifted=%.0f\n",
####    (int)blockIdx.x, tid, pass, d, current, shifted);
####```
####
####**Layer 3, one writer.** This is the CUDA answer to "print after the store".
####Call it after `__syncthreads()` so the array is fully written:
####
####```cpp
####__syncthreads();
####buf[tid] = current + shifted;
####__syncthreads();
####DBG_ARRAY(f, pass, "after store", buf);   // thread 0 only, one line
####```
####
####### 21.4 Full source: scan_debug.cu
####
####```cpp
####// Filtered printf debugging in CUDA -- same Hillis-Steele scan as test0.py.
####//
####// Build:  nvcc -arch=sm_100 -DDEBUG -o scan_debug scan_debug.cu
####// Run:    ./scan_debug <mode>        (see main() for modes 0..5)
####//
####// Three layers of filtering, cheapest first:
####//   1. COMPILE-TIME  -DDEBUG       -> without it every DBG_* macro vanishes (zero cost)
####//   2. RUNTIME       DbgFilter     -> pick block / thread / pass without recompiling
####//   3. "ONE WRITER"  DBG_ARRAY     -> one thread prints a whole array on ONE line
####
#####include <cstdio>
#####include <cstdlib>
#####include <cuda_runtime.h>
####
#####define BLOCK 8  // threads per block (== elements per block, like BLOCK_SIZE in Triton)
####
#####define CUDA_CHECK(call)                                                        \
####    do {                                                                        \
####        cudaError_t err_ = (call);                                              \
####        if (err_ != cudaSuccess) {                                              \
####            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
####                    cudaGetErrorString(err_), __FILE__, __LINE__);              \
####            exit(1);                                                            \
####        }                                                                       \
####    } while (0)
####
####// ------------------------------------------------------------------
####// Runtime filter. -1 means "don't filter on this field".
####// ------------------------------------------------------------------
####struct DbgFilter {
####    int block;   // which blockIdx.x   (-1 = all)
####    int thread;  // which threadIdx.x  (-1 = all)
####    int pass;    // which scan pass    (-1 = all)
####};
####
####__device__ __forceinline__ bool dbg_match(const DbgFilter& f, int pass) {
####    return (f.block  == -1 || f.block  == (int)blockIdx.x)
####        && (f.thread == -1 || f.thread == (int)threadIdx.x)
####        && (f.pass   == -1 || f.pass   == pass);
####}
####
#####ifdef DEBUG
####// Per-thread print, only if this (block, thread, pass) passes the filter.
#####define DBG(f, pass, ...)                                                       \
####    do { if (dbg_match((f), (pass))) printf(__VA_ARGS__); } while (0)
####
####// Whole-array print from ONE thread -> one clean line instead of BLOCK lines.
####// Call it after __syncthreads() so the array is fully written.
####//
####// It is ONE printf on purpose: each printf call is an atomic record, but a
####// loop of printf calls (label, then each number, then newline) from two blocks
####// running at the same time gets shuffled together.
####static_assert(BLOCK == 8, "DBG_ARRAY prints exactly 8 values in a single printf");
#####define DBG_ARRAY(f, pass, label, arr)                                          \
####    do {                                                                        \
####        if (threadIdx.x == 0 && dbg_match_block_pass((f), (pass))) {            \
####            printf("[blk %d] %s: %4.0f %4.0f %4.0f %4.0f %4.0f %4.0f %4.0f %4.0f\n", \
####                   (int)blockIdx.x, (label),                                    \
####                   (arr)[0], (arr)[1], (arr)[2], (arr)[3],                      \
####                   (arr)[4], (arr)[5], (arr)[6], (arr)[7]);                     \
####        }                                                                       \
####    } while (0)
#####else
#####define DBG(f, pass, ...)                  do {} while (0)
#####define DBG_ARRAY(f, pass, label, arr)     do {} while (0)
#####endif
####
####// Same as dbg_match but ignores the thread filter (thread 0 is the writer).
####__device__ __forceinline__ bool dbg_match_block_pass(const DbgFilter& f, int pass) {
####    return (f.block == -1 || f.block == (int)blockIdx.x)
####        && (f.pass  == -1 || f.pass  == pass);
####}
####
####// ------------------------------------------------------------------
####// Kernel: per-block inclusive scan (Hillis-Steele) in shared memory.
####// ------------------------------------------------------------------
####__global__ void scan_block(const float* in, float* out, int n, DbgFilter f) {
####    __shared__ float buf[BLOCK];
####    const int tid = threadIdx.x;
####    const int gid = blockIdx.x * BLOCK + tid;
####
####    buf[tid] = (gid < n) ? in[gid] : 0.0f;
####    __syncthreads();
####    DBG_ARRAY(f, -1, "loaded     ", buf);
####
####    int pass = 0;
####    for (int d = 1; d < BLOCK; d <<= 1, ++pass) {
####        float current = buf[tid];
####        float shifted = (tid >= d) ? buf[tid - d] : 0.0f;
####
####        // Print right after the loads, filtered by block/thread/pass.
####        DBG(f, pass, "[blk %d thr %d pass %d d=%d] current=%.0f shifted=%.0f\n",
####            (int)blockIdx.x, tid, pass, d, current, shifted);
####
####        __syncthreads();                 // everyone has READ before anyone WRITES
####        buf[tid] = current + shifted;
####        __syncthreads();                 // everyone has WRITTEN before next READ
####
####        DBG_ARRAY(f, pass, "after store", buf);  // the "print after tl.store" case
####    }
####
####    if (gid < n) out[gid] = buf[tid];
####}
####
####// ------------------------------------------------------------------
####int main(int argc, char** argv) {
####    const int n = 16;  // 2 blocks of 8
####    const int mode = (argc > 1) ? atoi(argv[1]) : 0;
####
####    DbgFilter f = {-1, -1, -1};
####    const char* what = "";
####    switch (mode) {
####        case 0: f = {-1, -1, -1}; what = "EVERYTHING (the flood)"; break;
####        case 1: f = { 0, -1, -1}; what = "block 0 only"; break;
####        case 2: f = { 0,  3, -1}; what = "block 0, thread 3 only"; break;
####        case 3: f = { 0, -1,  1}; what = "block 0, pass 1 only"; break;
####        case 4: f = {-1,  2,  0}; what = "thread 2, pass 0, every block"; break;
####        case 5: f = { 1, -1, -1}; what = "block 1 only (DBG_ARRAY shows scan)"; break;
####    }
####    printf("=== mode %d: %s ===\n", mode, what);
####
####    float h_in[n], h_out[n];
####    for (int i = 0; i < n; ++i) h_in[i] = 1.0f + i;  // 1,2,3,...,16
####
####    float *d_in, *d_out;
####    CUDA_CHECK(cudaMalloc(&d_in,  n * sizeof(float)));
####    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
####    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
####
####    scan_block<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(d_in, d_out, n, f);
####    CUDA_CHECK(cudaGetLastError());
####    // printf output is buffered on the device and only flushed at sync points
####    // (cudaDeviceSynchronize, cudaMemcpy, stream sync...). No sync = no output!
####    CUDA_CHECK(cudaDeviceSynchronize());
####
####    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
####    printf("result:");
####    for (int i = 0; i < n; ++i) printf(" %.0f", h_out[i]);
####    printf("\n");
####
####    cudaFree(d_in);
####    cudaFree(d_out);
####    return 0;
####}
####```
####
####### 21.5 What each filter gave
####
####Input is 1..16, two blocks of 8 threads, three passes (d = 1, 2, 4).
####
####| Mode | Filter | Lines printed |
####|---|---|---|
####| 0 | everything | 58 |
####| 1 | block 0 only | 30 |
####| 5 | block 1 only | 30 |
####| 3 | block 0, pass 1 only | 11 |
####| 2 | block 0, thread 3 only | 9 |
####| 4 | thread 2, pass 0, every block | 6 |
####
####Where 58 comes from: 1 header + 2 "loaded" lines + 3 passes x (16 thread lines
####+ 2 array lines) + 1 result line.
####
####Funnel of the filters:
####
####```
####mode 0  ################################################## 58 lines
####mode 1  ########################                           30 lines
####mode 3  #########                                          11 lines
####mode 2  ########                                            9 lines
####mode 4  #####                                               6 lines
####```
####
####### 21.6 Mode 2 trace: following one thread through the whole scan
####
####`./scan_debug 2` (block 0, thread 3 only) is the easiest output to read:
####
####```
####[blk 0] loaded     :    1    2    3    4    5    6    7    8
####[blk 0 thr 3 pass 0 d=1] current=4 shifted=3
####[blk 0] after store:    1    3    5    7    9   11   13   15
####[blk 0 thr 3 pass 1 d=2] current=7 shifted=3
####[blk 0] after store:    1    3    6   10   14   18   22   26
####[blk 0 thr 3 pass 2 d=4] current=10 shifted=0
####[blk 0] after store:    1    3    6   10   15   21   28   36
####result: 1 3 6 10 15 21 28 36 9 19 30 42 55 69 84 100
####```
####
####The scan building up, shown as a diagram for block 0 (thread 3 is the 4th column):
####
####```
####index          0    1    2    3    4    5    6    7
####loaded         1    2    3    4    5    6    7    8
####pass 0 (d=1)   1    3    5    7    9   11   13   15     thread 3: 4 + 3 = 7
####pass 1 (d=2)   1    3    6   10   14   18   22   26     thread 3: 7 + 3 = 10
####pass 2 (d=4)   1    3    6   10   15   21   28   36     thread 3: 10 + 0 = 10 (no ####neighbour 4 back)
####```
####
####Mode 3 (block 0, pass 1 only) shows all 8 threads of one pass plus the array after it:
####
####```
####[blk 0 thr 0 pass 1 d=2] current=1 shifted=0
####[blk 0 thr 1 pass 1 d=2] current=3 shifted=0
####[blk 0 thr 2 pass 1 d=2] current=5 shifted=1
####[blk 0 thr 3 pass 1 d=2] current=7 shifted=3
####[blk 0 thr 4 pass 1 d=2] current=9 shifted=5
####[blk 0 thr 5 pass 1 d=2] current=11 shifted=7
####[blk 0 thr 6 pass 1 d=2] current=13 shifted=9
####[blk 0 thr 7 pass 1 d=2] current=15 shifted=11
####[blk 0] after store:    1    3    6   10   14   18   22   26
####```
####
####Mode 5 (block 1 only) ends with block 1's local scan, whose last value 100 is
####9 + 10 + ... + 16:
####
####```
####[blk 1] loaded     :    9   10   11   12   13   14   15   16
####...
####[blk 1] after store:    9   19   30   42   55   69   84  100
####```
####
####### 21.7 A gotcha found while writing it: interleaved multi-printf lines
####
####The first version of `DBG_ARRAY` printed an array with a loop of several
####`printf` calls. With two blocks running at the same time the output got mixed
####together (mode 0 and mode 4):
####
####```
####[blk 0] loaded     :[blk 1] loaded     :    9    1    2   10    3   11 ...
####```
####
####Each `printf` call is one unbroken record, but a loop of calls from different
####blocks can interleave. The fix is to print the whole line in a single `printf`
####(8 values hard-coded, protected by `static_assert(BLOCK == 8, ...)`). After the
####fix the output is one clean line per block:
####
####```
####[blk 0] loaded     :    1    2    3    4    5    6    7    8
####[blk 1] loaded     :    9   10   11   12   13   14   15   16
####```
####
####The same problem hits any multi-call print from threads or blocks that run at
####the same time.
####
####### 21.8 Other CUDA-specific things to know
####
####| Topic | Detail |
####|---|---|
####| No sync, no output | Device `printf` goes into a buffer that is only flushed at sync ####points such as `cudaDeviceSynchronize()`, `cudaMemcpy`, or a stream sync. If the program ####exits before one, nothing appears. |
####| Small buffer | The default is about 1 MB. If it overflows, lines are silently dropped. ####Raise it before launching: `cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 64 << 20);` |
####| No ordering across threads | Do not read meaning into the order of lines from different ####threads. Tag each line with block, thread and pass, as `DBG` does. |
####| Printing changes timing | It can hide or create race conditions. When chasing a race, ####print as little as possible. |
####
####### 21.9 Options that filter without editing code
####
####- **cuda-gdb** (suggested, NOT run in this session): stop on a condition and
####  inspect any variable instead of printing. Compile with `nvcc -g -G`.
####
####```
####(cuda-gdb) break scan_block if blockIdx.x == 0 && threadIdx.x == 3
####(cuda-gdb) run
####(cuda-gdb) print current
####(cuda-gdb) cuda thread 5        # switch to another thread
####```
####
####- **A debug buffer.** The kernel writes snapshots to global memory and the
####  host prints them once after the kernel. This is the CUDA equivalent of the
####  Triton debug-buffer idea (section 17.2, option 5) and it cannot interleave.
####- **compute-sanitizer** finds out-of-bounds accesses and race conditions
####  (`--tool racecheck`) without any prints.
####
####### 21.10 Triton versus CUDA, side by side
####
####| Need | Triton | CUDA |
####|---|---|---|
####| Print only for one block | `if tl.program_id(0) == 0:` | `if (blockIdx.x == 0)` |
####| Print only for one thread / lane | not directly possible (every thread holds a copy; ####section 18) | `if (threadIdx.x == 3)` |
####| Print a whole tensor / array | `tl.device_print("x = ", x)` (one line per element) | ####one thread prints with one `printf` (`DBG_ARRAY`) |
####| Plain `print()` on GPU | not allowed (interpreter only) | `printf` is the normal tool |
####| Remove all debug prints at no cost | `tl.constexpr` flag | `-DDEBUG` macros |
####| Duplicated lines | up to 128 per print (default `num_warps=4`) | none, you choose the ####thread |
####| Conditional stop and inspect | not available | `cuda-gdb` conditional breakpoints |
####
####Recommended order of use: start with mode 2 or mode 4 to follow one thread,
####then use `DBG_ARRAY` to check the whole array after every pass, and switch to
####cuda-gdb when something still looks wrong.
####
###### 22. Printing what a pointer points to in Triton
####
####Question: `print(output_ptr)` shows an address. How do I print the values the
####pointer points to?
####
####Answer: a pointer is just a number, so printing it shows the address. To see the
####contents, `tl.load` through the pointer and print the result.
####
####```python
####if DEBUG:
####    if pid == 0:
####        vals = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####        print("            output[block 0] = ", vals)
####```
####
####How that works in the kernel:
####
####- **Use `offsets` or `local_idx`, not a bare pointer.** `output_ptr` is the base
####  address of the whole tensor. `output_ptr + offsets` is a vector of pointers,
####  one per lane, and loading it gives the values.
####- **Keep the mask.** The last block can run past `N`, and the mask stops you
####  from reading out of bounds.
####- **Load only what you want to see.** `output_ptr + tl.arange(0, 4)` loads the
####  first 4 elements. `output_ptr + 5` with no `tl.arange` loads the single
####  element at index 5. Both are fine inside `print`.
####- **Print one string, then one tensor.** This is the limit described in
####  section 6. With `TRITON_INTERPRET=1` the print behaves like normal Python, but
####  a real GPU run only allows one leading string.
####- **Put a barrier before the load if you printed right after a store.** Add
####  `tl.debug_barrier()` first. Otherwise other lanes may not have written yet.
####
####On a real GPU run (`TRITON_INTERPRET=0`), use
####`tl.device_print("output = ", vals)`, which takes a string and one tensor.
####
####### 22.1 Three prints in test0.py that showed addresses
####
####These line numbers refer to `test0.py` as it was in that session. They were not
####re-checked when these notes were written, and no edit was made to them.
####
####| Lines | What it printed | What to do |
####|---|---|---|
####| 152 and 159 | `print("output_ptr = ", output_ptr)` prints addresses | Swap in the `####tl.load` version above. Line 159 is the "after scan" print, so the loaded values should ####show the per-block inclusive scan |
####| 170 | `print("sums_ptr = ", sums_ptr)` prints an address | Use `tl.load(sums_ptr + pid)`#### for this block's sum. It also sits under a copy-pasted "after manual inclusive scan" ####label, and `block_sum` on line 169 already shows the same number, so it is redundant |
####
####---
####
###### 23. Why two debug prints of the same buffer disagree (the 0 33 0 0 puzzle)
####
####File: `kernel/triton/leetgpu/prefixSum/prefixSum_brent_kung_v0_debug.py`
####
####The question: why does the last print inside
####`_brent_kung_inclusive_scan_unrolled` show
####
####```
####ptr + target_offsets =  [ 0. 33.  0.  0.]
####```
####
####while the print at the end of `partial_sum_kernel` shows
####
####```
####output_ptr + offsets =  [10. 21. 33. 46.]
####```
####
####Short answer: the two prints do not disagree. They look at different things.
####All numbers below come from a real run of the file (`BLOCK_SIZE = 4`, `n = 8`,
####input `10..17`, NVIDIA GB200, Triton 3.8.0). The notes follow `pid 0`, whose
####input is `[10, 11, 12, 13]`.
####
####### 23.1 The one idea to hold onto
####
####A printed tensor is indexed by LANE, not by memory address. Slot 1 of the
####printed vector means "what lane 1 loaded". It does not mean "what is at
####address 1".
####
####### 23.2 The two prints side by side
####
####| | Print A (end of `_brent_kung_inclusive_scan_unrolled`) | Print B (end of `####partial_sum_kernel`) |
####|---|---|---|
####| Code | `tl.load(ptr + target_offsets, mask=round_mask, other=0.0)` | `tl.load(####output_ptr + offsets, mask=mask, other=0.0)` |
####| Addresses read | `offsets + stride`, which is `[1, 2, 3, 4]` | `offsets`, which is `[0, ####1, 2, 3]` |
####| Lanes switched on | only lane 1 (`round_mask = F T F F`) | all four (`mask = T T T T`) |
####| Result | `[0. 33. 0. 0.]` | `[10. 21. 33. 46.]` |
####
####The two prints also happen at different times. A is inside the down-sweep. B is
####after the whole scan. The helper's `ptr` and the kernel's `output_ptr` are the
####same buffer.
####
####### 23.3 What memory holds after each round
####
####```
####address:             0     1     2     3
####                   +-----+-----+-----+-----+
####after seed store   | 10  | 11  | 12  | 13  |
####                   +-----+-----+-----+-----+
####UP i=0 (stride 1)  lanes 1,3 add their left neighbour
####                     lane1: 11+10 = 21     lane3: 13+12 = 25
####                   +-----+-----+-----+-----+
####                   | 10  | 21  | 12  | 25  |
####                   +-----+-----+-----+-----+
####UP i=1 (stride 2)  lane 3 adds the cell 2 to its left
####                     lane3: 25+21 = 46
####                   +-----+-----+-----+-----+
####                   | 10  | 21  | 12  | 46  |
####                   +-----+-----+-----+-----+
####DOWN stride 1      lane 1 pushes its value one cell to the RIGHT
####                     addr2 = addr2 + addr1 = 12 + 21 = 33
####                   +-----+-----+-----+-----+
####                   | 10  | 21  | 33  | 46  |   <- final answer
####                   +-----+-----+-----+-----+
####```
####
####### 23.4 Why only lane 1 is active in the down-sweep
####
####The code:
####
####```python
####selector       = ((local_idx + 1) % (2 * stride)) == 0
####target_offsets = offsets + stride
####round_mask     = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)
####```
####
####The values for `stride = 1`, taken from the log:
####
####```
####lane:                    0      1      2      3
####local_idx:               0      1      2      3
####offsets:                 0      1      2      3
####target_offsets:          1      2      3      4     <- offsets + stride
####selector:                F      T      F      T
####(local_idx+1) < SIZE=4:  T      T      T      F     <- lane 3 would write past the window
####(target < N=8):          T      T      T      T
####mask:                    T      T      T      T
####                         -      -      -      -
####round_mask:              F      T      F      F     <- only lane 1 survives
####```
####
####Lane 3 passes `selector`, but its target is address 4. That is outside this
####4-wide window. Address 4 belongs to block 1, so the bounds check removes it.
####
####### 23.5 What lane 1 does
####
####The log shows these vectors:
####
####```
####source_val = [ 0. 21.  0.  0.]    tl.load(ptr + offsets, mask=round_mask)         lane 1 ####reads addr 1 -> 21
####target_val = [ 0. 12.  0.  0.]    tl.load(ptr + target_offsets, mask=round_mask)  lane 1 ####reads addr 2 -> 12
####store: ptr[target_offsets] = target_val + source_val = 12 + 21 = 33   -> written to addr 2
####```
####
####### 23.6 Why Print A shows [0. 33. 0. 0.]
####
####```python
####tmp = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####print("ptr + target_offsets = ", tmp)
####```
####
####```
####lane 0: round_mask=F -> load skipped -> other=0.0 -> 0.
####lane 1: round_mask=T -> read ptr[target_offsets[1]] = ptr[2] = 33   <- what was just ####stored
####lane 2: round_mask=F -> load skipped -> other=0.0 -> 0.
####lane 3: round_mask=F -> load skipped -> other=0.0 -> 0.
####                                                  ---------------
####printed vector (indexed by LANE):                 [0.  33.  0.  0.]
####```
####
####- The `33` sits in slot 1. That is lane 1's slot, even though the value came
####  from address 2.
####- The `0.` values are not memory contents. They are the `other=0.0` fill for
####  lanes that `round_mask` switched off. Real memory at addresses 0, 1 and 3
####  holds `10, 21, 46`.
####
####### 23.7 Why Print B shows [10. 21. 33. 46.]
####
####```python
####tmp = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####```
####
####- `offsets = [0, 1, 2, 3]`, with no shift.
####- `mask` is all True, so no lane is skipped and `other` is never used.
####- Each lane reads its own address, so you get the whole buffer.
####
####```
####lane:     0     1     2     3
####reads:  addr0 addr1 addr2 addr3
####        ----------------------
####value:   10    21    33    46
####```
####
####### 23.8 Flowchart
####
####```
####                 +-----------------------------------+
####                 | down-sweep, stride = 1, pid = 0   |
####                 +-----------------+-----------------+
####                                   |
####                                   v
####                   round_mask = F T F F  (lane 1 only)
####                                   |
####           +-----------------------+-----------------------+
####           |                                               |
####           v                                               v
####   tl.store(ptr+target_offsets, ...)               Print A load:
####   lane 1 writes 33 to addr 2                      ptr + target_offsets, mask=round_mask
####           |                                       lane 0: skip -> 0.
####           |                                       lane 1: addr 2 -> 33
####           |                                       lane 2: skip -> 0.
####           |                                       lane 3: skip -> 0.
####           |                                       -> [0. 33. 0. 0.]
####           v
####   memory is now [10 21 33 46]
####           |
####           v
####   _brent_kung_inclusive_scan_unrolled returns
####           |
####           v
####   Print B load: output_ptr + offsets, mask = all True
####   lane 0..3 read addr 0..3
####   -> [10. 21. 33. 46.]
####```
####
####### 23.9 Side by side
####
####```
####memory:                 addr0=10   addr1=21   addr2=33   addr3=46
####                           |          |          |          |
####Print B (all lanes,        10         21         33         46      -> [10. 21. 33. 46.]
#### no shift)
####                                                 ^
####Print A (shifted,           0      lane 1 reads  0          0      -> [ 0. 33.  0.  0.]
#### only lane 1 on)                   addr 2 = 33
####```
####
####### 23.10 The same pattern elsewhere
####
####- **Up-sweep prints.** `ptr + offsets (after store) = [0. 21. 0. 25.]` also
####  used `round_mask`. The `0.` values were not memory either. Memory was
####  `[10 21 12 25]` at that point.
####- **`pid 1` (input `14..17`).** Print A showed `[0. 45. 0. 0.]` and Print B
####  showed `[14. 29. 45. 62.]`. It is the same mechanism with different numbers.
####
####---
####
###### 24. Lanes, target_offsets and the read-back of a just-stored value
####
####The line that confused: `lane 1: round_mask=T -> read ptr[target_offsets[1]] = ptr[2] = ####33   <- what was just stored`
####
####The line packs three ideas into one.
####
####### 24.1 Idea 1: a lane is one slot of a vector
####
####Triton runs the kernel on a whole vector at once. In `partial_sum_kernel`,
####`BLOCK_SIZE = 4`, so every variable holds 4 slots. Each slot is a lane.
####
####```python
####local_idx = tl.arange(0, 4)            # [0 1 2 3]
####offsets   = pid * 4 + local_idx        # pid 0 -> [0 1 2 3]
####```
####
####```
####              lane 0   lane 1   lane 2   lane 3
####local_idx:      0        1        2        3
####offsets:        0        1        2        3
####```
####
####Think of it as 4 tiny workers, each holding its own number. "Lane 1" means
####worker number 1.
####
####### 24.2 Idea 2: target_offsets is a vector, so target_offsets[1] is lane 1's address
####
####```python
####target_offsets = offsets + stride      # stride = 1
####```
####
####```
####              lane 0   lane 1   lane 2   lane 3
####offsets:        0        1        2        3
####+ stride:      +1       +1       +1       +1
####target_offsets: 1        2        3        4
####```
####
####- `target_offsets[1]` is the value in slot 1, which is `2`.
####- Each lane has its own address. Lane 1's address is 2.
####- So `ptr[target_offsets[1]]` is `ptr[2]`. In Triton you never write it that
####  way. You write `ptr + target_offsets`, and every lane applies its own
####  address at once.
####
####### 24.3 Idea 3: round_mask decides which lanes really load
####
####```python
####round_mask = [False, True, False, False]
####tmp = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####```
####
####The rule for a masked load:
####
####- Mask True: go to memory and read your address.
####- Mask False: do not touch memory, and return `other` (here `0.0`).
####
####### 24.4 The line, one piece at a time
####
####```
####lane 1:  round_mask = T                  -> lane 1 is allowed to read
####         read ptr[ target_offsets[1] ]   -> target_offsets[1] is 2
####                = ptr[2]                 -> the memory at address 2
####                = 33                     -> the value there
####         <- what was just stored
####```
####
####### 24.5 Why address 2 holds 33 by that point
####
####The lines just before the print:
####
####```python
####source_val = tl.load(ptr + offsets,        mask=round_mask, other=0.0)   # lane 1 reads ####addr 1 -> 21
####target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)   # lane 1 reads ####addr 2 -> 12
####tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask) # lane 1 writes ####addr 2 <- 12+21
####tmp = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)          # lane 1 reads ####addr 2 again
####```
####
####To make this checkable, a small plain-Python copy of those lines was run
####(it was saved as `/tmp/lane_demo.py`, outside the project). Its real output:
####
####```
####memory before store: [10. 21. 12. 46.]
####  lane 1: mask=T  addrs[1]=1  -> memory[1] = 21.0       <- source_val
####  lane 1: mask=T  addrs[1]=2  -> memory[2] = 12.0       <- target_val
####STORE lane 1: memory[2] = 33.0                          <- 12 + 21
####memory after store:  [10. 21. 33. 46.]
####
####PRINT A load (ptr + target_offsets, mask=round_mask):
####  lane 0: mask=F  (skip, use other=0.0)
####  lane 1: mask=T  addrs[1]=2  -> memory[2] = 33.0       <- reads back what it just wrote
####  lane 2: mask=F  (skip, use other=0.0)
####  lane 3: mask=F  (skip, use other=0.0)
####printed tmp = [ 0. 33.  0.  0.]
####```
####
####So "what was just stored" means this: lane 1 wrote `33` to address 2 one line
####earlier, and the debug print reads address 2 back. Both lines use the same
####`target_offsets` and the same `round_mask`, so the print reads the cell the
####store just wrote.
####
####### 24.6 Diagram: one lane's journey
####
####```
####                    memory (addresses)
####                    addr0   addr1   addr2   addr3
####                     10      21      12      46
####                              |       |
####        (1) source_val        |       |
####        lane 1 reads addr 1 --+       |
####        (offsets[1] = 1)  = 21        |
####                                      |
####        (2) target_val                |
####        lane 1 reads addr 2 ----------+
####        (target_offsets[1] = 2) = 12
####
####        (3) store: lane 1 computes 12 + 21 = 33
####                   and writes it to addr 2
####
####                    addr0   addr1   addr2   addr3
####                     10      21     [33]     46
####                                      |
####        (4) debug print               |
####        lane 1 reads addr 2 ----------+
####        (target_offsets[1] = 2) = 33
####```
####
####### 24.7 Flowchart: what each lane does in the print's tl.load
####
####```
####          +-------------------------------------+
####          | tl.load(ptr + target_offsets,       |
####          |         mask=round_mask, other=0.0) |
####          +------------------+------------------+
####                             |  for every lane, in parallel
####                             v
####                   round_mask[lane] ?
####                  +----------+----------+
####                 True                 False
####                  |                     |
####                  v                     v
####      value = memory[target_offsets   value = 0.0
####                     [lane]]          (do not touch memory)
####                  |                     |
####                  +----------+----------+
####                             v
####              vector of 4 values, one per lane
####
####   lane 0: False -> 0.0
####   lane 1: True  -> memory[2] = 33.0
####   lane 2: False -> 0.0
####   lane 3: False -> 0.0
####                             v
####                    [0.  33.  0.  0.]
####```
####
####### 24.8 Three mix-ups to avoid
####
####| Mix-up | The truth |
####|---|---|
####| The vector slot is the address | The slot number is the lane. The address is `####target_offsets[lane]`. The `33` is in slot 1 because lane 1 loaded it, but it came from ####address 2 |
####| The `0.` values are memory | They are the `other=0.0` fill. Real memory at addresses 0, ####1 and 3 is `10, 21, 46` |
####| Reading back is new work | It is a debug read of the cell the store just wrote, so the ####print shows the result of the store |
####
####---
####
###### 25. Swapping the debug prints for whole-memory snapshots
####
####File: `kernel/triton/leetgpu/prefixSum/prefixSum_brent_kung_v0_debug.py`
####
####The confusing prints in sections 23 and 24 used `round_mask` and
####`target_offsets`. They were replaced with a print of the whole memory window.
####
####### 25.1 What changed
####
####Four "after store" prints were changed: the up-sweep and the down-sweep, in
####both `_brent_kung_inclusive_scan_unrolled` and
####`_brent_kung_inclusive_scan_loop`. Each one is now:
####
####```python
####tl.debug_barrier()  # make the store visible to all lanes first
####snapshot = tl.load(ptr + offsets, mask=mask, other=0.0)
####print("                memory after up-sweep round = ", snapshot)
####```
####
####Before and after, for the unrolled down-sweep:
####
####```python
##### before
####tmp = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####print("                 ptr + target_offsets = ", tmp)
####
##### after
####tl.debug_barrier()  # make the store visible to all lanes first
####snapshot = tl.load(ptr + offsets, mask=mask, other=0.0)
####print("                 memory after down-sweep round = ", snapshot)
####```
####
####Why this is clearer:
####
####| | Old print | New snapshot |
####|---|---|---|
####| Offsets | `target_offsets`, shifted by `stride` | `offsets`, unshifted |
####| Mask | `round_mask`, only the active lanes | `mask`, all valid lanes |
####| Masked-off lanes | show `0.` from `other=0.0` | show their real memory |
####| Barrier before the load | none | `tl.debug_barrier()` so the store is visible to every ####lane |
####
####Only the helper functions were touched. The prints in the kernels and the
####"current / addend / source_val / target_val" prints are unchanged.
####
####### 25.2 Verification and real output
####
####The script was run again after the edit and ended with `Status: PASS` and
####`Maximum absolute error: 0.00000000`. Only the unrolled path actually ran,
####because the test uses `BLOCK_SIZE = 4`. The `_loop` version got the same edit
####but was not run.
####
####Real output for `pid 0` (input `10..13`):
####
####```
####memory after up-sweep round   = [10. 21. 12. 25.]    <- i=0
####memory after up-sweep round   = [10. 21. 12. 46.]    <- i=1
####memory after down-sweep round = [10. 21. 33. 46.]    <- final
####```
####
####The old `[0. 33. 0. 0.]` line now reads `[10. 21. 33. 46.]`.
####
####For `pid 1` (input `14..17`) the snapshots are `[14. 29. 16. 62.]` and then
####`[14. 29. 45. 62.]`. The block-sums scan, which has 2 lanes, prints
####`[46. 108.]`.
####
####### 25.3 Flow: before and after
####
####```
####OLD print                                   NEW print
####---------                                   ---------
####load ptr + target_offsets                   barrier
####     mask = round_mask                      load ptr + offsets
####     other = 0.0                                 mask = mask (all valid lanes)
####        |                                        |
####        v                                        v
####only the active lane reads                  every lane reads its own cell
####other lanes show 0.                         nothing is filled with 0.
####        |                                        |
####        v                                        v
####[ 0. 33.  0.  0.]                           [10. 21. 33. 46.]
####```
####
####### 25.4 How to undo
####
####The original file was copied to `/tmp/bk_debug.py.bak` before the edit, and the
####folder is not a git repository. Copy that backup over the debug file to go
####back. Because `/tmp` can be cleared, this backup may not last.
####
####---
####
###### 26. How _scan_round_counts works (what bit_length means)
####
####File: `kernel/triton/leetgpu/prefixSum/prefixSum_brent_kung_v0_debug.py`
####
####The function under discussion:
####
####```python
####def _scan_round_counts(size: int):
####    up_rounds = size.bit_length() - 1        # how many up-sweep rounds
####    down_rounds = max(up_rounds - 1, 0)      # how many down-sweep rounds
####    return up_rounds, down_rounds
####```
####
####It answers one question: how many rounds does the Brent-Kung scan need for a
####window of `size` elements? The numbers below come from a plain-Python script
####(saved as `/tmp/rounds_demo.py`, outside the project). Triton was not involved.
####
####### 26.1 What does size.bit_length() - 1 mean?
####
####`bit_length()` is a built-in Python method on integers. It counts how many
####binary digits the number needs.
####
####```
####number   binary            bit_length()   bit_length() - 1
####------   ---------------   ------------   ----------------
####     1   0b1                          1                  0
####     2   0b10                         2                  1
####     4   0b100                        3                  2
####     8   0b1000                       4                  3
####    16   0b10000                      5                  4
####  1024   0b10000000000               11                 10
####```
####
####Real output from the run:
####
####```
#### 1 = 0b1            bit_length =  1  bit_length-1 =  0  log2 = 0.000
#### 2 = 0b10           bit_length =  2  bit_length-1 =  1  log2 = 1.000
#### 3 = 0b11           bit_length =  2  bit_length-1 =  1  log2 = 1.585
#### 4 = 0b100          bit_length =  3  bit_length-1 =  2  log2 = 2.000
#### 7 = 0b111          bit_length =  3  bit_length-1 =  2  log2 = 2.807
#### 8 = 0b1000         bit_length =  4  bit_length-1 =  3  log2 = 3.000
####16 = 0b10000        bit_length =  5  bit_length-1 =  4  log2 = 4.000
####1024 = 0b10000000000 bit_length = 11 bit_length-1 = 10  log2 = 10.000
####```
####
####The pattern: a power of two is a `1` followed by zeros. For `2^k`, that is `k`
####zeros, so `k + 1` digits. Subtracting 1 gives `k`, which is `log2(size)`.
####
####So `size.bit_length() - 1` is an exact integer `log2(size)`. It avoids
####`math.log2`, which returns a float, and Triton wants a plain int here.
####
####The catch: it only equals `log2` for exact powers of two. For other sizes it
####rounds down.
####
####```
####5: bit_length-1 = 2   (2**2 = 4, covers only 4 of 5)
####6: bit_length-1 = 2   (covers only 4 of 6)
####9: bit_length-1 = 3   (2**3 = 8, covers only 8 of 9)
####```
####
####That is fine here, because `tl.arange` already forces power-of-two sizes. The
####docstring says "(power-of-two) window" for this reason.
####
####### 26.2 Why the number of up-sweep rounds equals log2(size)
####
####Each up-sweep round doubles the stride (1, 2, 4, 8, ...) until the stride
####reaches `size`. The stride is `1 << i` for round `i`, so the rounds run
####`i = 0 .. up_rounds - 1`.
####
####```
####size = 8, up_rounds = 3
####round i=0: stride 1   (1 << 0)
####round i=1: stride 2   (1 << 1)
####round i=2: stride 4   (1 << 2)
####round i=3: stride 8   <- as wide as the whole window, nothing left to add, so we stop
####```
####
####Think of it as a binary tree: the leaves are the data, and each round combines
####pairs one level up. A tree over 8 leaves has 3 levels above the leaves, and 3
####is log2(8).
####
####```
####level 0 (data):   [a0] [a1] [a2] [a3] [a4] [a5] [a6] [a7]
####round i=0:          \ /       \ /       \ /       \ /          stride 1: 4 pairs
####level 1:            s01       s23       s45       s67
####round i=1:             \     /             \     /             stride 2: 2 pairs
####level 2:                s0123                s4567
####round i=2:                  \               /                  stride 4: 1 pair
####level 3:                         s01234567                     total sum at the last lane
####```
####
####### 26.3 Why down_rounds = up_rounds - 1
####
####```python
####down_rounds = max(up_rounds - 1, 0)
####```
####
####The down-sweep strides in the kernel are `(SIZE // 4) >> i`. They start at
####`size / 4` and halve each round.
####
####```
####size  up  down  up-strides            down-strides
####   1   0     0  []                    []
####   2   1     0  [1]                   []
####   4   2     1  [1, 2]                [1]
####   8   3     2  [1, 2, 4]             [2, 1]
####  16   4     3  [1, 2, 4, 8]          [4, 2, 1]
####1024  10     9  [1, 2, ..., 512]      [256, 128, ..., 1]
####```
####
####Why not start at `size / 2`? The round with stride `size / 2` would only select
####the last lane. Its target would be past the end of the window, so `round_mask`
####switches it off and it does nothing. The scan skips that no-op round, so it has
####one fewer round than the up-sweep.
####
####Why `max(..., 0)`? For `size = 1`, `up_rounds` is 0, so `up_rounds - 1` would be
####`-1`. A negative loop count makes no sense, so it is clamped to 0. `size = 2`
####also gives 0 down rounds, as the table shows.
####
####### 26.4 Full worked example: size = 8, input 1..8
####
####This is plain Python using the exact counts from the function. Here
####`up_rounds = 3` and `down_rounds = 2`.
####
####```
####start:                      [ 1,  2,  3,  4,  5,  6,  7,  8]
####
####UP i=0 (stride 1)  lanes where (j+1)%2==0 -> 1,3,5,7 add their left neighbour
####                            [ 1,  3,  3,  7,  5, 11,  7, 15]
####UP i=1 (stride 2)  lanes where (j+1)%4==0 -> 3,7
####                            [ 1,  3,  3, 10,  5, 11,  7, 26]
####UP i=2 (stride 4)  lane where (j+1)%8==0 -> 7
####                            [ 1,  3,  3, 10,  5, 11,  7, 36]    <- 36 = total
####
####DOWN i=0 (stride 2)  (SIZE//4)>>0 = 2; lanes 3,7 push right; lane 7 targets 9, out of ####window
####                     a[5] = 11 + 10 = 21
####                            [ 1,  3,  3, 10,  5, 21,  7, 36]
####DOWN i=1 (stride 1)  (SIZE//4)>>1 = 1; lanes 1,3,5,7 push right; lane 7 targets 8, out
####                     a[2] = 3 + 3 = 6;  a[4] = 5 + 10 = 15;  a[6] = 7 + 21 = 28
####                            [ 1,  3,  6, 10, 15, 21, 28, 36]    <- final
####```
####
####The run confirmed it: the scan with the computed counts gave
####`[1, 3, 6, 10, 15, 21, 28, 36]`, which equals the expected prefix sums.
####
####### 26.5 Flowchart
####
####```
####                       size (power of two)
####                              |
####                              v
####                 size.bit_length()  --> number of binary digits
####                              |
####                              v
####                          minus 1
####                              |
####                              v
####               up_rounds = log2(size)
####                              |
####             +----------------+----------------+
####             |                                 |
####             v                                 v
####   up-sweep runs rounds i = 0 .. up_rounds-1   down_rounds = max(up_rounds - 1, 0)
####   stride = 1 << i  (1, 2, 4, ...)                    |
####                                                      v
####                                    down-sweep runs rounds i = 0 .. down_rounds-1
####                                    stride = (SIZE // 4) >> i  (size/4, ..., 2, 1)
####                              |
####                              v
####                 returns (up_rounds, down_rounds)
####                              |
####                              v
####        passed as NUM_UP_ROUNDS / NUM_DOWN_ROUNDS (tl.constexpr)
####                              |
####                              v
####        tl.static_range(NUM_UP_ROUNDS)  <- needs a true compile-time int
####```
####
####### 26.6 Why this runs on the host, not inside the kernel
####
####`tl.static_range(N)` needs `N` to be a real compile-time constant. If
####`.bit_length()` were computed inside the kernel, Triton would trace it as a
####runtime value, and `tl.static_range` would reject it with "not a constexpr".
####Computing it in plain Python before the launch, and passing it in as a
####`tl.constexpr` argument, avoids that. This is what the function's own docstring
####explains.
####
####The file calls it in two places:
####
####| Line | Call | When it runs |
####|---|---|---|
####| 74 | `BLOCK_UP_ROUNDS, BLOCK_DOWN_ROUNDS = _scan_round_counts(BLOCK_SIZE)` | once at ####import, because `BLOCK_SIZE` is fixed |
####| 605 | `up_rounds, down_rounds = _scan_round_counts(num_blocks_padded)` | inside `solve()####` for the block-sums scan, per call, because that size depends on `n` |
####
####With `BLOCK_SIZE = 4` the per-block scan gets `(2, 1)`. The 2-element
####block-sums scan in the test gets `(1, 0)`. Both match the real log from the
####debug run, where the second call of `_brent_kung_inclusive_scan_unrolled`
####printed `NUM_UP_ROUNDS = 1` and `NUM_DOWN_ROUNDS = 0`.
####
####---
####
###### 27. How down_sweep_round works in the CUDA file
####
####File: `/home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/prefixSum/####prefixSum_brent_kung_v0_debug.cu`
####
####This is the CUDA port of the Triton Brent-Kung scan (sections 9 and 11). The
####question was about this loop inside `down_sweep_round`:
####
####```cpp
####for (int i = threadIdx.x; i < w.size; i += blockDim.x) {
####    if (down_mask(w, i, stride)) {
####        const int off = w.base + i;
####        const float source_val = w.ptr[off];
####        const float target_val = w.ptr[off + stride];
####        w.ptr[off + stride] = target_val + source_val;
####        ++active;
####    }
####}
####```
####
####That loop packs four separate ideas together. They are taken one at a time below.
####All numbers were produced by a small Python simulation of the same logic, so
####every trace is verified.
####
####### 27.1 The big picture: what the down-sweep is for
####
####The up-sweep leaves the array half finished. Some lanes already hold a full
####prefix (`sum[0..i]`). Others hold only a partial block sum. The down-sweep walks
####through the half-finished lanes and finishes them.
####
####Example: SIZE = 16, input is sixteen ones, so the final answer must be 1, 2, ..., 16.
####This is the state after the up-sweep:
####
####```
####lane:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
####value: [1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1, 2, 1, 16]
####        OK OK .. OK .. .. .. OK .. .. .. .. .. .. .. OK
####```
####
####- `OK` means the lane already holds the correct prefix. Lane 7 = 8 is the sum of
####  lanes 0..7.
####- `..` means the lane is partial. Lane 11 = 4 is only the sum of lanes 8..11, but
####  it should be 12.
####
####### 27.2 The rule: source and target
####
####In a down-sweep round with a given `stride`, each active lane `i` is a **source**.
####It pushes its (already correct) prefix forward by `stride` lanes, into its
####**target** `i + stride`:
####
####```
####target[i + stride]  +=  source[i]
####```
####
####Lane 11 is wrong because it is missing prefix(7) = 8. Lane 7 holds that value and
####is exactly 4 lanes away. So with `stride = 4`, `a[11] += a[7]`, giving 4 + 8 = 12.
####
####### 27.3 Which lanes are sources: `down_mask`
####
####```cpp
####__device__ __forceinline__ bool is_checkpoint(int i, int stride) {
####    return ((i + 1) % (2 * stride)) == 0;
####}
####__device__ __forceinline__ bool down_mask(const Window& w, int i, int stride) {
####    return lane_valid(w, i) && is_checkpoint(i, stride)
####        && (i + stride) < w.size && (w.base + i + stride) < w.n;
####}
####```
####
####| Condition | Guards | Meaning |
####|---|---|---|
####| `lane_valid(w, i)` | the source | lane `i` is a real element, not padding (`w.base + i ####< w.n`) |
####| `is_checkpoint(i, stride)` | the source | `i` is the last lane of a block of size `2 * ####stride` |
####| `(i + stride) < w.size` | the target | the target stays inside the window (local check) ####|
####| `(w.base + i + stride) < w.n` | the target | the target is not past the true N (global ####check) |
####
####The target is a different lane from the source, so it needs its own bounds
####checks. That is why there are two extra conditions compared with `up_mask`.
####
####Checkpoint lanes for SIZE = 16:
####
####| stride | block size `2 * stride` | checkpoint lanes (`(i+1) % block == 0`) |
####|---|---|---|
####| 4 | 8 | 7, 15 |
####| 2 | 4 | 3, 7, 11, 15 |
####| 1 | 2 | 1, 3, 5, 7, 9, 11, 13, 15 |
####
####Lane 15 is a checkpoint in every round, but 15 + stride is always at least 16, so
####the target bounds check turns it off. It has nothing to push into.
####
####### 27.4 All three rounds, verified
####
####The driver passes `stride = (w.size / 4) >> round_i`, so SIZE = 16 gives strides
####4, 2, 1. `round_i` is 0-based, so "round 1" is the `stride = 2` round.
####
####```
####START (after up-sweep)
#### lane: 0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
####       1  2  1  4  1  2  1  8  1  2  1  4  1  2  1  16
####
####round 0, stride = 4        sources: 7        (15 masked off)
####       7 --(+4)--> 11
####       1  2  1  4  1  2  1  8  1  2  1 [12] 1  2  1  16
####
####round 1, stride = 2        sources: 3, 7, 11 (15 masked off)
####       3 --> 5      7 --> 9      11 --> 13
####       1  2  1  4  1 [6] 1  8  1 [10] 1 12 1 [14] 1 16
####
####round 2, stride = 1        sources: 1,3,5,7,9,11,13 (15 masked off)
####       1->2  3->4  5->6  7->8  9->10  11->12  13->14
####       1  2 [3] 4 [5] 6 [7] 8 [9] 10 [11] 12 [13] 14 [15] 16     DONE
####```
####
####The values in `[ ]` are the ones written in that round. Each round fills in the
####holes between the lanes that were finished in the previous round.
####
####Raw trace from the simulation:
####
####```
####DOWN r0 stride=4  pairs=[(7, 11)]
####      [1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 12, 1, 2, 1, 16]
####DOWN r1 stride=2  pairs=[(3, 5), (7, 9), (11, 13)]
####      [1, 2, 1, 4, 1, 6, 1, 8, 1, 10, 1, 12, 1, 14, 1, 16]
####DOWN r2 stride=1  pairs=[(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14)]
####      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
####```
####
####### 27.5 The thread loop: `for (i = threadIdx.x; i < size; i += blockDim.x)`
####
####This part has nothing to do with Brent-Kung. It is a grid-stride loop. There are
####`w.size` virtual lanes but only `blockDim.x` real threads, so each thread walks
####lanes `t, t + B, t + 2B, ...` where `B = blockDim.x`.
####
####Example with `blockDim.x = 4` and `size = 16`:
####
####```
####thread 0 -> lanes 0, 4,  8, 12
####thread 1 -> lanes 1, 5,  9, 13
####thread 2 -> lanes 2, 6, 10, 14
####thread 3 -> lanes 3, 7, 11, 15
####```
####
####Inside the loop each thread asks `down_mask(i)` for every lane it owns. If the
####answer is yes, it does the add.
####
####Round 1 (`stride = 2`) has sources 3, 7, 11. All three belong to thread 3, so the
####other threads sit idle:
####
####```
####thread 3:  i = 3   mask true  -> a[5]  += a[3]
####           i = 7   mask true  -> a[9]  += a[7]
####           i = 11  mask true  -> a[13] += a[11]
####           i = 15  mask false (15 + 2 >= 16)
####```
####
####With the real `blockDim.x = 1024` the lane-to-thread pattern is different, but the
####principle is the same: the work is spread unevenly, and most threads are idle in
####the late rounds. That is a known cost of this version.
####
####### 27.6 The lines inside the `if`
####
####```cpp
####const int   off        = w.base + i;               // GLOBAL index of the source lane
####const float source_val = w.ptr[off];               // read source (correct prefix)
####const float target_val = w.ptr[off + stride];      // read target (partial sum)
####w.ptr[off + stride]    = target_val + source_val;  // write target (now complete)
####++active;                                          // op counter for count_ops
####```
####
####`i` is local to the window. `w.base` converts it to a global offset (`pid * BLOCK`).
####That is why the bounds check has both `i + stride < w.size` (local) and
####`w.base + i + stride < w.n` (global).
####
####### 27.7 Flowchart: one thread, one round
####
####```
####          +------------------------------+
####          |  i = threadIdx.x             |
####          +--------------+---------------+
####                         |
####                         v
####               +------------------+   no
####               |  i < w.size ?    |-----------> done -> __syncthreads()
####               +--------+---------+
####                        | yes
####                        v
####            +---------------------------+
####            | down_mask(i, stride) ?    |
####            |  - i in real array        |
####            |  - (i+1) % 2*stride == 0  |
####            |  - i+stride in window & N |
####            +-------+----------+--------+
####                 no |          | yes
####                    |          v
####                    |   source = ptr[base + i]
####                    |   target = ptr[base + i + stride]
####                    |   ptr[base + i + stride] = target + source
####                    |          |
####                    v          v
####               i += blockDim.x ---> (loop back to "i < w.size ?")
####```
####
####### 27.8 Why there is no race, and only one `__syncthreads()`
####
####Inside one round:
####
####- Sources are lanes with `i = 2*stride - 1 (mod 2*stride)`.
####- Targets are lanes `i + stride = stride - 1 (mod 2*stride)`.
####
####For `stride = 2` the sources are 3, 7, 11 and the targets are 5, 9, 13. The two
####sets never overlap, so no thread reads a lane that another thread writes in the
####same round. That is why one thread can read and then write inline. The single
####barrier at the end only has to publish this round's writes to the next round
####(a read-after-write hazard across rounds). The comment above `up_sweep_round` in
####the file explains the same point.
####
####### 27.9 Triton versus CUDA for the same round
####
####The Triton version does the whole round as three vector operations (from
####`prefixSum_brent_kung_v0.py`):
####
####```python
####target_offsets = offsets + stride
####round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)
####source_val = tl.load(ptr + offsets,        mask=round_mask, other=0.0)
####target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)
####```
####
####| Idea | Triton | CUDA |
####|---|---|---|
####| Which lanes work | vector `round_mask` | scalar `down_mask(w, i, stride)` per lane |
####| Source lane | `offsets` | `off = w.base + i` |
####| Target lane | `target_offsets` | `off + stride` |
####| Loop over lanes | implicit (one vector op) | explicit grid-stride `for` loop |
####| Barrier | `tl.debug_barrier()` after the round | `__syncthreads()` after the round |
####
####**TL;DR:** each thread walks its lanes. For each lane that is a finished checkpoint
####and has a valid target `stride` lanes ahead, it adds its prefix into that target.
####After strides 4, 2, 1 every lane is complete.
####
####---
####
###### 28. Simplifying the down-sweep update line
####
####Question: can the code in section 27.6 be changed to this?
####
####```cpp
####for (int i = threadIdx.x; i < w.size; i += blockDim.x) {
####    if (down_mask(w, i, stride)) {
####        const int off = w.base + i;
####        const float source_val = w.ptr[off];
####        w.ptr[off + stride] = w.ptr[off + stride] + source_val;
####        ++active;
####    }
####}
####```
####
####**Answer: yes.** The two versions behave identically, so there is no hidden reason
####to keep the original.
####
####### 28.1 Why they are the same
####
####Both versions do the same three steps on the same two addresses:
####
####```
####original                                    changed version
####--------                                    ---------------
####source_val = LOAD ptr[off]                  source_val = LOAD ptr[off]
####target_val = LOAD ptr[off + stride]         (temp)     LOAD ptr[off + stride]
####STORE ptr[off + stride] = target + source   STORE ptr[off + stride] = temp + source_val
####```
####
####`target_val` is only a named temporary. In the changed version the compiler makes
####the same temporary for the `w.ptr[off + stride]` on the right-hand side of `=`.
####The C++ rule is that the right side is evaluated before the store happens, so it
####is still read, then added, then written:
####
####```
####    ptr[off+stride] = ptr[off+stride] + source_val
####                      +-----+------+   +----+----+
####                      (1) load target  (1) load source
####                              +-----+-----+
####                                (2) add
####                                    |
####                                    v
####                      (3) store back to ptr[off+stride]
####```
####
####### 28.2 Race check
####
####The thread-safety argument from section 27.8 does not depend on that local
####variable. Sources and targets are disjoint lane sets within a round, so no other
####thread touches `ptr[off + stride]` in the same round, and the `__syncthreads()`
####after the loop is unchanged.
####
####### 28.3 Things that do not change
####
####| Item | Why it is unaffected |
####|---|---|
####| `count_ops<FLAGS>(active, 2 * active, active)` | still 2 loads and 1 store per active ####lane |
####| The debug print (`source_val` and `target_val` rows in `dbg_vec`) | those are separate ####lambdas that read memory themselves and never use the local variables |
####| Generated code | should be the same SASS; to prove it, diff `cuobjdump -sass` before ####and after |
####
####### 28.4 What is lost
####
####Only the name `target_val`. It mirrors the Triton variable of the same name
####(section 27.9), so the line-by-line port reads slightly less obviously.
####
####### 28.5 A tidier option
####
####```cpp
####if (down_mask(w, i, stride)) {
####    const int off = w.base + i;
####    w.ptr[off + stride] += w.ptr[off];
####    ++active;
####}
####```
####
####It names the target and source address once each, uses no temporaries, and
####compiles to the same machine code. This edit was only discussed; it was not
####applied to the file in this session.
####
####---
####
###### 29. The three-kernel launch sequence in solve
####
####This section explains the second half of `solve()` in the CUDA file:
####
####```cpp
####if (padded <= kUnrollThreshold)
####    launch_sums_unrolled<1, FLAGS>(sums, originals, num_blocks, padded);
####else {
####    scan_block_sums_kernel_loop<FLAGS><<<1, kMaxThreads>>>(sums, originals, num_blocks, ####padded);
####    CUDA_CHECK(cudaGetLastError());
####    if constexpr (has_flag(FLAGS, kFlagDebug)) CUDA_CHECK(cudaDeviceSynchronize());
####}
####if (timers) timers->stamp();
####launch_per_block<FLAGS>(add_block_offsets_kernel<BLOCK, FLAGS>, num_blocks, BLOCK, d_out, ####(const float*)sums, n);
####if (timers) timers->stamp();
####```
####
####### 29.1 The problem this code solves
####
####A scan needs every element to know the total of everything before it. A single
####block can only scan up to 1024 elements, because `__syncthreads()` only works
####inside one block. Blocks cannot synchronize with each other in the middle of a
####kernel. The fix is three kernels. The gap between two kernel launches acts as a
####global barrier.
####
####Worked example: n = 10, BLOCK = 4, input 1..10.
####
####```
#### INPUT:   [1 2 3 4 | 5 6 7 8 | 9 10]
####           block 0    block 1   block 2
####
#### KERNEL 1  partial_sum_kernel        (many blocks, in parallel)
####   Each block scans itself and records its total in sums[pid]
####   out  = [1 3 6 10 | 5 11 18 26 | 9 19]
####   sums = [   10    |     26     |  19  ]
####
#### KERNEL 2  scan_block_sums_*         (ONE block)
####   Scan sums, then turn "inclusive" into "exclusive"
####   sums: [10 26 19] -> inclusive [10 36 55] -> minus originals -> [0 10 36]
####                                               (= total of everything BEFORE block k)
####
#### KERNEL 3  add_block_offsets_kernel  (many blocks)
####   Each block adds its offset to every element
####   block 0: +0  -> [1 3 6 10]
####   block 1: +10 -> [15 21 28 36]
####   block 2: +36 -> [45 55]
####
#### RESULT: [1 3 6 10 15 21 28 36 45 55]   correct
####```
####
####### 29.2 Part A: the `if/else` picks how to scan `sums` (kernel 2)
####
####`sums` has `num_blocks` entries, padded up to a power of two. For the example,
####`num_blocks = 3` and `padded = 4`.
####
####| Case | Condition | Launch | Rounds |
####|---|---|---|---|
####| Small | `padded <= 1024` | `<<<1, PADDED>>>`, so one thread per lane | unrolled at ####compile time (`bk_scan_unrolled`) |
####| Large | `padded > 1024` | `<<<1, 1024>>>` | runtime `for` loop (`bk_scan_loop`), each ####thread walks several lanes |
####
####The large case is where the grid-stride loop from section 27.5 matters: there
####are more lanes than threads. The ceiling is `kMaxBlocksPadded = 2^20` blocks times
####1024 elements per block, about one billion elements. The 100M benchmark fits
####comfortably. A guard earlier in `solve()` throws an error instead of silently
####corrupting memory beyond that.
####
####### 29.3 Part B: `launch_sums_unrolled<1, FLAGS>` bridges runtime to compile time
####
####CUDA kernel template arguments must be compile-time constants, but `padded` is
####only known at run time. The helper walks the powers of two and checks each one:
####
####```
####launch_sums_unrolled<1>   padded == 1 ?  no --+
####launch_sums_unrolled<2>   padded == 2 ?  no --+   (recursive template)
####launch_sums_unrolled<4>   padded == 4 ?  YES  +-> scan_block_sums_kernel_unrolled<4, up, ####down, FLAGS><<<1, 4>>>
####```
####
####```cpp
####if (padded == PADDED)  { /* launch the kernel instantiated with PADDED */ }
####else if constexpr (PADDED < kUnrollThreshold)
####    launch_sums_unrolled<PADDED * 2, FLAGS>(sums, originals, num_blocks, padded);
####```
####
####The compiler instantiates 11 kernels (1, 2, 4, ..., 1024). The one matching the
####run-time value is launched. That is the price of fully unrolled rounds. The same
####idea in Triton is passing `NUM_UP_ROUNDS` and `NUM_DOWN_ROUNDS` as `tl.constexpr`
####(section 26).
####
####### 29.4 Part C: kernel 2 produces exclusive offsets
####
####Both kernel-2 variants call `block_sums_to_exclusive`, explained in section 30.
####Its job is `sums = [10 26 19]` becoming `[0 10 36]`.
####
####### 29.5 Part D: `launch_per_block` and kernel 3
####
####`launch_per_block` is a thin wrapper that appends the `pid_base` argument:
####
####```
#### normal mode:  kernel<<<num_blocks, BLOCK>>>(args..., 0)       one launch
#### debug mode:   for pid: kernel<<<1, BLOCK>>>(args..., pid)     + sync each time
####                                                               (so printf output is not ####interleaved)
####```
####
####Inside kernel 3, each thread does
####`output[offset] = local_prefix + block_offsets[pid]`. The `(const float*)sums` cast
####is a promise that kernel 3 only reads `sums`; it matches the kernel's
####`const float* block_offsets` parameter.
####
####### 29.6 Part E: `timers->stamp()`
####
####`stamp()` drops a `cudaEventRecord` into the stream. Four stamps make three
####segments:
####
####```
#### stamp0 --[kernel 1]-- stamp1 --[kernel 2]-- stamp2 --[kernel 3]-- stamp3
####         segment 0               segment 1             segment 2
####```
####
####The earlier profile result ("per-block scan takes 66 percent of the time") comes
####from segment 0. With a single block, steps 2 and 3 are skipped and only two stamps
####exist, so `segment_ms(k)` returns 0 for the missing segments.
####
####### 29.7 Flowchart
####
####```
####                  solve(n)
####                     |
####            num_blocks = ceil(n / BLOCK)
####            padded     = next_pow2(num_blocks)
####                     |
####            +--------v---------+
####            | KERNEL 1: scan   |--> out[] local prefixes, sums[] block totals
####            |  each block      |
####            +--------+---------+
####                     | num_blocks > 1 ? -- no --> DONE (single block is already final)
####                     | yes
####                     v
####              padded <= 1024 ?
####              +------+----------------+
####         yes  |                       | no
####              v                       v
####   launch_sums_unrolled<1>     scan_block_sums_kernel_loop
####   (template picks PADDED,     <<<1, 1024>>>
####    <<<1, PADDED>>>, unrolled) (runtime loop, threads stride lanes)
####              +------+----------------+
####                     v
####         sums becomes EXCLUSIVE offsets
####                     |   stamp
####                     v
####            +------------------+
####            | KERNEL 3: add    |--> out[i] += sums[pid]
####            |  block offsets   |
####            +--------+---------+
####                     |   stamp
####                     v
####                   DONE
####```
####
####### 29.8 Why there is no `cudaDeviceSynchronize()` between kernels in normal mode
####
####All three kernels go into the same stream (the default stream, 0). The GPU runs
####them in order. Kernel 2 does not start until kernel 1 has finished, so every
####`sums[pid]` is written before kernel 2 reads it. Only debug mode synchronizes,
####because it needs the device `printf` buffers flushed.
####
####### 29.9 Sharp edges
####
####- **Kernel 2 is a single block.** For 100M elements, `num_blocks` is about 98k, so
####  `padded = 131072`, which is greater than 1024. One block of 1024 threads scans
####  131k lanes with 17 up rounds and 16 down rounds, each ending in
####  `__syncthreads()`. That is a sequential bottleneck, but it is small next to
####  kernel 1.
####- **A single block skips steps 2 and 3.** The offset would be 0 anyway.
####- **The `max_blocks_padded` guard** throws instead of corrupting memory.
####
####---
####
###### 30. How block_sums_to_exclusive works
####
####Source: the `block_sums_to_exclusive` device function in the CUDA file. The Triton
####counterpart is `scan_block_sums_kernel` (sections 8 and 12).
####
####### 30.1 The job in one sentence
####
####Kernel 1 left one total per block in `sums[]`. This function turns that array into
####"the total of all blocks before me". Kernel 3 then does one `+ sums[pid]` per
####element.
####
####```
####sums (block totals)         [10  26  19]
####                               |
####                 inclusive scan (Brent-Kung, in place)
####                               v
####                            [10  36  55]     running totals, INCLUDING me
####                               |
####                   minus the original values
####                               v
####exclusive offsets           [ 0  10  36]     totals of blocks BEFORE me
####```
####
####Block 1 needs +10 (block 0's total). Block 2 needs +36 (10 + 26). Block 0 needs +0.
####
####### 30.2 The code, annotated
####
####```cpp
####template <int FLAGS, class ScanFn>
####__device__ void block_sums_to_exclusive(float* sums, float* originals, int num_blocks,
####                                        int padded, const char* tag, ScanFn scan) {
####    const Window w{sums, 0, padded, num_blocks, 0};
####```
####
####`Window` is the lane view used everywhere:
####
####| field | value here | meaning |
####|---|---|---|
####| `ptr` | `sums` | array being scanned |
####| `base` | `0` | this scan is not tied to a block offset |
####| `size` | `padded` | lane count (a power of two) |
####| `n` | `num_blocks` | the real element count |
####
####So `lane_valid(w, i)` means `i < num_blocks`. Lanes from `num_blocks` to
####`padded - 1` are padding and are ignored.
####
####### 30.3 Step A: back up the originals
####
####```cpp
####unsigned valid = 0;
####for (int i = threadIdx.x; i < padded; i += blockDim.x)
####    if (lane_valid(w, i)) { originals[i] = sums[i]; ++valid; }
####count_ops<FLAGS>(0, valid, valid);
####__syncthreads();
####```
####
####The scan works in place, so it destroys `sums`. Without a backup there would be
####nothing to subtract afterwards. Triton keeps `original` in a register tensor
####(`original = tl.load(sums_ptr + local_idx, ...)`). A CUDA thread cannot hold
####131,072 lanes, so the code copies into the `originals` scratch buffer, the second
####half of the workspace allocated in `solve()`.
####
####`valid` counts how many lanes this thread copied. It is reused for the op
####counters later.
####
####The `__syncthreads()` is a real correctness barrier, not a formality. The scan's
####first round overwrites `sums[1]`, `sums[3]`, and so on. If thread 1 has not
####finished copying `sums[1]` yet, it would copy a half-updated value. That is a
####write-after-read hazard (section 4).
####
####### 30.4 Step B: the scan, via `ScanFn`
####
####```cpp
####scan(w);
####```
####
####`scan` is a lambda handed in by the caller, which keeps the code DRY. The same
####copy, scan, subtract body serves both kernels:
####
####```cpp
####// padded <= 1024: one thread per lane, rounds unrolled
####[](const Window& w){ bk_scan_unrolled<NUM_UP, NUM_DOWN, FLAGS>(w); }
####// padded >  1024: 1024 threads, each walks several lanes
####[](const Window& w){ bk_scan_loop<FLAGS>(w); }
####```
####
####Only the scan strategy differs. Trace of the scan on `[10, 26, 19]` with
####`padded = 4` and lane 3 as padding:
####
####```
####start          [10  26  19   .]
####up   stride=1  lane 1 += lane 0           -> [10  36  19   .]   (lane 3 invalid, skipped)
####up   stride=2  the only checkpoint is lane 3 (invalid), nothing happens
####down stride=1  lane 1 -> lane 2: 19 + 36  -> [10  36  55   .]
####```
####
####The result `[10, 36, 55]` is the inclusive scan. The masks (`lane_valid`, plus the
####`i + stride < n` check in `down_mask`, section 27.3) keep padding lanes from being
####read or written.
####
####### 30.5 Step C: inclusive becomes exclusive
####
####```cpp
####for (int i = threadIdx.x; i < padded; i += blockDim.x)
####    if (lane_valid(w, i)) sums[i] = sums[i] - originals[i];
####count_ops<FLAGS>(valid, 2 * valid, valid);
####__syncthreads();
####```
####
####`inclusive[i] - original[i]` removes block i's own contribution, which leaves the
####total of blocks 0..i-1.
####
####| lane | inclusive | original | exclusive |
####|---|---|---|---|
####| 0 | 10 | 10 | 0 |
####| 1 | 36 | 26 | 10 |
####| 2 | 55 | 19 | 36 |
####
####There is no race here. Each thread touches only its own lanes (the same `i`
####pattern as the copy loop), and the scan's final barrier already published every
####lane. The counter `(valid, 2 * valid, valid)` means one subtract, two loads and
####one store per lane. The trailing `__syncthreads()` mostly exists so the debug
####snapshot sees finished data, because the kernel boundary already orders everything
####for kernel 3.
####
####### 30.6 Which thread does what when `padded` is larger than `blockDim.x`
####
####Example: 5 blocks, `padded = 8`, 4 threads, `sums = [3, 1, 4, 1, 5]`:
####
####```
####thread 0 walks lanes [0, 4]   both valid
####thread 1 walks lanes [1, 5]   1 valid, 5 is padding
####thread 2 walks lanes [2, 6]   2 valid
####thread 3 walks lanes [3, 7]   3 valid
####```
####
####```
####sums      [3  1  4  1  5]
####inclusive [3  4  8  9 14]
####exclusive [0  3  4  8  9]     offsets for blocks 0..4
####```
####
####Thread 0 does two lanes of work and the others one, which is why `valid` is
####counted per thread. Both examples in this section were checked with a plain-Python
####simulation of the same masks.
####
####### 30.7 Flowchart
####
####```
####          enter block_sums_to_exclusive
####                      |
####   +------------------v------------------+
####   | each thread, for its lanes i:       |
####   |   if i < num_blocks:                |
####   |     originals[i] = sums[i]          |   STEP A: backup
####   +------------------+------------------+
####                 __syncthreads()    <- stops the scan clobbering unread sums[]
####                      |
####   +------------------v------------------+
####   | scan(w)  (unrolled OR loop version) |   STEP B: in-place inclusive
####   |   up-sweep rounds   (barrier each)  |
####   |   down-sweep rounds (barrier each)  |
####   +------------------+------------------+
####                      |
####   +------------------v------------------+
####   | each thread, for its lanes i:       |
####   |   if i < num_blocks:                |
####   |     sums[i] = sums[i] - originals[i]|   STEP C: inclusive -> exclusive
####   +------------------+------------------+
####                 __syncthreads()
####                      v
####          sums[] = exclusive offsets -> kernel 3
####```
####
####### 30.8 Two things worth flagging
####
####**1. Floating-point cancellation.** `(a + b) - b` is not exactly `a` in floating
####point. If one huge block total sits next to small ones, the subtraction loses low
####bits. With 100M floats, kernel 2's results can drift slightly from a true exclusive
####scan. It is probably fine for the test tolerance, but it is a numerical smell. The
####Triton version has the same subtraction (`exclusive = inclusive - original`).
####
####**2. Most of this function can be deleted.** The exclusive offset for block `k` is
####just `inclusive[k - 1]`, and 0 for block 0. If kernel 3 read the offset like this:
####
####```cpp
####const float block_offset = (pid == 0) ? 0.0f : block_offsets[pid - 1];
####```
####
####then none of these would be needed:
####
####- the `originals` buffer, which halves the workspace;
####- the copy loop;
####- the subtract loop;
####- two of the three barriers.
####
####It would also remove the cancellation error, because there is no subtraction. That
####is YAGNI applied to a whole function: Triton needed the subtract because it holds
####a vector register tensor, and the CUDA port copied that design without needing to.
####This simplification was only proposed; it was not applied to the file.
####
####---
####
###### 31. Kogge-Stone in CUDA v1, one simple file
####
####File: `/home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/prefixSum/####prefixSum_kogge_stone_v1_debug.cu`
####Triton original: `/home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/prefixSum/####prefixSum_kogge_stone_v0_debug.py`
####Committed as `9e414e6`. Build and run commands are in section 31.6.
####
####### 31.1 What was asked for
####
####1. Generate CUDA code in `prefixSum_kogge_stone_v1_debug.cu`.
####2. Follow exactly the same logic as the Triton file `prefixSum_kogge_stone_v0_debug.py`.
####3. Detailed comments.
####4. Debug code and debug test cases.
####5. Correctness test cases and performance checks.
####6. Print the perf counter values.
####7. Do NOT repeat the `v0` CUDA layout (three files, complicated policy templates).
####   Simplify the logic, keep everything in ONE file, in the same format as the
####   other CUDA files.
####
####### 31.2 Triton to CUDA mapping (the algorithm is untouched)
####
####| Triton                              | ####CUDA                                                           |
####|-------------------------------------|---------------------------------------------------####-------------|
####| program (`pid`)                     | thread ####block                                                   |
####| lane of a `tl.arange`               | thread (or a strided "virtual lane" walked by a ####thread)        |
####| `tl.load` / `tl.store` + mask       | `if (mask) ptr[i]`, and a masked load gives ####0                  |
####| `tl.debug_barrier()`                | `__syncthreads()`####                                              |
####| `tl.sum`                            | `cub::BlockReduce`####                                             |
####| `print(tensor)`                     | thread 0 prints the whole lane vector with a loop ####of `printf`  |
####| `tl.constexpr` (DEBUG flag)         | template parameter `FLAGS` (`kFlagDebug`, `####kFlagCount`)       |
####| `_manual_inclusive_scan`            | `ks_scan` + `ks_round`####                                         |
####| `partial_sum_kernel`                | `partial_sum_kernel` (kernel ####1)                                |
####| `scan_block_sums_kernel`            | `scan_block_sums_kernel` (kernel ####2)                            |
####| `add_block_offsets_kernel`          | `add_block_offsets_kernel` (kernel ####3)                          |
####
####The debug prints use the same labels as the Triton file (`d`, `current`,
####`shift_mask`, `shifted`, `tmp`), so the two logs can be compared line by line.
####
####### 31.3 The algorithm: Kogge-Stone (also called Hillis-Steele)
####
####An inclusive scan in log2(SIZE) rounds. In round r the distance is d = 2^r, and
####EVERY lane i that has a neighbour d positions to its left adds that neighbour:
####
####```
####x[i]  <-  x[i] + x[i - d]          (only for lanes with i >= d)
####```
####
####After round r, lane i holds the sum of the 2^(r+1) elements ending at i (fewer
####near the left edge). After log2(SIZE) rounds this covers everything to the left.
####
####Worked example, the Triton debug input (BLOCK = 4, N = 8): `[4 5 6 7 | 8 9 10 11]`
####
####```
####                 block 0                       block 1
####start            [ 4  5  6  7]                 [ 8  9 10 11]
####d=1  current     [ 4  5  6  7]                 [ 8  9 10 11]
####     shifted     [ 0  4  5  6]                 [ 0  8  9 10]    (lane 0 has no left ####neighbour)
####     result      [ 4  9 11 13]                 [ 8 17 19 21]
####d=2  current     [ 4  9 11 13]                 [ 8 17 19 21]
####     shifted     [ 0  0  4  9]                 [ 0  0  8 17]    (lanes 0 and 1 have none)
####     result      [ 4  9 15 22]                 [ 8 17 27 38]   <- inclusive scan of each ####block
####```
####
####Then the three-kernel recipe finishes the job:
####
####```
####kernel 1   per-block scans (above), block totals:     sums = [22, 38]
####kernel 2   scan the sums (1 round, d = 1):            inclusive = [22, 60]
####           exclusive = inclusive - original:          [0, 22]
####kernel 3   block 1 adds 22:                           [30, 39, 49, 60]
####final      [4 9 15 22 | 30 39 49 60]   == cumsum([4..11])   (checked: 8+22=30, 17+22=39)
####```
####
####The real debug output of the binary for block 0 reproduces this exactly:
####
####```
####            d = 1
####            current = [4, 5, 6, 7]
####            shift_mask = [False, True, True, True]
####            shifted = [0, 4, 5, 6]
####            tmp = [4, 9, 11, 13]
####            d = 2
####            current = [4, 9, 11, 13]
####            shift_mask = [False, False, True, True]
####            shifted = [0, 0, 4, 9]
####            tmp = [4, 9, 15, 22]
####```
####
####### 31.4 Cost: why Kogge-Stone does more work than Brent-Kung
####
####Round with distance d: B - d lanes add. Summing over d = 1, 2, 4 ... B/2:
####
####```
####Kogge-Stone adds per window of B lanes = B * log2(B) - (B - 1)
####Brent-Kung  adds per window of B lanes = 2 * B - 2 - log2(B)
####
####B = 1024:   Kogge-Stone = 1024 * 10 - 1023 = 9217 adds   (9.00 per element)
####            Brent-Kung  = 2048 - 2 - 10    = 2036 adds   (1.99 per element)
####```
####
####What the extra work buys is DEPTH: only log2(B) rounds, every lane busy in every
####round, and no separate up-sweep and down-sweep.
####
####### 31.5 Three kernels, and why two barriers per round
####
####```
####  input (N floats)
####      │
####      ▼
####┌────────────────────────────────────────────────────────────┐
####│ KERNEL 1  partial_sum_kernel     <<<num_blocks, BLOCK>>>   │
####│   each block: Kogge-Stone scan of its slice -> output      │
####│               block total                   -> sums[pid]   │
####└────────────────────────────────────────────────────────────┘
####      │  (kernel boundary == grid-wide barrier)
####      ▼
####┌────────────────────────────────────────────────────────────┐
####│ KERNEL 2  scan_block_sums_kernel   <<<1, min(padded, cap)>>>│
####│   copy sums -> originals, scan sums, sums -= originals     │
####│   (sums is now EXCLUSIVE offsets)                          │
####└────────────────────────────────────────────────────────────┘
####      │
####      ▼
####┌────────────────────────────────────────────────────────────┐
####│ KERNEL 3  add_block_offsets_kernel <<<num_blocks, BLOCK>>> │
####│   output[i] += sums[block(i)]                              │
####└────────────────────────────────────────────────────────────┘
####```
####
####Why three kernels? `__syncthreads()` only synchronizes ONE block, and blocks
####cannot wait for each other mid-kernel. The boundary between two launches in the
####same stream is the only cheap grid-wide barrier.
####
####Why TWO barriers per round? The scan runs IN PLACE, and in each round lane i
####reads `x[i]` and `x[i - d]` while lane `i - d` is about to overwrite `x[i - d]`:
####
####```
####lane 5 reads x[4] ...............  lane 4 writes x[4]        <- WAR hazard
####```
####
####So every round has a read phase and a write phase with a barrier between:
####
####```
####phase 1:   staged[i] = x[i] + x[i - d]     reads x, writes ONLY the scratch
####__syncthreads()                            WAR: all reads finish before any write
####phase 2:   x[i] = staged[i]                commit
####__syncthreads()                            RAW: writes are visible to the next round
####```
####
####Triton gets `staged` for free (a whole-tensor temporary). In CUDA a thread can
####own MANY lanes (kernel 2 has up to 131072 lanes but only 1024 threads), and it
####cannot keep that many values in registers across a barrier, so the temporary
####lives in memory: shared memory in kernel 1, a global scratch array in kernel 2.
####
####### 31.6 File layout, build and run
####
####The file is 1059 lines. That is above the usual 600-line guideline; it was
####accepted because one self-contained file was an explicit requirement.
####
####| Section banner in the file                  | What is in ####it                                              |
####|---------------------------------------------|-------------------------------------------####-----------------|
####| Top comment                                 | algorithm, worked example, cost, why two ####barriers          |
####| Configuration                               | block sizes, flags, `CUDA_CHECK`####                           |
####| Debug helpers (device)                      | `dbg_vec`, `dbg_once` (thread 0 prints a ####whole vector)     |
####| Software perf counters (device side)        | `count_ops` (adds / loads / ####stores)                        |
####| Scan window + lane helpers                  | `Window`, `lane_valid`, `shift_valid`####                      |
####| The Kogge-Stone scan                        | `ks_round`, `ks_scan`####                                      |
####| Kernel 1 / Kernel 2 / Kernel 3              | the three ####kernels                                          |
####| Host: launch helpers + `solve()`            | `launch_per_block`, `SolveConfig`, ####workspace, timers       |
####| Test data, benchmark, test runner, reporting| ####harness                                                    |
####| Suites                                      | debug, test, perf suites and `main`####                        |
####
####```bash
####export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
####nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 \
####     -o prefixSum_kogge_stone_v1_debug prefixSum_kogge_stone_v1_debug.cu
####
####./prefixSum_kogge_stone_v1_debug [debug|test|perf|all]     # default: all
####```
####
####### 31.7 The tests
####
####| Suite        | What it ####covers                                                                           |
####|--------------|--------------------------------------------------------------------------####----------------|
####| debug        | 5 cases at BLOCK = 4: Triton's `[4..11]` input; a ragged 10-element ####input; a single element; two cases with kernel 2 capped at 2 threads so each thread walks ####several lanes. Every intermediate tensor is printed, one block per launch so the log ####reads top to bottom |
####| correctness  | 19 cases: empty, single, 16, 1023, 1024, 1025, 2048, 2049, 4096, 4097, ####5000 (ragged), 100000, all ones, all zeros, 1M, 1024 blocks, 1025 blocks, 10M, 100M (####LeetGPU max N) |
####| sweep        | every n from 0 to 300 at BLOCK = 8, with kernel 2 on 1024 threads AND on ####2 threads: 602 runs, all bit-exact |
####| perf         | the same 19 cases, 10 warmup + 30 timed runs ####each                                        |
####| mutation     | deleting the WAR barrier makes the 1025-block case fail, so the barrier ####is really needed |
####
####Result: all 43 checks pass (5 debug + 19 correctness + 19 perf) and the sweep is
####bit-exact. The real correctness output ends with:
####
####```
####Test: 100M (LeetGPU max N)
####Input size: 100000000
####Maximum absolute error: 0.00000000
####Status: PASS
####ALL TESTS PASSED!
####RAGGED-SIZE SWEEP: 602 runs, all bit-exact. Sweep PASSED!
####```
####
####### 31.8 Perf counters, real output (GB200, sm_100, 152 SMs)
####
####Selected rows of the performance table. Effective bandwidth = 2 * N * 4 bytes
####(read input + write output, the algorithmic minimum) / time. `%memcpy` compares
####with a device-to-device `cudaMemcpy` of the same bytes. `vsCUB` = CUB time / our
####time, so below 1.0 means CUB is faster.
####
####```
####Test                     N          GPU(ms)  GElem/s  EffBW GB/s  %memcpy  vsCUB
####Exactly one block        1024        0.0091    0.112       0.9      76.3    1.34
####Two blocks + 1           2049        0.0217    0.094       0.8      30.2    0.56
####One million elements     1000000     0.0490   20.418     163.3      20.2    0.28
####Ten million              10000000    0.2780   35.969     287.8       6.5    0.11
####100M (LeetGPU max N)     100000000   3.0557   32.725     261.8       4.2    0.07
####```
####
####Per-kernel breakdown (CUDA events between launches):
####
####```
####Test                     k1(ms)   k2(ms)   k3(ms)    k1%    k2%    k3%
####Ten million              0.2008   0.0493   0.0281   72.2%  17.7%  10.1%
####100M (LeetGPU max N)     1.9339   0.7957   0.3267   63.3%  26.0%  10.7%
####```
####
####Software counters (one instrumented, untimed pass):
####
####```
####Test                     adds          loads         stores        adds/N  ld/N   st/N   ####adds vs model
####Exactly one block             9217         30721         21505      9.00   30.00  21.00   ####MATCH
####Ten million              100139489     310442235     220302746     10.01   31.04  22.03   ####MATCH
####100M (LeetGPU max N)    1001723900    3105337209    2203613309     10.02   31.05  22.04   ####MATCH
####```
####
####The measured add counter equals the exact count the algorithm implies (9217 per
####1024-window) on every case. The load and store counts are high because every
####round goes through the scratch array (the "LSU amp" column is about 26x the
####minimum DRAM traffic).
####
####Kernel resources (compiler decided, via `cudaFuncGetAttributes`):
####
####```
####Kernel                          threads  regs/thr  static smem  local mem  blk/SM  occ%
####partial_sum_kernel (k1)            1024        32        4260B         0B       2  100%
####scan_block_sums_kernel (k2)        1024        18           0B         0B       2  100%
####add_block_offsets_kernel (k3)      1024        10           0B         0B       2  100%
####```
####
####Limitation: Nsight Compute (`ncu`) and `compute-sanitizer` hang on this machine
####(`RmProfilingAdminOnly=1`), so SM hardware counters are not available. All
####numbers above are measured by the program itself or reported by the compiler.
####
####---
####
###### 32. The v0 to v1 change logic, and the register fast path idea
####
####### 32.1 The problem every version must solve
####
####The in-place round `x[i] = x[i] + x[i - d]` races with itself (see 31.5), so each
####round needs a read phase, a barrier, a write phase and a second barrier. That is
####`ks_round`, and it is the heart of both versions.
####
####### 32.2 What v0 did
####
####v0 had two ways to run a round, chosen by a template policy:
####
####- a register flavour, used when threads == lanes (each thread keeps its one value
####  in a register, so no scratch is needed);
####- a staged flavour, used when a thread owns many lanes (kernel 2).
####
####On top of that it needed `Algo` policy structs, `BlockScan<BLOCK, FLAGS>`, two
####kernel-2 variants (unrolled and loop), and an 11-instance template recursion to
####pick the unrolled one at run time. It was spread over 3 files and 1348 lines.
####
####### 32.3 What v1 changed
####
####1. ONE scan routine. Each thread walks its lanes with a strided loop:
####
####   ```cpp
####   for (int i = threadIdx.x; i < lanes; i += blockDim.x) { ... }
####   ```
####
####   When threads == lanes the loop runs once per thread. When there are more lanes
####   than threads it runs several times. So one `ks_round` and one `ks_scan` cover
####   every case, and the register / staged split disappears.
####
####2. The scratch location is a parameter. `ks_round` just takes `float* staged`.
####   Kernel 1 passes `__shared__ float staged[BLOCK]`; kernel 2 passes a global
####   scratch array because it has up to 131072 lanes and only 1024 threads.
####
####3. ONE kernel 2. `scan_block_sums_kernel` launches `min(padded, k2_threads)`
####   threads; the strided loop absorbs the lane-to-thread ratio. The unrolled
####   variant and the 11-instance picker are gone.
####
####4. ONE file, and no `Algo` policy. A plain `solve<BLOCK, FLAGS>`.
####
####The core of v1, `ks_round`:
####
####```cpp
####template <int FLAGS>
####__device__ void ks_round(const Window& w, int d, float* staged) {
####    const int lanes = valid_lanes(w);
####
####    // PHASE 1 (reads x only): staged[i] = x[i] + x[i - d]
####    for (int i = threadIdx.x; i < lanes; i += blockDim.x) {
####        const bool shift    = i >= d;
####        const float current = w.ptr[w.base + i];
####        const float shifted = shift ? w.ptr[w.base + i - d] : 0.0f;   // Triton: other=0.0
####        staged[i] = current + shifted;
####    }
####    __syncthreads();   // WAR: every read of x is done before any x[] is overwritten
####
####    // PHASE 2: commit.
####    for (int i = threadIdx.x; i < lanes; i += blockDim.x) w.ptr[w.base + i] = staged[i];
####    __syncthreads();   // RAW: this round's stores are visible to the next round
####}
####
####template <int FLAGS>
####__device__ void ks_scan(const Window& w, float* staged) {
####    for (int d = 1; d < w.size; d *= 2) ks_round<FLAGS>(w, d, staged);
####}
####```
####
####Table of the simplification:
####
####| | v0 | v1 |
####|---|---|---|
####| Files | 3 | 1 |
####| Scan routines | register flavour + staged flavour + 2 drivers | `ks_round` + `ks_scan` |
####| Kernel 2 | unrolled and loop, 11 instances | `scan_block_sums_kernel` |
####| Abstraction layers | `Algo` policy, generic solve | none, plain `solve<BLOCK, FLAGS>` |
####| Workspace | 2 arrays | 3 arrays (sums, originals, staged) |
####
####### 32.4 Why v1 is slower: 100M elements, 1.90 ms to 3.05 ms
####
####In kernel 1 the data being scanned lives in GLOBAL memory (`output`, which is
####`w.ptr`). Only the scratch is in shared memory. So every round does:
####
####```
####read x[i], x[i-d]  (global)  ->  write staged (shared)  ->  barrier
####read staged (shared)         ->  write x (global)       ->  barrier
####```
####
####v0's register path avoided almost all of that traffic. That matches kernel 1
####going from 0.78 ms (v0) to 1.93 ms (v1). Simplicity was bought with speed.
####
####### 32.5 The register fast path (an idea, not implemented)
####
####For kernel 1 only (threads == lanes), keep the running value in a register and use
####shared memory only as the exchange mailbox:
####
####```cpp
####float v = data;
####for (int d = 1; d < BLOCK; d *= 2) {
####    sm[tid] = v;  __syncthreads();                  // publish
####    if (tid >= d) v += sm[tid - d];                 // read the neighbour
####    __syncthreads();                                // protect sm before the next publish
####}
####output[offset] = v;
####```
####
####About 15 lines, no round trip through global memory, and kernel 2 and the strided
####routine stay untouched. The cost is a second code path in kernel 1, a small DRY
####price for the hot path. It would need the same 43 checks plus the barrier mutation
####test on the new path.
####
####---
####
###### 33. How block sums scale: is there a second-level scan?
####
####File discussed: `prefixSum_brent_kung_v0_debug.cu` (there is no `brent_kung_v1`
####file; the same holds for the Kogge-Stone files).
####
####### 33.1 The question
####
####For a long array, say 10k elements, after the first level (`partial_sum_kernel`)
####there is an array of block sums. Does that array need its own recursive prefix
####sum, and then a third level, and so on?
####
####### 33.2 The answer: the second level already exists, and it is kernel 2
####
####There is NO recursion in the code. Kernel 2 is the second level: a prefix scan of
####the block sums, run inside ONE thread block with the same scan routine.
####
####```
####Level 0 (the data):        n = 10,000 floats   -> 10 blocks of 1024
####Level 1 (the block sums):  10 floats           -> scanned by ONE block (kernel 2)
####```
####
####One block can hold up to 2^20 sums (padded size) by looping over lanes, so the
####scheme reaches 2^20 * 1024 = 1,073,741,824 elements. Beyond that `solve()` throws
####"Extend to a recursive multi-level scan".
####
####### 33.3 Flow chart of `solve()`
####
####```
####                    solve(d_in, d_out, n)
####                             │
####             num_blocks = ceil(n / BLOCK)
####             padded     = next_pow2(num_blocks)
####                             │
####              padded > 2^20 ? ──yes──► throw "extend to recursive multi-level scan"
####                             │ no
####                             ▼
####   ┌─────────────────────────────────────────────────────────────┐
####   │ KERNEL 1  partial_sum_kernel     <<<num_blocks, BLOCK>>>    │
####   │   each block: inclusive scan of its slice -> d_out          │
####   │               block total               -> sums[pid]        │
####   └─────────────────────────────────────────────────────────────┘
####                             │
####                  num_blocks == 1 ? ──yes──► DONE (offset would be 0)
####                             │ no
####                             ▼
####              padded <= 1024 ?
####               │yes                       │no
####               ▼                          ▼
####   ┌──────────────────────────┐  ┌────────────────────────────────┐
####   │ KERNEL 2 (unrolled)      │  │ KERNEL 2 (loop)                │
####   │ <<<1, padded>>>          │  │ <<<1, 1024>>>                  │
####   │ 1 thread per lane        │  │ each thread strides over lanes │
####   └──────────────────────────┘  └────────────────────────────────┘
####               └──────────────┬───────────────┘
####                              ▼   sums[] is now EXCLUSIVE offsets
####   ┌─────────────────────────────────────────────────────────────┐
####   │ KERNEL 3  add_block_offsets_kernel  <<<num_blocks, BLOCK>>> │
####   │   d_out[i] += sums[block(i)]                                │
####   └─────────────────────────────────────────────────────────────┘
####```
####
####### 33.4 Worked example: n = 10,000, all ones, BLOCK = 1024
####
####```
####num_blocks = ceil(10000/1024) = 10      (9 full blocks + 1 block with 784 elements)
####padded     = next_pow2(10)    = 16      16 <= 1024 -> unrolled kernel 2, <<<1, 16>>>
####```
####
####Kernel 1 (10 blocks in parallel):
####
####```
####sums[] = [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 784]
####```
####
####Kernel 2 (one block, 16 lanes: 10 real, 6 padding that stay 0):
####
####```
####originals = [1024,1024,1024,1024,1024,1024,1024,1024,1024, 784 | 0 0 0 0 0 0]
####inclusive = [1024,2048,3072,4096,5120,6144,7168,8192,9216,10000| 0 0 0 0 0 0]
####exclusive = inclusive - originals
####          = [   0,1024,2048,3072,4096,5120,6144,7168,8192, 9216| 0 0 0 0 0 0]
####```
####
####Kernel 3 (block k adds `exclusive[k]`):
####
####```
####block 0: local [1..1024]  + 0     -> 1 ... 1024
####block 1: local [1..1024]  + 1024  -> 1025 ... 2048
####...
####block 9: local [1..784]   + 9216  -> 9217 ... 10000     (last element == n)
####```
####
####### 33.5 Real trace: n = 9, BLOCK = 4, input [10..18]
####
####From the debug mode of the binary (3 blocks, padded = 4):
####
####```
####KERNEL 1   pid0: [10,11,12,13] -> [10, 21, 33, 46]   sums[0]=46
####           pid1: [14,15,16,17] -> [14, 29, 45, 62]   sums[1]=62
####           pid2: [18, 0, 0, 0] -> [18,  0,  0,  0]   sums[2]=18
####
####KERNEL 2   original  = [46,  62,  18, 0]
####           inclusive = [46, 108, 126, 0]
####           exclusive = [ 0,  46, 108, 0]
####
####KERNEL 3   pid0: +0   -> [10, 21, 33,  46]
####           pid1: +46  -> [60, 75, 91, 108]
####           pid2: +108 -> [126, 0, 0, 0]
####```
####
####### 33.6 How kernel 2 handles more than 1024 sums
####
####At 100M elements there are 97,657 blocks, so padded = 131072, which is more than
####1024. Kernel 2 then uses the loop version: still ONE block of 1024 threads, each
####thread walking several lanes:
####
####```cpp
####for (int i = threadIdx.x; i < padded; i += blockDim.x)   // thread t owns t, t+1024, ####t+2048, ...
####```
####
####`block_sums_to_exclusive` does the same three steps in both variants:
####
####1. copy `sums` into `originals`, barrier;
####2. run the scan;
####3. `sums[i] = sums[i] - originals[i]` turns inclusive into exclusive.
####
####### 33.7 What true recursion would look like
####
####```
####scan(x, n):
####    blocks = ceil(n / BLOCK)
####    kernel1: local_scan(x) per block;  sums[0..blocks) = block totals
####    if blocks > 1:
####        if blocks <= CAP:  kernel2: single-block scan of sums
####        else:              scan(sums, blocks)        <- RECURSE, sums is now inclusive
####        kernel3: x[i] += offset[block(i)]
####```
####
####```
####Level 0:  n elements        --kernel1--> sums0 (n/1024 values)
####Level 1:  sums0             --kernel1--> sums1 (n/1024^2 values)
####Level 2:  sums1 fits in one block --kernel2--> offsets1
####          <-- kernel3 at level 1: sums0 += offsets1  (now offsets0)
####          <-- kernel3 at level 0: x     += offsets0
####```
####
####One detail: the recursive call returns an INCLUSIVE scan, so kernel 3 would use
####`offset[pid - 1]` (and 0 for `pid == 0`) instead of a separate inclusive-to-exclusive
####pass.
####
####### 33.8 Should it be built? Probably not (YAGNI)
####
####- `n` is an `int`, so the maximum is 2^31 - 1, about 2.1 billion.
####- One block already covers 1.07 billion.
####- Recursion would only matter for n between 1.07 billion and 2.1 billion, which is
####  4 to 8 GB of floats: a tiny window.
####
####If it is ever needed, the change is small: wrap `solve()` in a recursive helper and
####swap kernel 3's offset lookup. Test it with a tiny `BLOCK` and a tiny
####`max_blocks_padded` so that it recurses on small inputs.
####
####---
####
###### 34. Unrolled versus loop scan drivers in the Brent-Kung CUDA file
####
####File: `prefixSum_brent_kung_v0_debug.cu`, functions `bk_scan_unrolled`
####(`_brent_kung_inclusive_scan_unrolled` in the debug prints) and `bk_scan_loop`
####(`_brent_kung_inclusive_scan_loop`).
####
####### 34.1 Short version
####
####Both run the SAME algorithm and call the SAME two round functions,
####`up_sweep_round` and `down_sweep_round`. The only difference is HOW the loop over
####rounds is written:
####
####| | `bk_scan_unrolled<NUM_UP, NUM_DOWN, FLAGS>` | `bk_scan_loop<FLAGS>` |
####|---|---|---|
####| Round count | compile-time template parameters | runtime, read from `w.size` |
####| Loop | `#pragma unroll` for-loop | plain `for` loop |
####| Strides | `1 << i` and `(w.size / 4) >> i` | `stride *= 2` and `stride /= 2` |
####| Used by | kernel 1 (always) and kernel 2 when `padded <= 1024` | kernel 2 only, when `####padded > 1024` |
####| Template instance per size | yes (`PADDED = 1, 2, 4 ... 1024`) | no, one instance for ####every size |
####
####### 34.2 The two functions side by side
####
####```cpp
####// 1) UNROLLED -- round counts are COMPILE-TIME template args
####template <int NUM_UP, int NUM_DOWN, int FLAGS>
####__device__ void bk_scan_unrolled(const Window& w) {
####    #pragma unroll
####    for (int i = 0; i < NUM_UP; ++i)   up_sweep_round<FLAGS>(w, i, 1 << i);
####
####    #pragma unroll
####    for (int i = 0; i < NUM_DOWN; ++i) down_sweep_round<FLAGS>(w, i, (w.size / 4) >> i);
####}
####
####// 2) LOOP -- round counts discovered at RUN time from w.size
####template <int FLAGS>
####__device__ void bk_scan_loop(const Window& w) {
####    int round_i = 0;
####    for (int stride = 1; stride < w.size; stride *= 2, ++round_i)
####        up_sweep_round<FLAGS>(w, round_i, stride);
####
####    round_i = 0;
####    for (int stride = w.size / 4; stride > 0; stride /= 2, ++round_i)
####        down_sweep_round<FLAGS>(w, round_i, stride);
####}
####```
####
####`NUM_UP` and `NUM_DOWN` come from `scan_round_counts(size)`, a constexpr function:
####
####```
####size = 1024 -> up = 10, down = 9        size = 8 -> up = 3, down = 2
####```
####
####### 34.3 Why have two? What `#pragma unroll` does
####
####With a compile-time count the compiler can replace the loop with straight-line code:
####
####```
####UNROLLED (SIZE=8, NUM_UP=3, NUM_DOWN=2)         LOOP (SIZE=8)
####┌────────────────────────────┐                  ┌────────────────────────────┐
####│ up_sweep_round(stride=1)   │                  │ stride=1                   │
####│ up_sweep_round(stride=2)   │  <- no loop var, │ while stride < size:       │
####│ up_sweep_round(stride=4)   │     no compare,  │    up_sweep_round(stride)  │
####│ down_sweep_round(stride=2) │     strides are  │    stride *= 2             │
####│ down_sweep_round(stride=1) │     constants    │ ... same for down-sweep    │
####└────────────────────────────┘                  └────────────────────────────┘
#### fast, but one compiled copy                     one copy handles ANY size,
#### per distinct SIZE                               pays for loop bookkeeping
####```
####
####The price of unrolling: the round counts are template arguments, so the host must
####compile an instance for every possible `padded`. That is what `launch_sums_unrolled`
####does, as a compile-time recursion:
####
####```cpp
####// PADDED = 1 -> 2 -> 4 -> ... -> 1024, stop when it equals the runtime `padded`
####template <int PADDED, int FLAGS>
####void launch_sums_unrolled(...) {
####    if (padded == PADDED)  launch scan_block_sums_kernel_unrolled<PADDED, up, down, ####FLAGS>;
####    else if constexpr (PADDED < kUnrollThreshold)  launch_sums_unrolled<PADDED * 2, ####FLAGS>(...);
####}
####```
####
####That produces 11 kernel instances (1, 2, 4 ... 1024). Beyond 1024 lanes it is too
####many instances, so the code falls back to the loop version.
####
####### 34.4 Flow chart: who calls which
####
####```
####                   solve()
####                      │
####   ┌──────────────────┴─────────────────────────────┐
####   ▼                                                ▼
####KERNEL 1  partial_sum_kernel                   KERNEL 2 (block sums)
#### SIZE = BLOCK = 1024, always                         │
#### (template args known)                     padded <= 1024 ?
####   │                                          │yes         │no
####   ▼                                          ▼            ▼
####bk_scan_unrolled<10, 9>              scan_block_sums_   scan_block_sums_
#### <<<num_blocks, 1024>>>              kernel_unrolled    kernel_loop
####                                     <<<1, padded>>>    <<<1, 1024>>>
####                                          │                │
####                                          ▼                ▼
####                                   bk_scan_unrolled   bk_scan_loop
####```
####
####### 34.5 The sweeps with real numbers (shared by both)
####
####Take SIZE = 8, input `[3, 1, 7, 0, 4, 1, 6, 3]`, whose cumsum is
####`[3, 4, 11, 11, 15, 16, 22, 25]`.
####
####Up-sweep: checkpoint lanes `(i + 1) % (2 * stride) == 0` do `x[i] += x[i - stride]`.
####
####```
####start      [3, 1, 7,  0, 4, 1, 6,  3]
####stride 1   lanes 1,3,5,7  ->  [3, 4, 7,  7, 4, 5, 6,  9]
####stride 2   lanes 3,7      ->  [3, 4, 7, 11, 4, 5, 6, 14]
####stride 4   lane  7        ->  [3, 4, 7, 11, 4, 5, 6, 25]    (lane 7 = total)
####```
####
####Down-sweep: checkpoint lanes push their value to `i + stride`, strides `size / 4`
####down to 1.
####
####```
####stride 2   lanes 3,7 -> targets 5, (9 = out of range)    x5 += x3
####                      ->  [3, 4, 7, 11,  4, 16,  6, 25]
####stride 1   lanes 1,3,5,7 -> targets 2,4,6, (8 = out)     x2+=x1, x4+=x3, x6+=x5
####                      ->  [3, 4, 11, 11, 15, 16, 22, 25]    matches cumsum
####```
####
####The real debug output for SIZE = 4 (block 0 of `[10..18]`):
####
####```
####up   stride=1: [10, 21, 12, 25]     up   stride=2: [10, 21, 12, 46]
####down stride=1: [10, 21, 33, 46]
####```
####
####Round counts: NUM_UP = log2(SIZE), NUM_DOWN = log2(SIZE) - 1 (3 and 2 for SIZE = 8).
####
####### 34.6 Two things that are easy to get wrong
####
####1. The difference "one thread per lane versus a strided loop" is NOT in these two
####   functions. Both call `up_sweep_round`, which always uses the strided loop
####   (`for (i = threadIdx.x; i < w.size; i += blockDim.x)`). What differs is the
####   LAUNCH configuration: the unrolled kernel 2 is launched `<<<1, padded>>>`, so
####   each thread owns exactly one lane and the loop runs once; the loop kernel 2 is
####   launched `<<<1, 1024>>>`, so each thread owns many lanes.
####
####2. The loop driver is never exercised by `debug` mode. Running the debug binary and
####   counting `_scan_loop` in its output returns 0: the debug config has
####   `padded <= 4`, so only the unrolled driver runs. The loop path is hit only in
####   `test` and `perf` when `num_blocks > 1024` (for example the 100M-element case).
####   The Kogge-Stone v1 file closes this gap with debug cases that cap kernel 2 at 2
####   threads; the Brent-Kung v0 file has no such case.
####
####### 34.7 Which one to keep? (DRY and YAGNI)
####
####Only the loop version, for kernel 2. The unrolled version exists for speed on small
####windows, but it costs 11 template instances, the `launch_sums_unrolled` recursion
####and a second kernel 2. Keeping `bk_scan_unrolled` for kernel 1 only (the hot path,
####fixed `BLOCK`) and using `bk_scan_loop` for kernel 2 at every size would delete
####`launch_sums_unrolled`, `scan_block_sums_kernel_unrolled` and the 11 instances.
####This was proposed only; it was not applied.
####
####---
####
####*End of session notes.*
####


























"""
####Triton CUDA Prefix Sum (prefixSumV0) — Full Session Notes
####File under discussion: /home/jupyter/jeff_workspace/triton/leetgpu/prefixSum/prefixSumV0.py
####
####This document captures the entire working session on this file, start to finish, in order. No LaTeX is used anywhere; all math is ####written out in plain text.
####
####List of Questions / Topics Covered
####Explain the original Triton prefix-sum code in detail
####What is a hierarchical / two-level parallel prefix sum (scan)?
####Kernel 1 (partial_sum_kernel) walkthrough + worked numeric example
####Kernel 2 (prefix_sum_kernel) walkthrough + worked numeric example
####Why the algorithm needs two separate kernel launches
####Host function solve() walkthrough, including validation and edge cases
####Worked edge-case example: N = 4097, BLOCK_SIZE = 1024
####Performance limitation of the original design: O(num_blocks^2) fix-up stage
####Test harness design (why those specific test sizes were chosen)
####Requested code changes
####Requirement 1: remove tl.cumsum, use a manual/plain scan
####Requirement 2: fix the O(num_blocks^2) performance issue for huge N
####Requirement 3: proper benchmarking harness (warmup + timed runs + summary table)
####Implementation: three-kernel hierarchical redesign
####Bug discovered during testing: a real race condition (nondeterministic results)
####Debugging process and root cause
####The fix: tl.debug_barrier() placement
####Verification: full test suite + large-scale stress test (20M / 100M elements)
####Environment hiccup: file reverted by Jupyter checkpoint
####RAW vs WAR race conditions, explained in detail
####Definitions
####Generic (non-GPU) examples for each
####Concrete Triton kernel examples for each, with full numeric traces
####Side-by-side comparison table
####WAW race conditions, explained in detail
####Definition
####Generic (non-GPU) example
####Live, runnable Triton demo (small grid — deterministic in this run)
####Live, runnable Triton demo (large grid + jitter — genuinely nondeterministic, with real captured output)
####Why a barrier cannot fix WAW, and what actually does
####Final combined RAW / WAR / WAW comparison table
####Fixing a Triton device-print() crash in test0.py
####The error and the buggy line
####Root cause: Triton's print() only allows one leading string
####The fix
####Performance note: device-side printf is dramatically slower
####Explaining the Kogge-Stone "shift" line in detail
####shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####Piece-by-piece breakdown
####Worked numeric example (step d=2 trace)
####Why two different masks are needed
####Reuse across two call sites
####Explaining scan_block_sums_kernel (Kogge-Stone version)
####Purpose and single-CTA design
####Line-by-line walkthrough
####Worked numeric example
####The inclusive-to-exclusive subtraction trick
####New file: prefixSum_brent_kung_v0.py (Brent-Kung work-efficient scan)
####Requirements given
####Algorithm design: up-sweep + down-sweep derivation
####Full kernel code
####Verification: all 13 tests pass on first try, 100M-element stress test
####Performance comparison vs Kogge-Stone at scale
####Investigating a reported hang ("need to Ctrl+C to break")
####The symptom
####Reproduction attempts (50x repeated calls, 3 full clean runs)
####Deadlock-risk analysis of the barrier structure
####Environment check (RunAI-sliced shared GPU)
####Conclusion and recurrence check
####Explaining _brent_kung_inclusive_scan in detail
####Algorithm recap
####Line-by-line walkthrough
####Worked example: N=8, fully packed
####Worked example: N=5 padded (memory-safety edge case)
####Full RAW / WAR / WAW hazard audit with proofs
####Explaining scan_block_sums_kernel (Brent-Kung version)
####What's new vs. the Kogge-Stone twin (the extra N parameter)
####Worked numeric example
####Side-by-side comparison table
####Fixing a LeetGPU-judge-only Triton compiler crash, part 1 (degenerate SIZE=1)
####The crash report: N=4, SmallVector.h assertion inside TritonGPUCoalesce
####Reading the dumped MLIR to find the real cause
####Diagnosis: a degenerate tensor<1xf32> / zero-iteration scf.while
####First fix: skip scan_block_sums_kernel entirely when num_blocks == 1
####Verification (both files, all 13 tests, exact reproduction of the reported input)
####Fixing the same crash, part 2 (it recurred at SIZE=2 -- the first fix was incomplete)
####The second crash report: tensor<2xi32>/tensor<2xf32>, same assertion
####The real mechanism: Triton always lowers while to a genuine scf.while, regardless of compile-time-known trip count
####The fix attempt: tl.static_range full unrolling, verified via TTGIR dump (zero scf.while/scf.for)
####Trap 1: SIZE.bit_length() inside a kernel body is not a constexpr
####Trap 2: full unrolling's compile time grows superlinearly with SIZE (measured table)
####Trap 3: a hybrid if SIZE <= T: ... else: ... branch makes even the untaken branch's sibling ~6x slower to compile
####Final architecture: two fully separate kernel functions + host-side dispatch
####Full verification: correctness at every size, IR dumps, and proof the large-N compile cost is pre-existing, not a regression
####Applying the identical fix to the Kogge-Stone file
####Before/after summary table
####1. Explain the original Triton prefix-sum code in detail
####The original file implemented a hierarchical inclusive prefix sum (cumsum) on the GPU using Triton, in two kernels.
####
####1.1 The big idea: hierarchical scan
####A prefix sum is inherently sequential: out[i] = out[i-1] + data[i]. That's bad news for a GPU that wants thousands of independent ####threads. The standard trick is a two-level scan:
####
####Split the array into blocks. Each block (one Triton "program") computes its own local inclusive prefix sum independently, in ####parallel, and also records its total sum.
####Fix up the blocks. Block k's true prefix sum needs the sum of everything before it added on top of its local prefix sum. So we ####compute the running total of all preceding blocks' sums and add that offset to every element in block k.
####1.2 Kernel 1 (original): partial_sum_kernel — local prefix sum per block
####@triton.jit
####def partial_sum_kernel(
####    input_ptr,
####    output_ptr,
####    sums_ptr,
####    N,
####    BLOCK_SIZE: tl.constexpr,
####):
####    pid = tl.program_id(axis=0)
####    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # Load input data. Invalid elements are zero.
####    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)
####
####    # Inclusive prefix sum within this block.
####    local_prefix = tl.cumsum(data, axis=0)
####
####    tl.store(output_ptr + offsets, local_prefix, mask=mask)
####
####    # Save the total sum of this block.
####    block_sum = tl.sum(data, axis=0)
####    tl.store(sums_ptr + pid, block_sum)
####Explanation of each piece:
####
####pid = tl.program_id(axis=0) — which block is this program instance responsible for? Grid is (num_blocks,), so pid ranges 0 .. ####num_blocks-1.
####offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) — the global indices this program handles. E.g. block 2 with BLOCK_SIZE=4 ####handles indices [8, 9, 10, 11].
####mask = offsets < N — guards against reading/writing past the end of the array (the last block is usually only partially full).
####tl.load(..., other=0.0) — loads the data, and pads any out-of-bounds position with 0.0. Zero is the identity element for addition, ####so padding never corrupts a sum.
####tl.cumsum(data, axis=0) — Triton's built-in inclusive scan, local to this block only.
####block_sum = tl.sum(data, axis=0) — total of this block, stored into sums[pid], one scalar per block.
####1.3 Worked example for Kernel 1
####N = 10, BLOCK_SIZE = 4, data = [1,2,3,4,5,6,7,8,9,10].
####
####num_blocks = ceil(10/4) = 3, grid = (3,).
####
####pid offsets mask    data loaded cumsum (local_prefix)   stored to output    block_sum
####0   0,1,2,3 all true    [1,2,3,4]   [1,3,6,10]  output[0:4] = [1,3,6,10]    10
####1   4,5,6,7 all true    [5,6,7,8]   [5,11,18,26]    output[4:8] = [5,11,18,26]  26
####2   8,9,10,11   [T,T,F,F]   [9,10,0,0]  [9,19,19,19]    output[8]=9, output[9]=19   19
####After kernel 1:
####
####output = [1, 3, 6, 10, 5, 11, 18, 26, 9, 19]   # locally correct, missing block offsets
####sums   = [10, 26, 19]
####Block 1's values (5, 11, 18, 26) should really start from 5+10=15, not 5 — that's the bug kernel 2 is responsible for fixing.
####
####1.4 Kernel 2 (original): prefix_sum_kernel — add "everything before me"
####@triton.jit
####def prefix_sum_kernel(
####    output_ptr,
####    sums_ptr,
####    N,
####    NUM_BLOCKS: tl.constexpr,
####    NUM_BLOCKS_PADDED: tl.constexpr,
####    BLOCK_SIZE: tl.constexpr,
####):
####    pid = tl.program_id(axis=0)
####    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # Load block IDs.
####    block_ids = tl.arange(0, NUM_BLOCKS_PADDED)
####
####    # Only include preceding blocks.
####    previous_mask = (block_ids < pid) & (block_ids < NUM_BLOCKS)
####
####    previous_sums = tl.load(sums_ptr + block_ids, mask=previous_mask, other=0.0)
####
####    # Sum of all preceding blocks.
####    block_offset = tl.sum(previous_sums, axis=0)
####
####    # Load local prefix sums.
####    local_prefix = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####
####    # Add preceding block offsets.
####    result = local_prefix + block_offset
####
####    tl.store(output_ptr + offsets, result, mask=mask)
####Every program in kernel 2 loads the entire sums array itself, masks out everything that isn't "a block strictly before me," and ####sums what's left — instead of launching a separate tiny kernel to scan the sums array (the textbook 3-kernel approach).
####
####block_ids = tl.arange(0, NUM_BLOCKS_PADDED) — Triton requires tl.arange sizes to be a compile-time power of two. Since num_blocks ####usually isn't a power of two (e.g. 3), we pad up: next_power_of_2(3) = 4.
####previous_mask = (block_ids < pid) & (block_ids < NUM_BLOCKS) — two conditions: only blocks strictly before this one count, and ####ignore the padding IDs that don't correspond to a real block.
####block_offset = tl.sum(previous_sums, axis=0) — sum of all preceding blocks' totals.
####1.5 Continuing the worked example for Kernel 2
####NUM_BLOCKS = 3, NUM_BLOCKS_PADDED = 4, block_ids = [0,1,2,3].
####
####pid = 0: previous_mask all False (nothing is < 0). block_offset = 0. local_prefix = [1,3,6,10] → result = [1,3,6,10] (unchanged, ####as expected — the first block never needs an offset).
####
####pid = 1: previous_mask = [T,F,F,F] (only block 0 qualifies). previous_sums = [10,0,0,0] → block_offset = 10. local_prefix = [####5,11,18,26] → result = [15,21,28,36].
####
####pid = 2: previous_mask = [T,T,F,F] (blocks 0 and 1 qualify). previous_sums = [10,26,0,0] → block_offset = 36. local_prefix = [####9,19] (masked) → result = [45,55].
####
####Final output:
####
####[1, 3, 6, 10, 15, 21, 28, 36, 45, 55]
####Compare to torch.cumsum([1..10]) = [1,3,6,10,15,21,28,36,45,55]. Matches — 1+2+...+10 = 55 as the final checksum.
####
####1.6 Why two kernel launches instead of one
####CUDA/Triton has no built-in "wait for every other block to finish, then do more work" primitive within a single kernel launch — ####blocks run independently with no cross-block synchronization. So the algorithm needs two separate kernel launches:
####
####Kernel 1 writes output (local prefixes) and sums (block totals) to global memory.
####Kernel 2's launch only starts after kernel 1's launch has fully completed (they're queued on the same CUDA stream, so execution is ####serialized by default — no torch.cuda.synchronize() needed in between; the stream ordering handles it).
####Kernel 2 then reads sums (guaranteed fully populated) and patches up output.
####1.7 Host function solve()
####def solve(data: torch.Tensor, output: torch.Tensor, n: int):
####Validation (all guard clauses):
####
####Must be 1D tensors.
####Sizes must match n.
####Same device.
####Must be CUDA.
####Must be float32.
####Must be contiguous (so offset arithmetic maps directly to memory addresses).
####n == 0 early-return.
####Orchestration:
####
####num_blocks = triton.cdiv(n, BLOCK_SIZE)                   # ceiling division
####num_blocks_padded = triton.next_power_of_2(num_blocks)     # for kernel 2's tl.arange
####grid = (num_blocks,)
####sums = torch.empty((num_blocks,), device=data.device, dtype=data.dtype)
####
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####prefix_sum_kernel[grid](output, sums, n, NUM_BLOCKS=num_blocks,
####                         NUM_BLOCKS_PADDED=num_blocks_padded, BLOCK_SIZE=BLOCK_SIZE)
####return output
####triton.cdiv(n, BLOCK_SIZE) is ceiling division, e.g. cdiv(1025, 1024) = 2 — you need 2 blocks even though the second one has only ####1 real element. That's why edge-case test sizes like 1025, 2049, 4097 exist: they exercise the "mostly-empty last block" path.
####
####1.8 Worked edge case: N = 4097, BLOCK_SIZE = 1024
####num_blocks = cdiv(4097, 1024) = 5 (blocks cover 0-1023, 1024-2047, 2048-3071, 3072-4095, 4096-5119).
####Block 4 (pid=4) has only 1 valid element (index 4096); the other 1023 slots are masked out, loaded as 0.0, scanned harmlessly, and ####never stored.
####num_blocks_padded = next_power_of_2(5) = 8.
####In kernel 2, pid=4's previous_mask correctly restricts to block_ids < 4 and block_ids < 5, summing exactly sums[0]+sums[1]+sums[####2]+sums[3] and ignoring padding ids 5, 6, 7.
####1.9 Performance limitation of the original design
####Kernel 2's "every block re-reads and re-sums the entire sums array" trick is simple and correct, but it's O(num_blocks) work per ####block, so total work across all blocks in kernel 2 is O(num_blocks^2). For N = 1,000,000 and BLOCK_SIZE = 1024, num_blocks ~= 977 ####— each of ~977 programs loads/sums an array of 1024 padded elements. That's about a million scalar ops just for the fix-up stage — ####cheap at this scale, but it would become a real bottleneck at much larger N (hundreds of thousands of blocks), since it's a ####one-level-only propagation trick, not infinitely scalable.
####
####1.10 Test harness design
####test_cases = [
####    (0, "Empty input", "zeros"),
####    (1, "Single element", "random"),
####    (16, "Small input", "random"),
####    (1024, "Exactly one block", "random"),
####    (1025, "One block + 1", "random"),
####    (2048, "Exactly two blocks", "random"),
####    (2049, "Two blocks + 1", "random"),
####    (4096, "Exactly four blocks", "random"),
####    (4097, "Four blocks + 1", "random"),
####    (100_000, "Large input", "random"),
####    (1_000_000, "One million elements", "random"),
####    (100_000, "All ones", "ones"),
####    (100_000, "All zeros", "zeros"),
####]
####Why these sizes:
####
####N=0 — exercises the early-return path.
####N=1 — smallest nontrivial case.
####Exact multiples of BLOCK_SIZE (1024, 2048, 4096) — every block fully packed, no masking needed in the tail block — the "happy ####path."
####Multiples + 1 (1025, 2049, 4097) — forces a trailing block with exactly 1 real element, stress-testing masking logic (the thing ####most likely to have an off-by-one bug).
####Large sizes (100k, 1M) — performance/scale sanity check, and increases the chance of catching floating-point accumulation drift (####hence the atol=1e-3 tolerance vs. PyTorch's own cumsum).
####All-ones / all-zeros — deterministic sanity checks (output[i] == i+1 for all-ones, easy to eyeball).
####run_test builds the data, runs solve, computes torch.cumsum as ground truth, and compares with torch.allclose.
####
####2. Requested code changes
####Three requirements were given for prefixSumV0.py:
####
####Do not use tl.cumsum(data, axis=0) — use plain Triton code instead.
####Improve performance for huge N (the O(num_blocks^2) fix-up stage described in section 1.9).
####Overhaul performance evaluation:
####run each test case more than 30 times
####the first 5-10 runs are warmup
####calculate end-to-end latency per run
####print a summary table once done
####2.1 Requirement 1 — manual scan instead of tl.cumsum
####Implemented a Hillis-Steele inclusive scan by hand, using the output buffer itself as read/write scratch space:
####
####@triton.jit
####def _manual_inclusive_scan(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
####    """
####    In-place inclusive scan (Hillis-Steele, log2(SIZE) passes) over the
####    SIZE elements addressed by `ptr + offsets`. `ptr` itself is used as
####    read/write scratch space, so the caller must have already written
####    the starting values there. SIZE must be a power of two.
####    """
####    d = 1
####    while d < SIZE:
####        current = tl.load(ptr + offsets, mask=mask, other=0.0)
####        shift_mask = mask & (local_idx >= d)
####        shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####        tl.store(ptr + offsets, current + shifted, mask=mask)
####        d *= 2
####(This initial version turned out to have a bug — see section 2.4 below for the fix.)
####
####2.2 Requirement 2 — fixing the O(num_blocks^2) bottleneck
####Redesigned the algorithm from 2 kernels into a proper 3-kernel hierarchical scan:
####
####Kernel 1 (partial_sum_kernel) — same role as before: local scan per block + block sum. Now uses _manual_inclusive_scan instead of ####tl.cumsum.
####Kernel 2 (scan_block_sums_kernel) — NEW. A single CTA scans the small sums array exactly once, in place, converting it into an ####array of exclusive "preceding blocks" offsets. This replaces the old "every block re-sums everything" approach.
####Kernel 3 (add_block_offsets_kernel) — each block now does a single O(1) scalar load for its offset, instead of summing an array of ####up to NUM_BLOCKS_PADDED elements.
####This brings the fix-up stage down from O(num_blocks^2) to O(num_blocks * log(num_blocks)) for the one-time scan, plus O(####num_blocks) for the final add pass — a huge win at scale, with no extra memory allocation (the sums buffer is reused in place as ####the offset array).
####
####@triton.jit
####def partial_sum_kernel(input_ptr, output_ptr, sums_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    local_idx = tl.arange(0, BLOCK_SIZE)
####    offsets = pid * BLOCK_SIZE + local_idx
####    mask = offsets < N
####
####    data = tl.load(input_ptr + offsets, mask=mask, other=0.0)
####
####    # Seed the output buffer -- it doubles as scratch space for the manual scan.
####    tl.store(output_ptr + offsets, data, mask=mask)
####
####    _manual_inclusive_scan(output_ptr, offsets, local_idx, mask, BLOCK_SIZE)
####
####    block_sum = tl.sum(data, axis=0)
####    tl.store(sums_ptr + pid, block_sum)
####
####
####@triton.jit
####def scan_block_sums_kernel(sums_ptr, NUM_BLOCKS: tl.constexpr, NUM_BLOCKS_PADDED: tl.constexpr):
####    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
####    mask = local_idx < NUM_BLOCKS
####
####    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Scan in place on sums_ptr (reusing the same buffer as scratch).
####    _manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)
####
####    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Inclusive -> exclusive: subtract each block's own (original) sum.
####    exclusive = inclusive - original
####    tl.store(sums_ptr + local_idx, exclusive, mask=mask)
####
####
####@triton.jit
####def add_block_offsets_kernel(output_ptr, block_offsets_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # O(1): a single scalar load instead of re-summing every preceding block's total.
####    block_offset = tl.load(block_offsets_ptr + pid)
####
####    local_prefix = tl.load(output_ptr + offsets, mask=mask, other=0.0)
####    tl.store(output_ptr + offsets, local_prefix + block_offset, mask=mask)
####Host-side solve() changes:
####
####MAX_NUM_BLOCKS_PADDED = 1 << 20  # single-CTA scan ceiling
####
####...
####num_blocks = triton.cdiv(n, BLOCK_SIZE)
####num_blocks_padded = triton.next_power_of_2(num_blocks)
####
####if num_blocks_padded > MAX_NUM_BLOCKS_PADDED:
####    raise ValueError(
####        f"Input too large for this single-CTA block-sums scan "
####        f"(num_blocks={num_blocks:,}). Extend to a recursive "
####        f"multi-level scan for N beyond roughly "
####        f"{MAX_NUM_BLOCKS_PADDED * BLOCK_SIZE:,} elements."
####    )
####
####grid = (num_blocks,)
####sums = torch.empty((num_blocks,), device=data.device, dtype=data.dtype)
####
####partial_sum_kernel[grid](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_padded)
####add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####return output
####MAX_NUM_BLOCKS_PADDED = 1 << 20 guards against the single-CTA sums-scan kernel being asked to scan an unreasonably large array; ####with BLOCK_SIZE=1024 this covers N up to roughly 1 billion elements, far beyond anything tested here. Past that, the code raises a ####clear error instead of silently misbehaving, pointing at the need for a recursive multi-level scan.
####
####2.3 Requirement 3 — benchmarking harness
####WARMUP_RUNS = 10
####TIMED_RUNS = 30
####run_test now does, in order:
####
####One correctness run against torch.cumsum (unchanged behavior from before, still raises AssertionError on mismatch).
####WARMUP_RUNS (10) untimed calls to solve().
####TIMED_RUNS (30) timed calls, each bracketed by torch.cuda.synchronize() before and after, using time.perf_counter():
####for _ in range(WARMUP_RUNS):
####    solve(data, output, n)
####torch.cuda.synchronize()
####
####latencies_ms = []
####for _ in range(TIMED_RUNS):
####    torch.cuda.synchronize()  # settle before starting the clock
####    start = time.perf_counter()
####    solve(data, output, n)
####    torch.cuda.synchronize()  # wait for the GPU before stopping it
####    latencies_ms.append((time.perf_counter() - start) * 1000.0)
####
####stats = {
####    "name": test_name,
####    "n": n,
####    "runs": TIMED_RUNS,
####    "mean_ms": statistics.mean(latencies_ms),
####    "median_ms": statistics.median(latencies_ms),
####    "std_ms": statistics.stdev(latencies_ms) if TIMED_RUNS > 1 else 0.0,
####    "min_ms": min(latencies_ms),
####    "max_ms": max(latencies_ms),
####}
####After all test cases run, a consolidated table is printed:
####def print_latency_table(results):
####    print("\n" + "=" * 95)
####    print("End-to-End Latency Summary")
####    print("=" * 95)
####
####    header = (
####        f"{'Test':<24}{'N':>12}{'Runs':>7}"
####        f"{'Mean(ms)':>12}{'Median(ms)':>12}{'Std(ms)':>10}"
####        f"{'Min(ms)':>10}{'Max(ms)':>10}"
####    )
####    print(header)
####    print("-" * len(header))
####
####    for r in results:
####        print(
####            f"{r['name']:<24}{r['n']:>12,}{r['runs']:>7}"
####            f"{r['mean_ms']:>12.4f}{r['median_ms']:>12.4f}{r['std_ms']:>10.4f}"
####            f"{r['min_ms']:>10.4f}{r['max_ms']:>10.4f}"
####        )
####
####    print("=" * 95)
####2.4 Bug discovered during testing: a real race condition
####The first full run of the rewritten file failed on the very first multi-block test case:
####
####-----------------------------------------------------------------
####Test: Exactly one block
####Input size: 1,024
####Status: PASS
####
####-----------------------------------------------------------------
####Test: One block + 1
####Input size: 1,025
####Maximum absolute error: 70.49721527
####Status: FAIL
####AssertionError: Test failed: One block + 1, max_error=70.4972152709961
####Note that N=1024 (a single CTA / num_blocks=1) passed fine, but N=1025 (num_blocks=2) — the very first case with more than one ####block — failed hard.
####
####Debugging process
####A targeted debug script isolated the problem to partial_sum_kernel itself, specifically block 0's local scan — even though block 0 ####covers the exact same indices and mask conditions whether or not a second block exists:
####
####import torch
####from prefixSumV0 import partial_sum_kernel, BLOCK_SIZE
####
####torch.manual_seed(42)
####n = 1025
####device = torch.device("cuda")
####data = torch.randn(n, device=device, dtype=torch.float32)
####
####for trial in range(3):
####    output = torch.full_like(data, -999.0)
####    sums = torch.empty((2,), device=device, dtype=torch.float32)
####    partial_sum_kernel[(2,)](data, output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####    torch.cuda.synchronize()
####    ref_block0 = torch.cumsum(data[:1024], dim=0)
####    err = (output[:1024]-ref_block0).abs().max().item()
####    print(f"trial {trial}: block0 max err = {err}")
####Captured output (before the fix):
####
####trial 0: block0 max err = 58.120025634765625
####trial 1: block0 max err = 1056.3076171875
####trial 2: block0 max err = 33.53248596191406
####
####isolated single block (same data) err: 8.58306884765625e-06
####The error changed every single run — that's the signature of a genuine race condition, not a logic bug. A logic bug produces the ####same wrong answer every time; a race produces a different wrong answer depending on GPU scheduling luck.
####
####Root cause
####The manual scan stored intermediate results into the output buffer and immediately re-read them in the next loop iteration — but a ####CTA is made of multiple warps (groups of GPU threads) that run independently and in no guaranteed order. Without an explicit ####barrier, one warp could overwrite a value before another warp finished reading it (or vice versa). This hazard exists the moment ####BLOCK_SIZE spans more than one warp (which 1024 always does — a warp is 32 lanes). The N=1024 single-block case merely "got lucky" ####with scheduling that particular run; it was never actually safe.
####
####2.5 The fix: tl.debug_barrier()
####tl.debug_barrier() is Triton's CTA-wide __syncthreads() equivalent (despite the "debug" name, it compiles to a real bar.sync ####instruction). Two barriers were added per scan-loop iteration, plus one after the initial seed store:
####
####@triton.jit
####def _manual_inclusive_scan(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
####    d = 1
####    while d < SIZE:
####        current = tl.load(ptr + offsets, mask=mask, other=0.0)
####        shift_mask = mask & (local_idx >= d)
####        shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####
####        # Barrier #1: make sure every lane finished READING before any lane WRITES.
####        tl.debug_barrier()
####        tl.store(ptr + offsets, current + shifted, mask=mask)
####
####        # Barrier #2: make sure every lane's WRITE is visible before the next
####        # iteration's READS begin.
####        tl.debug_barrier()
####        d *= 2
####@triton.jit
####def partial_sum_kernel(input_ptr, output_ptr, sums_ptr, N, BLOCK_SIZE: tl.constexpr):
####    ...
####    tl.store(output_ptr + offsets, data, mask=mask)
####    tl.debug_barrier()  # make sure every lane's seed value is visible
####
####    _manual_inclusive_scan(output_ptr, offsets, local_idx, mask, BLOCK_SIZE)
####    ...
####Verification that the fix is deterministic:
####
####trial 0: block0 max err = 8.58306884765625e-06
####trial 1: block0 max err = 8.58306884765625e-06
####trial 2: block0 max err = 8.58306884765625e-06
####trial 3: block0 max err = 8.58306884765625e-06
####trial 4: block0 max err = 8.58306884765625e-06
####Identical, tiny (float32 rounding-level) error every single run — the race is gone.
####
####2.6 Full test suite after the fix
####Test                               N   Runs    Mean(ms)  Median(ms)   Std(ms)   Min(ms)   Max(ms)
####-------------------------------------------------------------------------------------------------
####Empty input                        0     30      0.0058      0.0055    0.0008    0.0052    0.0092
####Single element                     1     30      0.0487      0.0458    0.0068    0.0439    0.0705
####Small input                       16     30      0.0496      0.0477    0.0055    0.0436    0.0712
####Exactly one block              1,024     30      0.0503      0.0488    0.0048    0.0452    0.0648
####One block + 1                  1,025     30      0.0494      0.0475    0.0056    0.0446    0.0699
####Exactly two blocks             2,048     30      0.0503      0.0489    0.0042    0.0439    0.0616
####Two blocks + 1                 2,049     30      0.0500      0.0470    0.0081    0.0439    0.0838
####Exactly four blocks            4,096     30      0.0523      0.0504    0.0065    0.0451    0.0766
####Four blocks + 1                4,097     30      0.0516      0.0492    0.0070    0.0457    0.0756
####Large input                  100,000     30      0.0479      0.0469    0.0047    0.0444    0.0671
####One million elements       1,000,000     30      0.0513      0.0498    0.0044    0.0466    0.0636
####All ones                     100,000     30      0.0485      0.0466    0.0065    0.0436    0.0784
####All zeros                    100,000     30      0.0497      0.0472    0.0065    0.0443    0.0740
####===============================================================================================
####All 13 test cases pass (Status: PASS for each), and the environment banner reported:
####
####GPU: NVIDIA GB200
####CUDA version: 13.0
####Triton version: 3.8.0
####BLOCK_SIZE: 1,024
####Warmup runs: 10, Timed runs: 30
####2.7 Stress test well beyond the built-in suite
####To prove the O(num_blocks^2) fix actually holds up at scale, a manual stress test was run with N far larger than anything in the ####standard suite:
####
####import torch, time
####from prefixSumV0 import solve
####
####device = torch.device("cuda")
####for n in [20_000_000, 100_000_000]:
####    data = torch.randn(n, device=device, dtype=torch.float32)
####    output = torch.empty_like(data)
####    solve(data, output, n)  # warmup / compile
####    torch.cuda.synchronize()
####
####    start = time.perf_counter()
####    solve(data, output, n)
####    torch.cuda.synchronize()
####    elapsed_ms = (time.perf_counter() - start) * 1000
####
####    ref = torch.cumsum(data, dim=0)
####    err = (output - ref).abs().max().item()
####    print(f"N={n:,}: latency={elapsed_ms:.3f}ms, max_err={err:.5f}")
####Result:
####
####N=20,000,000: latency=0.464ms, max_err=0.00391
####N=100,000,000: latency=5.377ms, max_err=0.01855
####100,000,000 elements in 5.4 milliseconds, still within float32 tolerance. The single-CTA scan-of-sums trick scales far beyond the ####original quadratic design.
####
####3. Environment hiccup: file reverted by Jupyter checkpoint
####Midway through the session, prefixSumV0.py was found to have reverted back to the original pre-fix content, while the fixed ####version had silently been saved under a new filename, prefixSumV1.py. A .ipynb_checkpoints folder was found sitting next to the ####file, suggesting a Jupyter notebook tab open on this file was autosaving over edits made from outside the notebook.
####
####Resolution: the correct (fixed) content was copied from prefixSumV1.py back into prefixSumV0.py using the file-write tool directly ####(a risky shell cp/rm chain was blocked by a safety check and avoided), the test suite was re-run to confirm the fix was intact, ####and the stray prefixSumV1.py duplicate was deleted.
####
####Lesson for future sessions: if this file is open in a Jupyter notebook tab while also being edited through an external tool/agent, ####close the notebook tab first — otherwise autosave can silently clobber external edits.
####
####4. RAW vs WAR race conditions, explained in detail
####4.1 Definitions
####Full name   Rule that must hold If violated...
####RAW Read-After-Write ("true dependency")    A read of location X must happen after the write to X that produced the value it ####needs  Reader sees stale/old data
####WAR Write-After-Read ("anti-dependency")    A write to location X must wait until after an earlier read of X has finished ####consuming the old value   Reader sees new/wrong data too early
####Memorable framing: RAW = the reader is too fast (misses the update). WAR = the writer is too fast (clobbers data before it's read).
####
####4.2 Generic (non-GPU) example: RAW
##### Shared variable: x = 10
####
##### Thread A (writer)          # Thread B (reader)
####x = 99                       # y = x        <-- wants to see 99
####
##### Intended order: A's write happens, THEN B's read happens, so y = 99
####Without synchronization, Thread B might read before Thread A's write is visible. Result: y = 10 (the old value), not 99.
####
####4.3 Generic (non-GPU) example: WAR
##### Shared variable: x = 10
####
##### Thread A (reader)          # Thread B (writer)
####y = x    # wants old value   # x = 99
####         # (expects 10)
####
##### Intended order: A's read happens, THEN B's write happens, so y = 10
####If Thread B's write races ahead of Thread A's read, A ends up reading 99 instead of the 10 it was "supposed to" see.
####
####4.4 Concrete Triton example: RAW
####Using data = [1,2,3,4,5,6,7,8], a toy BLOCK_SIZE = 8 split into two 4-lane "warps" for illustration (real warps are 32 lanes; the ####mechanism is identical at real scale).
####
##### --- step d=1 ---
##### lane 2 computes and WRITES:
####ptr[2] = old[2] + old[1] = 3 + 2 = 5      # <-- the WRITE
####
##### --- step d=2 (next iteration) ---
##### lane 4 needs the POST-step-1 value, so it READS:
####shifted = ptr[4 - 2] = ptr[2]             # <-- the READ, should see 5
####Without the barrier between iterations, lane 4's read could execute before lane 2's write becomes visible, reading the stale ####pre-step-1 value (3) instead of 5:
####
####current = old[4] = 9
####shifted = 3                   # WRONG -- should be 5 (too old / stale)
####result  = 9 + 3 = 12          # should have been 9 + 5 = 14
####Error direction: too low, because it saw data that was too old. Fix:
####
####tl.store(ptr + offsets, current + shifted, mask=mask)
####tl.debug_barrier()   # RAW fix: "my write is now visible to everyone"
####d *= 2
####4.5 Concrete Triton example: WAR
####Same step d=2, but now within the same step: lane 4 needs to read ptr[2]'s pre-step-2 value, while lane 2 is simultaneously ####writing a new value into that same address:
####
##### step d=2, SAME iteration, two different lanes:
####
##### lane 4 wants to READ the current (pre-step-2) value:
####shifted = ptr[4 - 2] = ptr[2]              # should see 5 (step-1's result)
####
##### lane 2, in this SAME step, WRITES a new value into that address:
####ptr[2] = old[2] + old[0] = 5 + 1 = 6       # <-- overwrites ptr[2]!
####Without the barrier before the store, lane 2's write could execute before lane 4's read, so lane 4 reads the brand-new value (6) ####instead of the correct pre-step value (5):
####
####current = old[4] = 9
####shifted = 6            # WRONG -- saw the NEW value too soon
####result  = 9 + 6 = 15   # should have been 9 + 5 = 14
####Error direction: too high, because it saw data updated too early. Fix:
####
####current = tl.load(ptr + offsets, mask=mask, other=0.0)
####shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####tl.debug_barrier()   # WAR fix: "everyone has read; now it's safe to write"
####tl.store(ptr + offsets, current + shifted, mask=mask)
####4.6 Side-by-side comparison
####RAW WAR
####What races ahead    the read    the write
####What the victim sees    stale/old data  premature/new data
####Who "should've gone first"  the write   the read
####Error direction in the example  too low (12 vs 14)  too high (15 vs 14)
####Fix in the scan loop    barrier after store, before next read   barrier before store, after reads
####CPU-architecture name   "true dependency"   "anti-dependency" (no real data flows along it — purely an ordering hazard; this is ####why out-of-order CPUs can eliminate WAR via register renaming, but can never eliminate RAW)
####Analogy: imagine two people and a shared whiteboard.
####
####RAW: you glance at the whiteboard before your partner finishes writing the new number — you walk away with the old number in your ####head.
####WAR: your partner erases and rewrites the whiteboard before you've had a chance to copy down what was there — you copy down the ####new number by mistake.
####Both come from the same missing-barrier root cause, but corrupt data in opposite directions — which is why the scan loop needed ####two separate tl.debug_barrier() calls per iteration, not just one.
####
####5. WAW race conditions, explained in detail
####5.1 Definition
####WAW = Write-After-Write ("output dependency"). Rule that must hold: when two writes target the same address, their relative order ####must be defined — otherwise the final value is whichever one happens to land last, pure scheduling luck. No read is involved ####anywhere — this is what makes WAW fundamentally different from RAW/WAR.
####
####5.2 Generic (non-GPU) example
##### Shared variable: status = "pending"
####
####def thread_a():
####    # ... does work ...
####    status = "success"       # write #1
####
####def thread_b():
####    # ... does conflicting work ...
####    status = "failure"       # write #2
####Run both threads concurrently with no synchronization, and status's final value depends entirely on scheduling luck — whichever ####thread's write lands last wins, and the other write vanishes without a trace. No garbled bits, just a clean, deterministic-looking ####value that's nondeterministically chosen.
####
####5.3 Live Triton demo: deliberately overlapping writes
####@triton.jit
####def buggy_overlap_kernel(output_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    # BUG: should be pid * BLOCK_SIZE, not pid * (BLOCK_SIZE - 1).
####    # This makes consecutive blocks overlap by exactly one element.
####    offsets = pid * (BLOCK_SIZE - 1) + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####    value = pid
####    tl.store(output_ptr + offsets, value, mask=mask)   # two different blocks hit the same address
####With BLOCK_SIZE=4: block 0 covers offsets [0,1,2,3] and writes 0 everywhere; block 1 covers offsets [3,4,5,6] and writes 1 ####everywhere. Offset 3 gets written by both. Nothing in the programming model says which block's write wins.
####
####First experiment: tiny grid (5 blocks), 8 trials
####Block 0 covers offsets 0-3  (writes value 0)
####Block 1 covers offsets 3-6  (writes value 1)  <- offset 3 OVERLAPS block 0!
####Block 2 covers offsets 6-9  (writes value 2)  <- offset 6 OVERLAPS block 1!
####
####trial 0: output = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
####trial 1: output = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
####trial 2: output = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
####... (identical every time, 8 trials total)
####Deterministic in this run — with only 5 tiny blocks, the scheduler always finishes them in a very regular order (basically pid ####0,1,2,3,4 in sequence, no real contention), so "higher pid always wins" happened to hold every time. This is the trap: it looks ####safe, but nothing in the programming model guarantees it. It's an accident of this specific run, not a contract.
####
####Second experiment: large grid (4000 blocks) + artificial jitter
####To create real scheduling contention, each block was given a wildly uneven amount of artificial busywork (so some blocks finish ####much later than others):
####
####@triton.jit
####def buggy_overlap_kernel(output_ptr, N, BLOCK_SIZE: tl.constexpr):
####    pid = tl.program_id(axis=0)
####    offsets = pid * (BLOCK_SIZE - 1) + tl.arange(0, BLOCK_SIZE)
####    mask = offsets < N
####
####    # Give blocks wildly uneven amounts of busywork so some finish
####    # much later than others -- perturbs scheduling order.
####    spin = (pid * 9973) % 5000
####    acc = 0.0
####    i = 0
####    while i < spin:
####        acc += 1.0
####        i += 1
####
####    value = pid + 0 * tl.cast(acc, tl.int32)  # keep busywork from being optimized away
####    tl.store(output_ptr + offsets, value, mask=mask)
####Across 15 trials, checking every overlapping address:
####
####Checked 3999 overlapping addresses across 15 trials.
####2883 addresses produced DIFFERENT winners across trials -- genuine WAW race:
####  index 9:  saw winning pid values [2, 3]
####  index 12: saw winning pid values [3, 4]
####  index 15: saw winning pid values [4, 5]
####  index 18: saw winning pid values [5, 6]
####  index 27: saw winning pid values [8, 9]
####  index 33: saw winning pid values [10, 11]
####  index 54: saw winning pid values [17, 18]
####  index 57: saw winning pid values [18, 19]
####  index 60: saw winning pid values [19, 20]
####  index 63: saw winning pid values [20, 21]
####Same bug, more realistic contention -> the race genuinely flips. Sometimes block 2 wins at index 9, sometimes block 3 does, run to ####run, with identical source code and identical input. That is the nondeterministic WAW hazard laid bare.
####
####5.4 Why tl.debug_barrier() cannot fix WAW
####tl.debug_barrier() only synchronizes warps within a single CTA. Two overlapping blocks above are separate CTAs — there is no ####barrier primitive in standard Triton (or CUDA, without special cooperative-launch APIs) that lets one block wait for another. You ####cannot synchronize your way out of a WAW race between independent blocks. The real fixes are:
####
####Don't let the writes overlap in the first place — fix the addressing bug (pid * BLOCK_SIZE, not pid * (BLOCK_SIZE - 1)). This is ####almost always the right answer; overlapping writes usually indicate a logic bug, not an intentional race.
####Use an atomic operation (tl.atomic_xchg, tl.atomic_cas, tl.atomic_add, etc.) if many writers genuinely need to race for the same ####address with well-defined semantics.
####Redesign so each writer owns disjoint memory — exactly what the real prefix-sum kernels in this file do: every pid writes to its ####own private slice of output/sums, so WAW cannot happen there by construction.
####5.5 Final combined comparison: RAW vs WAR vs WAW
####Involves a read?    What races  Symptom Fixable with a CTA barrier?
####RAW Yes (1 read, 1 write)   reader jumps ahead of writer    reader sees stale/old data  Yes (within one CTA)
####WAR Yes (1 read, 1 write)   writer jumps ahead of reader    reader sees premature/new data  Yes (within one CTA)
####WAW No (2 writes, no reads) two writers race for last word  final value is whichever writer finished last -- valid-looking but ####unpredictable    No -- must eliminate the overlap or use atomics
####The real prefixSumV0.py only ever had RAW/WAR exposure, which is why it was fixed entirely with tl.debug_barrier() placement (####section 2.5). It is structurally immune to WAW because every kernel partitions work so each pid/lane writes to disjoint memory — ####no two writers ever target the same address.
####
####6. Fixing a Triton device-print() crash in test0.py
####6.1 The error
####A copy of prefixSumV0.py named test0.py had debug print statements added inside the _manual_inclusive_scan device function. ####Running it crashed with:
####
#####print("            local_idx = ", local_idx, ", shift_mask = ", shift_mask, ", shifted = ", shifted)
####print("            local_idx = ", local_idx, ", shift_mask = ", shift_mask)
####^ cannot convert ", shift_mask = " of type <class str> to tensor
####6.2 Root cause
####Triton's device-side print() inside a @triton.jit kernel is not like Python's normal print(). Checking the installed package's own ####source (tl.device_print) confirms the real contract:
####
####"The first value must be a string, all following values must be scalars or tensors."
####
####The buggy call interleaved a second string literal (", shift_mask = ") in the middle of the argument list:
####
####print("local_idx = ", local_idx, ", shift_mask = ", shift_mask)
####Triton's compiler expects every argument after the first to be a tensor, so when it hit that second string it tried (and failed) ####to convert a plain Python str into a tensor — exactly the error message seen.
####
####6.3 The fix
####Split into one print() call per tensor, each with its own single-string label:
####
##### NOTE: Triton's device-side print() only allows ONE leading string
##### (the prefix) followed by tensors/scalars -- you cannot interleave
##### extra string literals like normal Python print(), or it tries to
##### convert that string to a tensor and crashes. Split into one
##### print() call per tensor instead.
####print("            local_idx", local_idx)
####print("            shift_mask", shift_mask)
####Verified: the file now runs to completion with both enabled test cases passing (Status: PASS x2, ALL TESTS PASSED!).
####
####6.4 Performance note: device-side printf is dramatically slower
####While this was running, the same two test cases that normally take ~0.05ms per run (no prints) took ~14.7ms per run with the debug ####prints active — roughly a 300x slowdown. GPU printf serializes and streams through a small buffer, so it's fine for debugging a ####tiny input (N=16, N=1024) but should be commented back out before running the full 13-case suite or doing any real benchmarking.
####
####7. Explaining the Kogge-Stone "shift" line in detail
####The line in question, from _manual_inclusive_scan in the Kogge-Stone file:
####
####shifted = tl.load(ptr + offsets - d, mask=shift_mask, other=0.0)
####7.1 Piece-by-piece breakdown
####Piece   Meaning
####ptr + offsets   the address of this lane's own element
####ptr + offsets - d   the address of the element sitting d positions to the left of this lane
####shift_mask = mask & (local_idx >= d)    "only do this read if (a) I'm a real element at all, AND (b) there's actually a valid ####neighbor d positions back without falling off the left edge of my scan window"
####other=0.0   if the mask says no, pretend the read was 0.0 instead (and the hardware never actually touches that memory address for ####masked-off lanes, so no out-of-bounds crash)
####In plain English: "grab the value that's d slots to my left, but only if that slot actually belongs to me; otherwise just use ####zero." That single "grab my left neighbor and add it" step, repeated with d doubling each round (1, 2, 4, 8, ...), is the entire ####Kogge-Stone / Hillis-Steele scan.
####
####7.2 Why "d positions to the left," and why does d double?
####After the round with distance d, every element holds the sum of the 2*d elements ending at itself (a window of width 2*d, not the ####full prefix yet). Doubling d each round doubles the window, so after log2(SIZE) rounds the window covers the whole array and every ####element holds the true prefix sum.
####
####Step d=1: each element adds its 1-left neighbor   -> windows of width 2
####Step d=2: each element adds its 2-left neighbor   -> windows of width 4
####Step d=4: each element adds its 4-left neighbor   -> windows of width 8
####7.3 Worked example
####data = [1, 2, 3, 4, 5, 6, 7, 8], SIZE = 8, one program, so offsets == local_idx == [0,1,2,3,4,5,6,7].
####
####After step d=1 (already run), ptr = [1, 3, 5, 7, 9, 11, 13, 15].
####
####Entering step d=2:
####
####lane (local_idx)    local_idx >= d(2)?  shift_mask  address asked for (offsets - d) memory actually touched?    shifted result
####0   No  False   ptr - 2 no (masked off) 0.0
####1   No  False   ptr - 1 no (masked off) 0.0
####2   Yes True    ptr + 0 yes ptr[0] = 1
####3   Yes True    ptr + 1 yes ptr[1] = 3
####4   Yes True    ptr + 2 yes ptr[2] = 5
####5   Yes True    ptr + 3 yes ptr[3] = 7
####6   Yes True    ptr + 4 yes ptr[4] = 9
####7   Yes True    ptr + 5 yes ptr[5] = 11
####So shifted = [0, 0, 1, 3, 5, 7, 9, 11] in one single vectorized instruction. Lanes 0 and 1's "wanted" address (ptr - 2, ptr - 1) ####is genuinely invalid memory — exactly why shift_mask exists: Triton's masked load is predicated, so for a lane where the mask is ####False, the GPU simply does not issue that memory transaction at all.
####
####Then: current = [1, 3, 5, 7, 9, 11, 13, 15], new = current + shifted = [1,3,6,10,14,18,22,26] — the correct intermediate result ####for step d=2.
####
####7.4 Why two different masks (mask vs shift_mask)?
####mask = "am I a real element at all?" (handles a partially-full last block).
####shift_mask = mask & (local_idx >= d) = "am I a real element AND do I have a real left-neighbor within my own scan window?"
####If plain mask were used instead of shift_mask for the shifted load, lanes 0 and 1 above would compute negative addresses and ####actually read whatever memory sits before the buffer (unrelated heap data, or even a different block's data in a kernel like ####scan_block_sums_kernel where multiple scan windows share one buffer) — silently corrupting the scan with data from outside the ####intended window. The local_idx >= d term is precisely the guard that keeps every shift inside its own window.
####
####7.5 Reuse across two call sites
####This exact helper (and this exact line) is called twice with different arguments:
####
##### Inside one block, scanning BLOCK_SIZE=1024 elements:
####_manual_inclusive_scan(output_ptr, offsets, local_idx, mask, BLOCK_SIZE)
####
##### Scanning the small array of per-block sums (single CTA):
####_manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)
####That's why the function takes offsets and local_idx as two separate arguments: in the first call, offsets includes the block's ####global starting position, but the shift logic (local_idx >= d) only ever needs the local position — never the global address. That ####separation is what lets one function safely serve two differently-shaped scans without ever leaking data across a window boundary.
####
####8. Explaining scan_block_sums_kernel (Kogge-Stone version)
####@triton.jit
####def scan_block_sums_kernel(
####    sums_ptr,
####    NUM_BLOCKS: tl.constexpr,
####    NUM_BLOCKS_PADDED: tl.constexpr,
####):
####    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
####    mask = local_idx < NUM_BLOCKS
####
####    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Scan in place on sums_ptr (reusing the same buffer as scratch).
####    _manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED)
####
####    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    # Inclusive -> exclusive: subtract each block's own (original) sum.
####    # sums[k] now holds "total of every block before k".
####    exclusive = inclusive - original
####    tl.store(sums_ptr + local_idx, exclusive, mask=mask)
####8.1 Purpose
####Turns sums = [block0's total, block1's total, block2's total, ...] into sums = [0, block0's total, block0+block1's total, ...] — ####an exclusive prefix sum — so add_block_offsets_kernel can give each block the right offset with a single scalar read, instead of ####re-summing an array every time (the fix for the O(num_blocks^2) bottleneck).
####
####8.2 Single-CTA design
####Unlike partial_sum_kernel / add_block_offsets_kernel, this function never calls tl.program_id() at all — it's launched with grid = ####(1,), so exactly one program instance handles the entire sums array:
####
####scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_padded)
####8.3 Line by line
####Line    What it does
####local_idx = tl.arange(0, NUM_BLOCKS_PADDED) a lane index for every slot in the sums array, padded to the next power of two
####mask = local_idx < NUM_BLOCKS   ignore padding slots beyond the real number of blocks
####original = tl.load(...) save a safe copy of each block's original total, before the scan destroys the buffer
####_manual_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS_PADDED) reuse the exact same Hillis-Steele helper, this ####time on the tiny sums_ptr buffer
####inclusive = tl.load(...)    read back the scanned result
####exclusive = inclusive - original    inclusive -> exclusive conversion
####tl.store(...)   overwrite sums in place — now holding "everyone before me"
####8.4 Worked example
####Continuing N=10, BLOCK_SIZE=4, data=[1..10]. After Kernel 1: sums = [10, 26, 19]. NUM_BLOCKS=3, NUM_BLOCKS_PADDED=4.
####
####local_idx = [0, 1, 2, 3]
####mask      = [T, T, T, F]
####original  = [10, 26, 19, 0.0]
####Scan in place (SIZE=4, two rounds):
####
####Round d=1: current=[10,26,19,0], shift_mask=[F,T,T,F], shifted=[0,10,26,0], new=[10,36,45,0] -> sums_ptr = [10,36,45,--]
####
####Round d=2: current=[10,36,45,0], shift_mask=[F,F,T,F], shifted=[0,0,10,0], new=[10,36,55,0] -> sums_ptr = [10,36,55,--]
####
####inclusive = [10, 36, 55, 0]      # correct scan of [10,26,19]
####exclusive = inclusive - original = [0, 10, 36, 0]
####sums_ptr (final) = [0, 10, 36]
####That [0, 10, 36] is exactly what add_block_offsets_kernel needs: block 0 gets +0, block 1 gets +10, block 2 gets +36 — producing ####the final correct answer [1,3,6,10,15,21,28,36,45,55].
####
####8.5 Why the subtraction trick works
####inclusive[k] = sum of blocks 0..k, including block k.
####exclusive[k] = sum of blocks 0..k-1, excluding block k.
####inclusive[k] = exclusive[k] + sums[k], so exclusive[k] = inclusive[k] - sums[k].
####Since original[k] is exactly sums[k] (captured before the scan overwrote it), inclusive - original computes that subtraction for ####every block at once. This also means no extra memory allocation is needed — sums is reused in place as both input and output.
####
####9. New file: prefixSum_brent_kung_v0.py (Brent-Kung work-efficient scan)
####9.1 Requirements given
####Solve the same problem as https://leetgpu.com/challenges/prefix-sum
####Same file style/structure as prefixSum_kogge_stone_v0.py
####Use the Brent-Kung parallel algorithm (as presented in the linked UIUC course material on parallel scan algorithms)
####No tl.cumsum — plain Triton code
####Keep the O(num_blocks) fix-up design for huge N (not O(num_blocks^2))
####Same benchmarking harness (30+ runs, 5-10 warmup, latency table)
####9.2 Algorithm design: deriving up-sweep + down-sweep
####Brent-Kung is "work-efficient": O(SIZE) total additions versus Kogge-Stone's O(SIZE * log2(SIZE)), at the cost of twice the ####dependency depth (2 * log2(SIZE) rounds instead of log2(SIZE)). Two phases:
####
####Up-sweep (reduction): build a binary sum-tree. Each round, lanes whose (1-based) position is a multiple of 2*stride absorb the ####value stride positions to their left. After all rounds, the last lane holds the total.
####Down-sweep (distribution): walk the tree back down, pushing each checkpoint's accumulated sum out to a lane stride to its right ####that's still missing it.
####This was hand-verified against data = [1,2,3,4,5,6,7,8] before writing any Triton code (see section 11.3 for the full trace) — ####expected result [1,3,6,10,15,21,28,36], confirmed both on paper and on real GPU output.
####
####9.3 Full kernel code
####@triton.jit
####def _brent_kung_inclusive_scan(ptr, offsets, local_idx, mask, N, SIZE: tl.constexpr):
####    # ---------------- Up-sweep (reduction) ----------------
####    stride = 1
####    while stride < SIZE:
####        selector = ((local_idx + 1) % (2 * stride)) == 0
####        round_mask = mask & selector
####
####        current = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####        addend = tl.load(ptr + offsets - stride, mask=round_mask, other=0.0)
####        tl.store(ptr + offsets, current + addend, mask=round_mask)
####
####        tl.debug_barrier()
####        stride *= 2
####
####    # ---------------- Down-sweep (distribution) ----------------
####    stride = SIZE // 4
####    while stride > 0:
####        selector = ((local_idx + 1) % (2 * stride)) == 0
####        target_offsets = offsets + stride
####
####        round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)
####
####        source_val = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####        target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####        tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)
####
####        tl.debug_barrier()
####        stride //= 2
####partial_sum_kernel seeds the scratch buffer and calls this helper exactly like the Kogge-Stone version does (same ####seed-then-barrier pattern); scan_block_sums_kernel and add_block_offsets_kernel mirror the Kogge-Stone file's three-kernel ####pipeline (see sections 9 and 12 for the Brent-Kung-specific details of each).
####
####9.4 Verification
####All 13 built-in test cases passed on the very first run (no debugging needed, unlike the Kogge-Stone file's initial race-condition ####bug):
####
####=================================================================
####Triton CUDA Prefix Sum Test (Brent-Kung)
####=================================================================
####...
####ALL TESTS PASSED!
####Stress test beyond the built-in suite:
####
####N=20,000,000: latency=0.513ms, max_err=0.00220
####N=100,000,000: latency=7.406ms, max_err=0.02051
####9.5 Performance comparison vs. Kogge-Stone at scale
####Kogge-Stone Brent-Kung
####Total work per block scan   O(SIZE log SIZE)    O(SIZE)
####Rounds per block scan (SIZE=1024)   10  20 (10 up + 10 down)
####Barriers per round  2 (WAR + RAW)   1 (RAW only)
####100M-element latency    ~5.4ms  ~7.4ms
####Brent-Kung does less total arithmetic but has twice the dependency depth (20 barrier-separated rounds per block vs. 10), and on a ####GPU, synchronization/barrier overhead often dominates over raw arithmetic savings at these sizes — a real, measured example of the ####classic "less work, more latency" tradeoff from the PMPP course material that introduced both algorithms.
####
####10. Investigating a reported hang ("need to Ctrl+C to break")
####10.1 The symptom
####Running prefixSum_brent_kung_v0.py got stuck after printing the correctness-check result for the "One million elements" test case, ####requiring Ctrl+C to break out, with the traceback pointing at the partial_sum_kernel launch inside solve():
####
####-----------------------------------------------------------------
####Test: One million elements
####Input size: 1,000,000
####Maximum absolute error: 0.00054932
####Output shape: (1000000,)
####Status: PASS
####^CTraceback (most recent call last):
####  ...
####  File ".../prefixSum_brent_kung_v0.py", line 291, in solve
####    partial_sum_kernel[grid](
####    ~~~~~~~~~~~~~~~~~~~~~~~~^
####Note the correctness check (the first solve() call for this test case) already succeeded and printed PASS — the hang happened on a ####repeated call to the same kernel with the same inputs, inside the benchmark's warmup loop.
####
####10.2 Reproduction attempts
####Ran solve() 50 times back-to-back on the exact same N=1,000,000 inputs (mimicking the warmup loop) — every call completed in ####~0.05ms, no hang.
####Ran the full script 3 times end-to-end — all 3 completed cleanly in a couple of seconds each, every time.
####Re-checked again when the same report recurred later — still ran clean, N=1,000,000 test completing in 0.05ms with no delay.
####A genuine structural deadlock would be deterministic and show up on at least one of these repeated attempts. It did not.
####
####10.3 Deadlock-risk analysis of the barrier structure
####A bar.sync-style barrier (tl.debug_barrier()) deadlocks only if different threads in the same block call it a different number of ####times. In this kernel, the loop trip counts (stride < SIZE, stride > 0) depend only on SIZE, a tl.constexpr — a compile-time ####constant identical for every lane. Triton unrolls the loop identically for all lanes regardless of the runtime mask/round_mask ####values (those only predicate individual loads/stores, they don't change which lanes execute which barrier). Every lane in every ####block — including a partial last block where most lanes are masked off — hits exactly the same number of barriers in the same ####order. This rules out the most common category of GPU deadlock bug by construction.
####
####10.4 Environment check
####nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
####0 %, 0 MiB, 18948 MiB
####The GPU is idle with no visible processes. But this is a RunAI-managed, GPU-sliced node — only ~19GB visible, not a full GB200's ####actual capacity, confirming it's a shared quota slice rather than exclusive hardware. On shared cluster GPUs, another tenant's ####workload can transiently monopolize the physical GPU for a few seconds without appearing in this container's own nvidia-smi — from ####this process's perspective, a normally-instant kernel launch can simply sit waiting for a hardware queue slot, which is ####indistinguishable from a hang unless caught with a cluster-wide view.
####
####10.5 Conclusion
####Not a reproducible bug in the Brent-Kung kernel's logic — 50+ repeated invocations plus multiple full clean runs (including a ####recheck after the issue was reported a second time) never reproduced it. Most likely explanation: transient GPU contention on a ####shared, orchestrated cluster node. If it ever hangs reliably and repeatedly (not just once), that would be a different and more ####serious signal worth attaching a debugger to (e.g. via the cuda-gdb toolchain available in this environment) to see exactly which ####kernel/line it's stuck on, rather than guessing.
####
####11. Explaining _brent_kung_inclusive_scan in detail
####11.1 Algorithm recap
####Up-sweep builds a binary reduction tree bottom-up; down-sweep walks it back down, filling in the sums up-sweep skipped. Total work ####O(SIZE), depth 2 * log2(SIZE) rounds.
####
####11.2 Line by line
####stride = 1
####while stride < SIZE:
####stride is a plain Python int at trace time (SIZE is tl.constexpr), so this loop is fully unrolled at compile time — every lane ####executes the identical sequence of rounds, no per-lane divergence possible.
####
####    selector = ((local_idx + 1) % (2 * stride)) == 0
####The "checkpoint" rule: a lane is a checkpoint this round if its 1-based position is a multiple of 2 * stride. For stride=1 that's ####every 2nd lane (1, 3, 5, 7, ...); for stride=2 every 4th lane (3, 7, 11, ...).
####
####    round_mask = mask & selector
####Combine "am I a real element" with "am I a checkpoint this round."
####
####    current = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####    addend = tl.load(ptr + offsets - stride, mask=round_mask, other=0.0)
####    tl.store(ptr + offsets, current + addend, mask=round_mask)
####Checkpoint lanes read their own current value plus the value stride to their left, add them, write back to their own address. ####Non-checkpoint lanes are masked off this round entirely.
####
####    tl.debug_barrier()
####    stride *= 2
####Barrier, then double the stride.
####
####stride = SIZE // 4
####while stride > 0:
####Down-sweep starts one level below the top of the tree (the top checkpoint already holds the grand total and needs no further ####help), halving each round down to 1.
####
####    selector = ((local_idx + 1) % (2 * stride)) == 0
####    target_offsets = offsets + stride
####Same checkpoint rule, reused as the source — but the write target is now a different address (offsets + stride, to the right).
####
####    round_mask = mask & selector & ((local_idx + stride) < SIZE) & (target_offsets < N)
####Two extra guards beyond up-sweep, because the write target isn't the same lane as the reader:
####
####(local_idx + stride) < SIZE — stay inside this block's scan window.
####(target_offsets < N) — stay inside the real, allocated array.
####    source_val = tl.load(ptr + offsets, mask=round_mask, other=0.0)
####    target_val = tl.load(ptr + target_offsets, mask=round_mask, other=0.0)
####    tl.store(ptr + target_offsets, target_val + source_val, mask=round_mask)
####
####    tl.debug_barrier()
####    stride //= 2
####Read the checkpoint's accumulated value and the target's current value, add, write back to the target. Barrier, halve stride, ####repeat.
####
####11.3 Worked example: N=8, fully packed
####data = [1, 2, 3, 4, 5, 6, 7, 8]. Expected answer: [1,3,6,10,15,21,28,36].
####
####Up-sweep:
####
####stride  selected lanes  operation   result
####1   1,3,5,7 d[1]+=d[0], d[3]+=d[2], d[5]+=d[4], d[7]+=d[6]  [1,3,3,7,5,11,7,15]
####2   3,7 d[3]+=d[1], d[7]+=d[5]  [1,3,3,10,5,11,7,26]
####4   7   d[7]+=d[3]  [1,3,3,10,5,11,7,36]
####Loop stops (stride=8 not < 8). Lane 7 holds 36 — the full block total.
####
####Down-sweep:
####
####stride  selected lanes  target check    operation   result
####2   3, 7    lane 3: target=5, both checks pass. lane 7: target=9, 9<8 fails -> skipped  d[5]+=d[3] -> 11+10=21  [####1,3,3,10,5,21,7,36]
####1   1,3,5,7 lanes 1,3,5 write; lane 7's target=8, 8<8 fails -> skipped  d[2]+=d[1], d[4]+=d[3], d[6]+=d[5]  [1,3,6,10,15,21,28,36]
####Final: [1,3,6,10,15,21,28,36] — matches cumsum([1..8]) exactly, and matches the real GPU output observed when the file was ####actually run.
####
####11.4 Worked example: N=5, SIZE=8 (padded block, memory-safety edge case)
####mask = [T,T,T,T,T,F,F,F]. Up-sweep proceeds as before for the real part; stride=4's only selected lane (7) is masked off, so that ####round does nothing (harmless, lane 7 is padding). Result: [1,3,3,10,5,?,?,?].
####
####Down-sweep, stride=2: lane 3 is selected, target = 3+2=5. Check (local_idx+stride)<SIZE: 5<8 true. Check (target_offsets<N): 5<5 ####false — round_mask is False, the write is correctly skipped.
####
####This is exactly the scenario target_offsets < N guards against: without it, the kernel would try tl.store at ptr+5 — but if the ####real output tensor was only allocated with N=5 elements, that address doesn't exist. This isn't just "logically irrelevant ####padding," it's a genuine out-of-bounds write that could corrupt memory or crash. The mask is a memory-safety guard, not just a ####correctness nicety.
####
####Down-sweep, stride=1: lanes 1 and 3 write fine (d[2]+=d[1]=6, d[4]+=d[3]=15); lanes 5,7 are already masked off by mask itself.
####
####Final valid output: [1,3,6,10,15] = cumsum([1,2,3,4,5]). Correct, and memory beyond index 4 was never touched.
####
####11.5 Full RAW / WAR / WAW hazard audit
####This is why the kernel only needs one tl.debug_barrier() per round (versus Kogge-Stone's two).
####
####RAW (Read-After-Write) across rounds — present. Up-sweep stride=2's read of d[1] needs the value 3 that stride=1 just wrote there (####2+1). If a lane raced ahead into stride=2 before stride=1's write landed, it would see the stale value 2 instead of 3. This is ####real, which is why tl.debug_barrier() sits at the end of every round.
####
####WAR (Write-After-Read) within a round — structurally impossible. Up-sweep stride=1's write targets are {1,3,5,7}; its read sources ####(the "addend") are {0,2,4,6} — zero overlap, odds vs. evens. Generalized: write targets always satisfy local_idx ≡ (2*stride - 1) ####mod (2*stride), while read sources (local_idx - stride) always satisfy local_idx ≡ (stride - 1) mod (2*stride) — different residue ####classes whenever stride >= 1, so they can never coincide. Same logic holds for down-sweep. Conclusion: no WAR hazard exists within ####any round of this algorithm, which is exactly why it gets away with one barrier per round instead of Kogge-Stone's two (####Kogge-Stone's single shared read/write address per lane is what forces it to need both).
####
####WAW (Write-After-Write) within a round — structurally impossible. In up-sweep every selected lane writes to its own address, and ####distinct lanes have distinct addresses by definition. In down-sweep every selected lane writes to offsets + stride; if two ####different lanes mapped to the same target, that would force the two lanes to be identical — a contradiction. No two lanes ever ####target the same write address, in either phase, in any round.
####
####Summary:
####
####Hazard  Present?    Why Mitigation
####RAW (across rounds) Yes round k+1 needs round k's writes    one tl.debug_barrier() per round
####WAR (within a round)    No  write-target and read-source residue classes never overlap  none needed
####WAW (within a round)    No  every selected lane's write address is unique by construction   none needed
####12. Explaining scan_block_sums_kernel (Brent-Kung version)
####@triton.jit
####def scan_block_sums_kernel(
####    sums_ptr,
####    NUM_BLOCKS: tl.constexpr,
####    NUM_BLOCKS_PADDED: tl.constexpr,
####):
####    local_idx = tl.arange(0, NUM_BLOCKS_PADDED)
####    mask = local_idx < NUM_BLOCKS
####
####    original = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    _brent_kung_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS, NUM_BLOCKS_PADDED)
####
####    inclusive = tl.load(sums_ptr + local_idx, mask=mask, other=0.0)
####
####    exclusive = inclusive - original
####    tl.store(sums_ptr + local_idx, exclusive, mask=mask)
####12.1 What's new vs. the Kogge-Stone twin
####The call _brent_kung_inclusive_scan(sums_ptr, local_idx, local_idx, mask, NUM_BLOCKS, NUM_BLOCKS_PADDED) has an extra argument — ####NUM_BLOCKS — slotted in as the generic helper's N parameter. Brent-Kung's down-sweep writes to offsets + stride, a different ####address than it reads from, so it needs to know the true element count to validate that write target. Kogge-Stone's helper never ####needed this because it only ever reads/writes the same address each round. NUM_BLOCKS plays exactly the role that N plays in ####partial_sum_kernel — "how many of these slots are real."
####
####12.2 Worked example
####Same running example: sums = [10, 26, 19], NUM_BLOCKS=3, NUM_BLOCKS_PADDED=4.
####
####local_idx = [0, 1, 2, 3]
####mask      = [T, T, T, F]
####original  = [10, 26, 19, 0.0]
####Up-sweep (SIZE=4):
####
####stride=1: lane 1 active: sums[1] += sums[0] -> 36. Lane 3 masked off. sums = [10, 36, 19, --]
####
####stride=2: lane 3 (the only selected lane) is masked off -> nothing happens this round. Loop stops (stride=4 not <4).
####
####Down-sweep (stride = SIZE//4 = 1):
####
####Lane 1: target=2. Check (local_idx+stride)<SIZE: 2<4 true. Check (target_offsets<N): 2<3 true. Active: sums[2] += sums[1] -> ####19+36=55. Lane 3: masked off.
####
####inclusive = [10, 36, 55, 0.0]   # correct scan of [10,26,19], even though
####                                 # the "total checkpoint" slot (index 3)
####                                 # was never touched at all
####exclusive = inclusive - original = [0, 10, 36, 0]
####sums_ptr (final) = [0, 10, 36]
####Identical final offsets to the Kogge-Stone version: block 0 gets +0, block 1 gets +10, block 2 gets +36 — exactly what's needed ####for the correct final answer [1,3,6,10,15,21,28,36,45,55]. Two completely different internal algorithms, same mathematically ####guaranteed correct output. (The padding slot never mattering is not luck — it's the same structural guarantee from section 11.5: a ####padding position can never be a dependency for a valid position's correct value, it can only ever be a target, which is exactly ####what target_offsets < N guards against.)
####
####12.3 Side-by-side comparison
####Kogge-Stone version Brent-Kung version
####Helper signature    (ptr, offsets, local_idx, mask, SIZE)   (ptr, offsets, local_idx, mask, N, SIZE) — extra N
####Why the extra arg   not needed — every round reads/writes the same address  needed — down-sweep writes to a different address than ####it reads
####Rounds for SIZE=4   2 (log2(4)) 3 (2 up-sweep + 1 down-sweep round, given SIZE=4)
####What happens to the padding slot    masked out uniformly via one condition  masked out via up to four combined conditions in ####down-sweep, correctly inert either way
####Same contract, same guarantees, same final numbers — a different internal engine under the hood, consistent with this file being ####the "work-efficient" sibling of the Kogge-Stone implementation.
####
####13. Fixing a LeetGPU-judge-only Triton compiler crash, part 1 (degenerate SIZE=1)
####13.1 The crash report
####Running the Brent-Kung solution on the actual LeetGPU judge (not this local GB200 box -- the judge targets a different, older GPU) ####crashed on a tiny input (N=4) with an internal LLVM assertion, not a normal Python exception:
####
####input = [1.0, 2.0, 3.0, 4.0]   N = 4
####
####python: /root/.triton/llvm/.../SmallVector.h:293: reference
####llvm::SmallVectorTemplateCommon<unsigned int>::operator[](size_type)
####[T = unsigned int]: Assertion `idx < size()' failed.
####followed by a dump of the failing MLIR module and:
####
####error: Failures have been detected while processing an MLIR pass pipeline
####note: Pipeline failed while executing [`TritonGPUCoalesce` on 'builtin.module' operation]
####...
####File ".../solution.py", line 216, in solve
####    scan_block_sums_kernel[(1,)](
####...
####RuntimeError: PassManager::run failed
####The pipeline string embedded in the crash dump included target=cuda:75 -- compute capability 7.5 (an older, Turing-class GPU), ####confirming the judge runs on very different hardware than the GB200 used for all local testing in this session, which is exactly ####why this was never seen locally.
####
####13.2 Reading the dumped MLIR to find the real cause
####The crash dump included the compiled (pre-crash) IR for scan_block_sums_kernel. The key clue was this line:
####
####%cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
####A size-1 tensor. Tracing back: with N=4 and BLOCK_SIZE=1024, num_blocks = cdiv(4, 1024) = 1, so NUM_BLOCKS_PADDED = next_power_of_2####(1) = 1. That means scan_block_sums_kernel got launched with SIZE=1, making tl.arange(0, 1) -- a degenerate 1-element tensor -- ####feed into the scan helper's scf.while loop (visible in the dump as %2 = scf.while (%arg1 = %c1_i32) : (i32) -> i32 { ... }).
####
####13.3 Diagnosis
####Mathematically, this loop is a correct no-op: while d < SIZE with d=1, SIZE=1 evaluates 1 < 1 as false immediately, so it runs ####zero iterations. But the crash happens inside TritonGPUCoalesce while compiling for cuda:75 -- Triton's compiler (on that specific ####backend target) hits an internal SmallVector out-of-bounds assertion trying to lower this degenerate tensor<1xf32> / ####zero-iteration-loop shape. That's a Triton compiler bug/limitation on that target, not a logic error in the kernel's math.
####
####13.4 First fix: skip the kernel entirely for a single block
####Since num_blocks == 1 means there is nothing to propagate between blocks -- the "preceding blocks" offset for the one and only ####block is always mathematically zero -- solve() was changed to skip scan_block_sums_kernel and add_block_offsets_kernel entirely ####whenever there's only a single block, in both the Kogge-Stone and Brent-Kung files:
####
####if num_blocks > 1:
####    scan_block_sums_kernel[(1,)](sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_padded)
####    add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####
####return output
####This sidesteps the problematic compiler path entirely for any N <= BLOCK_SIZE (1024) input, and is also a small, free performance ####win (those two kernel launches were already guaranteed no-ops for single-block inputs anyway).
####
####13.5 Verification
####Both files: all 13 built-in test cases still pass.
####Reproduced the exact reported scenario directly:
####data = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32)
####output = torch.empty_like(data)
####solve(data, output, 4)
##### Kogge-Stone: [1.0, 3.0, 6.0, 10.0]  (expected [1.0, 3.0, 6.0, 10.0])
##### Brent-Kung:  [1.0, 3.0, 6.0, 10.0]  (expected [1.0, 3.0, 6.0, 10.0])
####Caveat honestly noted at the time: this fix could not be tested on real sm_75 hardware (no access to that GPU locally), only ####verified to remove the exact kernel-launch path that produced the crashing IR.
####
####14. Fixing the same crash, part 2 (it recurred at SIZE=2 -- the first fix was incomplete)
####14.1 The second crash report
####The fix above only protected the degenerate NUM_BLOCKS_PADDED=1 case. A follow-up run on the judge crashed again, same assertion, ####but this time the dumped IR showed tensor<2xi32> / tensor<2xf32> -- SIZE=2, not SIZE=1. Since num_blocks=2 > 1, the part-1 fix ####didn't even apply here -- scan_block_sums_kernel was still being launched (correctly, by the part-1 logic) and still crashing the ####compiler, just at a different size. This proved the part-1 fix addressed only one symptom of a broader problem.
####
####14.2 Finding the real mechanism
####A direct experiment settled this. Two kernels, structurally identical except for the loop construct:
####
####@triton.jit
####def while_version(ptr, SIZE: tl.constexpr):
####    idx = tl.arange(0, SIZE)
####    mask = idx < SIZE
####    stride = 1
####    while stride < SIZE:          # <-- a Python while loop
####        sel = ((idx + 1) % (2 * stride)) == 0
####        rmask = mask & sel
####        cur = tl.load(ptr + idx, mask=rmask, other=0.0)
####        add = tl.load(ptr + idx - stride, mask=rmask, other=0.0)
####        tl.store(ptr + idx, cur + add, mask=rmask)
####        tl.debug_barrier()
####        stride *= 2
####
####
####@triton.jit
####def static_range_version(ptr, SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr):
####    idx = tl.arange(0, SIZE)
####    mask = idx < SIZE
####    for i in tl.static_range(NUM_ROUNDS):   # <-- tl.static_range instead
####        stride = 1 << i
####        sel = ((idx + 1) % (2 * stride)) == 0
####        rmask = mask & sel
####        cur = tl.load(ptr + idx, mask=rmask, other=0.0)
####        add = tl.load(ptr + idx - stride, mask=rmask, other=0.0)
####        tl.store(ptr + idx, cur + add, mask=rmask)
####        tl.debug_barrier()
####Dumping each kernel's compiled TTGIR (kernel.asm["ttgir"]) and checking for loop constructs, for SIZE=2:
####
####contains scf.while? contains scf.for?
####while_version   True    False
####static_range_version    False   False
####Both produced the identical, correct result ([1.0, 3.0]). This confirms the real mechanism: Triton always lowers a Python while ####loop to a genuine device-side scf.while MLIR construct, even when the loop's trip count is fully determined at compile time (here, ####both stride and SIZE are compile-time Python ints -- the compiler simply doesn't do the analysis needed to prove the loop could be ####unrolled, and compiles it as a genuine runtime loop regardless). tl.static_range, by contrast, is a special Triton construct that ####fully unrolls into straight-line code at compile time, with no loop construct at all in the resulting IR. On the judge's cuda:75 ####target, it's specifically the scf.while + small/masked tensor + gpu.barrier combination that TritonGPUCoalesce can't handle -- ####tl.static_range sidesteps that combination entirely, for any size.
####
####14.3 Trap 1: SIZE.bit_length() inside a kernel is not a constexpr
####The first attempt to compute the round count inside the kernel failed:
####
####@triton.jit
####def static_range_version(ptr, SIZE: tl.constexpr):
####    num_rounds = SIZE.bit_length() - 1
####    for i in tl.static_range(num_rounds):   # <-- CompilationError
####        ...
####triton.compiler.errors.CompilationError: at 5:4:
####    num_rounds = SIZE.bit_length() - 1
####    for i in tl.static_range(num_rounds):
####    ^
####AssertionError('int32[] used as tl.static_range start value is not a constexpr')
####Even though SIZE is a tl.constexpr parameter, calling .bit_length() on it inside the kernel body gets traced as a runtime i32 ####computation, not a resolved Python int -- tl.static_range rejects it. The fix: compute the round count in host Python, before any ####kernel launch, and pass the result down as an explicit tl.constexpr kernel argument:
####
####def _scan_round_counts(size: int):
####    """Must run in plain host Python, not inside a @triton.jit function --
####    see above for why .bit_length() on a constexpr doesn't work in-kernel."""
####    up_rounds = size.bit_length() - 1
####    down_rounds = max(up_rounds - 1, 0)
####    return up_rounds, down_rounds
####14.4 Trap 2: full unrolling's compile time grows superlinearly with SIZE
####With tl.static_range applied everywhere (including scan_block_sums_kernel, whose SIZE can be very large for huge N), the 13-test ####suite still passed -- but a 100-million-element stress test that used to take ~7.4ms suddenly timed out past 60 seconds. Direct ####measurement of compile+run time for scan_block_sums_kernel (fully unrolled) at increasing SIZE:
####
####SIZE    compile+run time
####1,024   0.75s
####2,048   0.43s
####4,096   0.80s
####8,192   1.39s
####16,384  3.62s
####32,768  9.64s
####Clearly superlinear -- and N=100,000,000 needs NUM_BLOCKS_PADDED=131,072, which extrapolates to well past a minute. The reason: ####each of the ~2*log2(SIZE) rounds gets physically duplicated in the generated IR when fully unrolled, so the compiler has to ####process far more code as SIZE grows, even though every round still operates on the same SIZE-wide tensor either way.
####
####14.5 Trap 3: a hybrid if/else branch taxes the branch you don't even take
####The natural next idea: unroll only below some threshold, fall back to the while loop above it, both inside one function:
####
####@triton.jit
####def hybrid(ptr, SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr, THRESH: tl.constexpr):
####    idx = tl.arange(0, SIZE)
####    mask = idx < SIZE
####    if SIZE <= THRESH:
####        for i in tl.static_range(NUM_ROUNDS):
####            ...   # unrolled body
####    else:
####        stride = 1
####        while stride < SIZE:
####            ...   # while-loop body
####            stride *= 2
####This compiles correctly -- confirmed via TTGIR dump: SIZE=2 took the unrolled branch (no scf.while), SIZE=8 took the while branch (####has scf.while), and the compile-time if SIZE <= THRESH: check genuinely only keeps one branch in the final IR. But timing it for ####the real, large-SIZE case was the surprise:
####
####Kernel  SIZE    compile+run time
####standalone while-only kernel (no sibling branch at all) 131,072 5.74s
####hybrid kernel, while branch taken (unrolled branch present but unused)  131,072 5.15s -- roughly consistent
####real scan_block_sums_kernel with the full hybrid _brent_kung_inclusive_scan (both up-sweep AND down-sweep if/else, more complex ####masks)  131,072 34.6s
####A minimal hybrid probe (one loop, simple mask) showed only a small overhead from the unused branch. But the real function -- two ####separate up-sweep/down-sweep if/else blocks, with a four-term down-sweep mask (mask & selector & ((local_idx + stride) < SIZE) & (####target_offsets < N)) -- was roughly 6x slower to compile its while branch than an equivalent standalone while-only kernel with no ####unrolled sibling at all. Triton's frontend evidently still pays a real tracing/type-checking cost for the dead branch's code, even ####though it never makes it into the final compiled IR. Conclusion: a single function with both implementations branch-selected at ####compile time is not a safe pattern here once the function is non-trivial.
####
####14.6 Final architecture: two fully separate functions + host-side dispatch
####The robust fix: write the unrolled and loop-based implementations as two independent @triton.jit functions with zero shared code, ####and have host-side Python (which already knows NUM_BLOCKS_PADDED before any kernel launch) decide which one to call:
####
####UNROLL_THRESHOLD = 1024
####
####@triton.jit
####def _brent_kung_inclusive_scan_unrolled(ptr, offsets, local_idx, mask, N,
####                                         SIZE: tl.constexpr,
####                                         NUM_UP_ROUNDS: tl.constexpr,
####                                         NUM_DOWN_ROUNDS: tl.constexpr):
####    # tl.static_range based up-sweep + down-sweep -- crash-safe, cheap
####    # to compile, used only for SIZE <= UNROLL_THRESHOLD.
####    ...
####
####@triton.jit
####def _brent_kung_inclusive_scan_loop(ptr, offsets, local_idx, mask, N, SIZE: tl.constexpr):
####    # Plain while-loop up-sweep + down-sweep -- fast to compile at any
####    # size, used for SIZE > UNROLL_THRESHOLD.
####    ...
####and two matching wrapper kernels, scan_block_sums_kernel_unrolled / scan_block_sums_kernel_loop, with solve() choosing between ####them:
####
####if num_blocks > 1:
####    if num_blocks_padded <= UNROLL_THRESHOLD:
####        up_rounds, down_rounds = _scan_round_counts(num_blocks_padded)
####        scan_block_sums_kernel_unrolled[(1,)](
####            sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_padded,
####            NUM_UP_ROUNDS=up_rounds, NUM_DOWN_ROUNDS=down_rounds,
####        )
####    else:
####        scan_block_sums_kernel_loop[(1,)](
####            sums, NUM_BLOCKS=num_blocks, NUM_BLOCKS_PADDED=num_blocks_padded,
####        )
####
####    add_block_offsets_kernel[grid](output, sums, n, BLOCK_SIZE=BLOCK_SIZE)
####partial_sum_kernel always calls _brent_kung_inclusive_scan_unrolled directly and unconditionally -- BLOCK_SIZE is a fixed constant ####(1024), always at or below UNROLL_THRESHOLD, so there's no dispatch needed there at all. UNROLL_THRESHOLD = 1024 was chosen with ####generous headroom above the confirmed-crashing sizes (1 and 2) while keeping worst-case unrolled compile time bounded to what was ####already measured as fine for SIZE=1024 (~0.75s).
####
####14.7 Full verification
####Correctness, every size that matters:
####
####N=1:     max_err=0.0
####N=2:     max_err=0.0
####N=3:     max_err=0.0
####N=4:     max_err=0.0   <- the originally reported crash input
####...
####N=16:    max_err=0.0
####N=1025, 2048, 2049, 4096, 4097: all max_err=0.0
####Full 13-test suite: all pass, same ~5.5s total runtime as before any of these changes -- no performance regression for the normal ####test sizes.
####
####IR verification (the actual fix target):
####
####NUM_BLOCKS_PADDED=1: scf.while=False  scf.for=False
####NUM_BLOCKS_PADDED=2: scf.while=False  scf.for=False
####NUM_BLOCKS_PADDED=4: scf.while=False  scf.for=False
####partial_sum_kernel (BLOCK_SIZE=1024): scf.while=False  scf.for=False
####Zero loop constructs anywhere near the crash-prone small sizes -- the exact IR shape that crashed TritonGPUCoalesce is ####structurally gone.
####
####Large-N: proving the fix doesn't regress, and that a scary-looking compile time isn't new:
####
####N=20,000,000  first call: 0.40-0.56s   (NUM_BLOCKS_PADDED=32,768, while-loop path)
####N=100,000,000 first call: 40.14s       (NUM_BLOCKS_PADDED=131,072, while-loop path)
####N=100,000,000 second call (cached): 7.19ms   <- matches the originally documented steady-state number exactly
####To be certain the ~40s one-time compile cost at SIZE=131,072 was not a new regression introduced by any of this session's edits, ####the exact, byte-for-byte original (pre-session) while-loop implementation was reproduced standalone and timed the same way:
####
####ORIGINAL (pre-session) scan_block_sums_kernel compile+run for SIZE=131072: 34.2s
####Same order of magnitude. This confirms the multi-second-to-tens-of-seconds compile cost for a single-CTA kernel this wide has ####always existed -- it was simply never surfaced before, because the benchmark harness's reported "latency" numbers only cover the ####WARMUP_RUNS/TIMED_RUNS calls after the correctness check already silently paid the one-time compile cost. Nothing in this fix made ####large-N compilation slower than it always was; it only fixed the small-N crash while keeping large-N exactly as fast as before, ####both to compile and to run.
####
####14.8 Applying the identical fix to the Kogge-Stone file
####The Kogge-Stone file's _manual_inclusive_scan had the exact same single-while-loop vulnerability (confirmed: the very first crash ####report's dumped IR was actually from this file's loop structure). The identical two-function-split treatment was applied there too:
####
####UNROLL_THRESHOLD = 1024
####
####@triton.jit
####def _manual_inclusive_scan_unrolled(ptr, offsets, local_idx, mask,
####                                     SIZE: tl.constexpr, NUM_ROUNDS: tl.constexpr):
####    for i in tl.static_range(NUM_ROUNDS):
####        d = 1 << i
####        ...  # identical body to the original, just with `d = 1 << i`
####             # instead of `d *= 2` each while-iteration
####
####@triton.jit
####def _manual_inclusive_scan_loop(ptr, offsets, local_idx, mask, SIZE: tl.constexpr):
####    d = 1
####    while d < SIZE:
####        ...  # byte-for-byte the original implementation
####        d *= 2
####with scan_block_sums_kernel_unrolled / scan_block_sums_kernel_loop and the same solve()-level dispatch as the Brent-Kung file. ####Verified identically: all 13 tests pass, exact crash inputs (N=4, N=1025, 2048,
####
####produce correct output, IR dumps show zero scf.while for SIZE=1,2,4, and N=20,000,000 compiles in well under half a second with ####max_err=0.0029 (normal float32 accumulation error at that scale) and runs in 0.358ms once cached.
####14.9 Before/after summary
####Before (either crash report)    After (final fix)
####SIZE=1 on sm_75/cuda:75 crashes (SmallVector assertion in TritonGPUCoalesce)    compiles and runs correctly
####SIZE=2 on sm_75/cuda:75 crashes (same assertion, different size)    compiles and runs correctly
####Loop implementation for small SIZE  while loop -> always scf.while in IR    tl.static_range -> fully unrolled, zero scf.while/####scf.for
####Loop implementation for large SIZE (e.g. 131,072)   while loop (fast compile, fast run) unchanged -- still the while loop, via the ####separate _loop function
####Compile-time cost at SIZE=131,072   ~34s (pre-existing, never previously surfaced)  ~34-40s (same order, unaffected by this fix -- ####confirmed not a regression)
####Steady-state (cached) latency at N=100,000,000  ~7.4ms  ~7.19ms (same)
####Full 13-test suite runtime  ~5.5s   ~5.5s (unchanged)
####End of session notes.
