#include <cuda_runtime.h>

//histogram
//method0

/*
const int threads = 512;
const int coarse_factor = 16;

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    extern __shared__ int sdata[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
        sdata[i] = 0;
    }
    __syncthreads();

    for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
        atomicAdd(&sdata[input[i]], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
        atomicAdd(&histogram[i], sdata[i]);
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    int blocks = (N + threads * coarse_factor - 1) / (threads * coarse_factor);
    size_t sdata_size = num_bins * sizeof(int);
    histogram_kernel<<<blocks, threads, sdata_size>>>(input, histogram, N, num_bins);

}
*/


//------------------------------------------------------------------------------
//question 0:
/*
please explain this with examples:
/home/z0s06al/cuda/leet/histogrammingV0/histogrammingV0.cu

Read [](file:///home/z0s06al/cuda/leet/histogrammingV0/histogrammingV0.cu)

## Overview

This kernel builds a **histogram**: given `N` integer samples (each in the range `[0, num_bins)`), count how many times each value appears. Output is `histogram[b] = count of samples equal to b`.

Naïvely, every thread could `atomicAdd(&histogram[input[i]], 1)` directly into global memory. That works but is slow — hundreds of thousands of threads contending on the same handful of memory locations serializes them.

This implementation uses the classic **two-stage privatized histogram** pattern:

1. Each **block** builds its own private histogram in `__shared__` memory.
2. At the end, each block flushes its private histogram into the single global one.

Contention drops from *global* (all threads across the GPU) to *per-block* (up to 512 threads within one SM's L1/shared).

---

## The three-phase kernel

### Phase 1 — Zero the shared histogram

```cpp
extern __shared__ int sdata[];   // size = num_bins ints, passed at launch

for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
    sdata[i] = 0;
}
__syncthreads();
```

**Strided init.** With `blockDim.x = 512`:
- If `num_bins = 256`: threads 0..255 write once, 256..511 skip. Done in one pass.
- If `num_bins = 1024`: thread 0 writes `sdata[0], sdata[512]`; thread 1 writes `sdata[1], sdata[513]`; etc. Two passes.
- If `num_bins = 2000`: threads do 4 passes each (with the last pass having some idle threads).

`__syncthreads()` guarantees every bin is zero before anyone starts incrementing.

### Phase 2 — Accumulate into shared histogram

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
    atomicAdd(&sdata[input[i]], 1);
}
__syncthreads();
```

This is **grid-stride looping** — each thread processes multiple input samples spaced by `stride = blockDim.x * gridDim.x` (total-threads-per-launch).

**Example — `N=1,000,000`, `threads=512`, `coarse_factor=16`:**
- `blocks = ⌈1,000,000 / (512·16)⌉ = ⌈122.07⌉ = 123`.
- Total threads = `123 * 512 = 62,976`.
- Stride = 62 976, so each thread processes ~16 samples (matching `coarse_factor`).
- Thread `(block=0, tid=0)` reads `input[0], input[62976], input[125952], …`.
- Thread `(block=0, tid=1)` reads `input[1], input[62977], …`.

**Coalescing:** within one grid-stride step, adjacent threads read adjacent `input[i]` elements → the load is coalesced.

**Atomic on shared memory.** `atomicAdd(&sdata[bin], 1)` uses the SM's shared-memory atomic hardware — orders of magnitude faster than a global atomic because:
- Shared memory has ~30-cycle latency vs ~400+ for global.
- Contention is limited to at most 512 threads in this block.
- No cache-line invalidation across SMs.

Worked mini-example — `input = {2, 0, 2, 1, 2, 0}`, `num_bins = 3`, one block of 6 threads (imagine `blockDim.x=6`, one grid-stride step):

| thread | `input[i]` | atomicAdd effect |
|---|---|---|
| 0 | 2 | `sdata[2]` 0→1 |
| 1 | 0 | `sdata[0]` 0→1 |
| 2 | 2 | `sdata[2]` 1→2 |
| 3 | 1 | `sdata[1]` 0→1 |
| 4 | 2 | `sdata[2]` 2→3 |
| 5 | 0 | `sdata[0]` 1→2 |

Result: `sdata = [2, 1, 3]`. The atomics on `sdata[2]` (three concurrent adds) are serialized inside the SM.

### Phase 3 — Merge into the global histogram

```cpp
for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
    atomicAdd(&histogram[i], sdata[i]);
}
```

Same strided pattern as phase 1, but this time **adding shared counts into global counts**. Every block does this at the end.

**Example — 123 blocks, `num_bins=256`:**
- 123 blocks × 256 bins = 31,488 global atomics **total** across the entire launch.
- Compare to the naïve version: 1,000,000 global atomics — a **~32× reduction** in global-memory atomic traffic.

Contention analysis: for each bin `b`, only one thread per block writes to `histogram[b]`, and only 123 blocks exist, so per-bin global contention is bounded by ~123 racing atomics (spread over time). Much better than a million.

Note: **no `__syncthreads()` needed after this loop** — the kernel exits, and the caller synchronizes before reading `histogram`.

---

## The launcher

```cpp
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    int blocks = (N + threads * coarse_factor - 1) / (threads * coarse_factor);
    size_t sdata_size = num_bins * sizeof(int);
    histogram_kernel<<<blocks, threads, sdata_size>>>(input, histogram, N, num_bins);
}
```

**Grid sizing formula:**
```
blocks = ⌈N / (threads * coarse_factor)⌉ = ⌈N / 8192⌉
```

The `coarse_factor = 16` means each **thread** is expected to process ~16 input elements. This is called **thread coarsening** — the classic tradeoff:

- **More threads / less work each** → more parallelism, better memory-latency hiding, but more phase-1/phase-3 overhead (both scale with block count).
- **Fewer threads / more work each** → amortizes the fixed per-block overhead (shared-mem init + flush) over more useful work, and phase 2's grid-stride loop naturally handles it.

`coarse_factor = 16` is a reasonable middle ground on modern GPUs.

**Dynamic shared memory:** `num_bins * sizeof(int)` bytes requested at launch. For `num_bins = 256` → 1 KB; for `num_bins = 4096` → 16 KB; for `num_bins > ~12000` you'd exceed the default 48 KB per block limit and need `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`.

**`extern "C"`** — prevents C++ name mangling so the symbol is exported as plain `solve` (matches your other leet-style solvers).

---

## Full walkthrough — small example

**Inputs:** `N = 10`, `num_bins = 4`, `input = [1, 0, 3, 1, 2, 0, 3, 3, 1, 2]`.

Suppose we launch with `threads = 512, coarse_factor = 16` → `blocks = 1`, so one block of 512 threads.

**Phase 1** — threads 0..3 zero `sdata[0..3]`. Threads 4..511 skip.

**Phase 2** — `idx = threadIdx.x`, stride = 512. Only threads 0..9 pass the `i < N=10` check:
- t0: `input[0]=1` → `sdata[1] += 1`
- t1: `input[1]=0` → `sdata[0] += 1`
- t2: `input[2]=3` → `sdata[3] += 1`
- t3: `input[3]=1` → `sdata[1] += 1`
- t4: `input[4]=2` → `sdata[2] += 1`
- t5: `input[5]=0` → `sdata[0] += 1`
- t6: `input[6]=3` → `sdata[3] += 1`
- t7: `input[7]=3` → `sdata[3] += 1`
- t8: `input[8]=1` → `sdata[1] += 1`
- t9: `input[9]=2` → `sdata[2] += 1`

After sync: `sdata = [2, 3, 2, 3]`.

**Phase 3** — threads 0..3 atomicAdd into global `histogram[0..3]`. Since only one block ran, the global histogram becomes exactly `[2, 3, 2, 3]`.

Total counts: 2+3+2+3 = 10 ✓ (matches N).

---

## Where this design shines and where it doesn't

**Fast when:**
- `num_bins` is small enough to fit in shared memory (say `≤ 8192` int bins with the default 48 KB limit).
- Bin distribution isn't extremely skewed (few "hot" bins in a block → minimal atomic contention).

**Slower when:**
- **Very skewed** input (e.g. 99% of samples fall into bin 0) — every thread in a block collides on `sdata[0]`, serializing them. Mitigations: warp-level aggregation, sub-histograms per warp, or `atomicAdd` on a random-offset replica.
- `num_bins` exceeds shared memory — you'd need to split bins across passes or fall back to global atomics.

**Correctness caveat not handled here:** the code trusts `0 ≤ input[i] < num_bins`. Out-of-range values would corrupt shared memory. Fine if the caller guarantees the range; add a bounds-check `if` otherwise.

*/
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//question 1:
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 0:
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 0:
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 0:
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 0:
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 0:
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 0:
//------------------------------------------------------------------------------


// ::: Code Generated by Copilot 7b4e9d02-1a58-4c76-b3f0-6e91d5a4c728. This comment will be removed automatically after the file is saved :::
//
// Histogram (V1) — same API as histogrammingV0.cu.
//
// Optimization over V0: warp-aggregated atomics.
//   Within each warp, threads that will increment the *same* bin
//   coalesce via __match_any_sync and let one representative issue
//   a single atomicAdd(count) instead of `count` separate adds.
//   Big win on skewed inputs; neutral on uniform inputs.
//
// Requires SM 7.0+ (Volta or newer) for __match_any_sync.
//
// Build:  nvcc -O3 -arch=sm_70 -std=c++14 histogrammingV1.cu -o histogrammingV1
// Run:    ./histogrammingV1

//method1
///*
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

// ---------- Launch parameters ----------
static const int THREADS       = 512;   // threads per block (16 warps)
static const int COARSE_FACTOR = 16;    // input samples per thread (approx)

// ---------- Kernel ----------
__global__ void histogram_kernel(const int* __restrict__ input,
                                 int* __restrict__ histogram,
                                 int N, int num_bins)
{
    extern __shared__ int sdata[];   // size = num_bins ints

    // --- Phase 1: zero the private histogram ---
    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
        sdata[i] = 0;
    }
    __syncthreads();

    // --- Phase 2: warp-aggregated accumulation ---
    const int lane            = threadIdx.x & 31;
    const int warp_start_tid  = blockIdx.x * blockDim.x + (threadIdx.x - lane);
    const int stride          = blockDim.x * gridDim.x;

    // All 32 lanes of a warp step through the loop together (same 'base'),
    // so __ballot_sync / __match_any_sync see a well-defined active mask.
    for (int base = warp_start_tid; base < N; base += stride) {
        int i = base + lane;
        unsigned active = __ballot_sync(0xFFFFFFFFu, i < N);
        if (i < N) {
            int bin = input[i];
            // Lanes with the same bin form a group.
            unsigned peers = __match_any_sync(active, bin);
            int leader = __ffs(peers) - 1;   // lowest lane in the group
            if (lane == leader) {
                atomicAdd(&sdata[bin], __popc(peers));
            }
        }
    }
    __syncthreads();

    // --- Phase 3: flush shared histogram to global ---
    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
        int v = sdata[i];
        if (v > 0) atomicAdd(&histogram[i], v);
    }
}

// ---------- Host launcher (matches V0 signature) ----------
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    int blocks = (N + THREADS * COARSE_FACTOR - 1) / (THREADS * COARSE_FACTOR);
    if (blocks < 1) blocks = 1;
    size_t smem = size_t(num_bins) * sizeof(int);
    histogram_kernel<<<blocks, THREADS, smem>>>(input, histogram, N, num_bins);
}

// =====================================================================
// Test harness
// =====================================================================

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static void cpu_histogram(const int* input, int* histogram, int N, int num_bins) {
    std::memset(histogram, 0, num_bins * sizeof(int));
    for (int i = 0; i < N; ++i) {
        int b = input[i];
        if (b >= 0 && b < num_bins) histogram[b]++;
    }
}

enum class Dist { Uniform, Skewed, AllSame, Sequential };

static std::vector<int> generate(int N, int num_bins, Dist d, unsigned seed) {
    std::vector<int> v(N);
    std::mt19937 rng(seed);
    switch (d) {
        case Dist::Uniform: {
            std::uniform_int_distribution<int> u(0, num_bins - 1);
            for (int i = 0; i < N; ++i) v[i] = u(rng);
            break;
        }
        case Dist::Skewed: {
            // 80% of samples go to bin 0, remaining spread uniformly.
            std::uniform_int_distribution<int> u(0, num_bins - 1);
            std::uniform_real_distribution<float> p(0.f, 1.f);
            for (int i = 0; i < N; ++i) v[i] = (p(rng) < 0.8f) ? 0 : u(rng);
            break;
        }
        case Dist::AllSame: {
            std::fill(v.begin(), v.end(), num_bins / 2);
            break;
        }
        case Dist::Sequential: {
            for (int i = 0; i < N; ++i) v[i] = i % num_bins;
            break;
        }
    }
    return v;
}

static const char* dist_name(Dist d) {
    switch (d) {
        case Dist::Uniform:    return "uniform";
        case Dist::Skewed:     return "skewed80";
        case Dist::AllSame:    return "all_same";
        case Dist::Sequential: return "sequential";
    }
    return "?";
}

struct TestCase {
    const char* name;
    int N;
    int num_bins;
    Dist dist;
};

static bool run_correctness(const TestCase& tc) {
    auto h_in  = generate(tc.N, tc.num_bins, tc.dist, 0xC0DEu ^ unsigned(tc.N));
    std::vector<int> h_ref(tc.num_bins), h_got(tc.num_bins);

    cpu_histogram(h_in.data(), h_ref.data(), tc.N, tc.num_bins);

    int *d_in, *d_hist;
    CUDA_CHECK(cudaMalloc(&d_in,   tc.N        * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_hist, tc.num_bins * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), tc.N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hist, 0, tc.num_bins * sizeof(int)));

    solve(d_in, d_hist, tc.N, tc.num_bins);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_hist, tc.num_bins * sizeof(int), cudaMemcpyDeviceToHost));

    bool ok = (h_got == h_ref);
    int first_bad = -1, got_val = 0, ref_val = 0;
    if (!ok) {
        for (int b = 0; b < tc.num_bins; ++b) {
            if (h_got[b] != h_ref[b]) { first_bad = b; got_val = h_got[b]; ref_val = h_ref[b]; break; }
        }
    }

    cudaFree(d_in); cudaFree(d_hist);

    printf("  [%-18s] N=%9d bins=%5d dist=%-10s  %s",
           tc.name, tc.N, tc.num_bins, dist_name(tc.dist), ok ? "PASS" : "FAIL");
    if (!ok) printf("  (bin %d: got %d, expected %d)", first_bad, got_val, ref_val);
    printf("\n");
    return ok;
}

static void run_perf(const TestCase& tc, int iters) {
    auto h_in = generate(tc.N, tc.num_bins, tc.dist, 0xBEEFu);

    int *d_in, *d_hist;
    CUDA_CHECK(cudaMalloc(&d_in,   tc.N        * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_hist, tc.num_bins * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), tc.N * sizeof(int), cudaMemcpyHostToDevice));

    // Warm-up
    for (int i = 0; i < 3; ++i) {
        CUDA_CHECK(cudaMemset(d_hist, 0, tc.num_bins * sizeof(int)));
        solve(d_in, d_hist, tc.N, tc.num_bins);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) {
        // Zero histogram before each call (as V0 API expects).
        cudaMemsetAsync(d_hist, 0, tc.num_bins * sizeof(int));
        solve(d_in, d_hist, tc.N, tc.num_bins);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);

    double per_call_ms = ms / iters;
    // Effective input bandwidth: bytes read from `input` per call.
    double gib_per_s = (double(tc.N) * sizeof(int)) / (per_call_ms * 1e-3) / (1024.0*1024.0*1024.0);
    double gsamps    = double(tc.N) / (per_call_ms * 1e-3) / 1e9;

    printf("  [%-18s] N=%9d bins=%5d dist=%-10s  iters=%d  "
           "avg=%.3f ms  %.2f Gsamples/s  %.2f GiB/s\n",
           tc.name, tc.N, tc.num_bins, dist_name(tc.dist),
           iters, per_call_ms, gsamps, gib_per_s);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_in); cudaFree(d_hist);
}

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("Device: %s (SM %d.%d)\n\n", prop.name, prop.major, prop.minor);
    if (prop.major < 7) {
        fprintf(stderr, "This kernel requires SM 7.0+ for __match_any_sync.\n");
        return 1;
    }

    // ---------- Correctness ----------
    printf("=== Correctness ===\n");
    std::vector<TestCase> correctness = {
        {"tiny_uniform",        100,   16,  Dist::Uniform},
        {"tiny_sequential",     100,   16,  Dist::Sequential},
        {"small_uniform",     10000,  256,  Dist::Uniform},
        {"small_skewed",      10000,  256,  Dist::Skewed},
        {"small_all_same",    10000,  256,  Dist::AllSame},
        {"med_uniform_1k",   500000, 1024,  Dist::Uniform},
        {"med_skewed_1k",    500000, 1024,  Dist::Skewed},
        {"large_uniform_256", 5000000, 256, Dist::Uniform},
        {"large_skewed_256",  5000000, 256, Dist::Skewed},
        {"large_uniform_4k",  5000000, 4096, Dist::Uniform},
        {"nonaligned_N",       12345,  128, Dist::Uniform}, // N not multiple of stride
    };
    int pass = 0, fail = 0;
    for (auto& tc : correctness) (run_correctness(tc) ? pass : fail)++;
    printf("  --> %d passed, %d failed\n\n", pass, fail);

    // ---------- Performance ----------
    printf("=== Performance ===\n");
    std::vector<TestCase> perf = {
        {"1M uniform 256",   1'000'000,  256, Dist::Uniform},
        {"1M skewed  256",   1'000'000,  256, Dist::Skewed},
        {"1M allsame 256",   1'000'000,  256, Dist::AllSame},
        {"16M uniform 256", 16'000'000,  256, Dist::Uniform},
        {"16M skewed  256", 16'000'000,  256, Dist::Skewed},
        {"16M allsame 256", 16'000'000,  256, Dist::AllSame},
        {"16M uniform 1k",  16'000'000, 1024, Dist::Uniform},
        {"16M uniform 4k",  16'000'000, 4096, Dist::Uniform},
        {"64M uniform 256", 64'000'000,  256, Dist::Uniform},
        {"64M skewed  256", 64'000'000,  256, Dist::Skewed},
    };
    for (auto& tc : perf) run_perf(tc, 50);

    return fail == 0 ? 0 : 1;
}

//*/

//------------------------------------------------------------------------------
//question 0:

/*
please generate a cuda file

1. save it to /home/z0s06al/cuda/leet/histogrammingV1/histogrammingV1.cu

2. solve the Histogramming problem, same as histogrammingV0.cu

3. the code function api same as histogrammingV0.cu

4. add a main function, generate several test cases, to verify:
1) the code calculation accuracy
2) loop the test code to test the code performance

Looking at V0 first — it already uses shared-memory privatization. A natural V1 improvement is **warp-aggregated atomics**: lanes within a warp that would hit the same bin coalesce their increments via `__match_any_sync` and let one representative do the add. This cuts shared-atomic pressure dramatically on skewed inputs. 

Created [](file:///home/z0s06al/cuda/leet/histogrammingV1/histogrammingV1.cu)

Ran terminal command:  cd /home/z0s06al/cuda/leet/histogrammingV1 && nvcc -O3 -arch=sm_70 -std=c++14 histogrammingV1.cu -o histogrammingV1 2>&1 | tail -20 && ./histogrammingV1

All 11 correctness tests pass, and the performance results demonstrate exactly what warp aggregation is designed to accomplish.

## Summary

Created histogrammingV1.cu.

### V1 vs V0 — the optimization

V0 already uses shared-memory privatization (per-block private histogram → merge). V1 adds **warp-aggregated atomics** on top:

```cpp
unsigned peers  = __match_any_sync(active, bin);   // lanes with same bin
int leader      = __ffs(peers) - 1;                // lowest such lane
if (lane == leader) atomicAdd(&sdata[bin], __popc(peers));
```

Within each warp, all 32 lanes' bin values are compared in one instruction. Lanes that would hit the same bin form a group, and only **one** representative issues an `atomicAdd(count)` — instead of `count` separate atomics that would serialize on the same address.

### Robust warp-collective loop

The loop is restructured so all 32 lanes of a warp step to the same `base` value, ensuring `__ballot_sync`/`__match_any_sync` always see a well-defined active mask (avoids Volta ITS pitfalls on the tail iteration where `i >= N`).

### Test harness (same `solve` API as V0)
- **CPU reference** using `std::memset` + plain increments.
- **4 input distributions**: uniform, skewed (80% on bin 0), all-same, sequential — chosen to exercise varying atomic-contention patterns.
- **11 correctness cases** covering tiny/small/medium/large N, bin counts 16/128/256/1024/4096, and a non-aligned N.
- **10 perf cases** with warmup + `cudaEvent` timing, reporting ms/call, **Gsamples/s**, and effective **GiB/s** bandwidth.

### Results on V100

The payoff of warp aggregation is dramatic on contended distributions:

| Workload (16M samples, 256 bins) | Throughput |
|---|---|
| uniform | 48 Gsamples/s |
| skewed 80% → bin 0 | **133 Gsamples/s** |
| all_same | **167 Gsamples/s** |

Where V0 would slow down on skewed/all-same inputs (32 lanes serializing on one shared-mem address), V1 speeds up because `__match_any_sync` collapses those 32 adds into 1 add of value 32.

Made changes.
*/
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//question 1:
/*
why here using blockDim.x as stride?
    // --- Phase 1: zero the private histogram ---
    for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
        sdata[i] = 0;
    }

## Why `blockDim.x` is the stride

This is a **cooperative strided loop** — the standard idiom for having a whole block collectively touch an array whose size may not equal the block size.

### The pattern

```cpp
for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
    sdata[i] = 0;
}
```

- **Start:** each thread starts at its own index `threadIdx.x` (0, 1, 2, …, `blockDim.x - 1`).
- **Stride:** each thread jumps forward by exactly the block size, so the next thread's next slot is right after this thread's current slot — no gaps, no overlaps.

Think of `blockDim.x` threads standing in a row, each planting a flag at position `threadIdx.x`. Then all step forward together by `blockDim.x` positions and plant again. Repeat until the array is covered.

---

### Why `blockDim.x` specifically (and not something else)

| Candidate stride | What would happen |
|---|---|
| `blockDim.x` ✓ | Each element is written by exactly one thread; adjacent threads write adjacent slots. |
| `1` | All threads try to write `sdata[0]`, then all write `sdata[1]`, … — 511 out of 512 do nothing useful per step; race condition. |
| `num_bins` | Only thread 0's first iteration falls in range if `num_bins ≤ blockDim.x`; catastrophically wrong. |
| `blockDim.x * 2` | Skips half the array — bins at odd multiples of `blockDim.x` never get zeroed. |

`blockDim.x` is the **only** stride that partitions the array into disjoint contiguous chunks of size `blockDim.x`, with each thread owning one slot per chunk.

---

### Why this ensures correctness

Two properties matter:

1. **Every index is covered** — the sequence `threadIdx.x, threadIdx.x + blockDim.x, threadIdx.x + 2·blockDim.x, …` for `threadIdx.x ∈ [0, blockDim.x)` unioned across all threads gives you exactly `{0, 1, 2, …, num_bins-1}` (up to the loop bound).
2. **No index is written twice** — no race, no double-zeroing.

---

### Three concrete examples with `blockDim.x = 512`

**Case 1 — `num_bins = 256`** (smaller than block):

| Iteration | Threads that write | What they write |
|---|---|---|
| 0 | tid 0..255 (i=0..255) | `sdata[0..255]` |
| 0 | tid 256..511 (i=256..511, but 256 ≥ 256 → skip) | nothing |

Done in 1 pass. Threads 256..511 loop-check once and exit immediately.

**Case 2 — `num_bins = 512`** (exactly block-sized):

Every thread writes exactly once. `sdata[tid] = 0`. One pass, no idle threads.

**Case 3 — `num_bins = 1024`** (2× block):

| Iteration | i for tid 0 | i for tid 1 | … | i for tid 511 |
|---|---|---|---|---|
| 0 | 0 | 1 | … | 511 |
| 1 | 512 | 513 | … | 1023 |
| 2 | 1024 (skip) | 1025 (skip) | … | 1535 (skip) |

Two passes. Every bin written exactly once.

**Case 4 — `num_bins = 700`** (not a multiple of block):

- Iteration 0: threads 0..511 write `sdata[0..511]`.
- Iteration 1: thread 0 writes `sdata[512]`, thread 1 writes `sdata[513]`, …, thread 187 writes `sdata[699]`. Threads 188..511 have `i = 700..1023 ≥ 700` → exit.

The "ragged tail" is handled naturally by the loop condition — no special case needed.

---

### Bonus: memory-access benefit

Within one iteration, thread `k` writes `sdata[base + k]` where `base = iter * blockDim.x`. Adjacent threads write adjacent shared-memory addresses → **conflict-free bank access** (each thread hits a different bank in the 32-way-banked shared memory).

Contrast with `i = threadIdx.x * num_bins/blockDim.x` (stride-per-thread rather than per-warp) — that would put adjacent threads on far-apart banks or the same bank, degrading throughput.

---

### Same pattern appears three more times in this file

You'll notice the exact same idiom in:
- **Phase 3** (histogrammingV1.cu) — flushing shared bins to global.
- **Phase 2's warp-loop** (histogrammingV1.cu) — using `blockDim.x * gridDim.x` as stride, which is the grid-level generalization (whole grid steps together instead of one block).

It's such a common pattern in CUDA that NVIDIA calls it the "**grid-stride loop**" (block-level here, grid-level in phase 2). It lets the kernel decouple work-size from launch-size — you can launch any number of threads and still cover any array.    
*/
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 2:
/*
don't understand these 2, please use detailed examples to explain
1. num_bins Only thread 0's first iteration falls in range if num_bins ≤ blockDim.x; catastrophically wrong.
2. blockDim.x * 2   Skips half the array — bins at odd multiples of blockDim.x never get zeroed.

Good question — and looking back at my previous message, my case-1 description was actually wrong (I had it backwards). Let me correct that and work through both examples properly.

---

## Corrected: what really happens with `stride = num_bins`

The failure mode is the **opposite** of what I said: `stride = num_bins` works fine when `num_bins ≤ blockDim.x`, but **fails when `num_bins > blockDim.x`**. Here's why.

### The mechanics

```cpp
for (int i = threadIdx.x; i < num_bins; i += num_bins) {
    sdata[i] = 0;
}
```

Trace what each thread does:
- Iteration 0: `i = threadIdx.x`
- Iteration 1: `i = threadIdx.x + num_bins` — but this is already `≥ num_bins` (since `threadIdx.x ≥ 0`), so the loop exits immediately.

**So each thread writes at most one element.** That's the crux — total writes ≤ `blockDim.x`.

### Example A — `blockDim.x = 512`, `num_bins = 300` (case `num_bins < blockDim.x`)

| Thread | i on iter 0 | Result |
|---|---|---|
| 0 | 0 | writes `sdata[0]` |
| 1 | 1 | writes `sdata[1]` |
| … | … | … |
| 299 | 299 | writes `sdata[299]` |
| 300 | 300 (≥ 300) | skip — exits |
| … | … | … |
| 511 | 511 | skip |

Total writes = 300 = `num_bins` → **every bin covered exactly once**. This case actually works (by accident).

### Example B — `blockDim.x = 512`, `num_bins = 1024` (case `num_bins > blockDim.x`) — the failure

| Thread | i on iter 0 | i on iter 1 | Result |
|---|---|---|---|
| 0 | 0 | 0 + 1024 = 1024 → exit | writes `sdata[0]` |
| 1 | 1 | 1025 → exit | writes `sdata[1]` |
| … | … | … | … |
| 511 | 511 | 1535 → exit | writes `sdata[511]` |

**Total writes = 512.** But `num_bins = 1024`. **Bins 512..1023 are never zeroed!**

If shared memory happened to contain stale garbage there (from a previous kernel launch or reuse), the histogram would silently accumulate on top of nonsense values. Undetectable in tests until you look at bins ≥ 512.

### Example C — `blockDim.x = 512`, `num_bins = 4096` — even worse

Only bins 0..511 get zeroed. **87.5% of the histogram is left uninitialized.**

---

### Why `stride = blockDim.x` is the right choice

Each thread does `⌈num_bins / blockDim.x⌉` iterations, marching in lockstep by `blockDim.x` per step. Every bin gets touched exactly once regardless of the ratio between `num_bins` and `blockDim.x`.

Corrected summary of that row:

| Stride | Behavior |
|---|---|
| `num_bins` | Each thread writes at most 1 element → total writes ≤ `blockDim.x`. **Fails silently when `num_bins > blockDim.x`** (later bins left uninitialized). |

---

## `stride = 2 * blockDim.x` — the "skip half" failure

```cpp
for (int i = threadIdx.x; i < num_bins; i += 2 * blockDim.x) {
    sdata[i] = 0;
}
```

Now each thread jumps by `2 * blockDim.x`. Let's see what indices are ever visited.

### Example — `blockDim.x = 8` (small for readability), `num_bins = 32`

Stride = 16. Trace all threads:

| Thread | Iter 0 (i = tid) | Iter 1 (i = tid + 16) | Iter 2 (i = tid + 32) |
|---|---|---|---|
| 0 | **0** | **16** | 32 → exit |
| 1 | **1** | **17** | 33 → exit |
| 2 | **2** | **18** | 34 → exit |
| 3 | **3** | **19** | 35 → exit |
| 4 | **4** | **20** | 36 → exit |
| 5 | **5** | **21** | 37 → exit |
| 6 | **6** | **22** | 38 → exit |
| 7 | **7** | **23** | 39 → exit |

The set of indices actually written:
```
{0..7, 16..23}
```

Never written: **`{8..15, 24..31}`** — half the array.

### Why?

Adjacent threads' start values cover `[0, blockDim.x)` — the first 8 indices. Adding `2 * blockDim.x` skips right past the next `blockDim.x` indices and lands in the second block-window. So the pattern is:

```
tile written by tid 0..7:  [====]________[====]________
tile skipped:              ________[====]________[====]
                            0..7   8..15 16..23 24..31
```

The "holes" are exactly the ranges `[blockDim.x, 2·blockDim.x)`, `[3·blockDim.x, 4·blockDim.x)`, `[5·blockDim.x, 6·blockDim.x)`, …  — **every odd multiple of `blockDim.x`** as I mentioned.

### Realistic scaled-up case — `blockDim.x = 512`, `num_bins = 1024`

Stride = 1024. Each thread runs exactly one iteration, writing `sdata[0..511]`. Bins **512..1023** are left uninitialized. Same failure shape.

### The general rule

Any stride that's a **multiple** of `blockDim.x` other than `blockDim.x` itself misses `blockDim.x` indices for every `blockDim.x` it covers. So:
- `stride = 3 * blockDim.x` → misses 2/3 of the array.
- `stride = 4 * blockDim.x` → misses 3/4.

And any stride that's **less** than `blockDim.x` (say `stride = 1`) causes **races**: multiple threads write to the same index simultaneously — writes to the same word aren't guaranteed to produce a well-defined value (though for setting to zero the answer is still zero, so this particular case happens to survive; but the pattern is fundamentally broken).

`blockDim.x` is the unique stride that:
1. Covers **every** index (up to `num_bins`), and
2. Has **exactly one** thread write to each index (no races).
*/

//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 3:
/*
don't understand, please use detailed examples to explain:

Phase 3 (histogrammingV1.cu:67-70) — flushing shared bins to global.
Phase 2's warp-loop (histogrammingV1.cu:50-62) — using blockDim.x * gridDim.x as stride, which is the grid-level generalization (whole grid steps together instead of one block).
It's such a common pattern in CUDA that NVIDIA calls it the "grid-stride loop" (block-level here, grid-level in phase 2). It lets the kernel decouple work-size from launch-size — you can launch any number of threads and still cover any array.

## The two patterns side by side

Both loops use the same *shape* — "start at my ID, step forward by some stride" — but the two strides answer different questions:

| Loop | Stride | Who cooperates | What gets covered |
|---|---|---|---|
| **Block-stride** (phases 1 & 3) | `blockDim.x` | threads within one **block** | the shared array (`num_bins` elements), covered once **per block** |
| **Grid-stride** (phase 2) | `blockDim.x * gridDim.x` | threads across the **whole grid** | the input array (`N` elements), covered once **in total** |

The difference is fundamental: phase 1 & 3 do the same work in every block (each block owns a private shared histogram it must zero and flush). Phase 2 divides the input array across every thread in the entire grid so no element is processed twice.

---

## Phase 3 — block-stride flush to global (detailed walk)

```cpp
for (int i = threadIdx.x; i < num_bins; i += blockDim.x) {
    int v = sdata[i];
    if (v > 0) atomicAdd(&histogram[i], v);
}
```

### Example — `blockDim.x = 512`, `num_bins = 1024`, `gridDim.x = 3` blocks

Each block has its own `sdata[0..1023]` filled by phase 2. Now every block flushes its 1024 counts into the single global `histogram[0..1023]`.

**What thread `(blockIdx=1, threadIdx=7)` does:**

| Iteration | `i = 7 + iter*512` | Action |
|---|---|---|
| 0 | 7 | `atomicAdd(&histogram[7], sdata[7])` |
| 1 | 519 | `atomicAdd(&histogram[519], sdata[519])` |
| 2 | 1031 → exit | |

Two iterations, two atomic adds — into the *block's own* view of the global histogram.

**What all threads of block 1 do collectively:**
- Iteration 0: threads 0..511 flush `sdata[0..511]` → `histogram[0..511]` (one atomic each).
- Iteration 1: threads 0..511 flush `sdata[512..1023]` → `histogram[512..1023]`.

**Every block does the same 1024 flushes.** So global `histogram[b]` receives an atomic add from every block that had any samples in bin `b`. With 3 blocks and 1024 bins, up to `3 × 1024 = 3072` global atomic adds total.

### The key property

Phase 3 is **block-stride** because each block must independently traverse its own `sdata`. Blocks don't cooperate here — they each own a separate shared-memory region. The stride `blockDim.x` matches the size of the "cooperating group" (one block).

### Contrast: what would break if you used `blockDim.x * gridDim.x` here?

With 3 blocks and 512 threads, stride would be 1536. Thread `(blockIdx=1, threadIdx=7)` would use `i = 7`, then `i = 1543` → exit. It writes only `histogram[7]`. But which block's `sdata[7]` does it use? Its own (`sdata[7]` of block 1). Meanwhile block 0's `sdata[519]` never gets flushed, because no thread in block 0 reaches `i = 519` (thread 7 goes 7 → 1543 → exit; block-0 thread 519 doesn't exist). **Half the counts vanish.** So grid-stride would be wrong here.

---

## Phase 2 — grid-stride loop (with warp-collective structure)

```cpp
const int lane           = threadIdx.x & 31;
const int warp_start_tid = blockIdx.x * blockDim.x + (threadIdx.x - lane);
const int stride         = blockDim.x * gridDim.x;

for (int base = warp_start_tid; base < N; base += stride) {
    int i = base + lane;
    // ... process input[i]
}
```

Ignore the warp-alignment trick (`- lane` and `+ lane`) for a moment and consider the plain grid-stride form used in V0:

```cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x * gridDim.x;
for (int i = tid; i < N; i += stride) { ... }
```

### Example — `N = 1,000,000`, `blockDim.x = 512`, `gridDim.x = 123`

- Total threads in the launch: `123 × 512 = 62,976`.
- Stride: `62,976`.
- Each thread's iteration count: `⌈1,000,000 / 62,976⌉ = 16` (roughly).

**Thread `(blockIdx=0, threadIdx=0)`:**
- `tid = 0`. Processes `input[0], input[62976], input[125952], input[188928], …, input[944640]`. 16 iterations, then i = 1,007,616 → exit.

**Thread `(blockIdx=0, threadIdx=1)`:**
- `tid = 1`. Processes `input[1], input[62977], input[125953], …, input[944641]`. Same 16 iterations, shifted by 1.

**Thread `(blockIdx=122, threadIdx=511)`** (the very last thread):
- `tid = 62,975`. Processes `input[62975], input[125951], …, input[944623]`. It exits after 15 iterations because `62975 + 15*62976 = 1,007,615 ≥ 1,000,000`.

Note how threads near the "tail" iterate one fewer time — the loop handles this automatically. **Every input index is visited by exactly one thread.**

### Why `blockDim.x * gridDim.x` is the correct grid-stride

Consecutive `tid` values (0, 1, 2, …, 62975) partition the first `62976` input elements. Then adding `stride = 62976` shifts the whole batch forward by exactly one block's worth of threads to cover the next batch. No overlap, no gaps — same reasoning as block-stride, just at grid scale.

**Coalescing bonus:** adjacent lanes in a warp have `tid` differing by 1, so they read `input[i], input[i+1], input[i+2], …` — 32 consecutive 4-byte reads = one 128-byte transaction, ideal for global memory.

### Visual — how the input array is partitioned

For a tiny example with `N = 24`, 2 blocks of 4 threads, `stride = 8`:

```
input index:  0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
handled by:  b0 b0 b0 b0 b1 b1 b1 b1 b0 b0 b0 b0 b1 b1 b1 b1 b0 b0 b0 b0 b1 b1 b1 b1
             t0 t1 t2 t3 t0 t1 t2 t3 t0 t1 t2 t3 t0 t1 t2 t3 t0 t1 t2 t3 t0 t1 t2 t3
             └──iter 0──────────────┘└──iter 1──────────────┘└──iter 2──────────────┘
```

Every thread does 3 iterations; every index handled exactly once.

### Contrast: what if you used `blockDim.x` (block-stride) instead?

With `stride = 4`:
- Thread `(b0, t0)` handles indices 0, 4, 8, 12, 16, 20.
- Thread `(b1, t0)` also handles indices 0, 4, 8, 12, 16, 20 — the **same ones**!

Every index would be processed once **per block**, causing correctness bugs (over-counting by a factor of `gridDim.x`) and wasted work. **Grid-stride is required** whenever the array is a shared workload distributed across the whole launch.

---

## Why V1's phase 2 uses the "warp-aligned" variant

The V1 twist is that all 32 lanes of a warp step to the same `base`, and each lane offsets by its `lane` within the warp:

```cpp
warp_start_tid = blockIdx.x * blockDim.x + (threadIdx.x - lane);
//               ^^^^ block start ^^^^^^^^^   ^^^^ warp start within block ^^^^

for (base = warp_start_tid; base < N; base += stride) {
    int i = base + lane;  // this lane's actual index
    ...
}
```

Compare with the plain V0 version `for (i = tid; i < N; i += stride)`:

| Aspect | V0 (per-thread) | V1 (per-warp-aligned) |
|---|---|---|
| Loop counter | `i` (each thread's own) | `base` (shared by 32 lanes) |
| Termination check | `i < N` — differs across lanes | `base < N` — same for whole warp |
| Reachability at tail | Lanes may exit at different iterations | All 32 lanes always reach the loop body together (or none do) |

This matters because inside the body we call `__ballot_sync(0xFFFFFFFF, i < N)` and `__match_any_sync(active, bin)` — both **warp-collective** intrinsics that need all 32 lanes to reach the same instruction. On the Volta+ independent-thread-scheduling model, a plain `for (i = tid; i < N; i += stride)` could have lanes at different loop iterations at the tail, breaking the collective assumption.

The warp-aligned form guarantees perfect lockstep, with the intra-iteration `if (i < N)` handling the tail via the `active` mask.

### Example of a tail iteration — `N = 100`, `stride = 64`, `blockDim.x = 32`, `gridDim.x = 2`

Warp of block 1 has `warp_start_tid = 32`, `lane = 0..31`:
- Iteration 0: `base = 32`, so `i = 32..63`. All 32 lanes have `i < 100` → active mask = `0xFFFFFFFF`. All process an element.
- Iteration 1: `base = 96`, so `i = 96..127`. Lanes 0..3 have `i = 96..99 < 100`. Lanes 4..31 have `i ≥ 100`.
  - `__ballot_sync(0xFFFFFFFF, i < 100)` returns `active = 0x0000000F` (bits 0..3 set).
  - Inside `if (i < N)`, only lanes 0..3 read `input[i]`.
  - `__match_any_sync(0x0000000F, bin)` restricts matching to those 4 lanes.
- Iteration 2: `base = 160 ≥ 100` → loop exits, all 32 lanes together.

Every input from 0 to 99 processed exactly once by exactly one lane, and the warp-collective intrinsics always see a valid `active` mask.

---

## Summary — the "grid-stride loop" idiom

The core NVIDIA-recommended pattern is:

```cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
    process(i);
}
```

Two properties that make it universally useful:

1. **Decouples launch size from problem size.** You could launch 1 block of 32 threads on `N=1B` elements and it would still be correct (just slow). You could launch 100 000 blocks on `N=100` and only the first 100 threads do work (rest exit immediately). Kernel logic doesn't care.

2. **Reuses threads across many elements** — useful for latency-hiding (`coarse_factor` batches of independent memory reads outstanding per thread) and amortizes fixed-per-thread cost.

The **block-stride** variant in phases 1 & 3 is the same idea at a smaller scope: "cooperating group covers a shared array once."
*/

//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 4:
/*
don't understand this, explain with detailed examples:
why you say:
the same ones?

Thread (b0, t0) handles indices 0, 4, 8, 12, 16, 20.
Thread (b1, t0) also handles indices 0, 4, 8, 12, 16, 20 — the same ones!

input index: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
handled by: b0 b0 b0 b0 b1 b1 b1 b1 b0 b0 b0 b0 b1 b1 b1 b1 b0 b0 b0 b0 b1 b1 b1 b1
t0 t1 t2 t3 t0 t1 t2 t3 t0 t1 t2 t3 t0 t1 t2 t3 t0 t1 t2 t3 t0 t1 t2 t3
└──iter 0──────────────┘└──iter 1──────────────┘└──iter 2──────────────┘

## The two examples aren't the same setup

The confusion is that I gave two *different* strides in the same section. Let me separate them clearly.

### The visual diagram — that one uses **grid-stride = 8** (correct)

```cpp
int tid    = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x * gridDim.x;   // = 4 * 2 = 8   ← grid-level
for (int i = tid; i < N; i += stride) { ... }
```

With `blockDim.x = 4`, `gridDim.x = 2`:
- Thread `(b0, t0)`: `tid = 0`, stride = 8 → indices **0, 8, 16**
- Thread `(b1, t0)`: `tid = 4·1 + 0 = 4`, stride = 8 → indices **4, 12, 20**

Different indices ✓. That's the diagram, and it works.

---

### The "what if you used block-stride" case — stride = 4 (wrong)

Now imagine someone *incorrectly* used `blockDim.x` (= 4) as the stride:

```cpp
int tid    = blockIdx.x * blockDim.x + threadIdx.x;
int stride = blockDim.x;               // = 4   ← wrong! block-level, no gridDim
for (int i = tid; i < N; i += stride) { ... }
```

Let's trace all threads:

| Thread | `tid` | Indices visited (step = 4, N = 24) |
|---|---|---|
| (b0, t0) | 0 | 0, 4, 8, 12, 16, 20 |
| (b0, t1) | 1 | 1, 5, 9, 13, 17, 21 |
| (b0, t2) | 2 | 2, 6, 10, 14, 18, 22 |
| (b0, t3) | 3 | 3, 7, 11, 15, 19, 23 |
| (b1, t0) | **4** | **4, 8, 12, 16, 20** (only, since 24 exits) |
| (b1, t1) | 5 | 5, 9, 13, 17, 21 |
| (b1, t2) | 6 | 6, 10, 14, 18, 22 |
| (b1, t3) | 7 | 7, 11, 15, 19, 23 |

I misstated it earlier — `(b1, t0)` starts at `tid = 4`, not 0. My apologies for that error. But the **collision problem is real** — just look at what happens to **index 4**:

- `(b0, t0)` reaches index 4 on iteration 1 (0 → 4).
- `(b1, t0)` reaches index 4 on iteration 0 (starts at tid = 4).

**Both threads process `input[4]`!** In a histogram, that means `input[4]`'s bin gets incremented **twice** — over-counting.

### Let me highlight every collision

Marking indices covered by both `b0` and `b1`:

```
index:      0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
b0 threads: 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23   (all!)
b1 threads:             4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23   (from 4 onwards)
                        ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
                                          DOUBLE-COUNTED (20 out of 24 indices)
```

With `stride = 4` (block-level), block 0's threads eventually visit **every** index 0..23 (because 4 threads × step 4 = full coverage of a 24-element array). Block 1's threads also visit every index from 4 upward. The 20 indices in `[4, 24)` get counted twice.

### Contrast: with **grid-stride = 8** (correct)

```
index:      0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
handled by: b0 b0 b0 b0 b1 b1 b1 b1 b0 b0 b0 b0 b1 b1 b1 b1 b0 b0 b0 b0 b1 b1 b1 b1
```

Each index has **exactly one** handler. That's what the diagram shows.

---

## The corrected general statement

- **Right claim:** "If you used stride = `blockDim.x` (block-stride) instead of `blockDim.x * gridDim.x` (grid-stride) for phase 2, then indices `≥ blockDim.x` get processed by multiple blocks."

- **Wrong wording from before:** "Thread (b1, t0) also handles 0, 4, 8, ..." — that would only be true if I'd made `tid = threadIdx.x` (ignoring `blockIdx`). With `tid = blockIdx.x * blockDim.x + threadIdx.x`, block 1's t0 starts at 4, not 0. So the two threads I compared don't have *identical* index lists, but their lists **overlap** on `{4, 8, 12, 16, 20}`.

### Why the collision still causes a bug

For histogram counting, hitting the same input twice adds 2 to a bin instead of 1. Over-counting scales linearly with `gridDim.x` — with 100 blocks, every index in `[blockDim.x, N)` would be counted ~100 times. That's why phase 2 **must** use `blockDim.x * gridDim.x` as the stride.

### Simple rule to remember

- **stride = `blockDim.x`** → the array is walked once **per block** (many times total).
- **stride = `blockDim.x * gridDim.x`** → the array is walked once **per grid** (exactly once total).

Phase 1 & 3 want the first behavior (each block's private shared array must be fully covered by that block's threads). Phase 2 wants the second (the input array is a single global workload distributed across all blocks).
*/
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 4:
/*
I still don't understand why phase 1 and 3 stride has to be blockDim.x, can not be other values. please use detailed examples to explain

## The core mathematical picture

The loop always **starts** at `threadIdx.x`. Since `threadIdx.x` takes values `{0, 1, 2, …, blockDim.x − 1}` across the block, the **set of starting indices is fixed** — it's the contiguous range `[0, B)` where `B = blockDim.x`.

With stride `S`, thread `tid` visits indices `{tid, tid+S, tid+2S, …}`. So **index `i` is visited by thread `tid` if and only if:**

$$\text{tid} \equiv i \pmod S \quad \text{AND} \quad 0 \le \text{tid} < B$$

That's the only equation you need. Two properties matter:

- **Coverage:** every `i` in `[0, num_bins)` must have *at least one* matching `tid`.
- **Uniqueness:** each `i` should have *at most one* matching `tid` (no race/double-work).

Both properties are simultaneously satisfied **only when `S = B`**. Here's why.

---

## Concrete setup — `B = 4`, `num_bins = 12`

I'll try three stride choices and see what indices get visited.

---

### Case A — `S = 4` (correct, `S = B`)

Every thread advances by exactly 4 per iteration:

| Thread | Iter 0 | Iter 1 | Iter 2 | Iter 3 (exit) |
|---|---|---|---|---|
| tid = 0 | 0 | 4 | 8 | 12 → exit |
| tid = 1 | 1 | 5 | 9 | 13 → exit |
| tid = 2 | 2 | 6 | 10 | 14 → exit |
| tid = 3 | 3 | 7 | 11 | 15 → exit |

Coverage map:
```
index:      0 1 2 3 4 5 6 7 8 9 10 11
written by: 0 1 2 3 0 1 2 3 0 1  2  3
                          (thread IDs)
```

**Every index written by exactly one thread.** No gaps, no races, no wasted work.

---

### Case B — `S = 2` (too small, `S < B`) — races

Each thread advances by only 2 per iteration:

| Thread | Iter 0 | Iter 1 | Iter 2 | Iter 3 | Iter 4 | Iter 5 |
|---|---|---|---|---|---|---|
| tid = 0 | 0 | 2 | 4 | 6 | 8 | 10 |
| tid = 1 | 1 | 3 | 5 | 7 | 9 | 11 |
| tid = 2 | 2 | 4 | 6 | 8 | 10 | 12 → exit |
| tid = 3 | 3 | 5 | 7 | 9 | 11 | 13 → exit |

Coverage map:
```
index:      0  1  2   3   4   5   6   7   8   9   10  11
written by: 0  1  0,2 1,3 0,2 1,3 0,2 1,3 0,2 1,3 0,2 1,3
```

**Indices 2..11 are written by TWO threads simultaneously.** In phase 1 all writes are `0` so you *appear* to survive, but:

- **Wasted work:** 3× the shared-memory writes needed.
- **Undefined behavior technically:** concurrent non-atomic writes to the same location are UB in CUDA, even if all writes are the same value. The compiler is allowed to reorder or fuse them in surprising ways.

**Fatal in phase 3:**
```cpp
int v = sdata[i];
if (v > 0) atomicAdd(&histogram[i], v);
```
If tid 0 and tid 2 both read `sdata[4]` (say `v = 15`) and both call `atomicAdd(&histogram[4], 15)`, then `histogram[4]` gets **+30** instead of **+15**. **Every bin from index 2 onward gets counted twice.** The final histogram is silently wrong.

---

### Case C — `S = 6` (too large, `S > B`) — gaps

Each thread advances by 6 per iteration:

| Thread | Iter 0 | Iter 1 | Iter 2 (exit) |
|---|---|---|---|
| tid = 0 | 0 | 6 | 12 → exit |
| tid = 1 | 1 | 7 | 13 → exit |
| tid = 2 | 2 | 8 | 14 → exit |
| tid = 3 | 3 | 9 | 15 → exit |

Coverage map:
```
index:      0 1 2 3  4     5     6 7 8 9  10    11
written by: 0 1 2 3  —     —     0 1 2 3  —     —
                  (never)(never)          (never)(never)
```

**Indices 4, 5, 10, 11 are never touched.**

- **In phase 1:** `sdata[4], sdata[5], sdata[10], sdata[11]` keep whatever garbage was in shared memory. Phase 2's `atomicAdd(&sdata[bin], …)` accumulates *on top of garbage*. Wrong.
- **In phase 3:** even if phase 1 somehow zeroed those bins, phase 3 would never flush their counts to global. `histogram[4], histogram[5], histogram[10], histogram[11]` receive nothing from this block. Wrong.

---

### Case D — `S = 8` (even bigger gap)

| Thread | Iter 0 | Iter 1 |
|---|---|---|
| tid = 0 | 0 | 8 |
| tid = 1 | 1 | 9 |
| tid = 2 | 2 | 10 |
| tid = 3 | 3 | 11 |

Coverage map:
```
index:      0 1 2 3 4 5 6 7 8 9 10 11
written by: 0 1 2 3 — — — — 0 1  2  3
```

Half the array missed. The pattern generalizes: with `S > B`, you skip `S − B` indices in every window of `S`.

---

## The general rule

Combining coverage and uniqueness:

| Stride | Coverage | Uniqueness | Verdict |
|---|---|---|---|
| `S = 1` | ✓ (everything visited) | ✗ (every index written by many threads) | races, worst wastage |
| `S < B` | ✓ | ✗ (each index written by `⌈B/S⌉` threads) | races → wrong phase 3 |
| `S = B` | ✓ | ✓ | **correct** |
| `S > B`, S multiple of B | partial | ✓ | gaps |
| `S > B`, arbitrary | partial | ✓ | gaps |

**Only `S = B` gives both.**

Restated: the start set `{0, 1, …, B−1}` has size `B`. If your stride is `S`, you can only visit `B` distinct residues mod `S`. To cover the full range `[0, num_bins)` you need every residue in `[0, S)` to be one of your starts — meaning `S ≤ B`. To have each index visited only once, you need each residue in `[0, S)` to appear *at most* once as a start — meaning `S ≥ B`. Together: `S = B`.

---

## Why phase 1 and phase 3 are so unforgiving

Both phases have the same shape but different failure modes:

**Phase 1 (init `sdata`):**
- **Gaps** ⇒ shared memory keeps random leftover values ⇒ phase 2's `atomicAdd(&sdata[bin], 1)` adds onto garbage ⇒ wrong histogram.
- **Races** ⇒ multiple threads writing 0 to the same location — appears to work but is undefined behavior, and duplicates the memory traffic.

**Phase 3 (flush `sdata` → `histogram`):**
- **Gaps** ⇒ some bins never atomic-added to global ⇒ under-counting.
- **Races** ⇒ two threads read the same `sdata[i]` and both perform `atomicAdd(&histogram[i], v)` ⇒ **double-counting**. (The `atomicAdd` is atomic, but it fires twice — the atomicity doesn't protect you from having called it twice.)

Both failure modes silently produce wrong histograms — no crash, no warning.

---

## Try it yourself: mental exercise

For `blockDim.x = 512, num_bins = 1024`:

- `S = 512`: thread 0 writes indices `{0, 512}`, thread 1 writes `{1, 513}`, …, thread 511 writes `{511, 1023}`. **Every bin covered once.** ✓
- `S = 256`: thread 0 writes `{0, 256, 512, 768}`, thread 256 also writes `{256, 512, 768, 1024→exit}`. **Bins 256+ get double-written.** ✗
- `S = 1024`: thread 0 writes only `{0}`, thread 1 only `{1}`, …, thread 511 only `{511}`. **Bins 512..1023 never touched.** ✗

So `S = blockDim.x` is not just a convention — it's the **unique** value that makes the strided pattern correct given that starts are `{0, …, blockDim.x − 1}`.
*/

//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 5:
/*
is blockDim.x * gridDim.x = total number of threads in the kernel?

**Yes** — for a 1D launch, `blockDim.x * gridDim.x` is exactly the total number of threads in the kernel.

## Why

- `blockDim.x` = threads per block (in the x-dimension).
- `gridDim.x` = blocks per grid (in the x-dimension).
- Multiplying them gives total threads in the launch.

### Example — V1's launcher

```cpp
int blocks = (N + THREADS * COARSE_FACTOR - 1) / (THREADS * COARSE_FACTOR);
histogram_kernel<<<blocks, THREADS, smem>>>(...);
```

For `N = 1,000,000`, `THREADS = 512`, `COARSE_FACTOR = 16`:
- `blocks = ⌈1,000,000 / 8192⌉ = 123`
- Total threads = `blockDim.x * gridDim.x = 512 * 123 = 62,976`

That's why the grid-stride `stride = blockDim.x * gridDim.x = 62,976` walks the input in "batches of one thread each" — every batch consumes exactly one element per thread across the whole grid.

## The full 3D version

For a multi-dimensional launch, the total is the product across all three dimensions of both:

$$\text{total threads} = (\text{blockDim.x} \cdot \text{blockDim.y} \cdot \text{blockDim.z}) \times (\text{gridDim.x} \cdot \text{gridDim.y} \cdot \text{gridDim.z})$$

The V1 kernel is purely 1D (`blockDim.y = blockDim.z = 1`, `gridDim.y = gridDim.z = 1`), so `blockDim.x * gridDim.x` covers it.

## Why this matters for the grid-stride loop

The invariant behind the pattern is:

> If I assign each thread a unique starting index in `[0, T)` (where `T` = total threads) and each thread strides by `T`, the union of all threads' visits perfectly partitions any array.

That partition property only holds because `stride == total_threads`. Any other value breaks either coverage or uniqueness — the same mathematical situation as the phase 1/3 discussion, just at grid scope.
*/
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 0:
//------------------------------------------------------------------------------


#if 0
# Histogramming on the GPU: Triton and CUDA

### From the first question to the last: problem, atomics, privatization, memory hierarchy, code, tests, measurements

Written 2026-11-22. Everything below was run and measured on this machine, not copied from memory, except where a
sentence says otherwise.

| Item | Value |
|---|---|
| GPU | NVIDIA GB200, 152 SMs (compute capability 10.0, "sm_100") |
| Software | Triton 3.8.0, PyTorch 2.14.0+cu130, CUDA toolkit 13.0 (nvcc 13.0.88) |
| Python env | /home/jupyter/envs/jeff_triton |
| Work folder | /home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/histgramming/ |
| This document | histogramming_v0.md (UTF-8, plain Markdown, no LaTeX) |

---

## 0. Questions and topics (start here)

### 0.1 The questions, in the order they were asked

| # | Question or request | Where the answer is |
|---|---|---|
| Q1 | "Generate Triton code for the LeetGPU Histogramming problem, with detailed comments, debug code and debug test cases, correctness tests, performance tests and printed perf counters, following the logic of the Box lecture, in plain Triton." | Sections 1, 3, 9, 10 |
| Q2 | "What exactly does the LeetGPU problem say?" (the statement was pasted later: bins up to 1024, performance case N = 50M with 256 bins) | Section 1 |
| Q3 | "Which logic does the Box lecture use?" (ECE408 lecture 12, atomic operations and histogramming) | Section 3 |
| Q4 | "I am totally lost: explain `histo_naive_kernel` and what `tl.atomic_add(histo_ptr + value, tl.full((BLOCK,), 1, tl.int32), mask=i < N)` does." | Sections 4 and 5 |
| Q5 | "Simplify: fewer call stacks, remove unnecessary functions such as sum() and solve(), remove unnecessary data structures such as buffers, one file, as simple as possible but correct and fast." | Section 10 |
| Q6 | "Do not use `tl.histogram`; implement it yourself in Triton." | Sections 6 and 9 |
| Q7 | "The atomics still go to L2. Avoid that, the way `tl.histogram` avoids it." | Sections 7, 8 and 9 |
| Q8 | "Explain `histo_kernel` (file histogramming_v0_3.py), the atomic line, and what `tl.debug_barrier()`, the `.cg` load and the final `tl.atomic_add` do." | Section 6 |
| Q9 | "In Triton, do ALL atomic operations (for example `tl.atomic_add`) ONLY happen in L2 and NEVER in L1? What about CUDA?" | Section 7 |
| Q10 | "Write all of this into one document, with CUDA code, examples and a list of the questions." | This file |
| Q11 | "Please bring the last session", then "please keep both 78e855d and f6d5793" (the dot version and the private-row version) | Section 16 |
| Q12 | "You also made some test code in /tmp, for example /tmp/ones_demo.py; please bring all of the related code about histogramming to the histgramming folder" (/tmp had been wiped) | Section 17 |
| Q13 | "Generate the code in cuda/leetgpu/histogramming/histogramming_v0.cu: follow the LeetGPU problem, detailed comments, debug code and debug cases, correctness and performance tests, printed perf counters, the Box lecture logic written in CUDA, one flat file, as simple as possible, and avoid 'the atomics still go to L2' the way tl.histogram does" | Section 18 |
| Q14 | "Totally lost: in `histo_naive_kernel`, why is it `tl.full((BLOCK,), 1, tl.int32)`? Can it cover all elements in the array? How do we know the exact value of `num_bins`?" | Section 19 |
| Q15 | "Totally lost: in `__global__ void histogram_kernel`, why is the step `blockDim.x` in the merge loop, when the counting loop steps by `blockDim.x * gridDim.x`?" | Section 20 |
| Q16 | "Generate histogramming_v1.cu: only debug mode, as simple as possible, remove all unnecessary code, data structures and functions; the solve signature must remain unchanged" | Section 21 |
| Q17 | "Add all of the new content to the end of histogramming_v0.md (do not overwrite it), with explanations, examples, formulas, diagrams, tables and code, no LaTeX, UTF-8, and add the new questions to the list at the beginning" | Sections 16 to 22 (this addition) |

### 0.2 The topics

1. What a histogram is, and why it is hard to parallelize (race conditions), Section 1 and 4
2. GPU vocabulary: thread, warp, block, program, lane, SM, and how CUDA words map to Triton words, Section 2
3. The Box lecture: strided loops, coalescing, atomics, privatization, Section 3
4. Atomic operations: what they guarantee, how `tl.atomic_add` and `atomicAdd` work, masks, duplicates, Section 4
5. The naive kernel, line by line, in Triton and in CUDA, Section 5
6. Privatization: private histogram per block, merge, `__syncthreads()` / `tl.debug_barrier()`, `.cg` loads, Section 6
7. Where atomics execute: L2 versus shared memory, SASS evidence, an experiment on scope, Section 7
8. How `tl.histogram` works inside (PTX and SASS), Section 8
9. Writing the counting ourselves in plain Triton: three designs and everything that was tried, Section 9
10. The Triton file: structure, debug mode, test suite, perf suite, counters, mutation tests, how to run, Section 10
11. The CUDA implementation (three kernels) and its results, Section 11
12. Measurements side by side, Section 12
13. Pitfalls, corrections to earlier statements, Section 13
14. Which version to keep, Section 14
15. Appendix: all source code and logs, Section 15
16. Keeping both Triton versions: named files, tags, side-by-side numbers, Section 16
17. Recovering the experiment scripts after /tmp was wiped; each script with its output; a missing barrier found and fixed in a prototype, Section 17
18. The CUDA file `histogramming_v0.cu`: shared-memory privatization, counters, debug cases, 471 correctness tests, mutation tests, performance results, launch-shape sweep, Section 18
19. The vector of ones in `tl.atomic_add`, why it covers one tile and not the array, the scalar-1 form, where `num_bins` comes from, Section 19
20. Why the counting loop steps by the grid and the merge loop steps by the block, with a simulation, Section 20
21. The minimal debug-only file `histogramming_v1.cu`: DEBUG markers, stripping them, testing the stripped file at full size, Section 21
22. Corrections, superseded numbers, what is not verified, file list and commands, Section 22

---

## 1. The problem

### 1.1 The statement (as pasted from LeetGPU)

```
Histogramming (Medium)
Write a GPU program that computes the histogram of an array of 32-bit integers.
The histogram should count the number of occurrences of each integer value in the range [0, num_bins).
You are given an input array `input` of length N and the number of bins `num_bins`.
The result should be an array of integers of length num_bins, where each element represents
the count of occurrences of its corresponding index in the input array.

Implementation requirements
  - Use only native features (external libraries are not permitted)
  - The solve function signature must remain unchanged
  - The final result must be stored in the histogram array

Example 1:  input = [0, 1, 2, 1, 0], N = 5, num_bins = 3   ->   [2, 2, 1]
Example 2:  input = [3, 3, 3, 3],    N = 4, num_bins = 5   ->   [0, 0, 0, 4, 0]

Constraints
  1 <= N <= 100,000,000
  0 <= input[i] < num_bins
  1 <= num_bins <= 1024
Performance is measured with N = 50,000,000 and num_bins = 256.
```

Notes:

* The LeetGPU page is a JavaScript app that this machine cannot render (no browser available to the web agent). The
  first versions of the code were written from memory of LeetGPU's starter code: bins up to 256 and a wrong second
  example. The real statement above corrected that: bins go up to 1024 and example 2 is `[3,3,3,3]` with 5 bins.
* The pasted statement says the `solve` signature must stay unchanged but does not print it. This project assumes the
  usual LeetGPU form `solve(input, histogram, N, num_bins)` (the order of the names in the statement). Please check it
  against the page before submitting.

### 1.2 What a histogram is

A histogram counts how often each value occurs. Example with letters (lecture slide 22, "Programming Massively
Parallel Processors"), A=0, B=1, ..., Z=25:

```
text      : P R O G R A M M I N G M A S S I V E L Y P A R A L L E L P R O C E S S O R S   (38 letters)
histogram : A(4) C(1) E(3) G(2) I(2) L(4) M(3) N(1) O(3) P(3) R(5) S(5) V(1) Y(1)
```

The one-line sequential version (CPU):

```python
def histogram_cpu(values, num_bins):
    histogram = [0] * num_bins
    for v in values:
        histogram[v] += 1          # read the counter, add 1, write it back
    return histogram

histogram_cpu([0, 1, 2, 1, 0], 3)  # -> [2, 2, 1]
```

### 1.3 Why it is hard on a GPU

Every element ends in one of only `num_bins` counters, and thousands of threads run at the same time. When two threads
want the same counter they collide:

```
 counter[0] currently holds 5.   Thread A and thread B both found a value 0.

   thread A: read  -> 5
   thread B: read  -> 5            (A has not written yet)
   thread A: write -> 6
   thread B: write -> 6            one +1 is LOST. The right answer is 7.
```

The cure is an atomic operation (Section 4). The second problem is speed: atomics on a shared counter queue up one
after another. The whole history of this document is about doing the counting without making 100 million atomics queue
on 256 counters.

### 1.4 The requirements, as given (consolidated)

1. Triton code in `.../histgramming/histogramming_v0.py`.
2. Follow the logic of the LeetGPU Histogramming challenge.
3. Detailed comments.
4. Debug code and debug test cases.
5. Correctness test cases and performance tests.
6. Print perf counter values.
7. The code logic is the Box lecture's, written in Triton.
8. No fancy data structures, plain Triton.
9. Fewer call stacks; remove unnecessary functions (sum(), solve()); remove unnecessary data structures (buffers);
   everything in one file; as simple as possible, correct, high performance. Format similar to the CUDA file
   `prefixSum_kogge_stone_v0_debug.cu` (modes debug / test / perf / all, counters, worked example in the header).
10. Do not use `tl.histogram`; implement its job in Triton code.
11. Avoid the L2 atomics, following the way `tl.histogram` avoids them.
12. The LeetGPU statement (Section 1.1).

### 1.5 How fast could it possibly be?

The input is read once: 4 bytes per element. For N = 50,000,000 that is 200 MB. A read-only kernel (`torch.max`, which
reads every element and does almost no work) takes about 0.040 ms here, so the floor is

```
time_floor = bytes / bandwidth = 200 MB / 0.040 ms = about 5 TB/s      (HBM3e of the GB200)
```

Any histogram on this machine takes at least about 0.04 ms for the LeetGPU case. The best result in this document
(shared-memory atomics) is 0.054 ms in Triton and 0.062 ms in CUDA.

---

## 2. GPU vocabulary, and CUDA words versus Triton words

### 2.1 The hardware

```
 GPU
 +-----------------------------+   +-----------------------------+
 | SM 0                        |   | SM 1                        |    ... 152 SMs on a GB200
 |  registers                  |   |  registers                  |
 |  +-----------------------+  |   |  +-----------------------+  |
 |  | shared memory  + L1   |  |   |  | shared memory  + L1   |  |    <- private to ONE SM
 |  | (the same SRAM)       |  |   |  |                       |  |       L1 is NOT coherent with other SMs
 |  +-----------------------+  |   |  +-----------------------+  |
 +--------------+--------------+   +--------------+--------------+
                +------------------+--------------+
                          +--------v---------+
                          | L2 cache (slices)|    <- ONE copy of every global byte, shared by ALL SMs
                          +--------+---------+
                              +----v----+
                              |  HBM    |        global memory (the 200 MB input lives here)
                              +---------+
```

### 2.2 The words

| CUDA | Triton | Meaning |
|---|---|---|
| thread | (a lane, or an element of a tensor) | one execution lane |
| warp = 32 threads | `num_warps` | threads that step together; a block has `num_warps` warps |
| thread block | program (`tl.program_id(0)`) | a group that runs on one SM and can synchronize |
| `blockIdx.x` | `tl.program_id(0)` | which block / program am I |
| `gridDim.x` | `tl.num_programs(0)` | how many blocks / programs |
| `blockDim.x` | `BLOCK` (tile size) | elements handled per block per loop turn |
| `threadIdx.x` | `tl.arange(0, BLOCK)` | which lane am I, all lanes at once |
| `__syncthreads()` | `tl.debug_barrier()` | every thread of the block waits for all others |
| `__shared__ int a[256]` | (not available in plain Triton) | SM-local memory |
| `atomicAdd(&x[i], 1)` | `tl.atomic_add(x_ptr + i, 1)` | indivisible read-modify-write |
| `__ldcg(p)` | `tl.load(p, cache_modifier=".cg")` | load through L2, skip L1 |

A key difference: in CUDA you write what ONE thread does. In Triton you write what a whole program does, on whole
tensors: `value = tl.load(input_ptr + i)` loads BLOCK values at once. The compiler spreads those BLOCK lanes over the
program's threads (for example 1024 lanes over 4 warps = 128 threads = 8 lanes per thread). Because the threads of a
program are not in lock-step, a barrier is still needed whenever one thread reads what other threads wrote (Section 6).

---

## 3. The Box lecture (the logic to follow)

The Box link is `lecture12-histogram-2.pdf`: ECE408 / CS483, University of Illinois, "Lecture 12: Atomic Operations and
Histogramming" (43 slides, David Kirk / Wen-mei Hwu / Steven Lumetta). The PDF was downloaded from the shared link and
read slide by slide. The parts that matter:

| Slides | Content |
|---|---|
| 12 to 14 | When two threads may write the same location the program needs atomic operations. Atomicity is always relative to something. |
| 15 to 18 | Atomics are single instructions (read-modify-write). CUDA `atomicAdd`, `atomicCAS`, ... |
| 21 to 22 | Histogram example: letter frequencies of "Programming Massively Parallel Processors". |
| 23 to 27 | First idea: give each thread a contiguous section of the input. Reads are not coalesced. |
| 28 to 29 | Better: STRIDED pattern. In iteration k thread t reads element t + k * (number of threads). Adjacent threads read adjacent elements. |
| 30 to 31 | The kernel with one global atomicAdd per element. |
| 32 to 36 | Atomics on DRAM: each takes a full read plus write latency, atomics on one address are serialized, throughput can drop below 1/1000 of the bandwidth under contention. |
| 37 | Hardware improvement: atomics in L2. |
| 38 | Hardware improvement: atomics in shared memory, very short latency, private to a block. |
| 39 to 41 | PRIVATIZATION: a private histogram per block in shared memory, atomics on it, then merge into the global histogram. |
| 42 | Privatization needs an associative and commutative operation and a histogram small enough for shared memory. |

### 3.1 The lecture's kernels in CUDA

Naive (slides 30 and 31): one atomic per element on the one global histogram.

```cuda
__global__ void histo_kernel(unsigned char *buffer, long size, unsigned int *histo) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;          // stride is the total number of threads
    while (i < size) {
        atomicAdd(&(histo[buffer[i]]), 1);
        i += stride;
    }
}
```

Privatized (slides 39 to 41, typos fixed; the slides write `histo_private` and `private_histo` for the same array):

```cuda
__global__ void histo_kernel(unsigned char *buffer, long size, unsigned int *histo) {
    __shared__ unsigned int histo_private[256];
    // slide warning: "this will not work correctly if there are fewer than 256 threads!"
    if (threadIdx.x < 256) histo_private[threadIdx.x] = 0;
    __syncthreads();

    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;
    while (i < size) {
        atomicAdd(&(histo_private[buffer[i]]), 1);
        i += stride;
    }
    __syncthreads();                               // wait for all other threads in the block to finish
    if (threadIdx.x < 256)
        atomicAdd(&(histo[threadIdx.x]), histo_private[threadIdx.x]);
}
```

### 3.2 The strided pattern, drawn

4 threads, input of 16 letters, stride = 4:

```
 input index :  0  1  2  3 | 4  5  6  7 | 8  9 10 11 | 12 13 14 15
 iteration   :      0      |      1      |      2     |      3
 thread      :  0  1  2  3 | 0  1  2  3 | 0  1  2  3 |  0  1  2  3
```

In every iteration the 4 threads touch 4 neighbouring elements, so the memory system serves them with one wide, coalesced
read. In Triton the same thing is `for start in range(pid * BLOCK, N, stride): i = start + tl.arange(0, BLOCK)`.

### 3.3 Two details of the slides worth knowing

* Slide 22 prints "A(4), C(1), E(1), G(1)". Only A(4) and C(1) are right. The sentence really has E(3) and G(2). The
  code in this project compares against plain Python counting (`str.count`), not against the slide.
* The slide 39 warning ("fewer than 256 threads") is a CUDA problem: `if (threadIdx.x < 256)` zeroes only as many
  entries as there are threads. The fix is a loop `for (b = threadIdx.x; b < num_bins; b += blockDim.x)`, used in the CUDA code of
  Section 11. In Triton `bins` is a vector, so the problem does not exist.

---

## 4. Atomic operations explained

### 4.1 What "atomic" guarantees

`histogram[b] += 1` is really three steps: read, add, write. An atomic operation performs all three as ONE indivisible
step. No other thread can touch that location in between.

```
 WITHOUT atomic (plain load / store)              WITH atomic
 -----------------------------------              ------------------------------------
 A: read  -> 5                                    A: read 5, add 1, write 6   (indivisible)
 B: read  -> 5   (A has not written)              B: read 6, add 1, write 7   (waits its turn)
 A: write -> 6
 B: write -> 6   one +1 is LOST                   result 7, correct
 result 6, WRONG
```

### 4.2 Measured: how bad is "no atomic"

This script runs the same loop with a plain load / store and with `tl.atomic_add`; all 1,000,000 elements are in bin 0:

```python
import torch, triton, triton.language as tl


@triton.jit
def broken_kernel(input_ptr, histo_ptr, N, BLOCK: tl.constexpr):
    """Same as the naive kernel, but with a plain read-modify-write instead of atomic_add."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, N, stride):
        i = start + tl.arange(0, BLOCK)
        value = tl.load(input_ptr + i, mask=i < N, other=0)
        old = tl.load(histo_ptr + value, mask=i < N)          # READ
        tl.store(histo_ptr + value, old + 1, mask=i < N)      # ... +1 ... WRITE  (not atomic!)


@triton.jit
def naive_kernel(input_ptr, histo_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, N, stride):
        i = start + tl.arange(0, BLOCK)
        value = tl.load(input_ptr + i, mask=i < N, other=0)
        tl.atomic_add(histo_ptr + value, tl.full((BLOCK,), 1, tl.int32), mask=i < N)


N = 1_000_000
x = torch.zeros(N, dtype=torch.int32, device="cuda")        # every element is bin 0
for name, k in [("plain load/store (broken)", broken_kernel), ("tl.atomic_add", naive_kernel)]:
    h = torch.zeros(4, dtype=torch.int32, device="cuda")
    k[(64,)](x, h, N, BLOCK=1024)
    print(f"{name:28s}: histogram[0] = {h[0].item():>8}   (correct answer: {N})")

# duplicates inside ONE vector atomic_add: 8 lanes, all hit bin 1
x8 = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32, device="cuda")
h = torch.zeros(4, dtype=torch.int32, device="cuda")
naive_kernel[(1,)](x8, h, 8, BLOCK=8)
print("one program, 8 lanes, all value 1 ->", h.tolist())
```

Output on the GB200:

```
plain load/store (broken)   : histogram[0] =       16   (correct answer: 1000000)
tl.atomic_add               : histogram[0] =  1000000   (correct answer: 1000000)
one program, 8 lanes, all value 1 -> [0, 8, 0, 0]
```

Without atomics it kept 16 of 1,000,000 counts (99.998% lost). The last line shows that several lanes of ONE vector
atomic that name the same counter all count.

### 4.3 The Triton function

```
tl.atomic_add(pointer, val, mask=None, sem=None, scope=None)  ->  old values
```

* `pointer` is a tensor of addresses (here: `histo_ptr + value`, one address per lane).
* `val` is a tensor (or scalar) of amounts, one per lane.
* `mask` says which lanes take part. Masked-off lanes do nothing.
* It is a VECTOR operation: one atomic per participating lane. If five lanes hold the same bin, five atomics hit the same
  counter and all five count.
* Defaults: memory order `acq_rel`, scope `gpu`. The PTX of the default call is `atom.global.gpu.acq_rel.add.u32`.
* A global pointer is the only kind a Triton program can pass. There is no pointer into shared memory in plain Triton.

The CUDA counterpart is `int old = atomicAdd(int* address, int val)`. It is one scalar atomic per thread; the compiler
emits `RED` (reduction, no result needed) or `ATOM` (the old value is used).

### 4.4 Ghost lanes and the mask

The input length N is rarely a multiple of the tile size, so the last tile has "ghost lanes" with index `i >= N`.

```
 N = 11, BLOCK = 4:   input  = [0 1 2 1 | 0 2 2 1 | 0 0 1 .]       "." = ghost lane (i = 11)
                      i      =  0 1 2 3   4 5 6 7   8 9 10 11
                      i < N  =  T T T T   T T T T   T T T  F
```

`tl.load(..., mask=i < N, other=0)` returns a dummy 0 for the ghost lane. If the atomic did not carry the same mask, the
ghost lane would add 1 to bin 0 and the answer would be wrong (a mutation test in Section 10 proves it).

### 4.5 Why atomics are slow when they collide

* Atomics on the same address are executed one after another (lecture slides 32 to 36).
* Global atomics run in L2 (Section 7), hundreds of cycles away from the thread.
* The naive kernel at N = 50M puts 50,000,000 atomics on 256 counters: 11.5 ms for uniform data and 35 to 50 ms when
  every element has the same value (all atomics on ONE address).

---

## 5. The naive kernel, line by line (Q4)

This is the baseline of the perf tests: the lecture's first kernel (slides 30 and 31).

### 5.1 Triton

```python
@triton.jit
def histo_naive_kernel(input_ptr, histo_ptr, N, BLOCK: tl.constexpr):
    """Perf baseline, lecture slides 30-31: the same walk and the same counting line, but there is no private row:
    every atomic lands on the ONE global histogram."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, N, stride):
        i = start + tl.arange(0, BLOCK)
        value = tl.load(input_ptr + i, mask=i < N, other=0)
        tl.atomic_add(histo_ptr + value, tl.full((BLOCK,), 1, tl.int32), mask=i < N)
```

What each name means:

| Name | Meaning |
|---|---|
| `input_ptr` | start of the input array (int32); each element is a bin number |
| `histo_ptr` | start of the output counters, one int32 per bin, zeroed by the host before the launch |
| `N` | number of input elements |
| `BLOCK` | `tl.constexpr`: elements one program handles per loop turn (a compile-time constant) |
| `pid` | which program am I (0, 1, 2, ...) |
| `stride` | `num_programs * BLOCK`: how far to jump to my next tile |
| `start` | first element index of my current tile |
| `i` | the BLOCK element numbers of my tile, `[start, start+1, ..., start+BLOCK-1]` |
| `value` | the BLOCK input values = the BLOCK bin numbers to count |

In one sentence: every program walks the input in tiles, and for every element adds 1 to the counter of the bin that
element names.

### 5.2 Worked example

N = 10, BLOCK = 4, 2 programs (stride = 8), 3 bins:

```
 index :   0  1  2  3 | 4  5  6  7 | 8  9  .  .          (. = i >= N: no such element)
 input :   2  0  2  1 | 2  2  0  1 | 2  0
           tile 0       tile 1       tile 2
           program 0    program 1    program 0           (tile k belongs to program k mod 2)

 program 0, start = 0 :  i = [0 1 2 3]    value = [2 0 2 1]    mask = [T T T T]
 program 0, start = 8 :  i = [8 9 10 11]  value = [2 0 0 0]    mask = [T T F F]    (ghost lanes: no effect)
 program 1, start = 4 :  i = [4 5 6 7]    value = [2 2 0 1]    mask = [T T T T]
 program 1, start = 12:  12 >= N, loop ends

 final histogram = [3, 2, 5]     zeros at index 1, 6, 9 | ones at 3, 7 | twos at 0, 2, 4, 5, 8
```

### 5.3 The atomic line

```python
tl.atomic_add(histo_ptr + value, tl.full((BLOCK,), 1, tl.int32), mask=i < N)
```

It is three per-lane vectors:

| Argument | First tile of program 0 | Meaning |
|---|---|---|
| `histo_ptr + value` | `[h+2, h+0, h+2, h+1]` | for each lane, the address of the counter to bump |
| `tl.full((BLOCK,), 1, tl.int32)` | `[1, 1, 1, 1]` | for each lane, the amount to add: one +1 per lane |
| `mask=i < N` | `[T, T, T, T]` | for each lane, whether it takes part |

It is the vector form of:

```python
for lane in range(BLOCK):
    if i[lane] < N:
        histo[value[lane]] += 1          # but indivisibly
```

After the first tile of program 0: `histo[2]` got +2 (two lanes named bin 2), `histo[0]` got +1, `histo[1]` got +1.

`tl.full((BLOCK,), 1, tl.int32)` just builds a vector of BLOCK ones, so each lane's "+1" is visible in the code.

### 5.4 Flow chart

```
              +-----------------------------+
              | program pid starts          |
              +--------------+--------------+
                             v
              +-----------------------------+
              | start = pid * BLOCK         |
              +--------------+--------------+
                             v
                     +---------------+   no
          +--------->| start < N ?   |--------------> DONE
          |          +-------+-------+
          |                  | yes
          |                  v
          |    +-------------------------------+
          |    | i = start + [0 .. BLOCK-1]    |
          |    | value = input[i]  (ghosts     |
          |    |   masked, other = 0)          |
          |    +---------------+---------------+
          |                    v
          |    +-------------------------------+
          |    | for EVERY lane, atomically:   |
          |    |   histo[value[lane]] += 1     |   <- the line explained in 5.3
          |    +---------------+---------------+
          |                    v
          |    +-------------------------------+
          +----| start = start + stride        |
               +-------------------------------+
```

### 5.5 The CUDA version of the same kernel

```cuda
__global__ void histo_naive(const int* input, int* histo, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;                // total number of threads in the grid
    while (i < n) {
        atomicAdd(&histo[input[i]], 1);                 // REDG.E.ADD.STRONG.GPU : executes in L2
        i += stride;
    }
}
```

The mapping is one to one: `while (i < n)` is the `for start in range(...)` loop, `i` per thread is `start + lane`,
and `atomicAdd` per thread is the vector `tl.atomic_add`. The `if (i < n)` mask is the loop condition.

### 5.6 Why it is slow

```
 Every atomic of the whole grid lands on the same N-bin histogram:

   program 0 --+
   program 1 --+--> histo[0..255]  (256 counters, one L2 location each)
   program 2 --+       atomics on one counter execute ONE AFTER ANOTHER
   ...      ---+
```

Measured at N = 50M, 256 bins: Triton naive 11.5 ms (uniform) and 34.8 ms (one bin); CUDA naive 12.9 ms and 50.6 ms.
The best version here takes about 0.05 ms: more than 200 times faster.

---

## 6. Privatization: the private histogram, the barrier, the merge (Q8)

### 6.1 The idea (lecture slides 39 to 41)

```
 NAIVE                                         PRIVATIZED
 every element -- atomic --> global histo      every element -- atomic --> PRIVATE histogram of its block
 N atomics, all fighting                                        (only that block's threads touch it)
                                               once per block:  private histogram -- atomic --> global histo
                                               blocks * num_bins atomics, a tiny number
```

Counts are added with +, which is associative and commutative, so adding partial histograms in any order gives the
same answer. That is why privatization is allowed (slide 42).

### 6.2 In CUDA the private histogram lives in SHARED memory

```cuda
constexpr int MAX_BINS = 1024;
__global__ void histo_shared_private(const int* input, int* histo, int n, int num_bins) {
    __shared__ int histo_private[MAX_BINS];             // 4 KB per block
    for (int b = threadIdx.x; b < num_bins; b += blockDim.x) histo_private[b] = 0;
    __syncthreads();                                    // zeroing finished before anybody counts

    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;
    while (i < n) {
        atomicAdd(&histo_private[input[i]], 1);         // ATOMS.POPC.INC.32 : executes in the SM
        i += stride;
    }
    __syncthreads();                                    // all counting finished before the merge reads

    for (int b = threadIdx.x; b < num_bins; b += blockDim.x)
        atomicAdd(&histo[b], histo_private[b]);         // the only global atomics: blocks * num_bins
}
```

Shared-memory atomics never leave the SM, so they are fast. Plain Triton cannot write this (Section 7 and 9).

### 6.3 In Triton (first version): the private histogram is a ROW of global scratch memory

Triton cannot declare shared memory. The nearest plain-Triton imitation: give each program its own row of a global
scratch array. That version is commit f6d5793 (the saved copy `histogramming_v0_3.py`). The kernel:

```python
@triton.jit(do_not_specialize=["N", "num_bins"])
def histo_kernel(
    input_ptr, histo_ptr,
    private_ptr, counters_ptr,                         # private: int32[programs*BINS] zeros, counters: int64[6] (COUNT)
    N, num_bins,
    BLOCK: tl.constexpr,                               # == blockDim.x: elements per tile
    BINS: tl.constexpr,                                # num_bins rounded up to a power of two
    DEBUG: tl.constexpr, COUNT: tl.constexpr,          # compiled out when False
):
    pid = tl.program_id(0)                             # blockIdx.x
    stride = tl.num_programs(0) * BLOCK                # blockDim.x * gridDim.x
    t = tl.arange(0, BLOCK)                            # threadIdx.x, all lanes at once
    bins = tl.arange(0, BINS)                          # bin numbers 0 .. BINS-1
    row = private_ptr + pid * BINS                     # histo_private[]: this program's own row of counters
    n_loaded = pid * 0                                 # COUNT tallies ("pid * 0" = an int32 zero Triton can loop-carry)
    n_tiles = pid * 0

    if DEBUG:
        tl.device_print("==== program (pid)", pid)
        tl.device_print("  stride = num_programs * BLOCK", stride)

    for start in range(pid * BLOCK, N, stride):        # while (i < size) { ...; i += stride; }
        i = start + t                                  # adjacent lanes read adjacent elements: coalesced
        in_range = i < N                               # the last tile is ragged
        value = tl.load(input_ptr + i, mask=in_range, other=0)
        # atomicAdd(&histo_private[value], 1) for every lane at once. Lanes holding the same bin all count,
        # ghost lanes (in_range false) do nothing.
        tl.atomic_add(row + value, tl.full((BLOCK,), 1, tl.int32), mask=in_range)

        if COUNT:
            n_loaded += tl.minimum(N - start, BLOCK)   # real lanes in this tile
            n_tiles += 1
        if DEBUG:
            tl.debug_barrier()                         # (only to print: the atomics of all lanes are done)
            tl.device_print("  iteration, start", start)
            tl.device_print("    i                         ", i)
            tl.device_print("    in_range (1/0)            ", in_range.to(tl.int32))
            tl.device_print("    value (ghost lane: ignored)", value)
            tl.device_print("    private histogram so far  ", tl.load(row + bins))

    # ---- __syncthreads(), then merge: atomicAdd(&histo[threadIdx.x], histo_private[threadIdx.x]) ----
    tl.debug_barrier()                                 # every lane's atomics on `row` are finished
    private = tl.load(row + bins, cache_modifier=".cg")    # .cg: read from L2 (where atomics happen), never a stale L1 line
    tl.atomic_add(histo_ptr + bins, private, mask=bins < num_bins)
    if DEBUG:
        tl.device_print("  loop over, merged. private histogram (padding bins are 0)", private)
        tl.device_print("  global histogram after this merge (-1 = padding bin)",
                        tl.load(histo_ptr + bins, mask=bins < num_bins, other=-1))
    if COUNT:   # 6 atomics per program
        tl.atomic_add(counters_ptr + 0, n_loaded.to(tl.int64))
        tl.atomic_add(counters_ptr + 1, n_tiles.to(tl.int64))
        tl.atomic_add(counters_ptr + 2, (n_tiles * BLOCK - n_loaded).to(tl.int64))
        tl.atomic_add(counters_ptr + 3, num_bins.to(tl.int64))       # one atomic per real bin
        tl.atomic_add(counters_ptr + 4, (pid * 0 + 1).to(tl.int64))
        tl.atomic_max(counters_ptr + 5, n_tiles.to(tl.int64))
```

Triton lines and their CUDA twins:

| Triton | CUDA | What it does |
|---|---|---|
| `row = private_ptr + pid * BINS` | `__shared__ int histo_private[]` | this program's private counters (zeroed by the host) |
| `tl.atomic_add(row + value, ones, mask=in_range)` | `atomicAdd(&histo_private[input[i]], 1)` | count the tile on the private row |
| `tl.debug_barrier()` | `__syncthreads()` | wait until every thread finished counting |
| `private = tl.load(row + bins, cache_modifier=".cg")` | `histo_private[b]` | read the finished private histogram |
| `tl.atomic_add(histo_ptr + bins, private, mask=bins < num_bins)` | `atomicAdd(&histo[b], histo_private[b])` | merge into the global histogram |

### 6.4 Worked example (BLOCK = 4, 2 programs, num_bins = 3 so BINS = 4, N = 11)

```
 input          [0 1 2 1 | 0 2 2 1 | 0 0 1 .]      tile 0 and 2 -> program 0, tile 1 -> program 1 (stride 8)

 private_ptr (zeros, one row of BINS per program):
        row 0 (program 0) [0 0 0 0]        row 1 (program 1) [0 0 0 0]
 histo_ptr (zeros)  [0 0 0]

 program 0, start 0 : value [0 1 2 1]   mask [T T T T]   row 0 becomes [1 2 1 0]
 program 0, start 8 : value [0 0 1 0]   mask [T T T F]   row 0 becomes [3 3 1 0]     (lane 3 is a ghost)
 program 0 merge    : barrier, private = [3 3 1 0], mask bins < 3 drops bin 3  ->  histo = [3 3 1]
 program 1, start 4 : value [0 2 2 1]   mask [T T T T]   row 1 becomes [1 1 2 0]
 program 1 merge    : private = [1 1 2 0]                                       ->  histo = [4 4 3]
```

The program's real debug output for this case (version f6d5793):

```text
DEBUG: header worked example: N=11, 2 programs of BLOCK 4 -> [4,4,3]
===============================================================================================
input = [0, 1, 2, 1, 0, 2, 2, 1, 0, 0, 1]
N=11 num_bins=3 BLOCK=4 grid=2 programs, stride=8
  tile 0: input[0:4] -> program 0
  tile 1: input[4:8] -> program 1
  tile 2: input[8:11] -> program 0
-----------------------------------------------------------------------------------------------
(0, 0, 0)  ==== program (pid):  [0]
(0, 0, 0)   stride = num_programs * BLOCK:  [8]
(0, 0, 0)   iteration, start:  [0]
(0, 0, 0)     i                        :  [0 1 2 3]
(0, 0, 0)     in_range (1/0)           :  [1 1 1 1]
(0, 0, 0)     value (ghost lane: ignored):  [0 1 2 1]
(0, 0, 0)     private histogram so far :  [1 2 1 0]
(0, 0, 0)   iteration, start:  [8]
(0, 0, 0)     i                        :  [ 8  9 10 11]
(0, 0, 0)     in_range (1/0)           :  [1 1 1 0]
(0, 0, 0)     value (ghost lane: ignored):  [0 0 1 0]
(0, 0, 0)     private histogram so far :  [3 3 1 0]
(0, 0, 0)   loop over, merged. private histogram (padding bins are 0):  [3 3 1 0]
(0, 0, 0)   global histogram after this merge (-1 = padding bin):  [ 3  3  1 -1]
(1, 0, 0)  ==== program (pid):  [1]
(1, 0, 0)   stride = num_programs * BLOCK:  [8]
(1, 0, 0)   iteration, start:  [4]
(1, 0, 0)     i                        :  [4 5 6 7]
(1, 0, 0)     in_range (1/0)           :  [1 1 1 1]
(1, 0, 0)     value (ghost lane: ignored):  [0 2 2 1]
(1, 0, 0)     private histogram so far :  [1 1 2 0]
(1, 0, 0)   loop over, merged. private histogram (padding bins are 0):  [1 1 2 0]
(1, 0, 0)   global histogram after this merge (-1 = padding bin):  [ 4  4  3 -1]
    counter                     measured         model
    elements loaded                   11            11
    tiles processed                    3             3
    ghost lanes (i>=N)                 1             1
    merge atomics                      6             6
    programs launched                  2             2
    max tiles / program                2             2
program 0 private histogram: [3, 3, 1, 0]
program 1 private histogram: [1, 1, 2, 0]
final histogram: [4, 4, 3]
[PASS] header worked example
```

### 6.5 Flow chart of `histo_kernel` (global private row version)

```
        +-----------------------------+
        | program pid starts          |
        | row = my private row        |
        +--------------+--------------+
                       v
                +-------------+  no
          +---->| start < N ? |--------------------+
          |     +------+------+                    |
          |            | yes                       v
          |            v                 +----------------------+
          |   +--------------------+     | tl.debug_barrier()   |  all threads done counting
          |   | load BLOCK values  |     +----------+-----------+
          |   | (ghosts masked)    |                v
          |   +---------+----------+     +----------------------+
          |             v                | private = load row   |  (.cg: through L2)
          |   +--------------------+     +----------+-----------+
          |   | row[value] += 1    |                v
          |   | (atomic, per lane) |     +----------------------+
          |   +---------+----------+     | histo[b] += private[b]|  (atomic, only b < num_bins)
          |             v                +----------+-----------+
          |   start += stride                       v
          +-------------+                         DONE
```

### 6.6 The three lines you asked about (Q8)

```python
tl.debug_barrier()                                          # (a)
private = tl.load(row + bins, cache_modifier=".cg")         # (b)
tl.atomic_add(histo_ptr + bins, private, mask=bins < num_bins)   # (c)
```

#### (a) `tl.debug_barrier()` is `__syncthreads()`

All threads of the program wait here until every one has arrived. Why it is needed: a program is not one thread. For
example 1024 lanes live on 4 warps (128 threads), and those threads are not in lock-step.

```
 thread group A:  [atomics on row ........] --+ barrier +--[load row][merge]
 thread group B:  [atomics on row ..................] --+ barrier +--...
                                                    nobody passes until everybody has issued its atomics
```

The load in (b) reads the WHOLE row, which is filled by all threads. If group A loaded early it would read a
half-finished row, and since the merge happens only once per program, the missing counts would be lost for ever.

Measured: delete just that one barrier, N = 10,000,000, 256 bins, uniform:

```
WITH barrier    : sum(histogram) = 10,000,000 -> 0 counts lost,      0/256 bins wrong     (3 trials)
WITHOUT barrier : sum(histogram) =  9,974,383 -> 25,617 counts lost, 256/256 bins wrong
                  sum(histogram) =  9,973,428 -> 26,572 counts lost                         (different every run)
```

It is a race, so the loss changes from run to run. Small inputs often still pass: the test suite caught this mutation
only on the big launch configuration. The script:

```python
import importlib, sys, torch

SRC = "/home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/histgramming/histogramming_v0_3.py"
src = open(SRC).read()
code = src.split("failed = 0")[0].replace('MODE = sys.argv[1] if len(sys.argv) > 1 else "all"', 'MODE = "test"')

# variant: delete ONLY the barrier in front of the merge (keep everything else)
no_barrier = code.replace(
    "    tl.debug_barrier()                                 # every lane's atomics on `row` are finished\n",
    "    pass\n")
assert no_barrier != code
open("/tmp/_h_ok.py", "w").write(code)
open("/tmp/_h_nobar.py", "w").write(no_barrier)
sys.path.insert(0, "/tmp")
ok, nobar = importlib.import_module("_h_ok"), importlib.import_module("_h_nobar")

N, nb = 10_000_000, 256
x = torch.randint(0, nb, (N,), dtype=torch.int32, device="cuda")
want = torch.bincount(x.long(), minlength=nb).int()
for name, m in (("WITH barrier   ", ok), ("WITHOUT barrier", nobar)):
    for trial in range(3):
        h, _, _, _, _ = m.run(x, nb, m.BLOCK, m.MAX_PROGRAMS, count=False)
        lost = N - int(h.sum())
        wrong_bins = int((h != want).sum())
        print(f"{name} trial {trial}: sum(histogram)={int(h.sum()):,} (N={N:,}) -> {lost:,} counts lost, {wrong_bins}/{nb} bins wrong")
```

#### (b) `tl.load(row + bins, cache_modifier=".cg")`

It reads the finished private row into a register vector `private`, one entry per bin. The modifier `.cg` means
"cache at the global level (L2), skip L1" (PTX `ld.global.cg`, CUDA `__ldcg`). Atomics happen in L2 and L1 is not kept
coherent with it, so a line that this SM had read earlier could sit in L1 with old values.

Honest note: in the normal run nothing reads `row` before this point, so nothing could be stale; `.cg` is a safety
belt. In debug mode the loop does load `row` every iteration, which is the case it protects. No failure without `.cg`
was ever reproduced.

#### (c) the merge `tl.atomic_add(histo_ptr + bins, private, mask=bins < num_bins)`

Adds the finished private row into the global answer, one atomic per bin.

* It must be atomic: many programs merge at about the same time into the same counters.
* The mask drops the padding bins. `BINS` is `num_bins` rounded up to a power of two (3 becomes 4 in the example). Bin 3
  does not exist and `histo` has only 3 entries; writing it would corrupt memory past the end.
* Cost: programs * num_bins atomics (608 * 256 = 155,648 in the final config, 2432 * 256 = 622,592 in the f6d5793
  config) instead of N for the naive kernel.

### 6.7 Private row versus naive: what changes and what does not

```
 naive : every atomic in the grid lands on the SAME `histo` counters     -> heavy queuing
 row   : each program's atomics land on ITS OWN row (private)            -> little queuing
```

Both kinds of atomic execute in L2 (next section). A private row in global memory reduces collisions but still pays
a trip to L2 per element. Real shared memory (CUDA kernel C) avoids that trip.

---

## 7. Where do atomics execute? (Q7 and Q9)

### 7.1 The answers

1. Triton: `tl.atomic_add` on a pointer, always a global-memory pointer, executes in L2 and never in L1. But "all atomics
   produced by Triton are L2 only" is false: `tl.histogram` makes the compiler emit atomics that execute in the SM's own
   shared memory. They cannot be reached from `tl.atomic_add`.
2. CUDA: the same. A global `atomicAdd` executes in L2, a `__shared__` `atomicAdd` executes in the SM's shared memory.
   CUDA lets you write both; plain Triton lets you write only the first.

### 7.2 Why global atomics have to be in L2

An atomic is only correct if there is exactly ONE copy of the counter. L1 is per SM and not coherent: SM 0 and SM 1 would
each update their own copy and lose each other's counts. L2 is the one place that all SMs share (see the picture in
Section 2.1).

Shared memory is the other possibility, but only for data private to one block. It is physically the same SRAM as L1, but
the atomic operates on the shared-memory space, not on a cached copy of global data. So "in L1" is not quite the right
phrase either: it is "in the SM-local shared memory".

### 7.3 The evidence: the real instructions

The instruction name tells the memory space: ATOMG / REDG = global, ATOMS = shared.

CUDA, compiled with `nvcc -arch=sm_100` and disassembled with `cuobjdump -sass`:

```cuda
atomicAdd(&hist[in[i]], 1);                 // global, result unused
old_out[i] = atomicAdd(&hist[in[i]], 1);    // global, result used
atomicAdd(&priv[in[i] & 255], 1);           // __shared__
```
```
global, result unused : REDG.E.ADD.STRONG.GPU        (G = global, a reduction without a return value)
global, result used   : ATOMG.E.ADD.STRONG.GPU       (returns the old value)
__shared__            : ATOMS.POPC.INC.32            (S = shared)
```

Triton, from the cubin of three tiny kernels:

```
tl.atomic_add(global ptr)             PTX  atom.global.gpu.add                  SASS  ATOMG.E.ADD.STRONG.GPU
tl.atomic_add(..., scope="cta")       PTX  atom.global.cta.relaxed.add.u32      SASS  REDG.E.ADD.STRONG.SM
tl.histogram                          PTX  atom.relaxed.sys.shared.add.u32      SASS  ATOMS.POPC.INC.32
```

| What you write | Instruction | Where it executes |
|---|---|---|
| CUDA `atomicAdd` on global memory | `ATOMG` or `REDG` | L2 |
| CUDA `atomicAdd` on `__shared__` | `ATOMS` | the SM's shared memory |
| Triton `tl.atomic_add(global pointer)` | `ATOMG` | L2 |
| Triton `tl.histogram` | `ATOMS` | the SM's shared memory |

Triton and CUDA compile to the same instruction families. The files that produced this table are in Section 15
(`atomics_where.cu`, `atomics_where.py`).

### 7.4 What about a narrower scope?

Triton lets you pass `scope="cta"` ("only my block needs to see this"). Could that move the atomic into L1? The
instruction becomes `REDG.E.ADD.STRONG.SM`: still the global family, only the scope label changed. The behaviour was
tested: 20M elements, all in one bin, 608 programs spread over all SMs:

```
scope=gpu: histogram[0] = 20,000,000  correct=True   time 13.15 ms
scope=cta: histogram[0] = 20,000,000  correct=True   time 13.33 ms
```

If those atomics had executed in each SM's private L1, different SMs would have lost each other's updates and the answer
would be wrong. It is exactly right, with the same speed, so they still resolve in L2.

### 7.5 Flow chart: which instruction do you get?

```
              you write an atomic add
                        |
             +----------+-----------+
       pointer into GLOBAL     pointer into SHARED memory
       memory                  (CUDA: a __shared__ array)
             |                       |
   +---------+---------+       +-----+------------------------+
   | CUDA:  atomicAdd  |       | CUDA:  atomicAdd(&smem[..])  |
   | Triton: tl.atomic_|       | Triton: NOT WRITABLE by hand;|
   |   add             |       |   only tl.histogram makes it |
   +---------+---------+       +-----+------------------------+
             v                       v
       ATOMG / REDG               ATOMS
       executes in L2             executes in the SM
       long latency               short latency
       (a round trip to L2)       (stays inside the SM)
       shared by all SMs          private to ONE block
```

### 7.6 What it costs

All measured on this GB200 (Triton and CUDA agree, Section 12 has the full table). N = 50M, 256 bins, uniform:

| Where the per-element atomic executes | Triton | CUDA |
|---|---|---|
| L2, ONE shared histogram (naive) | 11.5 ms | 12.9 ms |
| L2, private row per block | 0.32 ms | 0.30 ms |
| SM shared memory | 0.054 ms (`tl.histogram`) | 0.062 ms |

### 7.7 Honest limits of the evidence

The proof is two things: the instruction names (ATOMG versus ATOMS) and the experiment above. NVIDIA does not publish a
sentence for every scope and architecture, and the silicon cannot be inspected from here. "Global atomics execute in L2"
is solid for these results; the rest is inference. The SASS above is from the sm_100 (Blackwell) toolchain used here.
The split between global and shared atomics has existed since the Fermi and Kepler generations.

---

## 8. How `tl.histogram` works inside, and why it is fast

`tl.histogram(x, BINS)` counts, for a whole tile, how many lanes hold each value 0..BINS-1. Its PTX (kernel with
BLOCK = 1024, BINS = 256, 4 warps) is:

```
 shared memory used: 1024 bytes (= 256 int32 counters)
 1. st.shared ...                                   zero the block-local histogram in shared memory
 2. bar.sync 0                                      everybody finished zeroing
 3. atom.relaxed.sys.shared.add.u32 [smem+bin*4], 1     one shared atomic per element (8 per thread)
 4. bar.sync 0                                      everybody finished counting
 5. ld.shared ...                                   read the finished histogram back into registers
```

That is exactly the lecture's privatization (Section 6.2), done by the compiler inside one call. The loop of the kernel
then only adds the returned tile histogram to a register vector:

```python
@triton.jit(do_not_specialize=["N", "num_bins"])
def histo_kernel(
    input_ptr, histo_ptr,
    private_out_ptr, counters_ptr,                     # private_out: int32[programs*BINS] (DEBUG), counters: int64[6] (COUNT)
    N, num_bins,
    BLOCK: tl.constexpr,                               # == blockDim.x: elements per tile
    BINS: tl.constexpr,                                # num_bins rounded up to a power of two
    DEBUG: tl.constexpr, COUNT: tl.constexpr,          # compiled out when False
):
    pid = tl.program_id(0)                             # blockIdx.x
    stride = tl.num_programs(0) * BLOCK                # blockDim.x * gridDim.x
    t = tl.arange(0, BLOCK)                            # threadIdx.x, all lanes at once
    bins = tl.arange(0, BINS)                          # bin numbers 0 .. BINS-1

    private = tl.zeros((BINS,), dtype=tl.int32)        # __shared__ histo_private[], zeroed. Lives in registers.
    n_loaded = pid * 0                                 # COUNT tallies ("pid * 0" = an int32 zero Triton can loop-carry)
    n_tiles = pid * 0

    if DEBUG:
        tl.device_print("==== program (pid)", pid)
        tl.device_print("  stride = num_programs * BLOCK", stride)

    for start in range(pid * BLOCK, N, stride):        # while (i < size) { ...; i += stride; }
        i = start + t                                  # adjacent lanes read adjacent elements: coalesced
        value = tl.load(input_ptr + i, mask=i < N, other=-1)   # the last tile is ragged: ghost lane = -1 = "no bin"
        tile_histo = tl.histogram(value, BINS)         # how many lanes of THIS tile hold each bin
        private += tile_histo                          # atomicAdd(&private[value], 1) for the whole tile

        if COUNT:
            n_loaded += tl.minimum(N - start, BLOCK)   # real lanes in this tile
            n_tiles += 1
        if DEBUG:
            tl.device_print("  iteration, start", start)
            tl.device_print("    i                         ", i)
            tl.device_print("    value (-1 = ghost lane)   ", value)
            tl.device_print("    tile histogram            ", tile_histo)
            tl.device_print("    private histogram so far  ", private)

    # ---- merge: if (threadIdx.x < 256) atomicAdd(&histo[threadIdx.x], private[threadIdx.x]) ----
    tl.atomic_add(histo_ptr + bins, private, mask=bins < num_bins)
    if DEBUG:
        tl.store(private_out_ptr + pid * BINS + bins, private)
        tl.device_print("  loop over, merged. private histogram (padding bins are 0)", private)
        tl.device_print("  global histogram after this merge (-1 = padding bin)",
                        tl.load(histo_ptr + bins, mask=bins < num_bins, other=-1))
    if COUNT:   # 6 atomics per program
        tl.atomic_add(counters_ptr + 0, n_loaded.to(tl.int64))
        tl.atomic_add(counters_ptr + 1, n_tiles.to(tl.int64))
        tl.atomic_add(counters_ptr + 2, (n_tiles * BLOCK - n_loaded).to(tl.int64))
        tl.atomic_add(counters_ptr + 3, num_bins.to(tl.int64))       # one atomic per real bin
        tl.atomic_add(counters_ptr + 4, (pid * 0 + 1).to(tl.int64))
        tl.atomic_max(counters_ptr + 5, n_tiles.to(tl.int64))
```

Why it is fast: no per-element trip to L2. The per-element atomics happen in the SM. Measured at N = 50M, 256 bins:
0.054 ms, which is within 35% of the read-only floor of 0.040 ms.

Important details about `tl.histogram` found while testing:

* Values outside `[0, BINS)` are ignored on the GPU (tested with -1 and with BINS). That is how ghost lanes are made harmless: load `other=-1`.
* The CPU interpreter (`TRITON_INTERPRET=1`) is different: it counts the value `BINS` in the last bin (numpy's last
  bin is closed). `-1` is ignored by both, so `-1` is used, not `BINS`.
* An early claim that "the PTX has no `atom.shared`" was WRONG: the grep missed the spelling
  `atom.relaxed.sys.shared.add.u32`. See Section 13.

Plain Triton has no way to write step 1 to 5 by hand: no shared-memory allocation and no atomic on it. That is the
reason Section 9 exists.

---

## 9. Writing the counting ourselves in plain Triton (Q6 and Q7)

### 9.1 The constraint

* Item 10: no `tl.histogram`.
* Item 11: avoid the L2 atomics, the way `tl.histogram` does, that is with atomics in shared memory.
* But plain Triton can neither allocate shared memory nor atomically update it (Section 7 and 8).

So the question became: how can a plain-Triton program count the values of a tile inside the SM, without per-element
atomics to L2? Three designs were built and measured. All numbers in this section: GB200, correct results verified
against `torch.bincount` each time.

### 9.2 Design A: compare every value with every bin, then add up ("one-hot")

For a tile of BLOCK values and BINS bins, build the matrix `onehot[e, b] = (value[e] == b)` and add over the lanes:

```
 count[b] = sum over e of (value[e] == b)
```

The kernel (prototype):

```python
@triton.jit
def onehot_kernel(inp, histo, N, nb, BLOCK: tl.constexpr, BINS: tl.constexpr, AXIS: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    t = tl.arange(0, BLOCK)
    bins = tl.arange(0, BINS)
    private = tl.zeros((BINS,), dtype=tl.int32)
    for start in range(pid * BLOCK, N, stride):
        i = start + t
        v = tl.load(inp + i, mask=i < N, other=-1)
        if AXIS == 0:      # [BLOCK, BINS], reduce over lanes
            private += tl.sum((v[:, None] == bins[None, :]).to(tl.int32), axis=0)
        else:              # [BINS, BLOCK], reduce over lanes
            private += tl.sum((v[None, :] == bins[:, None]).to(tl.int32), axis=1)
    tl.atomic_add(histo + bins, private, mask=bins < nb)
```

Cost: BINS comparisons per element, that is N * BINS = 50M * 256 = 12.8 billion comparisons plus the reduction.

Measured at N = 100M, 256 bins: 3.7 ms with the lanes on axis 0 (`[BLOCK, BINS]` layout); 10 to 24 ms when the matrix is built
the other way round (`[BINS, BLOCK]`). Correct, but 40 times slower than shared-memory atomics. Rejected.

### 9.3 Design B: private row in global memory with `tl.atomic_add`

Section 6.3. Correct, simple (about one line of counting), and exactly the lecture's logic. Its atomics still execute
in L2, but each program has its own row, so there is little collision. Measured sweeps (N = 100M, 256 bins):

| Setting | Result |
|---|---|
| BLOCK 1024, 4 warps, 16 programs per SM | 0.58 ms, the best, flat from 16 to 128 programs per SM |
| 1 program per SM | 4.7 ms (not enough atomics in flight) |
| replicated copies per program (8 or 32 sub-rows) | no gain on uniform data; one-bin case improves from 1.5 ms to 1.0 ms |
| BLOCK 4096 | 0.62 to 0.66 ms with 16 warps, 0.72 to 0.78 ms with 8 warps |

Replicated copies were rejected as extra complexity for a case (all values equal) that is not the LeetGPU test.

The first version of this design had a bug found by the tests: without a barrier before reading the row the answer is
wrong (Section 6.6a).

### 9.4 Design C: no atomics at all: count with a matrix product (hi / lo split)

Idea: split every bin number into a high part and a low part,

```
 bin = hi * 16 + lo           lo = bin AND 15 (= bin & 15)         hi = bin >> 4       (BINS/16 values of hi, 16 of lo)
```

and for the BLOCK values of a tile build two small 0/1 matrices:

```
 hi_onehot[e, h] = 1 if hi(value[e]) == h          shape [BLOCK, BINS/16]
 lo_onehot[e, l] = 1 if lo(value[e]) == l          shape [BLOCK, 16]
```

Then the table

```
 table[h, l] = sum over e of hi_onehot[e, h] * lo_onehot[e, l]
```

has entry [h, l] = the number of values of the tile equal to bin h*16 + l, because the product is 1 only when BOTH
parts match. In matrix terms it is `transpose(hi_onehot) @ lo_onehot`, a single `tl.dot`. Flattened row by row, entry
number h*16 + l is bin number h*16 + l, so the flat table IS the histogram of the tile.

Worked example, BINS = 256, values `[37, 5, 37, 250]`:

```
 value :  37   5   37   250
 hi    :   2   0    2    15          (37 = 2*16 + 5,  5 = 0*16 + 5,  250 = 15*16 + 10)
 lo    :   5   5    5    10

 table[2][5]   = 2      (the two 37s: both hi=2 and lo=5)
 table[0][5]   = 1      (the 5)
 table[15][10] = 1      (the 250)
 everything else 0
 flat index h*16 + l :  bin 37 -> 2,  bin 5 -> 1,  bin 250 -> 1
```

Costs and exactness:

* Compares per element: BINS/16 + 16 instead of BINS (32 instead of 256 for 256 bins; 80 instead of 1024 for 1024 bins).
* 0/1 values are exact in fp16; a product is 0 or 1; the fp32 accumulation of at most BLOCK ones per tile is exact.
  The table is converted to int32 for every tile and summed in int32, so counts are exact for any N.
* Ghost lanes load -1: `(-1 >> 4)` is -1 (arithmetic shift) and matches no row, so a ghost counts nowhere.
* `tl.dot` needs tiles of at least 16, so BLOCK >= 16 and BINS = max(256, num_bins rounded up to a power of two).
* The loop has NO atomics. The only atomics are the merge: programs * num_bins of them.

The kernel (current `histogramming_v0.py`, commit 78e855d):

```python
@triton.jit(do_not_specialize=["N", "num_bins"])
def histo_kernel(
    input_ptr, histo_ptr,
    private_ptr, counters_ptr,                         # private: int32[programs*BINS] (DEBUG), counters: int64[6] (COUNT)
    N, num_bins,
    BLOCK: tl.constexpr,                               # == blockDim.x: elements per tile
    BINS: tl.constexpr,                                # max(256, num_bins rounded up to a power of two)
    DEBUG: tl.constexpr, COUNT: tl.constexpr,          # compiled out when False
):
    pid = tl.program_id(0)                             # blockIdx.x
    stride = tl.num_programs(0) * BLOCK                # blockDim.x * gridDim.x
    t = tl.arange(0, BLOCK)                            # threadIdx.x, all lanes at once
    his = tl.arange(0, BINS // 16)                     # high part of a bin number = row of the count table
    los = tl.arange(0, 16)                             # low part of a bin number  = column of the count table
    bins = tl.arange(0, BINS)                          # bin numbers 0 .. BINS-1 (= h*16 + l)

    private = tl.zeros((BINS // 16, 16), dtype=tl.int32)   # histo_private[]: registers, entry [h, l] counts bin h*16+l
    n_loaded = pid * 0                                 # COUNT tallies ("pid * 0" = an int32 zero Triton can loop-carry)
    n_tiles = pid * 0

    if DEBUG:
        tl.device_print("==== program (pid)", pid)
        tl.device_print("  stride = num_programs * BLOCK", stride)

    for start in range(pid * BLOCK, N, stride):        # while (i < size) { ...; i += stride; }
        i = start + t                                  # adjacent lanes read adjacent elements: coalesced
        value = tl.load(input_ptr + i, mask=i < N, other=-1)   # the last tile is ragged: ghost lane = -1 = "no bin"
        # Count the whole tile with one matrix product: tile[h, l] = #lanes with value == h*16 + l
        hi_onehot = ((value >> 4)[:, None] == his[None, :]).to(tl.float16)     # [BLOCK, BINS/16]
        lo_onehot = ((value & 15)[:, None] == los[None, :]).to(tl.float16)     # [BLOCK, 16]
        tile = tl.dot(tl.trans(hi_onehot), lo_onehot).to(tl.int32)             # [BINS/16, 16], exact counts
        private += tile                                # atomicAdd(&histo_private[value], 1) for the whole tile

        if COUNT:
            n_loaded += tl.minimum(N - start, BLOCK)   # real lanes in this tile
            n_tiles += 1
        if DEBUG:
            tl.device_print("  iteration, start", start)
            tl.device_print("    i                         ", i)
            tl.device_print("    value (-1 = ghost lane)   ", value)
            tl.device_print("    hi = value >> 4           ", value >> 4)
            tl.device_print("    lo = value & 15           ", value & 15)
            tl.device_print("    tile count table [hi, lo]  (entry h,l = bin h*16+l)", tile)
            tl.device_print("    private table so far      ", private)

    # ---- merge: atomicAdd(&histo[b], histo_private[b]) for every real bin. The ONLY atomics of the kernel. ----
    flat = tl.reshape(private, (BINS,))                # row-major: entry h*16+l is bin h*16+l
    tl.atomic_add(histo_ptr + bins, flat, mask=bins < num_bins)
    if DEBUG:
        tl.store(private_ptr + pid * BINS + bins, flat)
        first = tl.arange(0, 32)
        tl.device_print("  loop over, merged. private histogram, first 32 bins", tl.load(private_ptr + pid * BINS + first))
        tl.device_print("  global histogram after this merge, first 32 bins (-1 = not a bin)",
                        tl.load(histo_ptr + first, mask=first < num_bins, other=-1))
    if COUNT:   # 6 atomics per program
        tl.atomic_add(counters_ptr + 0, n_loaded.to(tl.int64))
        tl.atomic_add(counters_ptr + 1, n_tiles.to(tl.int64))
        tl.atomic_add(counters_ptr + 2, (n_tiles * BLOCK - n_loaded).to(tl.int64))
        tl.atomic_add(counters_ptr + 3, num_bins.to(tl.int64))       # one atomic per real bin
        tl.atomic_add(counters_ptr + 4, (pid * 0 + 1).to(tl.int64))
        tl.atomic_max(counters_ptr + 5, n_tiles.to(tl.int64))
```

The dot prototype that was benchmarked first:

```python
@triton.jit
def dot_kernel(inp, histo, N, nb, BLOCK: tl.constexpr, H: tl.constexpr, L: tl.constexpr):
    """bin = hi*L + lo.  counts[hi, lo] = onehot_hi[H, BLOCK] @ onehot_lo[BLOCK, L]  (a tensor-core matmul)."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    t = tl.arange(0, BLOCK)
    his = tl.arange(0, H)
    los = tl.arange(0, L)
    private = tl.zeros((H, L), dtype=tl.int32)
    for start in range(pid * BLOCK, N, stride):
        i = start + t
        v = tl.load(inp + i, mask=i < N, other=-1)          # ghost = -1: (-1 >> 4) = -1 matches no row
        hi_onehot = ((v >> 4)[None, :] == his[:, None]).to(tl.float16)       # [H, BLOCK]
        lo_onehot = ((v & (L - 1))[:, None] == los[None, :]).to(tl.float16)  # [BLOCK, L]
        private += tl.dot(hi_onehot, lo_onehot).to(tl.int32)
    flat = tl.reshape(private, (H * L,))
    bins = tl.arange(0, H * L)
    tl.atomic_add(histo + bins, flat, mask=bins < nb)
```

CUDA reading of the same idea: it is a way to count with tensor-core math instead of atomics. A CUDA programmer would
rather use shared-memory atomics (kernel C in Section 11), which is simpler and faster.

### 9.5 Why design C is slower than hoped, and what was tried

A profile of the three stages, N = 50M, 256 bins:

| Variant | Time |
|---|---|
| memory only (load and add) | 0.035 to 0.049 ms |
| plus one-hot of hi, summed (16 compares per element, no dot) | 0.14 to 0.17 ms |
| plus both one-hots and the dot | 0.55 to 0.89 ms |

So the counting arithmetic is cheap and the machinery around `tl.dot` (converting layouts, feeding small 16x16 tiles
to the tensor cores) costs most. Everything tried:

| Experiment | Result |
|---|---|
| fp16 one-hots | 0.56 ms (baseline) |
| int8 one-hots, int32 accumulate | 0.53 ms |
| bf16 one-hots | same as fp16 |
| build both one-hots as [BLOCK, 16] and use `tl.trans` | 0.55 to 0.58 ms |
| `num_stages` 1 to 5 | best 0.44 ms (BLOCK 512, 2 warps, 1 stage) but with a cliff for 1024 bins (3.6 ms), so not adopted |
| BLOCK 1024 with 1024 bins | does not compile ("blockN must be less than or equal to 512") |
| BLOCK 256, 4 warps (adopted) | 0.58 ms in the prototype, 0.67 ms inside the file (it includes the zero-fill launch) |

### 9.6 The three designs side by side

| Design | Per-element atomics | Where | N=50M, 256 bins uniform | One bin | 1024 bins |
|---|---|---|---|---|---|
| `tl.histogram` (compiler) | yes | SM shared memory | 0.054 ms | 0.044 ms | 0.060 ms |
| B: private row, `tl.atomic_add` | yes | L2 | 0.32 ms | 0.66 ms | 0.38 ms |
| C: hi/lo matrix product | none | (tensor core math) | 0.67 ms | 0.67 ms | 1.40 ms |

Design C does not depend on the data (same time for uniform and one-bin); design B degrades when all values collide;
`tl.histogram` is best everywhere but is the one the project was told not to use.

---

## 10. The Triton file: structure, debug, tests, perf

### 10.1 Evolution of the file

| Commit | Saved copy | Design | Lines | What changed |
|---|---|---|---|---|
| 961b4a6 | histogramming_v0_1.py | `tl.histogram`, with `solve()`, `Buffers`, helper classes | 512 | first version (modes debug / test / perf / all) |
| 7db99c6 | histogramming_v0_2.py | `tl.histogram` | 323 | flat rewrite: no `solve()`, no `Buffers`, no `tl.sum`; counters without sums |
| f6d5793 | histogramming_v0_3.py | private row in global scratch, `tl.atomic_add` | 332 | no `tl.histogram` |
| 78e855d | histogramming_v0.py | hi / lo matrix product, no atomics in the loop | 358 | bins up to 1024, perf case N = 50M and 256 bins, the real LeetGPU statement |

Every saved copy was checked byte for byte against its commit. Any older version can be re-read with
`git show <commit>:triton/leetgpu/histgramming/histogramming_v0.py`.

What the simplification (request Q5) removed: the `solve()` wrapper, the `Buffers` class with canaries and poison
values, `model_counts` / `print_counts` / `reference` helpers, every `tl.sum`, and separate suite functions. What is left
is four helpers and the three suites as plain blocks at the bottom of the file:

| Helper | Job |
|---|---|
| `run(values, num_bins, block, cap, debug, count)` | allocate fresh outputs, launch the kernel, return (histogram, counters, private, grid, compiled kernel) |
| `check(values, num_bins, block, cap, debug, verbose)` | run with counters; compare with `torch.bincount`; compare counters with the exact model; in debug also compare every program's private histogram with one built on the host |
| `make_input(n, num_bins, pattern, seed)` | deterministic data: uniform, same_first, same_last, ramp, skewed |
| `time_runs(fn)` | 10 warm-up runs, then 30 timed runs bracketed by CUDA events; returns min, median, mean |

### 10.2 Modes

```
/home/jupyter/envs/jeff_triton/bin/python histogramming_v0.py [debug|test|perf|all]      (default: all)
```

| Mode | What it does |
|---|---|
| debug | 4 tiny scenarios on the CPU under `TRITON_INTERPRET=1`. `tl.device_print` shows WHOLE tensors in program order |
| test | correctness on the real GPU: 3 launch shapes x 10 sizes x 8 bin counts x 5 data patterns (1200 combinations) + 3 sweeps N = 1..300 |
| perf | correctness, then timing and counters for 5 cases, next to naive atomics, `torch.bincount`, read-only `torch.max` |
| all | runs the three above, each in its own process: the interpreter switch must be set before `import triton` |

### 10.3 The debug scenarios (current file)

| Scenario | Why it is there |
|---|---|
| LeetGPU example 1: `[0,1,2,1,0]`, 3 bins -> `[2,2,1]` | the first statement example (BLOCK 16, so one tile with 11 ghosts) |
| LeetGPU example 2: `[3,3,3,3]`, 5 bins -> `[0,0,0,4,0]` | the second statement example |
| two programs, strided: N = 40, 5 bins | tiles 0 and 2 go to program 0, tile 1 to program 1: the strided walk |
| lecture slide 22: the 38 letters, 26 bins | bins 16..25 land in table row hi = 1; checked against Python `str.count` |

(BLOCK is 16 in debug because `tl.dot` needs tiles of at least 16.) Real output for example 1 (the first 58 lines of
the run log; the 16x16 tables are printed as matrices; `(0, 0, 0)` is the program id):

```text
DEBUG: LeetGPU example 1: [0,1,2,1,0], 3 bins -> [2,2,1]
===============================================================================================
input = [0, 1, 2, 1, 0]
N=5 num_bins=3 BLOCK=16 grid=1 programs, stride=16
  tile 0: input[0:5] -> program 0
-----------------------------------------------------------------------------------------------
(0, 0, 0)  ==== program (pid):  [0]
(0, 0, 0)   stride = num_programs * BLOCK:  [16]
(0, 0, 0)   iteration, start:  [0]
(0, 0, 0)     i                        :  [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15]
(0, 0, 0)     value (-1 = ghost lane)  :  [ 0  1  2  1  0 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1]
(0, 0, 0)     hi = value >> 4          :  [ 0  0  0  0  0 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1]
(0, 0, 0)     lo = value & 15          :  [ 0  1  2  1  0 15 15 15 15 15 15 15 15 15 15 15]
(0, 0, 0)     tile count table [hi, lo]  (entry h,l = bin h*16+l):  [[2 2 1 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]]
(0, 0, 0)     private table so far     :  [[2 2 1 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]]
(0, 0, 0)   loop over, merged. private histogram, first 32 bins:  [2 2 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0]
(0, 0, 0)   global histogram after this merge, first 32 bins (-1 = not a bin):  [ 2  2  1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1
 -1 -1 -1 -1 -1 -1 -1 -1]
    counter                     measured         model
    elements loaded                    5             5
    tiles processed                    1             1
    ghost lanes (i>=N)                11            11
    merge atomics                      3             3
    programs launched                  1             1
    max tiles / program                1             1
program 0 private histogram (first 32 bins): [2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
final histogram: [2, 2, 1]
[PASS] LeetGPU example 1
```

Reading it: lane 0..4 hold values 0,1,2,1,0; lanes 5..15 are ghosts (-1, with hi = -1 so they match no row). The tile
table has `2 2 1` in row 0: bin 0 twice, bin 1 twice, bin 2 once. The merge prints the first 32 bins of the global
histogram (`-1` marks "not a bin").

### 10.4 Counters

Measured inside the kernel with atomics (only when `COUNT` is on) and compared with an exact model on every run:

| Counter | Model |
|---|---|
| elements loaded | N |
| tiles processed | ceil(N / BLOCK) |
| ghost lanes (i >= N) | tiles * BLOCK - N |
| merge atomics | programs * num_bins |
| programs launched | min(tiles, cap), where cap is the most programs allowed |
| max tiles by one program | ceil(tiles / programs) |

Derived quantities printed by the perf mode: effective bandwidth = 4 * N bytes / time; atomics on the shared histogram
(naive: N; here: programs * num_bins); registers, spills and shared memory of the compiled kernel; speed compared with
the naive kernel, `torch.bincount` and the read-only `torch.max`.

Hardware counters (Nsight Compute) hang on this machine (RmProfilingAdminOnly=1), so those are not available.

A trick used in the kernel: `n_loaded = pid * 0` is an int32 zero that Triton can carry through a loop (a plain `0`
is a constexpr and cannot be re-assigned inside a loop).

### 10.5 The correctness tests and what they prove

* Reference: `torch.bincount`, an independent implementation.
* Launch shapes: (BLOCK 16, at most 1 program) = one program loops over everything; (64, 3) = three programs;
  (256, 608) = the real configuration. Small tiles and few programs force many loop iterations and many strided turns.
* Sizes: 1, 2, 31, 33, 64, 65, 1000, 4097, 100003, 1048577 (tile boundaries and ragged tails).
* Bin counts: 1, 2, 3, 16, 255, 256, 1000, 1024 (padding bins, powers of two, the maximum).
* Patterns: uniform; same_first and same_last (every lane hits one bin, the first or the last real bin); ramp (i mod
  bins: all bins equal); skewed (90% bin 0).
* Sweeps: every N from 1 to 300 for three shapes.
* Every case also checks the counters against the model.

### 10.6 Mutation tests: proof that the tests can fail

A test suite that cannot fail is worthless, so the kernel was deliberately broken one line at a time:

| Broken line | Result of the suite |
|---|---|
| ghost lanes load 0 instead of -1 (hi/lo version) | FAIL: 40 of 400 pass at BLOCK 16 |
| `stride = BLOCK` instead of `num_programs * BLOCK` | FAIL: 200 of 400 (BLOCK 64), 240 of 400 (BLOCK 256) |
| merge mask `bins < 1` instead of `bins < num_bins` | FAIL: 139 of 400 pass |
| wrong low part: `value & 7` | FAIL: 234 of 400 |
| wrong high part: `value >> 5` | FAIL: 255 of 400 |
| (private row version) the barrier before the merge removed | FAIL on the real configuration only: 210 of 300; passes the small shapes |
| (private row version) ghost lanes not masked in the atomic | FAIL |

The last two show why the real launch configuration is part of the suite.

### 10.7 The perf suite

* Warm-up 10 runs, then 30 timed runs, median reported. No L2 flush between runs, so part of a 200 MB input can stay
  in L2 (the reason some ratios against `torch.max` exceed 100% in earlier logs).
* The timed region of `run()` includes `torch.zeros` of the histogram (one launch), as in a real `solve()`.
  Early on `run()` also zero-filled counters and scratch buffers that were unused and inflated the small-N time
  (0.069 ms instead of 0.040 ms at N = 1M): now they are allocated only when needed.
* Cases: the LeetGPU case N = 50M with 256 bins (uniform); one bin; 1024 bins; 16 bins; and N = 1M.

Final output of the current file (log in `run_log_perf_v0.txt`):

```text
==========================================================================================================
Summary (median ms)
==========================================================================================================
case                                       ms    GB/s   naive ms  bincount ms   max ms
LeetGPU: N=50M, 256 bins, uniform      0.6691     299     11.461       0.3123   0.0399
N=50M, 256 bins, ONE bin               0.6691     299     33.773       5.5849   0.0399
N=50M, 1024 bins, uniform              1.1004     182      3.769       0.2753   0.0399
N=50M, 16 bins, uniform                0.6683     299      8.273       0.8673   0.0399
N=1M, 256 bins, uniform                0.0414      97      0.238       0.0866   0.0207

ALL CHECKS PASSED
```

### 10.8 Paste-able `solve()` for LeetGPU (tested)

The file has no `solve()` wrapper, as requested. The statement says the signature must stay unchanged, so the header of
the file contains this exact function; it was extracted from the header and executed on GPU for
(N, bins) = (5, 3), (4, 5), (50M, 256), (100M, 1024), (1, 1), all correct, including `[0, 0, 0, 4, 0]`:

```python
def solve(input, histogram, N, num_bins):
    histogram.zero_()                                     # the kernel only ADDS into it
    grid = min(triton.cdiv(N, BLOCK), MAX_PROGRAMS)
    histo_kernel[(grid,)](input, histogram, histogram, histogram, N, num_bins, BLOCK=BLOCK,
                          BINS=max(256, triton.next_power_of_2(num_bins)), DEBUG=False, COUNT=False, num_warps=4)
```

(`histogram` is passed three times: the second and third pointers are unused when DEBUG and COUNT are off.)

### 10.9 Other facts about the Triton file worth knowing

* `@triton.jit(do_not_specialize=["N", "num_bins"])`: stops Triton from recompiling for special values of N or num_bins
  (divisible by 16, equal to 1).
* `DEBUG` and `COUNT` are `tl.constexpr`: the code under `if DEBUG:` / `if COUNT:` does not exist in the compiled kernel
  of a real run.
* `@triton.jit` needs a real source file; defining kernels through `exec` from stdin fails ("@jit functions should be
  defined in a Python file").
* The grid is `min(ceil(N / BLOCK), cap)`; `cap = 608` is 152 SMs * 4 programs per SM; flat from 2 to 16 programs per SM.

---

## 11. The CUDA implementation

CUDA versions of the three designs, written like the lecture, built and measured on the same GPU. Build and run:

```
export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
nvcc -O3 -std=c++17 -arch=sm_100 -o histo_cuda histo_cuda.cu
./histo_cuda
```

Kernel A is the lecture's naive kernel, B is the private row in global memory (the CUDA twin of the Triton version
f6d5793), C is the lecture's shared-memory privatization (the twin of what `tl.histogram` compiles to). Complete file:

```cuda
// Histogramming in CUDA: the three designs of the Triton file, written the way the ECE408 lecture writes them.
// Build: nvcc -O3 -std=c++17 -arch=sm_100 -o histo_cuda histo_cuda.cu      Run: ./histo_cuda
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

// ---------------------------------------------------------------------------------------------------------
// Kernel A: NAIVE (lecture slides 30-31). One global atomic per element, all on the ONE global histogram.
// ---------------------------------------------------------------------------------------------------------
__global__ void histo_naive(const int* input, int* histo, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;                // total number of threads in the grid
    while (i < n) {
        atomicAdd(&histo[input[i]], 1);                 // -> REDG.E.ADD.STRONG.GPU : executes in L2
        i += stride;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Kernel B: PRIVATE ROW IN GLOBAL MEMORY (the Triton version f6d5793). Each block counts into its own row of a
// global scratch array (zeroed beforehand), then merges. The private atomics still execute in L2.
// ---------------------------------------------------------------------------------------------------------
__global__ void histo_global_private(const int* input, int* histo, int* scratch, int n, int num_bins) {
    int* row = scratch + (size_t)blockIdx.x * num_bins;
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;
    while (i < n) {
        atomicAdd(&row[input[i]], 1);                   // L2, but few blocks collide on one row
        i += stride;
    }
    __syncthreads();                                    // every thread's atomics on `row` are issued
    for (int b = threadIdx.x; b < num_bins; b += blockDim.x)
        atomicAdd(&histo[b], __ldcg(&row[b]));          // __ldcg = ld.global.cg : read through L2, skip L1
}

// ---------------------------------------------------------------------------------------------------------
// Kernel C: PRIVATE HISTOGRAM IN SHARED MEMORY (lecture slides 39-41). Atomics run in the SM, never reach L2.
// This is what tl.histogram compiles to; plain Triton cannot write it. Works for num_bins <= MAX_BINS.
// ---------------------------------------------------------------------------------------------------------
constexpr int MAX_BINS = 1024;
__global__ void histo_shared_private(const int* input, int* histo, int n, int num_bins) {
    __shared__ int histo_private[MAX_BINS];             // 4 KB per block
    for (int b = threadIdx.x; b < num_bins; b += blockDim.x) histo_private[b] = 0;   // the slide's "if (threadIdx.x < 256)" fixed
    __syncthreads();                                    // zeroing finished before anybody counts

    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;
    while (i < n) {
        atomicAdd(&histo_private[input[i]], 1);         // -> ATOMS.POPC.INC.32 : executes in shared memory
        i += stride;
    }
    __syncthreads();                                    // all counting finished before the merge reads

    for (int b = threadIdx.x; b < num_bins; b += blockDim.x)
        atomicAdd(&histo[b], histo_private[b]);         // the only global atomics: blocks * num_bins of them
}

// ---------------------------------------------------------------------------------------------------------
// Host harness: correctness against a CPU histogram, then timing with cudaEvent (10 warm-up + 30 timed runs).
// ---------------------------------------------------------------------------------------------------------
static std::vector<int> make_data(size_t n, int bins, const char* pattern) {
    std::vector<int> v(n);
    std::mt19937 gen(1);
    std::uniform_int_distribution<int> dist(0, bins - 1);
    for (size_t i = 0; i < n; i++) v[i] = (pattern[0] == 'u') ? dist(gen) : 0;       // 'u'niform or 'o'ne bin
    return v;
}

int main() {
    int dev = 0; cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
    const int threads = 256;
    const int blocks = prop.multiProcessorCount * 4;

    struct Case { const char* name; size_t n; int bins; const char* pattern; };
    std::vector<Case> cases = {
        {"tiny: [0,1,2,1,0] style (N=5, 3 bins)", 5, 3, "u"},
        {"N=1000003, 255 bins, uniform", 1000003, 255, "u"},
        {"N=1000003, 1024 bins, uniform", 1000003, 1024, "u"},
        {"LeetGPU: N=50M, 256 bins, uniform", 50000000, 256, "u"},
        {"N=50M, 256 bins, ONE bin", 50000000, 256, "o"},
        {"N=50M, 1024 bins, uniform", 50000000, 1024, "u"},
    };
    for (auto& c : cases) {
        std::vector<int> h_in = make_data(c.n, c.bins, c.pattern);
        std::vector<int> ref(c.bins, 0);
        for (size_t i = 0; i < c.n; i++) ref[h_in[i]]++;
        int *d_in, *d_hist, *d_scratch;
        CHECK(cudaMalloc(&d_in, c.n * sizeof(int)));
        CHECK(cudaMalloc(&d_hist, c.bins * sizeof(int)));
        CHECK(cudaMalloc(&d_scratch, (size_t)blocks * c.bins * sizeof(int)));
        CHECK(cudaMemcpy(d_in, h_in.data(), c.n * sizeof(int), cudaMemcpyHostToDevice));

        auto launch = [&](int which) {
            CHECK(cudaMemsetAsync(d_hist, 0, c.bins * sizeof(int)));
            if (which == 0) histo_naive<<<blocks, threads>>>(d_in, d_hist, (int)c.n);
            if (which == 1) {
                CHECK(cudaMemsetAsync(d_scratch, 0, (size_t)blocks * c.bins * sizeof(int)));
                histo_global_private<<<blocks, threads>>>(d_in, d_hist, d_scratch, (int)c.n, c.bins);
            }
            if (which == 2) histo_shared_private<<<blocks, threads>>>(d_in, d_hist, (int)c.n, c.bins);
        };
        const char* names[3] = {"A naive (global atomics, 1 histogram)", "B private row in GLOBAL memory   ", "C private histogram in SHARED   "};
        printf("\n%s\n", c.name);
        for (int k = 0; k < 3; k++) {
            launch(k); CHECK(cudaDeviceSynchronize());
            std::vector<int> got(c.bins);
            CHECK(cudaMemcpy(got.data(), d_hist, c.bins * sizeof(int), cudaMemcpyDeviceToHost));
            bool ok = (got == ref);
            for (int w = 0; w < 10; w++) launch(k);
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            std::vector<float> ms;
            for (int r = 0; r < 30; r++) { cudaEventRecord(e0); launch(k); cudaEventRecord(e1); cudaEventSynchronize(e1);
                float t; cudaEventElapsedTime(&t, e0, e1); ms.push_back(t); }
            std::sort(ms.begin(), ms.end());
            printf("  %s : %s  median %.4f ms\n", names[k], ok ? "correct" : "WRONG  ", ms[15]);
        }
        cudaFree(d_in); cudaFree(d_hist); cudaFree(d_scratch);
    }
    return 0;
}
```

Notes on the CUDA code:

* `blocks = 4 * SMs = 608`, 256 threads per block, a grid-stride loop (`i += blockDim.x * gridDim.x`).
* Kernel C zeroes and merges with `for (b = threadIdx.x; b < num_bins; b += blockDim.x)`, which fixes the slide's
  `if (threadIdx.x < 256)` problem and handles 1024 bins.
* Kernel B reads the finished row with `__ldcg` (the CUDA name of the `.cg` load); `__syncthreads()` is the barrier.
* Every kernel is checked against a CPU histogram before it is timed (30 timed runs with `cudaEvent`, median).

Results (GB200; `cudaMemsetAsync` of the outputs is inside the timed region, as in the Triton runs):

| Case | A naive (global atomics, one histogram) | B private row in global memory | C private histogram in shared memory |
|---|---|---|---|
| tiny: N = 5, 3 bins | 0.0074 ms | 0.0108 ms | 0.0083 ms |
| N = 1,000,003, 255 bins, uniform | 0.2367 ms | 0.0195 ms | 0.0129 ms |
| N = 1,000,003, 1024 bins, uniform | 0.0819 ms | 0.0225 ms | 0.0126 ms |
| LeetGPU: N = 50M, 256 bins, uniform | 12.887 ms | 0.297 ms | 0.0618 ms |
| N = 50M, 256 bins, ONE bin | 50.566 ms | 0.516 ms | 0.0611 ms |
| N = 50M, 1024 bins, uniform | 4.150 ms | 0.305 ms | 0.0671 ms |

All 18 results were marked correct against the CPU. Observations:

* C (shared memory) is the same speed whatever the data: the contention happens inside the SM, where it is cheap.
* B is slower when all values collide (0.52 ms against 0.30 ms).
* A is catastrophic with contention (50 ms).
* CUDA C (0.062 ms) and `tl.histogram` (0.054 ms) agree, which is what the PTX said: `tl.histogram` is this kernel.
* CUDA B (0.30 ms) and the Triton private row (0.32 ms) agree: same instructions, same L2 atomics.

---

## 12. Measurements side by side

### 12.1 The LeetGPU case family, N = 50,000,000 (one process, all designs, GB200)

Triton (the three real files extracted from git, same inputs, 10 warm-up + 30 timed runs, median):

| Case | `tl.histogram` (7db99c6) | private row, L2 atomics (f6d5793) | hi/lo matrix product (78e855d) | `torch.bincount` | `torch.max` (read-only) |
|---|---|---|---|---|---|
| 256 bins, uniform (the LeetGPU case) | 0.0538 ms | 0.3221 ms | 0.6702 ms | 0.6032 ms | 0.0399 ms |
| 256 bins, ONE bin | 0.0436 ms | 0.6643 ms | 0.6703 ms | 7.3722 ms | 0.0407 ms |
| 1024 bins, uniform | 0.0598 ms | 0.3813 ms | 1.3988 ms | 0.5468 ms | 0.0410 ms |
| 16 bins, uniform | 0.0436 ms | 0.2360 ms | 0.6694 ms | 1.1791 ms | 0.0399 ms |

CUDA, same sizes (Section 11): naive 12.9 / 50.6 / 4.15 ms, private row 0.30 / 0.52 / 0.31 ms, shared memory
0.062 / 0.061 / 0.067 ms for 256 uniform / 256 one bin / 1024 uniform.

Naive atomics at the LeetGPU case: Triton 11.5 ms (uniform), 34.8 ms (one bin), 3.77 ms (1024 bins), 8.27 ms (16 bins).

### 12.2 Earlier logs at N = 100M (256 bins) for reference

| Version | Uniform | One bin | 16 bins |
|---|---|---|---|
| `tl.histogram`, BLOCK 4096, 8 warps (7db99c6) | 0.095 ms (4.2 TB/s) | 0.077 ms | 0.078 ms |
| private row, BLOCK 1024, 4 warps, 2432 programs (f6d5793) | 0.61 ms | 1.2 to 1.3 ms | 0.41 ms |
| naive atomics | 22.9 ms | 66 to 72 ms | 16.4 ms |
| `torch.bincount` | 0.59 ms | 10.9 ms | 1.7 ms |
| `torch.max` read-only | 0.087 ms | | |

### 12.3 Run-to-run variation

The GPU is not guaranteed to be idle and clocks vary: `torch.bincount` on the same 50M / 256-bin input measured 0.32 ms
in one process and 0.60 ms in another; the hi/lo version measured 1.10 ms and 1.40 ms for 1024 bins. Compare ratios
within one process (as in 12.1), not numbers across runs.

---

## 13. Pitfalls and corrections (everything that went wrong on the way)

### 13.1 Corrections of earlier statements

1. "The PTX of `tl.histogram` has no `atom.shared`": WRONG. The grep looked for `atom.shared`, but the instruction is
   spelled `atom.relaxed.sys.shared.add.u32` (SASS: `ATOMS.POPC.INC.32`). `tl.histogram` DOES use shared-memory
   atomics. That discovery explained its speed and led to Section 7.
2. The first LeetGPU example list was written from memory: bins up to 256 and example 2 as `[3,3,3,3,3]` with 4 bins.
   The pasted statement says bins up to 1024 and `[3,3,3,3]` with 5 bins; the code and tests were updated.
3. The lecture slide 22 says E(1), G(1); the text has E(3), G(2).

### 13.2 Technical pitfalls

| Pitfall | What happens | What to do |
|---|---|---|
| Interpreter and the sentinel | `tl.histogram` in `TRITON_INTERPRET=1` counts the value BINS in the last bin; the GPU ignores it | use -1 as the ghost value |
| Missing barrier before reading the private row | wrong result, random loss of counts, only on large launches | `tl.debug_barrier()` (Section 6.6) |
| `n = 0` as a loop-carried counter | Triton cannot re-assign a constexpr in a loop | `n = pid * 0` |
| `@triton.jit` from stdin / `exec` | "@jit functions should be defined in a Python file" | put kernels in a real file |
| `tl.dot` with small tiles | needs M, N, K >= 16 | BLOCK >= 16 and BINS >= 256 |
| BLOCK 1024 with 1024 bins in the dot version | compile error "blockN must be less than or equal to 512" | BLOCK 256 |
| `tl.atomic_add` on masked lanes with `other=0` | a ghost adds 1 to bin 0 if the atomic is not masked | carry the same mask on the atomic |
| Counters reset by the second run | harness bug: the plain run zeroed the counters of the counting run | run the counting kernel LAST |
| Extra zero-fill launches inside the timed region | inflated small-N times | allocate counters / scratch only when used |
| `sh` features | `time` and `<( )` are not available | use `bash` or plain commands |
| Nsight Compute | hangs (RmProfilingAdminOnly=1) | use CUDA events and software counters |
| L2 not flushed between timed runs | ratios above 100% against the read-only baseline | state it, or flush L2 |
| `tl.histogram` and out-of-spec values | on the GPU the values -1 and BINS (the two tested) are dropped silently | validate inputs if they may violate the constraints |

### 13.3 What is not verified

* The LeetGPU page itself could not be opened by the tools here; everything about it comes from the pasted statement.
* The exact `solve` signature is assumed, see Section 1.1.
* "Global atomics execute in L2" rests on instruction names and an experiment, see Section 7.7.

---

## 14. Which version to keep?

| If you want | Choose | Because |
|---|---|---|
| the fastest, simplest code and `tl.histogram` is allowed | version 7db99c6 (`histogramming_v0_2.py`) | shared-memory atomics inside one call: 0.054 ms |
| plain Triton, the lecture's logic, good speed on uniform data | version f6d5793 (`histogramming_v0_3.py`) | 0.32 ms, about 2x slower when all values are equal; its atomics are in L2 |
| plain Triton with NO atomics in the loop and time independent of the data | version 78e855d (`histogramming_v0.py`, current) | 0.67 ms at 256 bins, 1.1 to 1.4 ms at 1024 bins |
| the fastest possible, outside Triton | CUDA kernel C | 0.062 ms, shared-memory atomics written by hand |

The current `histogramming_v0.py` is the most literal answer to requests 10 and 11 (no `tl.histogram`, no atomics in the
loop) and the slowest of the three; the decision between it and the private-row version is open.

---

## 15. Appendix: all the other code

### 15.1 Which instruction does an atomic become? (CUDA source)

```cuda
// CUDA: the same atomicAdd written for global memory and for shared memory.
__global__ void atomic_global(int* hist, const int* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&hist[in[i]], 1);            // result unused -> compiler may emit RED
}

__global__ void atomic_global_returns(int* hist, const int* in, int* old_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) old_out[i] = atomicAdd(&hist[in[i]], 1);   // result used -> ATOM (returns old value)
}

__global__ void atomic_shared(int* hist, const int* in, int n) {
    __shared__ int priv[256];
    if (threadIdx.x < 256) priv[threadIdx.x] = 0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&priv[in[i] & 255], 1);       // __shared__ target
    __syncthreads();
    if (threadIdx.x < 256) atomicAdd(&hist[threadIdx.x], priv[threadIdx.x]);   // merge: global target
}
```

### 15.2 The same question for Triton (prints the SASS of three tiny kernels)

```python
import re, subprocess, sys, torch, triton, triton.language as tl


@triton.jit
def k_atomic(inp, histo, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(inp + i, mask=i < N, other=0)
    tl.atomic_add(histo + v, tl.full((BLOCK,), 1, tl.int32), mask=i < N)          # what we used in the naive kernel


@triton.jit
def k_atomic_cta(inp, histo, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(inp + i, mask=i < N, other=0)
    tl.atomic_add(histo + v, tl.full((BLOCK,), 1, tl.int32), mask=i < N, sem="relaxed", scope="cta")   # narrowest scope Triton offers


@triton.jit
def k_histogram(inp, histo, N, BLOCK: tl.constexpr, BINS: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(inp + i, mask=i < N, other=-1)
    tl.store(histo + tl.arange(0, BINS), tl.histogram(v, BINS))


def sass(compiled):
    open("/tmp/_k.cubin", "wb").write(compiled.asm["cubin"])
    out = subprocess.run(["nvdisasm", "-c", "/tmp/_k.cubin"], capture_output=True, text=True).stdout
    return [l.strip() for l in out.splitlines() if re.search(r"(ATOM|RED)[GS]?\.|ATOMS|ATOMG|REDG", l)]


x = torch.randint(0, 256, (4096,), dtype=torch.int32, device="cuda")
h = torch.zeros(256, dtype=torch.int32, device="cuda")
for name, run in [
    ("Triton tl.atomic_add (default scope)", lambda: k_atomic[(4,)](x, h, 4096, BLOCK=1024)),
    ("Triton tl.atomic_add (scope='cta')", lambda: k_atomic_cta[(4,)](x, h, 4096, BLOCK=1024)),
    ("Triton tl.histogram", lambda: k_histogram[(4,)](x, h, 4096, BLOCK=1024, BINS=256)),
]:
    c = run()
    print(f"\n=== {name}")
    for line in sass(c):
        print("   ", re.sub(r"/\*[0-9a-fx]+\*/", "", line).strip()[:110])
    ptx = [l.strip() for l in c.asm["ptx"].splitlines() if re.search(r"\b(atom|red)\.", l)]
    print("  PTX:", "; ".join(sorted(set(re.sub(r"%\w+|\[.*?\]|,|;", " ", p).split("acq_rel")[0].strip()[:60] for p in ptx))))
```

### 15.3 Does `scope="cta"` move a global atomic into L1? (experiment)

```python
import torch, triton, triton.language as tl


@triton.jit
def naive(inp, histo, N, BLOCK: tl.constexpr, SCOPE: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, N, stride):
        i = start + tl.arange(0, BLOCK)
        v = tl.load(inp + i, mask=i < N, other=0)
        tl.atomic_add(histo + v, tl.full((BLOCK,), 1, tl.int32), mask=i < N, sem="relaxed", scope=SCOPE)


def bench(f, n=5):
    f(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n): f()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / n


N, nb = 20_000_000, 256
sms = torch.cuda.get_device_properties(0).multi_processor_count
x = torch.zeros(N, dtype=torch.int32, device="cuda")            # ONE bin: every SM hammers the same counter
want = torch.bincount(x.long(), minlength=nb).int()
for scope in ("gpu", "cta"):
    h = torch.zeros(nb, dtype=torch.int32, device="cuda")
    def run():
        h.zero_()
        naive[(sms * 4,)](x, h, N, BLOCK=1024, SCOPE=scope, num_warps=4)
    run()
    print(f"scope={scope}: histogram[0] = {int(h[0]):,} (correct: {N:,})  correct={torch.equal(h, want)}   time {bench(run):.2f} ms")
```

### 15.4 Design A and B prototypes (whole file: the one-hot compare kernel, and the private row with replicated copies)

```python
import sys, torch, triton, triton.language as tl


@triton.jit
def onehot_kernel(inp, histo, N, nb, BLOCK: tl.constexpr, BINS: tl.constexpr, AXIS: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    t = tl.arange(0, BLOCK)
    bins = tl.arange(0, BINS)
    private = tl.zeros((BINS,), dtype=tl.int32)
    for start in range(pid * BLOCK, N, stride):
        i = start + t
        v = tl.load(inp + i, mask=i < N, other=-1)
        if AXIS == 0:      # [BLOCK, BINS], reduce over lanes
            private += tl.sum((v[:, None] == bins[None, :]).to(tl.int32), axis=0)
        else:              # [BINS, BLOCK], reduce over lanes
            private += tl.sum((v[None, :] == bins[:, None]).to(tl.int32), axis=1)
    tl.atomic_add(histo + bins, private, mask=bins < nb)


@triton.jit
def gpriv_kernel(inp, histo, priv, N, nb, BLOCK: tl.constexpr, BINS: tl.constexpr, COPIES: tl.constexpr):
    """private histogram(s) per program in GLOBAL scratch, atomics on it; COPIES>1 spreads lanes over replicas."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    t = tl.arange(0, BLOCK)
    bins = tl.arange(0, BINS)
    row = priv + pid * (BINS * COPIES)
    lane_copy = (t % COPIES) * BINS
    for start in range(pid * BLOCK, N, stride):
        i = start + t
        m = i < N
        v = tl.load(inp + i, mask=m, other=0)
        tl.atomic_add(row + lane_copy + v, tl.full((BLOCK,), 1, tl.int32), mask=m)
    total = tl.zeros((BINS,), dtype=tl.int32)
    for c in range(COPIES):
        total += tl.load(row + c * BINS + bins)
    tl.atomic_add(histo + bins, total, mask=bins < nb)


def bench(f, n=10):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


N = 100_000_000
sms = torch.cuda.get_device_properties(0).multi_processor_count
for nb, kind in [(256, "uniform"), (256, "one bin"), (16, "uniform")]:
    BINS = triton.next_power_of_2(nb)
    x = torch.randint(0, nb, (N,), dtype=torch.int32, device="cuda") if kind == "uniform" else torch.zeros(N, dtype=torch.int32, device="cuda")
    ref = torch.bincount(x.long(), minlength=nb).int()
    print(f"==== bins={nb} {kind}")
    h = torch.zeros(nb, dtype=torch.int32, device="cuda")
    for BLOCK in (64, 128, 256):
        for axis in (0, 1):
            for warps in (4, 8):
                grid = min(triton.cdiv(N, BLOCK), sms * 8)
                def run():
                    h.zero_()
                    onehot_kernel[(grid,)](x, h, N, nb, BLOCK=BLOCK, BINS=BINS, AXIS=axis, num_warps=warps)
                try:
                    run(); ok = torch.equal(h, ref)
                    print(f"  onehot BLOCK={BLOCK} axis={axis} warps={warps}: {bench(run):8.3f} ms {'ok' if ok else 'BAD'}")
                except Exception as e:
                    print(f"  onehot BLOCK={BLOCK} axis={axis} warps={warps}: ERR {str(e)[:60]}")
    for BLOCK in (1024, 4096):
        for copies in (1, 8, 32):
            grid = min(triton.cdiv(N, BLOCK), sms * 4)
            priv = torch.zeros(grid * BINS * copies, dtype=torch.int32, device="cuda")
            def run():
                h.zero_(); priv.zero_()
                gpriv_kernel[(grid,)](x, h, priv, N, nb, BLOCK=BLOCK, BINS=BINS, COPIES=copies, num_warps=8)
            run(); ok = torch.equal(h, ref)
            print(f"  global-private BLOCK={BLOCK} copies={copies}: {bench(run):8.3f} ms {'ok' if ok else 'BAD'}")
```

### 15.5 Design C prototype: hi/lo dot sweep (whole file)

```python
import sys, torch, triton, triton.language as tl


@triton.jit
def dot_kernel(inp, histo, N, nb, BLOCK: tl.constexpr, H: tl.constexpr, L: tl.constexpr):
    """bin = hi*L + lo.  counts[hi, lo] = onehot_hi[H, BLOCK] @ onehot_lo[BLOCK, L]  (a tensor-core matmul)."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    t = tl.arange(0, BLOCK)
    his = tl.arange(0, H)
    los = tl.arange(0, L)
    private = tl.zeros((H, L), dtype=tl.int32)
    for start in range(pid * BLOCK, N, stride):
        i = start + t
        v = tl.load(inp + i, mask=i < N, other=-1)          # ghost = -1: (-1 >> 4) = -1 matches no row
        hi_onehot = ((v >> 4)[None, :] == his[:, None]).to(tl.float16)       # [H, BLOCK]
        lo_onehot = ((v & (L - 1))[:, None] == los[None, :]).to(tl.float16)  # [BLOCK, L]
        private += tl.dot(hi_onehot, lo_onehot).to(tl.int32)
    flat = tl.reshape(private, (H * L,))
    bins = tl.arange(0, H * L)
    tl.atomic_add(histo + bins, flat, mask=bins < nb)


def bench(f, n=10):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


N = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000_000
sms = torch.cuda.get_device_properties(0).multi_processor_count
for nb, kind in [(256, "uniform"), (256, "one bin"), (1024, "uniform"), (16, "uniform")]:
    BINS = max(256, triton.next_power_of_2(nb))
    L, H = 16, BINS // 16
    x = torch.randint(0, nb, (N,), dtype=torch.int32, device="cuda") if kind == "uniform" else torch.zeros(N, dtype=torch.int32, device="cuda")
    ref = torch.bincount(x.long(), minlength=nb).int()
    h = torch.zeros(nb, dtype=torch.int32, device="cuda")
    print(f"==== N={N:,} bins={nb} {kind}   (H={H} L={L})   torch.bincount {bench(lambda: torch.bincount(x, minlength=nb)):.3f} ms")
    for BLOCK in (256, 512, 1024, 2048):
        for warps in (4, 8):
            row = []
            for ppsm in (2, 4, 8, 16):
                grid = min(triton.cdiv(N, BLOCK), sms * ppsm)
                def run():
                    h.zero_()
                    dot_kernel[(grid,)](x, h, N, nb, BLOCK=BLOCK, H=H, L=L, num_warps=warps)
                try:
                    run(); ok = torch.equal(h, ref)
                    row.append(f"ppsm{ppsm}={bench(run):.3f}{'' if ok else '!BAD'}")
                except Exception as e:
                    row.append(f"ppsm{ppsm}=ERR({str(e)[:40]})")
                    break
            print(f"  BLOCK={BLOCK:<5} warps={warps}: " + "  ".join(row))
```

### 15.6 The side-by-side benchmark of the three Triton versions

```python
"""All three Triton designs at the same sizes, using the real files from git (extracted to /tmp/hv)."""
import importlib, sys, torch

sys.path.insert(0, "/tmp/hv")
mods = {}
for name, f in [("tl.histogram (7db99c6)", "v_tlhist"), ("global private row (f6d5793)", "v_global"), ("hi/lo dot (78e855d)", "v_dot")]:
    src = open(f"/tmp/hv/{f}.py").read()
    code = src.split("failed = 0")[0].replace('MODE = sys.argv[1] if len(sys.argv) > 1 else "all"', 'MODE = "test"')
    open(f"/tmp/hv/_m_{f}.py", "w").write(code)
    mods[name] = importlib.import_module(f"_m_{f}")

for title, N, nb, pattern in [("LeetGPU: N=50M, 256 bins, uniform", 50_000_000, 256, "uniform"),
                              ("N=50M, 256 bins, ONE bin", 50_000_000, 256, "same_first"),
                              ("N=50M, 1024 bins, uniform", 50_000_000, 1024, "uniform"),
                              ("N=50M, 16 bins, uniform", 50_000_000, 16, "uniform")]:
    print(f"\n{title}")
    for name, m in mods.items():
        x = m.make_input(N, nb, pattern, seed=1)
        want = torch.bincount(x.long(), minlength=nb).int()
        histo = m.run(x, nb, m.BLOCK, m.MAX_PROGRAMS, count=False)[0]
        ok = torch.equal(histo, want)
        med = m.time_runs(lambda: m.run(x, nb, m.BLOCK, m.MAX_PROGRAMS, count=False))[1]
        print(f"  {name:32s} {'correct' if ok else 'WRONG  '}  median {med:.4f} ms")
    bc = m.time_runs(lambda: torch.bincount(x, minlength=nb))[1]
    mx = m.time_runs(lambda: x.max())[1]
    print(f"  {'torch.bincount':32s}          median {bc:.4f} ms")
    print(f"  {'torch.max (read-only)':32s}          median {mx:.4f} ms")
```

### 15.7 Formulas used in this document (plain text)

```
 stride                    = num_programs * BLOCK                       (Triton),  blockDim.x * gridDim.x  (CUDA)
 owner of tile k           = k mod num_programs                          (tile k = elements [k*BLOCK, (k+1)*BLOCK))
 tiles                     = ceil(N / BLOCK)
 programs (grid)           = min(tiles, cap)
 tiles per program (max)   = ceil(tiles / programs)
 ghost lanes               = tiles * BLOCK - N
 merge atomics             = programs * num_bins              (naive kernel: N)
 BINS                      = num_bins rounded up to a power of two    (dot version: max(256, that))
 hi / lo split             = bin = hi * 16 + lo,   hi = bin >> 4,   lo = bin & 15
 tile table                = table[h][l] = sum_e hi_onehot[e][h] * lo_onehot[e][l];  flat index h*16 + l = bin
 compares per element      = BINS (one-hot),   BINS/16 + 16 (hi/lo)
 effective bandwidth       = 4 * N bytes / time           (the input is read once, 4 bytes per element)
 read-only floor           = 4 * N / bandwidth            (about 0.040 ms for N = 50M here)
```

### 15.8 Files and commands

| What | Where |
|---|---|
| current Triton file | /home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/histgramming/histogramming_v0.py |
| older versions | histogramming_v0_1.py (961b4a6), histogramming_v0_2.py (7db99c6), histogramming_v0_3.py (f6d5793) |
| run logs of the current file | run_log_debug_v0.txt, run_log_perf_v0.txt (same folder) |
| this document | histogramming_v0.md |
| run the Triton file | `/home/jupyter/envs/jeff_triton/bin/python histogramming_v0.py all` |
| build and run the CUDA file | `nvcc -O3 -std=c++17 -arch=sm_100 -o histo_cuda histo_cuda.cu && ./histo_cuda` (code in Section 11) |
| read an old version | `git show f6d5793:triton/leetgpu/histgramming/histogramming_v0.py` |

The experiment scripts of this document were written under /tmp; their complete source is printed in Sections 4.2, 6.6
and 15 so nothing depends on /tmp surviving.


---

# Part 2: what was added after the first version of this document (2026-11-23)

Sections 16 to 22 were appended on 2026-11-23. Sections 1 to 15 above are unchanged, except for the two lists in Section 0,
which got the new questions (Q11 to Q17) and the new topics (16 to 22). Where a later finding changes something said
above, Section 22 says so.

## 16. Overview of the update, and keeping both Triton versions (Q11)

### 16.1 What was added, in the order it happened

| # | What happened | Section | Files and commits |
|---|---|---|---|
| Q11 | The last session was brought back, and the user asked to keep both Triton versions `78e855d` and `f6d5793` | 16 | `histogramming_v0_atomic_private_row.py`, `histogramming_v0_dot_no_atomics.py`, tags `keep-histo-*`, commit `0c97335` |
| Q12 | All the histogramming code that had been written under /tmp was to be brought into the work folder (but /tmp had been wiped) | 17 | `experiments/` (commit `a8e4d56`, fix `6e9057f`) |
| Q13 | A CUDA version in one file, with debug code, tests, performance tests and printed perf counters, using shared memory like `tl.histogram` | 18 | `cuda/leetgpu/histogramming/histogramming_v0.cu` (commit `a52eb09`) |
| Q14 | "Why `tl.full((BLOCK,), 1, tl.int32)`? Can it cover all elements? How do we know the exact `num_bins`?" | 19 | `experiments/ones_demo.py`, `experiments/ones_and_num_bins_demo.py` (commit `16018d1`) |
| Q15 | "Why is the loop step `blockDim.x` in the merge loop, when the counting loop steps by the whole grid?" | 20 | `cuda/leetgpu/histogramming/loop_steps_demo.py` (commit `f987880`) |
| Q16 | A second CUDA file that is as small as possible and only has debug mode | 21 | `cuda/leetgpu/histogramming/histogramming_v1.cu` (commit `9c611c2`) |
| Q17 | Put all of the above into this document | 16 to 22 | this file |

### 16.2 The decision of Section 14 is closed: both versions are kept

Section 14 ended with an open decision: keep the private-row version or the dot version. The answer was "keep both".
Git already had both, but a commit hash is easy to lose, so each version now also has a named file and a tag.

| | Version A | Version B |
|---|---|---|
| Commit | `f6d5793` | `78e855d` |
| Named file | `histogramming_v0_atomic_private_row.py` | `histogramming_v0_dot_no_atomics.py` |
| Git tag | `keep-histo-atomic-private-row` | `keep-histo-dot-no-atomics` |
| Design | one private row per program in global scratch; `tl.atomic_add` on that row; merge with atomics | no atomics in the loop; each tile is counted with a hi/lo one-hot matrix product (`tl.dot`) |
| Where its atomics execute | L2 (global memory) | there are none in the counting loop |
| Same file as the old copy | `histogramming_v0_3.py` (byte for byte, checked with `diff`) | `histogramming_v0.py` (byte for byte, checked with `diff`) |

How the two named files were made, and how to get any version back:

```text
git show f6d5793:triton/leetgpu/histgramming/histogramming_v0.py > histogramming_v0_atomic_private_row.py
git show 78e855d:triton/leetgpu/histgramming/histogramming_v0.py > histogramming_v0_dot_no_atomics.py
git tag keep-histo-atomic-private-row f6d5793
git tag keep-histo-dot-no-atomics    78e855d
git show keep-histo-dot-no-atomics:triton/leetgpu/histgramming/histogramming_v0.py     # read a tagged version
```

The old copies `histogramming_v0_1.py`, `_2.py`, `_3.py` and `histogramming_v0.py` are still in the folder (they are what
Sections 10 and 14 refer to). `_3.py` and `histogramming_v0.py` are now duplicates of the two named files.

### 16.3 The two versions side by side (measured again on 2026-11-23, GB200, N = 50,000,000, median ms)

The third column is `tl.histogram` (commit `7db99c6`, `histogramming_v0_2.py`), for reference. The script is
`experiments/bench_three_versions.py` (Section 17); the complete log is printed in Section 17.4.

| Case | `tl.histogram` | A: private row, atomics (`f6d5793`) | B: hi/lo dot (`78e855d`) | `torch.bincount` | `torch.max` (read-only floor) |
|---|---|---|---|---|---|
| 256 bins, uniform (the LeetGPU case) | 0.0563 | 0.3071 | 0.6738 | 0.5427 | 0.0419 |
| 256 bins, all values equal | 0.0446 | 0.6282 | 0.6736 | 6.5296 | 0.0410 |
| 1024 bins, uniform | 0.0609 | 0.3805 | 1.3803 | 0.4949 | 0.0410 |
| 16 bins, uniform | 0.0448 | 0.2269 | 0.6734 | 1.1884 | 0.0410 |

What the table shows:

- Version A is 2 to 6 times faster than B on uniform data, but it doubles its time when every element goes to the same bin
  (0.31 to 0.63 ms), because all atomics of a program then hit the same address in L2.
- Version B takes the same time for every data pattern at a given number of bins (about 0.67 ms for 16 or 256 bins), because it
  has no atomics in the loop. It slows down at 1024 bins (1.38 ms) because the one-hot matrices get bigger.
- Neither plain-Triton version reaches `tl.histogram` or the CUDA shared-memory kernel (Section 18), because plain Triton
  cannot allocate or atomically update shared memory (Section 8 and 9).

---

## 17. The experiment scripts were lost with /tmp and were recovered (Q12)

### 17.1 What happened

The request was: "you also made some test code in /tmp, for example /tmp/ones_demo.py; please bring all of the related code
about histogramming to the histgramming folder". The scripts were gone. `/tmp` only held a few sockets from 03:40 to 03:42
on 2026-11-23, which means the machine had restarted and `/tmp` was cleared. A search of the whole disk found no
`ones_demo*`, `gen_md*` or `md_part*` file.

Two things made a recovery possible:

1. Section 4.2, 6.6 and 15 of this document print the complete source of nearly every experiment script, so the code could be
   extracted from the Markdown file by line range.
2. `ones_demo.py` had never been printed in the document (it was written afterwards, to answer Q14). It was rebuilt from the
   description and the output of the earlier run, and then run again; the new output matches (Section 19).

### 17.2 How the code was extracted

The code blocks of the document were cut out by the line number of their opening fence. Every block was checked to start
with a fence before it was written:

```python
lines = open("histogramming_v0.md", encoding="utf-8").read().split("\n")
blocks = {  # fence-open line (1-based) -> file name
    308: "atomics_race_demo.py",      777: "barrier_removal.py",        1504: "histo_cuda.cu",
    1753: "atomics_where.cu",         1778: "atomics_where.py",         1826: "scope_cta.py",
    1864: "proto_onehot_and_replicated.py",  1951: "proto_dot.py",      2016: "bench_three_versions.py",
}
for start, name in blocks.items():
    assert lines[start - 1].startswith("```")
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("```"))
    open(f"experiments/{name}", "w", encoding="utf-8").write("\n".join(lines[start:end]) + "\n")
```

Two scripts needed a change, because they read files from `/tmp/hv` (which no longer exists):

| Script | Was | Now |
|---|---|---|
| `barrier_removal.py` | read `histogramming_v0_3.py` by absolute path, wrote its variants to /tmp | reads `../histogramming_v0_atomic_private_row.py` (the same code) relative to the script, writes the two variants to a temporary folder |
| `bench_three_versions.py` | read `v_tlhist.py`, `v_global.py`, `v_dot.py` from /tmp/hv | reads `histogramming_v0_2.py` (`7db99c6`), `histogramming_v0_atomic_private_row.py` (`f6d5793`), `histogramming_v0_dot_no_atomics.py` (`78e855d`) from the parent folder |

Triton needs the kernel source on disk (it reads it with `inspect`), which is why the modified copies are written to a
temporary folder that stays alive during the run.

### 17.3 The scripts, what each one proves, and what they print now

All scripts are in `/home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/histgramming/experiments/`, together with a
`README.md`. They were all run again on 2026-11-23, and every result matches the document.

| Script | Section | What it shows |
|---|---|---|
| `atomics_race_demo.py` | 4.2 | a plain load/store loses counts, `tl.atomic_add` does not |
| `ones_demo.py` | 19 | the tile loop plus the many programs visit every element exactly once |
| `ones_and_num_bins_demo.py` | 19 | the vector of ones is the amount each lane adds; a scalar 1 also works; `num_bins` is an input, not `max + 1` |
| `barrier_removal.py` | 6.6 | removing `tl.debug_barrier()` before the merge loses about 25,000 of 10,000,000 counts |
| `histo_cuda.cu` | 11 | CUDA: naive, private row in global memory, private histogram in shared memory |
| `atomics_where.cu`, `atomics_where.py` | 15.1, 15.2 | which SASS instruction each atomic becomes |
| `scope_cta.py` | 15.3 | `scope="cta"` on a global atomic is still an L2 atomic |
| `proto_onehot_and_replicated.py` | 15.4 | prototypes of design A and B (see Section 22.2: a missing barrier was found and fixed) |
| `proto_dot.py` | 15.5 | prototype of design C, the hi/lo one-hot `tl.dot` |
| `bench_three_versions.py` | 15.6 | the three Triton versions side by side |

Output of `atomics_race_demo.py` (1,000,000 elements, all equal to 0, 64 programs of 1024 lanes; then one program with 8 lanes that all hit bin 1):

```text
plain load/store (broken)   : histogram[0] =       16   (correct answer: 1000000)
tl.atomic_add               : histogram[0] =  1000000   (correct answer: 1000000)
one program, 8 lanes, all value 1 -> [0, 8, 0, 0]
```

The plain read-modify-write kept only 16 of 1,000,000 increments. Atomic add kept all of them. The last line shows that even
inside ONE vector call, 8 lanes that name the same bin all count (the result is 8, not 1).

Output of `barrier_removal.py` (10,000,000 random values, 256 bins, three runs of each variant):

```text
WITH barrier    trial 0: sum(histogram)=10,000,000 (N=10,000,000) -> 0 counts lost, 0/256 bins wrong
WITH barrier    trial 1: sum(histogram)=10,000,000 (N=10,000,000) -> 0 counts lost, 0/256 bins wrong
WITH barrier    trial 2: sum(histogram)=10,000,000 (N=10,000,000) -> 0 counts lost, 0/256 bins wrong
WITHOUT barrier trial 0: sum(histogram)=9,974,893 (N=10,000,000) -> 25,107 counts lost, 256/256 bins wrong
WITHOUT barrier trial 1: sum(histogram)=9,974,844 (N=10,000,000) -> 25,156 counts lost, 256/256 bins wrong
WITHOUT barrier trial 2: sum(histogram)=9,974,386 (N=10,000,000) -> 25,614 counts lost, 256/256 bins wrong
```

Without the barrier, about 25,000 counts (0.25 %) are lost and every one of the 256 bins is wrong, so the error is not
visible on a quick look at one bin.

Output of `scope_cta.py` (20,000,000 atomics on one address, scope `gpu` against scope `cta`):

```text
scope=gpu: histogram[0] = 20,000,000 (correct: 20,000,000)  correct=True   time 27.27 ms
scope=cta: histogram[0] = 20,000,000 (correct: 20,000,000)  correct=True   time 22.90 ms
```

Both scopes are correct, and they are about equally fast (the times vary from run to run, 15 to 27 ms in the two runs
made). The narrower scope does not move the atomic into L1: it stays an L2 atomic (REDG ... STRONG.SM, Section 7.4).

### 17.4 The side-by-side benchmark of the three Triton versions (full log)

```text

LeetGPU: N=50M, 256 bins, uniform
  tl.histogram (7db99c6)           correct  median 0.0563 ms
  global private row (f6d5793)     correct  median 0.3071 ms
  hi/lo dot (78e855d)              correct  median 0.6738 ms
  torch.bincount                            median 0.5427 ms
  torch.max (read-only)                     median 0.0419 ms

N=50M, 256 bins, ONE bin
  tl.histogram (7db99c6)           correct  median 0.0446 ms
  global private row (f6d5793)     correct  median 0.6282 ms
  hi/lo dot (78e855d)              correct  median 0.6736 ms
  torch.bincount                            median 6.5296 ms
  torch.max (read-only)                     median 0.0410 ms

N=50M, 1024 bins, uniform
  tl.histogram (7db99c6)           correct  median 0.0609 ms
  global private row (f6d5793)     correct  median 0.3805 ms
  hi/lo dot (78e855d)              correct  median 1.3803 ms
  torch.bincount                            median 0.4949 ms
  torch.max (read-only)                     median 0.0410 ms

N=50M, 16 bins, uniform
  tl.histogram (7db99c6)           correct  median 0.0448 ms
  global private row (f6d5793)     correct  median 0.2269 ms
  hi/lo dot (78e855d)              correct  median 0.6734 ms
  torch.bincount                            median 1.1884 ms
  torch.max (read-only)                     median 0.0410 ms
```

### 17.5 The prototype of designs A and B (after the fix of Section 22.2): the `global-private` rows

These are the rows of `proto_onehot_and_replicated.py` that use a private row in global memory, with 1, 8 or 32 copies of
the row per program (the copies are meant to spread colliding atomics over several addresses). Every row is now `ok`.

```text
==== bins=256 uniform
  global-private BLOCK=1024 copies=1:    0.907 ms ok
  global-private BLOCK=1024 copies=8:    1.808 ms ok
  global-private BLOCK=1024 copies=32:    1.864 ms ok
  global-private BLOCK=4096 copies=1:    1.486 ms ok
  global-private BLOCK=4096 copies=8:    1.699 ms ok
  global-private BLOCK=4096 copies=32:    1.424 ms ok
==== bins=256 one bin
  global-private BLOCK=1024 copies=1:    1.634 ms ok
  global-private BLOCK=1024 copies=8:    1.147 ms ok
  global-private BLOCK=1024 copies=32:    1.112 ms ok
  global-private BLOCK=4096 copies=1:    2.866 ms ok
  global-private BLOCK=4096 copies=8:    2.203 ms ok
  global-private BLOCK=4096 copies=32:    1.538 ms ok
==== bins=16 uniform
  global-private BLOCK=1024 copies=1:    1.861 ms ok
  global-private BLOCK=1024 copies=8:    0.847 ms ok
  global-private BLOCK=1024 copies=32:    1.047 ms ok
  global-private BLOCK=4096 copies=1:    1.865 ms ok
  global-private BLOCK=4096 copies=8:    1.304 ms ok
  global-private BLOCK=4096 copies=32:    1.157 ms ok
```

Timings of this prototype vary a lot from run to run (for example, `copies=1` on uniform data took 1.8 ms in one run and
0.9 ms in the next), so only the broad trend is reliable: copies help only when all values are equal (1.63 ms with one
copy, about 1.1 ms with 8 or 32 copies), and they do not help, or even hurt, on uniform data. This is the conclusion
Section 9.3 already stated.


---

## 18. The CUDA file `histogramming_v0.cu` (Q13)

File: `/home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/histogramming/histogramming_v0.cu` (one flat file, 486 lines,
commit `a52eb09`; log of a full run: `run_log_all_v0.txt` in the same folder).

### 18.1 The request and how each point was met

The request had 13 points (the same list as Q1 and Q5, applied to CUDA). In short:

| Point of the request | How it was met |
|---|---|
| CUDA code in `.../cuda/leetgpu/histogramming/histogramming_v0.cu` (the text said "triton" but the path and point 7 said CUDA) | CUDA, one file |
| follow the LeetGPU problem exactly | same statement as Section 1; the `solve()` signature is given as a paste-able block in the file header |
| detailed comments | a header with the algorithm, a worked example and the reasons for the barriers and for each loop step |
| debug code and debug test cases | mode `debug`: three tiny cases, the kernel narrates one block at a time |
| correctness tests and performance tests | modes `test` (471 cases) and `perf` (5 cases) |
| print perf counter values | software counters measured inside the kernel, plus time, bandwidth, registers and occupancy |
| logic of the Box lecture, written in CUDA | privatization, lecture slides 39 to 41 |
| plain code, few call stacks, no `sum()`, no `solve()` helper chain, no buffer classes, one file | no templates beyond one `bool INSTR`, no headers, `main` calls the helpers directly |
| avoid "the atomics still go to L2"; do it the way `tl.histogram` does | the private histogram lives in SHARED memory |
| format like `prefixSum_kogge_stone_v0_debug.cu` | header, modes `debug / test / perf / all`, counters, resources |

### 18.2 The algorithm

Launch: `blocks` blocks of `threads` threads, and `num_bins` ints of dynamic shared memory per block (4 bytes times the number
of bins, at most 4096 bytes).

```text
Phase 1  ZERO    histo_private[b] = 0                      b = tid, tid + threads, ...      then __syncthreads()
Phase 2  COUNT   atomicAdd(&histo_private[input[i]], 1)    i = tid + block*threads, step = blocks*threads    then __syncthreads()
Phase 3  MERGE   if (count != 0) atomicAdd(&histogram[b], count)    b = tid, tid + threads, ...
```

Formulas (all integers):

```text
stride                 = blocks * threads                      threads in the whole grid
element of (block b, thread t, loop turn k)  i = t + b * threads + k * stride      (valid when i < N)
loop turns of one thread                    <= ceil(N / stride)
global atomics of the merge                 <= blocks * num_bins          (instead of N for the naive kernel)
shared-memory atomics                       = N                           (one per element)
```

#### Where the memory levels are, and where each atomic executes

```text
GPU
 |-- L2 cache (one, shared by all SMs)        a GLOBAL atomic executes here (REDG / ATOMG, STRONG.GPU)
 |      '-- HBM: input[N], histogram[num_bins]
 '-- SM  (152 of them on a GB200)
        |-- shared memory (one slice per block)   histo_private[num_bins]: a SHARED atomic executes here (ATOMS),
        |                                          it never leaves the SM and only the threads of ONE block can collide on it
        '-- registers
```

A global atomic must be executed by L2, because L2 is the one place all SMs agree on. A shared-memory atomic is executed by
the SM itself. The kernel therefore does N cheap atomics in shared memory, and only `blocks * num_bins` atomics in L2.

#### Worked example (N = 11, 3 bins, 2 blocks of 2 threads, stride = 4)

```text
index :  0  1  2  3 | 4  5  6  7 | 8  9 10  .         input = [0 1 2 1 0 2 2 1 0 0 1]
value :  0  1  2  1 | 0  2  2  1 | 0  0  1  .
owner : b0 b0 b1 b1 | b0 b0 b1 b1| b0 b0 b1 b1        (index 11 does not exist: a ghost lane)

block 0 counts i = 0,1 | 4,5 | 8,9     private = [4 1 1]
block 1 counts i = 2,3 | 6,7 | 10,.    private = [0 3 2]
merge:  histogram = [0 0 0] + [4 1 1] + [0 3 2] = [4 4 3]       (block 1 skips bin 0: its count is 0)
```

#### Flow chart of one block

```text
 start (block b, thread t)
        |
        v
 ZERO    for (x = t; x < num_bins; x += blockDim.x)   histo_private[x] = 0
        |
 __syncthreads()      <- nobody adds before every bin is zero
        |
        v
 COUNT   for (i = t + b*blockDim.x; i < n; i += blockDim.x*gridDim.x)
                 atomicAdd(&histo_private[input[i]], 1)         (shared memory)
        |
 __syncthreads()      <- the merge reads bins that OTHER threads incremented
        |
        v
 MERGE   for (x = t; x < num_bins; x += blockDim.x)
                 count == 0 ? skip : atomicAdd(&histogram[x], count)       (global memory, L2)
        |
        v
      done
```

Why two barriers: the Triton experiment of Section 6.6 and `barrier_removal.py` (Section 17.3) show what happens without the
second one: about 25,000 of 10,000,000 counts are lost, and every bin is wrong.

Why `if (count != 0)`: a zero adds nothing, and skipping it saves a global atomic. It matters when the data is concentrated
in few bins (all values equal: 304 global atomics instead of 77,824) or when N is small.

### 18.3 The kernel (verbatim from the file)

The kernel exists in two builds from the same source: `histogram_kernel<false>` is the plain one that is timed, and
`histogram_kernel<true>` (`INSTR`) also fills the software counters and narrates one block. The `if constexpr (INSTR)`
parts disappear from the plain build at compile time.

```cuda
enum Counter {
    kElements,        // elements counted        (= input loads = shared atomics)
    kZeroStores,      // shared-memory zero stores
    kGlobalAtomics,   // global atomics of the merge (bins with a non-zero count)
    kMergeSkipped,    // bins skipped in the merge because their count was 0
    kMergeSum,        // sum of everything the merge added (must equal N)
    kMaxTurns,        // most loop turns of any thread
    kIdleThreads,     // threads that never found an element
    kNumCounters
};
static const char* kCounterNames[kNumCounters] = {
    "elements counted", "shared zero stores", "global atomics (merge)", "merge skipped (zero)",
    "merge total", "max loop turns", "idle threads"};
```

```cuda
// Debug narration, printed by thread 0 of ONE block (`narrate_block`). Only the instrumented build
// contains it. A block only narrates its first 32 bins so the lines stay readable.
__device__ void narrate_turns(const int* input, int n, int threads) {
    const int stride = threads * gridDim.x;
    printf("  [block %d] COUNT: element index and value that each of the %d threads reads, per loop turn\n",
           blockIdx.x, threads);
    for (int turn = 0; turn * stride + blockIdx.x * threads < n; ++turn) {
        printf("    turn %d  i     = [", turn);
        for (int t = 0; t < threads; ++t) {
            int i = t + blockIdx.x * threads + turn * stride;
            if (i < n) printf(" %d", i); else printf(" .");
        }
        printf(" ]\n            value = [");
        for (int t = 0; t < threads; ++t) {
            int i = t + blockIdx.x * threads + turn * stride;
            if (i < n) printf(" %d", input[i]); else printf(" .");     // '.' = ghost lane, reads nothing
        }
        printf(" ]\n");
    }
}

__device__ void narrate_private(const char* what, const int* histo_private, int num_bins) {
    printf("  [block %d] %s histo_private = [", blockIdx.x, what);
    for (int b = 0; b < num_bins && b < 32; ++b) printf(" %d", histo_private[b]);
    printf(" ]%s\n", num_bins > 32 ? " ..." : "");
}

template <bool INSTR>
__global__ void histogram_kernel(const int* __restrict__ input, int* __restrict__ histogram,
                                 int n, int num_bins, unsigned long long* counters, int narrate_block) {
    extern __shared__ int histo_private[];                        // num_bins ints, one copy per block
    const int tid    = threadIdx.x;
    const int stride = blockDim.x * gridDim.x;                    // threads in the whole grid
    const bool narrate = INSTR && blockIdx.x == narrate_block;

    // ---- 1. ZERO the private histogram ---------------------------------------------------------
    unsigned long long zeroed = 0;                                // zero stores this thread did
    for (int b = tid; b < num_bins; b += blockDim.x) { histo_private[b] = 0; ++zeroed; }
    __syncthreads();                                              // zeroed before anybody counts
    if constexpr (INSTR) {
        if (narrate && tid == 0) {
            printf("  [block %d] ZERO: %d shared bins set to 0 by %d threads\n", blockIdx.x, num_bins, blockDim.x);
            narrate_turns(input, n, blockDim.x);
        }
    }

    // ---- 2. COUNT: grid-stride loop, one shared-memory atomic per element -------------------------
    unsigned long long mine = 0;                                  // elements this thread counted
    for (int i = tid + blockIdx.x * blockDim.x; i < n; i += stride) {
        atomicAdd(&histo_private[input[i]], 1);                   // ATOMS: runs in the SM, not in L2
        ++mine;
    }
    __syncthreads();                                              // all counting done before the merge reads
    if constexpr (INSTR) {
        if (narrate && tid == 0) narrate_private("after COUNT:", histo_private, num_bins);
    }

    // ---- 3. MERGE: the only global atomics of the kernel -----------------------------------------
    unsigned long long merged = 0, merge_sum = 0, skipped = 0;
    for (int b = tid; b < num_bins; b += blockDim.x) {
        const int count = histo_private[b];
        if (count != 0) {
            atomicAdd(&histogram[b], count);                      // REDG: executes in L2, blocks*bins of them
            ++merged; merge_sum += count;
        } else {
            ++skipped;
        }
        if constexpr (INSTR) {
if (narrate && b < 32) {
                if (count) printf("  [block %d] MERGE: bin %d  histogram[%d] += %d\n", blockIdx.x, b, b, count);
                else       printf("  [block %d] MERGE: bin %d  count is 0, no global atomic\n", blockIdx.x, b);
            }
        }
    }

    // ---- counters: one flush per thread (instrumented build only) ---------------------------------
    if constexpr (INSTR) {
        atomicAdd(&counters[kElements], mine);
        atomicAdd(&counters[kZeroStores], zeroed);
        atomicAdd(&counters[kGlobalAtomics], merged);
        atomicAdd(&counters[kMergeSkipped], skipped);
        atomicAdd(&counters[kMergeSum], merge_sum);
        atomicMax(&counters[kMaxTurns], mine);
        atomicAdd(&counters[kIdleThreads], (unsigned long long)(mine == 0));
    }
}
```

### 18.4 The host side that matters: launch, counter check, one test case

```cuda
// Zero the output (the kernel only ever ADDS to it), then run one of the two builds.
static void launch(const int* d_in, int* d_hist, int n, int bins, int blocks, int threads,
                   bool instr, unsigned long long* d_counters, int narrate_block) {
    CUDA_CHECK(cudaMemsetAsync(d_hist, 0, bins * sizeof(int)));
    const size_t smem = bins * sizeof(int);
    if (instr) histogram_kernel<true><<<blocks, threads, smem>>>(d_in, d_hist, n, bins, d_counters, narrate_block);
    else       histogram_kernel<false><<<blocks, threads, smem>>>(d_in, d_hist, n, bins, nullptr, -1);
    CUDA_CHECK(cudaGetLastError());
}
```

```cuda
// Check every counter against the value the algorithm implies; optionally print the table.
static bool verify_counters(const unsigned long long* c, long long n, int bins, int blocks, int threads, bool print) {
    const long long stride = (long long)blocks * threads, cells = (long long)blocks * bins;
    const long long turns  = n > 0 ? (n + stride - 1) / stride : 0;
    const long long idle   = std::max(0LL, stride - n);
    const bool ok[kNumCounters] = {
        (long long)c[kElements] == n,
        (long long)c[kZeroStores] == cells,
        (long long)c[kGlobalAtomics] <= std::min(cells, n),
        (long long)(c[kGlobalAtomics] + c[kMergeSkipped]) == cells,
        (long long)c[kMergeSum] == n,
        (long long)c[kMaxTurns] == turns,
        (long long)c[kIdleThreads] == idle};
    const char* expected[kNumCounters] = {"N", "blocks*bins", "<= min(blocks*bins, N)", "blocks*bins - global atomics",
                                          "N", "ceil(N / stride)", "max(0, stride - N)"};
    const long long want[kNumCounters] = {n, cells, -1, cells - (long long)c[kGlobalAtomics], n, turns, idle};
    bool all = true;
    for (int k = 0; k < kNumCounters; ++k) {
        all = all && ok[k];
        if (print) {
            printf("    %-24s %14llu   expected %-30s", kCounterNames[k], c[k], expected[k]);
            if (want[k] >= 0) printf(" = %lld", want[k]);
            printf("  %s\n", ok[k] ? "ok" : "MISMATCH");
        }
    }
    if (print && c[kGlobalAtomics] > 0)
        printf("    -> %lld global atomics instead of the naive %lld  (%.0fx fewer)\n",
               (long long)c[kGlobalAtomics], n, (double)n / c[kGlobalAtomics]);
    return all;
}
```

```cuda
struct Result {
    bool correct = false, counters_ok = false;
    float median_ms = 0, min_ms = 0;
    unsigned long long counters[kNumCounters] = {};
};
```

```cuda
// Runs one input through BOTH builds (instrumented, then plain), compares each with the CPU
// histogram, checks the counters, and optionally times the plain build (memset + kernel).
// The output buffer is pre-filled with garbage so a missing zeroing would show up as a failure.
static Result run_case(const std::vector<int>& h_in, int bins, int blocks, int threads,
                       int narrate_block, bool timed) {
    const int n = (int)h_in.size();
    std::vector<int> want(bins, 0), got(bins);
    for (int x : h_in) want[x]++;

    int *d_in, *d_hist; unsigned long long* d_ctr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_hist, bins * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ctr, kNumCounters * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(int), cudaMemcpyHostToDevice));

    Result r;
    // instrumented build: result + counters (+ narration)
    CUDA_CHECK(cudaMemset(d_hist, 0x7f, bins * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_ctr, 0, kNumCounters * sizeof(unsigned long long)));
    launch(d_in, d_hist, n, bins, blocks, threads, true, d_ctr, narrate_block);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), d_hist, bins * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.counters, d_ctr, sizeof(r.counters), cudaMemcpyDeviceToHost));
    r.correct = (got == want);
    r.counters_ok = verify_counters(r.counters, n, bins, blocks, threads, false);

    // plain build: the one that is timed and the one LeetGPU would run
    CUDA_CHECK(cudaMemset(d_hist, 0x7f, bins * sizeof(int)));
    launch(d_in, d_hist, n, bins, blocks, threads, false, nullptr, -1);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), d_hist, bins * sizeof(int), cudaMemcpyDeviceToHost));
    r.correct = r.correct && (got == want);

    if (timed) {
        for (int w = 0; w < 10; ++w) launch(d_in, d_hist, n, bins, blocks, threads, false, nullptr, -1);
        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        std::vector<float> ms;
        for (int rep = 0; rep < 30; ++rep) {
            CUDA_CHECK(cudaEventRecord(e0));
            launch(d_in, d_hist, n, bins, blocks, threads, false, nullptr, -1);
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            float t; CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1)); ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        r.median_ms = ms[ms.size() / 2]; r.min_ms = ms[0];
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaMemcpy(got.data(), d_hist, bins * sizeof(int), cudaMemcpyDeviceToHost));
        r.correct = r.correct && (got == want);                   // still right after 40 repeated runs
    }
    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_ctr));
    return r;
}
```

The rest of the file (`make_input` with five data patterns, `run_debug`, `run_test`, `run_perf`, `main`) is plain harness
code and is not repeated here.

### 18.5 The perf counters

All counters are counted inside the kernel, one flush per thread, and then compared with the value the algorithm implies.

| Counter | Meaning | Expected value |
|---|---|---|
| elements counted | input elements read, and shared atomics done | N |
| shared zero stores | shared-memory stores of the ZERO phase | blocks * num_bins |
| global atomics (merge) | bins merged with a global atomic | at most min(blocks * num_bins, N) |
| merge skipped (zero) | bins whose count was 0 | blocks * num_bins - global atomics |
| merge total | sum of everything added to the global histogram | N (nothing is lost or counted twice) |
| max loop turns | most turns of any thread | ceil(N / stride) |
| idle threads | threads that never found an element | max(0, stride - N) |

The LeetGPU case (N = 50,000,000, 256 bins, 304 blocks of 1024 threads, so stride = 311,296):

```text
elements counted               50000000   = N
shared zero stores                77824   = 304 * 256
global atomics (merge)            77824   <= 77824
merge skipped (zero)                  0
merge total                    50000000   = N
max loop turns                      161   = ceil(50,000,000 / 311,296)
idle threads                          0
-> 77824 global atomics instead of the naive 50000000  (642x fewer)
```

Where the hardware allows, the same file could be profiled with `ncu --set full ./histogramming_v0 perf`. On this machine
Nsight Compute hangs (`RmProfilingAdminOnly=1`), so no SM hardware counters are available; the counters above are software
counters.

### 18.6 Debug mode: what the kernel prints

Three cases: the two LeetGPU examples, and the 11-element example of Section 18.2. For each case the program runs the kernel
once per block, and in that run only that block narrates (so the lines of different blocks do not mix). Output for the third
case:

```text
==== worked example from the header: N=11, 3 bins (2 blocks x 2 threads, 3 loop turns) -> [4,4,3]
  input = [ 0 1 2 1 0 2 2 1 0 0 1 ]   N=11 bins=3 grid=2 blocks x 2 threads (stride 4)
 -- narrated block 0 --
  [block 0] ZERO: 3 shared bins set to 0 by 2 threads
  [block 0] COUNT: element index and value that each of the 2 threads reads, per loop turn
    turn 0  i     = [ 0 1 ]
            value = [ 0 1 ]
    turn 1  i     = [ 4 5 ]
            value = [ 0 2 ]
    turn 2  i     = [ 8 9 ]
            value = [ 0 0 ]
  [block 0] after COUNT: histo_private = [ 4 1 1 ]
  [block 0] MERGE: bin 0  histogram[0] += 4
  [block 0] MERGE: bin 1  histogram[1] += 1
  [block 0] MERGE: bin 2  histogram[2] += 1
 -- narrated block 1 --
  [block 1] ZERO: 3 shared bins set to 0 by 2 threads
  [block 1] COUNT: element index and value that each of the 2 threads reads, per loop turn
    turn 0  i     = [ 2 3 ]
            value = [ 2 1 ]
    turn 1  i     = [ 6 7 ]
            value = [ 2 1 ]
    turn 2  i     = [ 10 . ]
            value = [ 1 . ]
  [block 1] after COUNT: histo_private = [ 0 3 2 ]
  [block 1] MERGE: bin 1  histogram[1] += 3
  [block 1] MERGE: bin 0  count is 0, no global atomic
  [block 1] MERGE: bin 2  histogram[2] += 2
  expected histogram = [ 4 4 3 ]
  counters:
    elements counted                     11   expected N                              = 11  ok
    shared zero stores                    6   expected blocks*bins                    = 6  ok
    global atomics (merge)                5   expected <= min(blocks*bins, N)          ok
    merge skipped (zero)                  1   expected blocks*bins - global atomics   = 1  ok
    merge total                          11   expected N                              = 11  ok
    max loop turns                        3   expected ceil(N / stride)               = 3  ok
    idle threads                          0   expected max(0, stride - N)             = 0  ok
    -> 5 global atomics instead of the naive 11  (2x fewer)
  result: histogram CORRECT, counters ok
```

How to read it: in `turn 2` of block 1 the second lane shows `.`, the ghost lane (index 11 does not exist). The private
histograms `[4 1 1]` and `[0 3 2]` add up to `[4 4 3]`, and block 1 skips bin 0 because its count is 0.

### 18.7 The test suite (mode `test`): 471 cases, all pass

Every case runs through BOTH builds (instrumented and plain). Each result is compared with a histogram computed on the CPU,
and the counters of the instrumented build are checked. The output buffer is filled with garbage (0x7f bytes) before every
run, so a missing zeroing would show up as a failure.

| Stage | What | Cases |
|---|---|---|
| 1 | the two LeetGPU examples with their exact expected output | 2 |
| 2 | N in {1, 2, 5, 255, 256, 257, stride-1, stride, stride+1, 1,000,003} times bins in {1, 2, 3, 16, 255, 256, 257, 1023, 1024} times 5 data patterns (uniform, all bin 0, all last bin, ramp i % bins, 90 % bin 0) | 450 |
| 3 | launch shapes (blocks x threads): 1x32, 1x1024, 3x64, 5x96, 7x1000, 64x128 with N = 100,003 and bins in {3, 256, 1024} (one block with many turns, odd sizes, thread counts that are not a power of 2) | 18 |
| 4 | the largest N of the statement: 100,000,000 elements, 1024 bins | 1 |
| | total | 471 |

The sizes around `stride` (311,296 on this GPU) test the border where a thread gets exactly one element, one less, or one more.

#### Mutation tests: do the tests really fail when the kernel is wrong?

Three broken copies of the file were built and run through the same test:

| Mutant | Cases that still pass | What it shows |
|---|---|---|
| the barrier before the MERGE removed | 170 of 471 | merge reads half-finished counts |
| the global `cudaMemset` of the output removed | 0 of 471 | the kernel only adds, so it needs a zeroed output (the garbage fill catches it at once) |
| the zeroing of `histo_private` removed | 431 of 471 | shared memory is not guaranteed to be zero; it is zero often by luck, which is why only 40 cases fail |

### 18.8 Performance results (mode `perf`)

GPU: NVIDIA GB200, 152 SMs. Theoretical memory peak, computed from the device attributes: 2 (DDR) x 3,996 MHz x 7,936 bit / 8
= 7,928 GB/s. The time is the median of 30 runs after 10 warm-up runs and includes the `cudaMemsetAsync` of the output.
"Effective bandwidth" is 4 bytes x N divided by the median time, so it only counts the input that is read.

| Case | Median ms | Min ms | Bandwidth GB/s | % of peak | Global atomics | Naive would do | Fewer |
|---|---|---|---|---|---|---|---|
| LeetGPU: N = 50M, 256 bins, uniform | 0.0405 | 0.0391 | 4933 | 62.2 | 77,824 | 50,000,000 | 642x |
| N = 50M, 256 bins, all values equal | 0.0421 | 0.0392 | 4749 | 59.9 | 304 | 50,000,000 | 164,474x |
| N = 50M, 1024 bins, uniform | 0.0411 | 0.0391 | 4871 | 61.4 | 311,296 | 50,000,000 | 161x |
| N = 50M, 16 bins, uniform | 0.0395 | 0.0386 | 5065 | 63.9 | 4,864 | 50,000,000 | 10,280x |
| N = 1M, 256 bins, uniform | 0.0104 | 0.0100 | 383 | 4.8 | 77,824 | 1,000,000 | 13x |

Every case is correct and every counter matches. The kernel uses 21 registers per thread, 0 bytes of static shared memory plus
`num_bins * 4` bytes of dynamic shared memory, and 2 blocks per SM fit (100 % of the thread slots).

Observations:

- The time does not depend on the data (0.0395 to 0.0421 ms for 16 bins, 256 bins, 1024 bins, and all-equal values). In the
  all-equal case every element of a block lands in one shared counter, and the shared atomic handles that without trouble;
  the naive CUDA kernel took 40 ms for the same input in the run of Section 17.3.
- The last row (N = 1M) is probably limited by fixed costs (the memset, the launch, and 304 blocks that each zero and merge 256
  bins) and not by memory: it reads only 4 MB, so it reaches 4.8 % of peak bandwidth. This was not confirmed with hardware
  counters. It also shows the cost of the merge: 77,824 global atomics for 1,000,000 elements is only 13 times fewer than the naive kernel.

### 18.9 The launch shape was tuned: 1024 threads x 2 blocks per SM

The first version used 256 threads and 4 blocks per SM (0.059 ms). A sweep of threads per block and blocks per SM on the LeetGPU
case (median ms, uniform / all values equal):

| threads per block | 2 blocks/SM | 4 blocks/SM | 8 blocks/SM | 16 blocks/SM |
|---|---|---|---|---|
| 128 | 0.1918 / 0.1913 | 0.1012 / 0.1015 | 0.0642 / 0.0608 | 0.0563 / 0.0383 |
| 256 | 0.1033 / 0.1015 | 0.0587 / 0.0585 | 0.0502 / 0.0405 | 0.0535 / 0.0409 |
| 512 | 0.0611 / 0.0594 | 0.0426 / 0.0432 | 0.0458 / 0.0428 | 0.0471 / 0.0439 |
| 1024 | **0.0387** / 0.0407 | 0.0406 / 0.0419 | 0.0447 / 0.0426 | 0.0501 / 0.0439 |

The best settings put 2048 threads on each SM (which is the number of thread slots of an SM) in one wave, and fewer blocks
with more threads beat many small blocks. The best result, 0.0387 ms, equals the time of a read-only pass over the same array
(`torch.max`: 0.040 ms), so the kernel is at the read floor of this machine. The likely reason is that fewer, larger blocks
mean fewer private histograms to zero and to merge, and one wave means no tail; this explanation was not checked with
hardware counters, because `ncu` is not usable here. The sweep is specific to a GB200; another GPU can prefer another shape.

The constants in the file are:

```text
constexpr int kThreads     = 1024;   // threads per block in the perf launch
constexpr int kBlocksPerSM = 2;      // blocks per SM: 2 x 1024 = 2048 threads = every thread slot of an SM, one wave
```

### 18.10 All implementations side by side (N = 50,000,000, 256 bins, uniform, GB200)

| Implementation | Median ms | Source of the number |
|---|---|---|
| CUDA, naive (one global atomic per element) | 13.33 | `experiments/histo_cuda.cu`, Section 17.3 |
| CUDA, private row in global memory | 0.313 | same |
| CUDA, private histogram in shared memory, 256 threads x 4 blocks/SM | 0.0604 | same |
| **CUDA, private histogram in shared memory, 1024 threads x 2 blocks/SM (`histogramming_v0.cu`)** | **0.0405** | Section 18.8 |
| Triton `tl.histogram` | 0.0563 | Section 16.3 |
| Triton, private row in global memory (`f6d5793`) | 0.3071 | Section 16.3 |
| Triton, hi/lo `tl.dot`, no atomics (`78e855d`) | 0.6738 | Section 16.3 |
| `torch.bincount` | 0.5427 | Section 16.3 |
| `torch.max` (read-only floor) | 0.0419 | Section 16.3 |

The hand-written CUDA kernel is about 330 times faster than the naive CUDA kernel (13.33 / 0.0405), and it is as fast as a
read-only pass.

### 18.11 The paste-able LeetGPU submission

The file has no `solve()` function of its own (the tests need to choose the launch shape), so the file header contains this
ready-to-paste block. The kernel `histogram_kernel` is the one of Section 18.3. Section 21 shows a smaller file that does
contain `solve()` and a version of the kernel without the debug parts, tested at full size.

```cuda
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaMemset(histogram, 0, num_bins * sizeof(int));
    histogram_kernel<false><<<sms * 2, 1024, num_bins * sizeof(int)>>>(input, histogram, N, num_bins, nullptr, -1);
}
```


---

## 19. The vector of ones, whether it covers all elements, and where `num_bins` comes from (Q14)

The question was: "in `histo_naive_kernel` of `histogramming_v0_3.py`, why is it `tl.full((BLOCK,), 1, tl.int32)`? Can it cover
all elements in the array? And how do we know the exact value of `num_bins`?" Sections 4.4 and 5.3 explain the same line
in the order of the first version of this document; this section answers the three questions directly and adds two
experiments.

### 19.1 The kernel (verbatim from `histogramming_v0_3.py`, lines 148 to 157)

```python
@triton.jit
def histo_naive_kernel(input_ptr, histo_ptr, N, BLOCK: tl.constexpr):
    """Perf baseline, lecture slides 30-31: the same walk and the same counting line, but there is no private row:
    every atomic lands on the ONE global histogram."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, N, stride):
        i = start + tl.arange(0, BLOCK)
        value = tl.load(input_ptr + i, mask=i < N, other=0)
        tl.atomic_add(histo_ptr + value, tl.full((BLOCK,), 1, tl.int32), mask=i < N)
```

### 19.2 What `tl.full((BLOCK,), 1, tl.int32)` is

It is a vector of BLOCK ones. With BLOCK = 4 it is `[1, 1, 1, 1]`, in 32-bit integers (the histogram is int32, so the
amount must be int32 too).

`tl.atomic_add(pointers, amounts, mask)` takes three vectors of the same length (BLOCK). Lane k does this:

```python
if mask[k]:
    histo[ value[k] ] += amounts[k]            # for k = 0 .. BLOCK-1, all lanes at once
```

The ones vector holds the `amounts`: adding 1 to a bin means "one more element with this value was seen".

### 19.3 Three different sizes (this is what causes the confusion)

| Name | Size | Meaning |
|---|---|---|
| `N` | the whole array, up to 100,000,000 | everything that must be counted |
| `BLOCK` | one tile, for example 4 or 1024 | how many elements ONE program handles in ONE loop turn |
| the ones vector | exactly BLOCK | one "+1" for each lane of one tile |

So the answer to "can it cover all elements?" is **no, and it does not have to**: it covers one tile. The loop over tiles
and the many programs together cover the whole array.

### 19.4 Worked example: N = 11, BLOCK = 4, 2 programs (stride = 2 x 4 = 8)

```text
index :   0  1  2  3 | 4  5  6  7 | 8  9 10  .
value :   0  1  2  1 | 0  2  2  1 | 0  0  1  .      (index 11 does not exist)
tile  :       0      |      1      |     2
owner :   program 0  |  program 1  |  program 0
turn  :       0      |      0      |     1
```

Each row below is one execution of the `tl.atomic_add` line:

```text
program 0, turn 0:  i=[0 1 2 3]    value=[0 1 2 1]   ones=[1 1 1 1]  mask=[T T T T]
     lane0: histo[0]+=1  lane1: histo[1]+=1  lane2: histo[2]+=1  lane3: histo[1]+=1        -> histo = [1 2 1]
program 1, turn 0:  i=[4 5 6 7]    value=[0 2 2 1]   ones=[1 1 1 1]  mask=[T T T T]
     lanes 1 and 2 both hit bin 2 and both count (that is what atomic is for)              -> histo = [2 3 3]
program 0, turn 1:  i=[8 9 10 11]  value=[0 0 1 0]   ones=[1 1 1 1]  mask=[T T T F]
     lane3 is a GHOST lane: its "1" exists, but mask is False, so nothing is added         -> histo = [4 4 3]
```

The ones vector has a 1 for the ghost lane too; the mask is what switches it off. That is also why the load uses `other=0`:
a ghost lane reads a fake value 0, and the mask stops it from counting.

### 19.5 Proof that every element is visited exactly once

`experiments/ones_demo.py` (rebuilt in this session, see Section 17.1) has the same loop structure as the histogram kernel,
but adds the vector of ones to `visits[i]`, one counter per ELEMENT. If every counter ends at exactly 1, the tile loop plus
the many programs cover the array with no gap and no overlap.

```python
"""Does the loop in the histogram kernel visit every element exactly once?

The kernel below has the same loop structure as the histogram kernel (tile = BLOCK elements,
programs stride over the array), but instead of counting values it adds the vector of ones
to visits[i], one counter per ELEMENT.  If every counter ends at exactly 1, then the tile
loop plus the many programs cover the whole array, with no gap and no overlap.

Run:  python ones_demo.py
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def visit_kernel(visits_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, N, stride):          # one pass per tile of this program
        i = start + tl.arange(0, BLOCK)                  # the BLOCK elements of this tile
        tl.atomic_add(visits_ptr + i, tl.full((BLOCK,), 1, tl.int32), mask=i < N)


CASES = [  # (N, BLOCK, programs)
    (10, 4, 2),
    (11, 4, 2),
    (1_000, 64, 3),
    (1_000_003, 256, 608),
    (50_000_000, 1024, 608),
]

for N, BLOCK, programs in CASES:
    visits = torch.zeros(N, dtype=torch.int32, device="cuda")
    visit_kernel[(programs,)](visits, N, BLOCK=BLOCK)
    per_turn = programs * BLOCK                           # elements covered by one loop turn of the whole GPU
    turns = math.ceil(math.ceil(N / BLOCK) / programs)    # ceil(tiles / programs)
    lo, hi = int(visits.min()), int(visits.max())
    print(f"N={N:>12,} BLOCK={BLOCK:>5} programs={programs:>5} | one loop turn covers {per_turn:>9,} elements, "
          f"loop turns needed = {turns:>3} | every element visited exactly once: {lo == hi == 1}   (min={lo}, max={hi})")
```

Output (on the GB200):

```text
N=          10 BLOCK=    4 programs=    2 | one loop turn covers         8 elements, loop turns needed =   2 | every element visited exactly once: True   (min=1, max=1)
N=          11 BLOCK=    4 programs=    2 | one loop turn covers         8 elements, loop turns needed =   2 | every element visited exactly once: True   (min=1, max=1)
N=       1,000 BLOCK=   64 programs=    3 | one loop turn covers       192 elements, loop turns needed =   6 | every element visited exactly once: True   (min=1, max=1)
N=   1,000,003 BLOCK=  256 programs=  608 | one loop turn covers   155,648 elements, loop turns needed =   7 | every element visited exactly once: True   (min=1, max=1)
N=  50,000,000 BLOCK= 1024 programs=  608 | one loop turn covers   622,592 elements, loop turns needed =  81 | every element visited exactly once: True   (min=1, max=1)
```

The formulas behind the table:

```text
elements per loop turn (whole GPU) = programs * BLOCK                      (608 * 1024 = 622,592)
tiles                              = ceil(N / BLOCK)
loop turns per program             = ceil(tiles / programs)                (81 for N = 50,000,000)
every element visited exactly once  <=>  min(visits) = max(visits) = 1     (true in all five cases)
```

### 19.6 Flow chart of the kernel

```text
  start program pid (0 .. programs-1)
            |
            v
  start = pid * BLOCK <---------------------------+
            |                                     |
            v                                     |
   start < N ? --- no ---> done                   |
            | yes                                 |
            v                                     |
   i     = start + [0 1 2 .. BLOCK-1]             |
   value = load input[i]    (ghost lanes read 0)  |
   atomic_add(histo + value, ones, mask = i < N)  |
            |                                     |
            v                                     |
   start += stride  (programs * BLOCK) -----------+
```

### 19.7 What the ones vector does, and is a scalar 1 enough?

`experiments/ones_and_num_bins_demo.py` runs the naive kernel with different amounts, with a vector and with a scalar:

```python
"""Three small experiments that explain the line in histo_naive_kernel (histogramming_v0_3.py):

    tl.atomic_add(histo_ptr + value, tl.full((BLOCK,), 1, tl.int32), mask=i < N)

  A. What the "vector of ones" is: change its contents and watch the histogram change.
  B. Would a plain scalar 1 do the same job?
  C. Where num_bins comes from: it is an INPUT, you cannot recover it from the data.

Run:  python ones_and_num_bins_demo.py
"""
import torch
import triton
import triton.language as tl

BLOCK = 4


@triton.jit
def naive_with_amount(input_ptr, histo_ptr, N, AMOUNT: tl.constexpr, USE_SCALAR: tl.constexpr, BLOCK: tl.constexpr):
    """histo_naive_kernel, but the amount added per lane is a parameter, and the scalar form is selectable."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, N, stride):
        i = start + tl.arange(0, BLOCK)
        value = tl.load(input_ptr + i, mask=i < N, other=0)
        if USE_SCALAR:
            tl.atomic_add(histo_ptr + value, AMOUNT, mask=i < N)                           # a single number
        else:
            tl.atomic_add(histo_ptr + value, tl.full((BLOCK,), AMOUNT, tl.int32), mask=i < N)   # one number PER LANE


def run(values, num_bins, amount=1, scalar=False, programs=2):
    histo = torch.zeros(num_bins, dtype=torch.int32, device="cuda")
    naive_with_amount[(programs,)](values, histo, values.numel(), AMOUNT=amount, USE_SCALAR=scalar, BLOCK=BLOCK)
    return histo.tolist()


x = torch.tensor([0, 1, 2, 1, 0, 2, 2, 1, 0, 0, 1], dtype=torch.int32, device="cuda")   # N = 11, the md's worked example

print("A. the vector of ones is the AMOUNT each lane adds to its bin")
print("   input                 =", x.tolist())
print("   ones  = [1,1,1,1]     ->", run(x, 3, amount=1), "  (counts: how many times each value appears)")
print("   twos  = [2,2,2,2]     ->", run(x, 3, amount=2), "  (every lane adds 2: the counts double)")
print("   zeros = [0,0,0,0]     ->", run(x, 3, amount=0), "  (every lane adds 0: nothing is counted)")

print("\nB. scalar 1 instead of tl.full((BLOCK,), 1, tl.int32)")
try:
    print("   scalar 1              ->", run(x, 3, amount=1, scalar=True))
except Exception as e:
    print("   scalar 1 failed:", type(e).__name__, str(e)[:100])

print("\nC. num_bins is given, not computed")
ex2 = torch.tensor([3, 3, 3, 3], dtype=torch.int32, device="cuda")           # LeetGPU example 2: num_bins = 5
print("   input =", ex2.tolist(), "  max(input)+1 =", int(ex2.max()) + 1, "  but num_bins = 5")
print("   with num_bins=5          ->", run(ex2, 5), "  (right: bins 0,1,2 and 4 are empty but they exist)")
print("   with num_bins=max+1 = 4  ->", run(ex2, 4), "  (WRONG LENGTH: bin 4 is missing from the answer)")
print("   with num_bins=3 (too small) ->", end=" ")
try:
    print(run(ex2, 3))
except Exception as e:
    print("error", type(e).__name__)
print("   (value 3 is then written PAST the end of a 3-element array: out-of-bounds, undefined behaviour)")
```

Output:

```text
A. the vector of ones is the AMOUNT each lane adds to its bin
   input                 = [0, 1, 2, 1, 0, 2, 2, 1, 0, 0, 1]
   ones  = [1,1,1,1]     -> [4, 4, 3]   (counts: how many times each value appears)
   twos  = [2,2,2,2]     -> [8, 8, 6]   (every lane adds 2: the counts double)
   zeros = [0,0,0,0]     -> [0, 0, 0]   (every lane adds 0: nothing is counted)

B. scalar 1 instead of tl.full((BLOCK,), 1, tl.int32)
   scalar 1              -> [4, 4, 3]

C. num_bins is given, not computed
   input = [3, 3, 3, 3]   max(input)+1 = 4   but num_bins = 5
   with num_bins=5          -> [0, 0, 0, 4, 0]   (right: bins 0,1,2 and 4 are empty but they exist)
   with num_bins=max+1 = 4  -> [0, 0, 0, 4]   (WRONG LENGTH: bin 4 is missing from the answer)
   with num_bins=3 (too small) -> [0, 0, 0]
   (value 3 is then written PAST the end of a 3-element array: out-of-bounds, undefined behaviour)
```

What it shows:

- The vector of ones is the amount each lane adds. With twos the counts double; with zeros nothing is counted.
- A plain scalar `1` also works (`tl.atomic_add(histo_ptr + value, 1, mask=i < N)` gives `[4, 4, 3]`). So `tl.full` is **not
  required**: it was written to make "one amount per lane" visible. It is explicit, but it is extra code; the simplest form
  is the scalar. (The kernels were not changed, because the document describes the files as they are.)

### 19.8 How do we know the exact value of `num_bins`?

It is **given**, never computed. It is the 4th parameter of `solve(input, histogram, N, num_bins)`, the output array
`histogram` has exactly `num_bins` elements, and the constraints are `1 <= num_bins <= 1024` and
`0 <= input[i] < num_bins`.

It cannot be recovered from the data. LeetGPU example 2 is `[3, 3, 3, 3]` with 5 bins (second half of the output above):

| `num_bins` used | Result | Verdict |
|---|---|---|
| 5 (the given value) | `[0, 0, 0, 4, 0]` | right: bins 0, 1, 2 and 4 are empty, but they exist |
| `max(input) + 1` = 4 | `[0, 0, 0, 4]` | wrong length: bin 4 is missing from the answer |
| 3 (too small) | `[0, 0, 0]` | out-of-bounds: the 4 counts were written past the end of a 3-element array (undefined behaviour; here the count simply vanished) |

Where `num_bins` is used in the files:

| Place | Use |
|---|---|
| `histo_naive_kernel` (Section 19.1) | not used at all: the kernel trusts that every value is a valid index into `histo` |
| `run()` in `histogramming_v0_3.py` | `bins_pad = triton.next_power_of_2(num_bins)`: Triton vectors need a power-of-2 length, so 3 bins use 4 slots; the output array still has exactly `num_bins` elements |
| the merge of `histo_kernel` (line 134) | `tl.atomic_add(histo_ptr + bins, private, mask=bins < num_bins)`: the mask switches off the padding slots, so nothing is added past the end of the real histogram |
| `histogramming_v0.cu` (Section 18) | the size of the shared array (`num_bins` ints), the bounds of the ZERO and MERGE loops, the `cudaMemset` size |

If an input value were outside `[0, num_bins)`, the naive kernel and the CUDA kernels would write outside the arrays; the
problem statement promises this never happens, so the kernels do not check it (checking every element would cost time and
is not asked for).

---

## 20. Why the loop steps differ: counting steps by the grid, merging steps by the block (Q15)

The question was: in the CUDA kernel, the counting loop steps by `blockDim.x * gridDim.x`, but why does the merge loop
step by `blockDim.x`? (The question named `histogramming_v0_3.py`, which is the Triton file; the `__global__` kernel is in
`histogramming_v0.cu`, so Section 18 is the code that was explained.)

```cuda
// COUNT:  the job is "all N elements".                  Workers: EVERY thread of the grid
const int stride = blockDim.x * gridDim.x;
for (int i = tid + blockIdx.x * blockDim.x; i < n; i += stride) { ... }

// MERGE:  the job is "all bins of MY private histogram". Workers: the threads of MY block
for (int b = tid; b < num_bins; b += blockDim.x) { ... }
```

### 20.1 The rule: the step is the number of workers that share the job

If the step is too small, two workers do the same item. If it is too large, nobody does some items.

**COUNT.** The input array is the same for everybody. Every thread of every block must take different elements, so the step
is the total number of threads, `blockDim.x * gridDim.x`. The start `tid + blockIdx.x * blockDim.x` is the thread's global
number, so every thread starts on a different element. Simulation of N = 11 with 2 blocks of 2 threads (stride 4):

```text
element i :  0    1    2    3  |  4    5    6    7  |  8    9   10
reader    : b0t0 b0t1 b1t0 b1t1 | b0t0 b0t1 b1t0 b1t1 | b0t0 b0t1 b1t0
            \________ turn 0 ___/ \________ turn 1 ___/ \_____ turn 2 ____/
```

**MERGE.** The private histogram exists once per block. In the example block 0 has `[4 1 1]` and block 1 has `[0 3 2]`. Each
block must merge ALL `num_bins` bins of its OWN copy into the global histogram. So the workers are only the `blockDim.x`
threads of that block:

- the start is `tid`, not `tid + blockIdx.x * blockDim.x`, because every block starts at bin 0 (the bins are not split between
  blocks, each block has a full copy);
- the step is `blockDim.x`, because only the threads of this block share the work.

With 10 bins and 4 threads per block:

```text
bin     :  0 1 2 3 | 4 5 6 7 | 8 9
thread  :  0 1 2 3 | 0 1 2 3 | 0 1       thread 0: bins 0,4,8    thread 1: bins 1,5,9
                                         thread 2: bins 2,6      thread 3: bins 3,7
```

The ZERO loop has the same shape as MERGE, for the same reason.

### 20.2 Proof by simulation: `loop_steps_demo.py`

The script (no GPU needed) simulates every thread of both loops, and asserts that every element is visited exactly once by
the grid, and every bin exactly once by each block. It is in `/home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/histogramming/`.

```python
"""Why do the two loops of histogram_kernel use different steps?  (CPU simulation, no GPU needed)

   COUNT loop (elements):  for (i = tid + blockIdx.x*blockDim.x; i < n; i += blockDim.x*gridDim.x)
   MERGE loop (bins)    :  for (b = tid; b < num_bins;                    b += blockDim.x)

Every thread of every block is simulated. We record WHO touches WHAT and assert that
  * every element index 0..n-1 is visited exactly once by the whole GRID
  * every bin 0..num_bins-1 is visited exactly once by each BLOCK

Run:  python loop_steps_demo.py
"""


def count_loop(n, blocks, threads):
    """-> visits[i] = list of (block, tid) that read element i"""
    stride = blocks * threads
    visits = [[] for _ in range(n)]
    for block in range(blocks):
        for tid in range(threads):
            i = tid + block * threads
            while i < n:
                visits[i].append((block, tid))
                i += stride
    return visits


def merge_loop(num_bins, threads):
    """-> visits[b] = list of tid of ONE block that handle bin b"""
    visits = [[] for _ in range(num_bins)]
    for tid in range(threads):
        b = tid
        while b < num_bins:
            visits[b].append(tid)
            b += threads
    return visits


# ---- the worked example of the md: N=11, 2 blocks x 2 threads -------------------------------------
n, blocks, threads = 11, 2, 2
v = count_loop(n, blocks, threads)
print(f"COUNT loop: n={n}, {blocks} blocks x {threads} threads, stride = blockDim*gridDim = {blocks * threads}")
print("  element i : (block, thread) that reads it")
for i in range(n):
    print(f"      {i:2d}    : b{v[i][0][0]} t{v[i][0][1]}")
assert all(len(x) == 1 for x in v)
print("  -> every element visited exactly once by the GRID\n")

for num_bins, threads in [(3, 2), (10, 4), (3, 8), (1024, 256), (1024, 32), (257, 256), (1, 1024)]:
    v = merge_loop(num_bins, threads)
    assert all(len(x) == 1 for x in v), (num_bins, threads)
    turns = -(-num_bins // threads)
    idle = max(0, threads - num_bins)
    print(f"MERGE loop: num_bins={num_bins:5d} threads={threads:5d}  -> loop turns per thread {turns:3d}, "
          f"threads with no bin at all {idle:4d}, every bin handled exactly once by the BLOCK")

print("\nMERGE loop detail, num_bins=10, 4 threads, step = blockDim.x = 4:")
v = merge_loop(10, 4)
for tid in range(4):
    print(f"  thread {tid}: bins {[b for b in range(10) if v[b][0] == tid]}")

print("\nWhat if the MERGE loop used the COUNT step (blockDim*gridDim = 8 with 2 blocks x 4 threads)?")
num_bins, threads, blocks = 10, 4, 2
touched = sorted({b for tid in range(threads) for b in range(tid, num_bins, threads * blocks)})
print(f"  bins reached = {touched}  -> bins {sorted(set(range(num_bins)) - set(touched))} are NEVER merged (silently wrong)")
```

Output:

```text
COUNT loop: n=11, 2 blocks x 2 threads, stride = blockDim*gridDim = 4
  element i : (block, thread) that reads it
       0    : b0 t0
       1    : b0 t1
       2    : b1 t0
       3    : b1 t1
       4    : b0 t0
       5    : b0 t1
       6    : b1 t0
       7    : b1 t1
       8    : b0 t0
       9    : b0 t1
      10    : b1 t0
  -> every element visited exactly once by the GRID

MERGE loop: num_bins=    3 threads=    2  -> loop turns per thread   2, threads with no bin at all    0, every bin handled exactly once by the BLOCK
MERGE loop: num_bins=   10 threads=    4  -> loop turns per thread   3, threads with no bin at all    0, every bin handled exactly once by the BLOCK
MERGE loop: num_bins=    3 threads=    8  -> loop turns per thread   1, threads with no bin at all    5, every bin handled exactly once by the BLOCK
MERGE loop: num_bins= 1024 threads=  256  -> loop turns per thread   4, threads with no bin at all    0, every bin handled exactly once by the BLOCK
MERGE loop: num_bins= 1024 threads=   32  -> loop turns per thread  32, threads with no bin at all    0, every bin handled exactly once by the BLOCK
MERGE loop: num_bins=  257 threads=  256  -> loop turns per thread   2, threads with no bin at all    0, every bin handled exactly once by the BLOCK
MERGE loop: num_bins=    1 threads= 1024  -> loop turns per thread   1, threads with no bin at all 1023, every bin handled exactly once by the BLOCK

MERGE loop detail, num_bins=10, 4 threads, step = blockDim.x = 4:
  thread 0: bins [0, 4, 8]
  thread 1: bins [1, 5, 9]
  thread 2: bins [2, 6]
  thread 3: bins [3, 7]

What if the MERGE loop used the COUNT step (blockDim*gridDim = 8 with 2 blocks x 4 threads)?
  bins reached = [0, 1, 2, 3, 8, 9]  -> bins [4, 5, 6, 7] are NEVER merged (silently wrong)
```

### 20.3 What the merge loop does for every combination of bins and threads

`num_bins` is between 1 and 1024, but a block has a fixed number of threads, so the loop must work when there are more bins
than threads, fewer bins than threads, or the same number:

| `num_bins` | threads per block | loop turns per thread | threads with no bin |
|---|---|---|---|
| 1024 | 256 | 4 | 0 |
| 1024 | 32 | 32 | 0 |
| 257 | 256 | 2 | 0 |
| 10 | 4 | 3 | 0 |
| 3 | 8 | 1 | 5 |
| 1 | 1024 | 1 | 1023 |

The check `b < num_bins` is what keeps spare threads from touching bins that do not exist. Every bin is handled exactly
once in every row.

### 20.4 What breaks if the two steps are swapped

- If MERGE used the grid step (8 with 2 blocks of 4 threads), then with 10 bins **bins 4, 5, 6 and 7 are never merged**. The
  kernel does not crash; it returns a wrong histogram without any message (the last lines of the output above).
- If COUNT used the block step (4) with 2 blocks that both start at the same place, elements would be counted twice or more.

### 20.5 Why the merge needs `atomicAdd` on the global histogram

Different blocks finish at different times, and all of them add into the same `histogram[b]`:

```text
block 0: histogram[1] += 1  \
block 1: histogram[1] += 3   >  same address at the same time -> needs atomicAdd
block 2: histogram[1] += 2  /
```

This is the only global atomic of the kernel: at most `blocks * num_bins` of them instead of N. Bins with a zero count skip it.


---

## 21. The minimal CUDA file `histogramming_v1.cu`, debug mode only (Q16)

File: `/home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/histogramming/histogramming_v1.cu` (209 lines, commit `9c611c2`;
log of a run: `run_log_debug_v1.txt`; helper script: `strip_debug_and_test_v1.py`, commit `0a5eece`).

### 21.1 The request, and how it was read

The request repeated the 13 points of Q13 and added: "12. please only use debug mode", "13. please make the code as simple as
possible, remove all unnecessary code, data structures, functions, etc.", and "the solve function signature must remain
unchanged". It also named Python helpers to remove (`run()`, `time_runs`), which belong to the Triton file; in CUDA the
equivalent helpers are the launch function, the timing loop and the test harness.

Decisions that follow from it:

| Decision | Reason |
|---|---|
| CUDA, not Triton | the file name is `.cu` and the request says "write it in cuda" (the text also says "triton", as in Q13) |
| debug mode only: no `test` and no `perf` mode, no timing code | point 12 |
| keep the debug narration and the perf counters | point 6 (print the counter values) is the one thing a debug-only file still needs |
| `solve(input, histogram, N, num_bins)` is the one launcher, and `main` calls it | the signature must stay, and it replaces the separate launch function of v0 |
| full-size correctness and timing are not repeated here | they are in `histogramming_v0.cu` (Section 18); v1 was only checked at full size after stripping (Section 21.4) |

### 21.2 v1 compared with v0

| | `histogramming_v0.cu` (Section 18) | `histogramming_v1.cu` |
|---|---|---|
| Lines | 486 | 209 |
| Modes | debug, test, perf, all | debug only |
| Kernel | a template with a flag `INSTR`, two builds (plain and instrumented) | one kernel; debug lines are marked and can be deleted |
| Launcher | `launch()` with 9 parameters, plus `run_case()` | `solve()` with the LeetGPU signature |
| Counters | 7 | 4 (elements counted, shared zero stores, global atomics, bins skipped) |
| Debug cases | 3 | 4 (adds "more bins than threads", where the merge loop needs 3 turns) |
| Data patterns, launch-shape sweep, mutation tests, timing | yes | no |
| Helper functions | `narrate_turns`, `narrate_private`, `verify_counters`, `run_case`, `make_input`, `sm_count`, `run_debug`, `run_test`, `run_perf` | none: everything is in the kernel, `solve` and `main` |
| Global state | none | `g_counters`, `g_narrate_block`, `g_blocks`, `g_threads` (debug only; `solve()` has a fixed signature, so the debug control cannot be a parameter) |

### 21.3 How the debug code is marked, and why

The kernel and `solve()` contain debug lines. They are marked in two ways:

- a line that ends in `// DEBUG` is one debug statement (a counter increment, for example);
- everything between `// ---- DEBUG begin` and `// ---- DEBUG end` is a debug block (the narration, the counters, `main()`).

To submit the file to LeetGPU, remove both. What is left is `histogram_kernel` and `solve()`.

### 21.4 Two bugs found while building it, and the proof that the stripped file works

**Bug 1: the narration of the merge was scrambled.** In the first version every thread of the narrated block printed its own
MERGE line, so the lines of different threads interleaved in the middle of a line:

```text
  [block 0] MERGE: bin  0 handled by thread 0 (turn 0):   [block 0] MERGE: bin  1 handled by thread 1 (turn 0):   [block 0] MERGE: bin  2 handled by thread 2 (turn 0): histogram[0] += 1
histogram[1] += 2
histogram[2] += 1
```

The fix: the merge loop only does the work and counts; afterwards thread 0 prints the whole merge story in bin order. This is safe
because `histo_private` is only read after the COUNT barrier.

**Bug 2: the instruction "delete every line marked DEBUG" was wrong.** Debug blocks span many lines, and only their first
line carried the marker. Deleting only marked lines would have left unmatched braces, and some debug counting was mixed into
real lines (for example `if (count != 0) { atomicAdd(...); ++merged; } else { ++skipped; }`). The kernel was restructured so
that every debug statement is a line of its own, blocks are bracketed with `DEBUG begin` and `DEBUG end`, and the multi-line
`CUDA_CHECK` macro is a block.

**Proof.** The script `strip_debug_and_test_v1.py` deletes the debug code exactly as Section 21.3 describes, appends a small
`main` that compares `solve()` with a CPU histogram (the output array is filled with garbage first), builds the result with
`nvcc` and runs it. The stripped file is 95 lines (of which the header comment and the includes are most), and the part from
`__global__` on is shown in Section 21.6.

```python
"""Strip the DEBUG code out of histogramming_v1.cu and test what is left at full size.

histogramming_v1.cu marks its debug code in two ways:
    * a line that contains "// DEBUG"                      -> removed
    * everything from "DEBUG begin" to "DEBUG end"         -> removed (includes main())
What remains is histogram_kernel + solve(), the part to submit to LeetGPU.
This script strips, appends a small main that checks solve() against a CPU histogram, builds with nvcc and runs it.

Run:  python strip_debug_and_test_v1.py        (needs nvcc on PATH and a GPU)
"""
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent

TEST_MAIN = r"""
#include <vector>
#include <random>
#include <cstdio>
int main() {
    int fails = 0;
    // (N, num_bins): the LeetGPU case, the largest bins, the largest N, and small edge cases
    for (auto [n, bins] : std::vector<std::pair<int, int>>{{50000000, 256}, {50000000, 1024}, {100000000, 1024},
                                                           {1, 1}, {5, 3}, {4, 5}, {1000003, 255}}) {
        std::vector<int> input(n), want(bins, 0), got(bins);
        std::mt19937 gen(1);
        std::uniform_int_distribution<int> any_bin(0, bins - 1);
        for (int i = 0; i < n; i++) want[input[i] = any_bin(gen)]++;
        int *d_in, *d_hist;
        cudaMalloc(&d_in, n * 4); cudaMalloc(&d_hist, bins * 4);
        cudaMemcpy(d_in, input.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_hist, 0x7f, bins * 4);                       // garbage: solve() must zero it
        solve(d_in, d_hist, n, bins);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), d_hist, bins * 4, cudaMemcpyDeviceToHost);
        printf("N=%d bins=%d: %s\n", n, bins, got == want ? "correct" : "WRONG");
        fails += (got != want);
        cudaFree(d_in); cudaFree(d_hist);
    }
    return fails;
}
"""

kept, skipping = [], False
for line in (HERE / "histogramming_v1.cu").read_text().split("\n"):
    if "DEBUG begin" in line:
        skipping = True
    if not skipping and "// DEBUG" not in line:
        kept.append(line)
    if "DEBUG end" in line:
        skipping = False

work = pathlib.Path(tempfile.mkdtemp())
(work / "stripped.cu").write_text("\n".join(kept) + "\n" + TEST_MAIN)
print(f"stripped file: {len(kept)} lines (original: {len((HERE / 'histogramming_v1.cu').read_text().splitlines())}), in {work}")
subprocess.run(["nvcc", "-O3", "-std=c++17", "-arch=sm_100", "-o", str(work / "stripped"), str(work / "stripped.cu")], check=True)
sys.exit(subprocess.run([str(work / "stripped")]).returncode)
```

Output:

```text
stripped file: 95 lines (original: 209), in /tmp/tmpok830ngr
N=50000000 bins=256: correct
N=50000000 bins=1024: correct
N=100000000 bins=1024: correct
N=1 bins=1: correct
N=5 bins=3: correct
N=4 bins=5: correct
N=1000003 bins=255: correct
```

The stripped submission is correct for the LeetGPU case, for the largest bins, for the largest N of the statement (100,000,000)
and for the edge cases N = 1, both examples, and a size that is not a multiple of anything.

### 21.5 The complete file

```cuda
// ============================================================================
// Histogramming in CUDA, v1 -- the smallest version: kernel + solve() + debug cases. Nothing else.
//
// Problem (https://leetgpu.com/challenges/histogramming):
//   input[N] of 32-bit ints, every value in [0, num_bins). Output histogram[num_bins]:
//   histogram[b] = how many input elements equal b.      N <= 100,000,000, num_bins <= 1024.
//   Examples: [0,1,2,1,0], 3 bins -> [2,2,1]      [3,3,3,3], 5 bins -> [0,0,0,4,0]
//
// Logic (ECE408 lecture "privatization", slides 39-41; also what tl.histogram compiles to):
// every block counts into its OWN histogram in SHARED memory, then adds it to the global one.
// A shared-memory atomic is executed by the SM itself (ATOMS) and never reaches L2; a global atomic
// is executed by L2 (REDG). So only blocks * num_bins atomics go to L2 instead of N.
//
// Build:  export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
//         nvcc -O3 -std=c++17 -arch=sm_100 -o histogramming_v1 histogramming_v1.cu
// Run:    ./histogramming_v1        (runs the debug cases below; the kernel narrates one block at a time)
//
// To submit to LeetGPU: delete every line ending in `// DEBUG`, every block between `DEBUG begin` and
// `DEBUG end`, and main(). What is left is histogram_kernel + solve(), whose signature is the one LeetGPU
// requires. (That stripped file was compiled and checked at N = 50M, 256 bins: see the commit message.)
// Full-size correctness (471 cases) and timing (0.04 ms at N = 50M) live in histogramming_v0.cu.
// ============================================================================

#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

// ---- DEBUG begin
#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    printf("CUDA error '%s' at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
// ---- DEBUG end

// ============================================================================
// THE ALGORITHM
// ============================================================================
//
// Launch: `blocks` blocks x `threads` threads, `num_bins` ints of dynamic shared memory per block.
//
//   Phase 1  ZERO    histo_private[b] = 0                    step = blockDim.x      __syncthreads()
//   Phase 2  COUNT   atomicAdd(&histo_private[input[i]], 1)  step = blockDim.x * gridDim.x   __syncthreads()
//   Phase 3  MERGE   atomicAdd(&histogram[b], count)         step = blockDim.x      (skip zero counts)
//
// WHY THE STEPS DIFFER: the step is the number of workers that share the job.
//   COUNT: the N elements are shared by EVERY thread of the grid  -> step = blockDim.x * gridDim.x,
//          and thread (block, tid) starts at element tid + block*blockDim.x (its global thread number).
//   ZERO / MERGE: each block owns a full private copy of num_bins bins, so every block handles ALL its
//          bins, shared by the threads of that block only -> start = tid, step = blockDim.x.
//          (Using the grid step here would leave bins untouched: silently wrong.)
//
// WHY THE BARRIERS: after ZERO, nobody may add before every bin is zero. After COUNT, the merge reads
// bins that other threads incremented, so all counting must be finished.
//
// Worked example: N = 11, num_bins = 3, 2 blocks x 2 threads (stride = 4)
//
//     index :  0  1  2  3 | 4  5  6  7 | 8  9 10  .         input = [0 1 2 1 0 2 2 1 0 0 1]
//     value :  0  1  2  1 | 0  2  2  1 | 0  0  1  .
//     owner : b0 b0 b1 b1 | b0 b0 b1 b1| b0 b0 b1 b1        (index 11 does not exist: a ghost lane)
//
//     block 0 counts i = 0,1 | 4,5 | 8,9     private = [4 1 1]
//     block 1 counts i = 2,3 | 6,7 | 10,.    private = [0 3 2]
//     merge: histogram = [0 0 0] + [4 1 1] + [0 3 2] = [4 4 3]   (block 1 skips bin 0: its count is 0)
// ============================================================================

// ---- DEBUG begin: software counters filled by the kernel and checked by main(), and the narrated block
__device__ unsigned long long g_counters[4];     // [0] elements counted  [1] shared zero stores
                                                 // [2] global atomics    [3] bins skipped (count 0)
__device__ int g_narrate_block;                  // the block that narrates (others stay silent)
static int g_blocks = 0, g_threads = 1024;       // launch shape chosen by main(); 0 blocks = LeetGPU default
// ---- DEBUG end

__global__ void histogram_kernel(const int* input, int* histogram, int n, int num_bins) {
    extern __shared__ int histo_private[];                     // num_bins ints, one copy per block
    const int tid = threadIdx.x;
    unsigned long long zeroed = 0, counted = 0, merged = 0, skipped = 0;          // DEBUG
    const bool narrate = (blockIdx.x == g_narrate_block);                         // DEBUG

    // ---- 1. ZERO ------------------------------------------------------------------------------
    for (int b = tid; b < num_bins; b += blockDim.x) {
        histo_private[b] = 0;
        ++zeroed;                                                                 // DEBUG
    }
    __syncthreads();

    // ---- DEBUG begin: thread 0 prints which element every thread will read in every loop turn
    if (narrate && tid == 0) {
        const int stride = blockDim.x * gridDim.x;
        printf("  [block %d] ZERO : %d bins zeroed, bin b by thread b %% %d\n", blockIdx.x, num_bins, blockDim.x);
        printf("  [block %d] COUNT: element index i / value read by each of the %d threads, per loop turn\n", blockIdx.x, blockDim.x);
        for (int turn = 0; turn * stride + blockIdx.x * blockDim.x < n; ++turn) {
            printf("    turn %d  i     = [", turn);
            for (int t = 0; t < blockDim.x; ++t) { int i = t + blockIdx.x * blockDim.x + turn * stride; if (i < n) printf(" %d", i); else printf(" ."); }
            printf(" ]\n            value = [");
            for (int t = 0; t < blockDim.x; ++t) { int i = t + blockIdx.x * blockDim.x + turn * stride; if (i < n) printf(" %d", input[i]); else printf(" ."); }
            printf(" ]\n");
        }
    }
    // ---- DEBUG end

    // ---- 2. COUNT: one SHARED-memory atomic per element (ATOMS: runs in the SM, not in L2) ----------
    const int stride = blockDim.x * gridDim.x;                 // threads in the whole grid
    for (int i = tid + blockIdx.x * blockDim.x; i < n; i += stride) {
        atomicAdd(&histo_private[input[i]], 1);
        ++counted;                                                                // DEBUG
    }
    __syncthreads();

    // ---- DEBUG begin
    if (narrate && tid == 0) {
        printf("  [block %d] after COUNT: histo_private = [", blockIdx.x);
        for (int b = 0; b < num_bins && b < 32; ++b) printf(" %d", histo_private[b]);
        printf(" ]\n");
    }
    // ---- DEBUG end

    // ---- 3. MERGE: the only GLOBAL atomics (REDG: executes in L2), blocks * num_bins at most ----------
    for (int b = tid; b < num_bins; b += blockDim.x) {
        const int count = histo_private[b];
        if (count != 0) atomicAdd(&histogram[b], count);       // a zero adds nothing: skip the global atomic
        merged += (count != 0); skipped += (count == 0);                          // DEBUG
    }

    // ---- DEBUG begin: thread 0 tells the merge story in bin order (histo_private is only read after COUNT)
    if (narrate && tid == 0) {
        for (int b = 0; b < num_bins && b < 32; ++b) {
            printf("  [block %d] MERGE: bin %2d handled by thread %d (turn %d): ", blockIdx.x, b, b % blockDim.x, b / blockDim.x);
            if (histo_private[b]) printf("histogram[%d] += %d\n", b, histo_private[b]); else printf("count is 0, no global atomic\n");
        }
    }
    // ---- DEBUG end

    atomicAdd(&g_counters[0], counted); atomicAdd(&g_counters[1], zeroed);        // DEBUG: one flush per thread
    atomicAdd(&g_counters[2], merged);  atomicAdd(&g_counters[3], skipped);       // DEBUG
}

// The LeetGPU entry point. input and histogram are DEVICE pointers.
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int blocks = 2 * sms, threads = 1024;                      // 2 x 1024 = every thread slot of an SM, one wave
    if (g_blocks) { blocks = g_blocks; threads = g_threads; }                     // DEBUG: tiny shapes from main()
    cudaMemset(histogram, 0, num_bins * sizeof(int));          // the kernel only ADDS, so start from zero
    histogram_kernel<<<blocks, threads, num_bins * sizeof(int)>>>(input, histogram, N, num_bins);
}

// ---- DEBUG begin ===============================================================================
// DEBUG cases (main): run solve(), narrate each block, compare with a CPU histogram, check the counters
// ============================================================================
int main() {
    struct Case { const char* name; std::vector<int> input; int bins, blocks, threads; };
    const Case cases[] = {
        {"LeetGPU example 1: [0,1,2,1,0], 3 bins -> [2,2,1]  (2 blocks x 4 threads: 3 ghost lanes)",
         {0, 1, 2, 1, 0}, 3, 2, 4},
        {"LeetGPU example 2: [3,3,3,3], 5 bins -> [0,0,0,4,0]  (all lanes hit bin 3; block 1 has no data)",
         {3, 3, 3, 3}, 5, 2, 4},
        {"header example: N=11, 3 bins (2 blocks x 2 threads, 3 loop turns) -> [4,4,3]",
         {0, 1, 2, 1, 0, 2, 2, 1, 0, 0, 1}, 3, 2, 2},
        {"more bins than threads: N=14, 10 bins, 4 threads -> MERGE loop needs 3 turns (bins 0-3, 4-7, 8-9)",
         {9, 0, 9, 4, 4, 4, 7, 1, 0, 9, 2, 8, 4, 9}, 10, 2, 4},
    };
    int failed = 0;
    for (const Case& c : cases) {
        const int n = (int)c.input.size();
        printf("\n==== %s\n  input = [", c.name);
        for (int x : c.input) printf(" %d", x);
        printf(" ]  N=%d bins=%d grid=%d blocks x %d threads (stride %d)\n", n, c.bins, c.blocks, c.threads, c.blocks * c.threads);
        g_blocks = c.blocks; g_threads = c.threads;

        int *d_in, *d_hist;
        CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hist, c.bins * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_in, c.input.data(), n * sizeof(int), cudaMemcpyHostToDevice));

        std::vector<int> want(c.bins, 0), got(c.bins);
        for (int x : c.input) want[x]++;                                          // CPU reference
        unsigned long long ctr[4];
        for (int b = 0; b < c.blocks; ++b) {                   // one run per narrated block: output is not interleaved
            printf(" -- narrated block %d --\n", b);
            const unsigned long long zero[4] = {0, 0, 0, 0};
            CUDA_CHECK(cudaMemcpyToSymbol(g_counters, zero, sizeof(zero)));
            CUDA_CHECK(cudaMemcpyToSymbol(g_narrate_block, &b, sizeof(b)));
            CUDA_CHECK(cudaMemset(d_hist, 0x7f, c.bins * sizeof(int)));           // garbage: solve() must zero it
            solve(d_in, d_hist, n, c.bins);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaMemcpy(got.data(), d_hist, c.bins * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyFromSymbol(ctr, g_counters, sizeof(ctr)));

        const long long cells = (long long)c.blocks * c.bins;
        const bool ok[4] = {(int)ctr[0] == n, (long long)ctr[1] == cells,
                            (long long)ctr[2] <= cells && (long long)(ctr[2] + ctr[3]) == cells, (long long)(ctr[2] + ctr[3]) == cells};
        const char* name[4] = {"elements counted", "shared zero stores", "global atomics (merge)", "bins skipped (count 0)"};
        const char* want_txt[4] = {"N", "blocks*bins", "<= blocks*bins", "blocks*bins - global atomics"};
        printf("  expected histogram = [");
        for (int x : want) printf(" %d", x);
        printf(" ]\n  got histogram      = [");
        for (int x : got) printf(" %d", x);
        printf(" ]  %s\n  counters:\n", got == want ? "CORRECT" : "WRONG");
        bool counters_ok = true;
        for (int k = 0; k < 4; ++k) {
            counters_ok = counters_ok && ok[k];
            printf("    %-24s %6llu   expected %-30s %s\n", name[k], ctr[k], want_txt[k], ok[k] ? "ok" : "MISMATCH");
        }
        printf("    -> %llu global atomics instead of the naive %d\n", ctr[2], n);
        failed += !(got == want && counters_ok);
        CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_hist));
    }
    printf("\n%s\n", failed ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
    return failed != 0;
}
// ---- DEBUG end
```

### 21.6 What is left after stripping (the part that would be submitted)

```cuda
__global__ void histogram_kernel(const int* input, int* histogram, int n, int num_bins) {
    extern __shared__ int histo_private[];                     // num_bins ints, one copy per block
    const int tid = threadIdx.x;

    // ---- 1. ZERO ------------------------------------------------------------------------------
    for (int b = tid; b < num_bins; b += blockDim.x) {
        histo_private[b] = 0;
    }
    __syncthreads();


    // ---- 2. COUNT: one SHARED-memory atomic per element (ATOMS: runs in the SM, not in L2) ----------
    const int stride = blockDim.x * gridDim.x;                 // threads in the whole grid
    for (int i = tid + blockIdx.x * blockDim.x; i < n; i += stride) {
        atomicAdd(&histo_private[input[i]], 1);
    }
    __syncthreads();


    // ---- 3. MERGE: the only GLOBAL atomics (REDG: executes in L2), blocks * num_bins at most ----------
    for (int b = tid; b < num_bins; b += blockDim.x) {
        const int count = histo_private[b];
        if (count != 0) atomicAdd(&histogram[b], count);       // a zero adds nothing: skip the global atomic
    }


}

// The LeetGPU entry point. input and histogram are DEVICE pointers.
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int blocks = 2 * sms, threads = 1024;                      // 2 x 1024 = every thread slot of an SM, one wave
    cudaMemset(histogram, 0, num_bins * sizeof(int));          // the kernel only ADDS, so start from zero
    histogram_kernel<<<blocks, threads, num_bins * sizeof(int)>>>(input, histogram, N, num_bins);
}
```

### 21.7 Debug output for the fourth case (more bins than threads)

The LeetGPU examples and the 11-element example print what Section 18.6 shows. The fourth case has 10 bins and 4 threads, so the
merge loop needs three turns (bins 0 to 3, 4 to 7, 8 and 9): the narration prints which thread merges which bin in which turn.
The log below is the whole fourth case, including its counters.

```text
==== more bins than threads: N=14, 10 bins, 4 threads -> MERGE loop needs 3 turns (bins 0-3, 4-7, 8-9)
  input = [ 9 0 9 4 4 4 7 1 0 9 2 8 4 9 ]  N=14 bins=10 grid=2 blocks x 4 threads (stride 8)
 -- narrated block 0 --
  [block 0] ZERO : 10 bins zeroed, bin b by thread b % 4
  [block 0] COUNT: element index i / value read by each of the 4 threads, per loop turn
    turn 0  i     = [ 0 1 2 3 ]
            value = [ 9 0 9 4 ]
    turn 1  i     = [ 8 9 10 11 ]
            value = [ 0 9 2 8 ]
  [block 0] after COUNT: histo_private = [ 2 0 1 0 1 0 0 0 1 3 ]
  [block 0] MERGE: bin  0 handled by thread 0 (turn 0): histogram[0] += 2
  [block 0] MERGE: bin  1 handled by thread 1 (turn 0): count is 0, no global atomic
  [block 0] MERGE: bin  2 handled by thread 2 (turn 0): histogram[2] += 1
  [block 0] MERGE: bin  3 handled by thread 3 (turn 0): count is 0, no global atomic
  [block 0] MERGE: bin  4 handled by thread 0 (turn 1): histogram[4] += 1
  [block 0] MERGE: bin  5 handled by thread 1 (turn 1): count is 0, no global atomic
  [block 0] MERGE: bin  6 handled by thread 2 (turn 1): count is 0, no global atomic
  [block 0] MERGE: bin  7 handled by thread 3 (turn 1): count is 0, no global atomic
  [block 0] MERGE: bin  8 handled by thread 0 (turn 2): histogram[8] += 1
  [block 0] MERGE: bin  9 handled by thread 1 (turn 2): histogram[9] += 3
 -- narrated block 1 --
  [block 1] ZERO : 10 bins zeroed, bin b by thread b % 4
  [block 1] COUNT: element index i / value read by each of the 4 threads, per loop turn
    turn 0  i     = [ 4 5 6 7 ]
            value = [ 4 4 7 1 ]
    turn 1  i     = [ 12 13 . . ]
            value = [ 4 9 . . ]
  [block 1] after COUNT: histo_private = [ 0 1 0 0 3 0 0 1 0 1 ]
  [block 1] MERGE: bin  0 handled by thread 0 (turn 0): count is 0, no global atomic
  [block 1] MERGE: bin  1 handled by thread 1 (turn 0): histogram[1] += 1
  [block 1] MERGE: bin  2 handled by thread 2 (turn 0): count is 0, no global atomic
  [block 1] MERGE: bin  3 handled by thread 3 (turn 0): count is 0, no global atomic
  [block 1] MERGE: bin  4 handled by thread 0 (turn 1): histogram[4] += 3
  [block 1] MERGE: bin  5 handled by thread 1 (turn 1): count is 0, no global atomic
  [block 1] MERGE: bin  6 handled by thread 2 (turn 1): count is 0, no global atomic
  [block 1] MERGE: bin  7 handled by thread 3 (turn 1): histogram[7] += 1
  [block 1] MERGE: bin  8 handled by thread 0 (turn 2): count is 0, no global atomic
  [block 1] MERGE: bin  9 handled by thread 1 (turn 2): histogram[9] += 1
  expected histogram = [ 2 1 1 0 4 0 0 1 1 4 ]
  got histogram      = [ 2 1 1 0 4 0 0 1 1 4 ]  CORRECT
  counters:
    elements counted             14   expected N                              ok
    shared zero stores           20   expected blocks*bins                    ok
    global atomics (merge)        9   expected <= blocks*bins                 ok
    bins skipped (count 0)       11   expected blocks*bins - global atomics   ok
    -> 9 global atomics instead of the naive 14
```

Reading it: block 0 ends with `histo_private = [2 0 1 0 1 0 0 0 1 3]` and block 1 with `[0 1 0 0 3 0 0 1 0 1]`; the sum of the two
is `[2 1 1 0 4 0 0 1 1 4]`, the expected histogram. 9 of the 20 (block, bin) pairs are non-zero, so the merge does 9 global atomics
instead of the naive 14, and the other 11 are skipped.

---

## 22. Corrections, superseded numbers, open points, and the file list

### 22.1 Sections of the first version that are now outdated

| Where | What it said | Now |
|---|---|---|
| the last paragraph of Section 15.8 | the experiment scripts were written under /tmp and "nothing depends on /tmp surviving" | `/tmp` was wiped by a restart (Section 17); the scripts were recovered from this document and now live in `experiments/` |
| Section 14, last paragraph | the decision between the dot version and the private-row version is open | closed: both are kept (Section 16.2) |
| Section 11 and Section 14, "CUDA kernel C: 0.062 ms" | shared-memory kernel with 256 threads x 4 blocks per SM | with 1024 threads x 2 blocks per SM the kernel takes 0.0405 ms (Section 18.9); the older file `experiments/histo_cuda.cu` still uses 256 x 4 |

### 22.2 A missing barrier in the prototype of Section 15.4 (found and fixed)

While recovering the scripts, the `global-private` rows of `proto_onehot_and_replicated.py` printed `BAD` for every
configuration. The cause: the kernel `gpriv_kernel` of that prototype has no `tl.debug_barrier()` between the counting atomics and
the merge, which is exactly the race Section 6.6 demonstrates (about 25,000 of 10,000,000 counts lost). The fix, in
commit `6e9057f`, adds the barrier and a `.cg` load, as the real kernel does (`ones` stands for the `tl.full((BLOCK,), 1, tl.int32)` of the
file, shortened here):

```text
-        tl.atomic_add(row + lane_copy + v, ones, mask=m)
-    total = tl.zeros((BINS,), dtype=tl.int32)
-    for c in range(COPIES):
-        total += tl.load(row + c * BINS + bins)
+        tl.atomic_add(row + lane_copy + v, ones, mask=m)
+    tl.debug_barrier()                      # all lanes' atomics on `row` are done before the merge reads it
+    total = tl.zeros((BINS,), dtype=tl.int32)
+    for c in range(COPIES):
+        total += tl.load(row + c * BINS + bins, cache_modifier=".cg")   # read through L2 (the atomics live there)
```

All rows are `ok` after the fix (Section 17.5). The effect on Section 9.3: its conclusion (replicated copies help only when
all values are equal, and do not help on uniform data) still holds, but the timings printed by that prototype are noisy
between runs, so the exact numbers in Section 9.3 (for example "1.5 ms to 1.0 ms") should be read as approximate.
The listing of this prototype in Section 15.4 shows the version WITHOUT the barrier; the file in `experiments/` is the fixed one.

### 22.3 An arithmetic error in the first version of `histogramming_v0.cu` (fixed)

The header comment of `histogramming_v0.cu` and the first summary of that file said that the merge does **311,296** global
atomics for the LeetGPU case. That number is blocks x threads (304 x 1024). The merge does blocks x **bins** atomics:
304 x 256 = **77,824**, which is what the perf counter prints (642 times fewer than the naive 50,000,000). 311,296 is the
correct number for the 1024-bin case. The comment was fixed in commit `2e19ec3`; the counters were always right, because they
are counted, not computed.

### 22.4 What the occupancy figure means

The first perf run of `histogramming_v0.cu` printed "8 blocks/SM resident (100 % occupancy)" while the launch used only 4 blocks
per SM. The figure from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` is the most blocks that FIT on an SM, not what the
launch uses. With the final shape (1024 threads, 2 blocks per SM) the two agree (2 and 2).

### 22.5 What is not verified

- No SM hardware counters: Nsight Compute hangs on this machine (`RmProfilingAdminOnly=1`). Every counter in Sections 18 and 21 is
  a software counter counted inside the kernel; the explanation of why 1024 x 2 is fastest (Section 18.9) is a likely reason,
  not a measured one.
- All timings are from one GB200 (152 SMs, 7,928 GB/s theoretical). The best launch shape can differ on another GPU,
  including the GPU LeetGPU uses.
- Timings include the `cudaMemsetAsync` of the output. Run-to-run variation is a few percent for the CUDA kernel and larger for
  `torch.bincount` and for the Triton prototypes.
- The stripped `histogramming_v1.cu` was tested on uniform random data (and on the edge cases listed in Section 21.4), not on the
  five data patterns of the v0 suite; those patterns are tested in `histogramming_v0.cu`, whose kernel has the same logic.
- No input value outside `[0, num_bins)` is checked (the statement forbids it).
- The scalar-1 form of the atomic (Section 19.7) was tested for correctness only; its generated code was not compared with the
  `tl.full` form.

### 22.6 Files and commands of Part 2

| What | Where |
|---|---|
| this document | `/home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/histgramming/histogramming_v0.md` |
| the two kept Triton versions | `histogramming_v0_atomic_private_row.py` (`f6d5793`), `histogramming_v0_dot_no_atomics.py` (`78e855d`), same folder; tags `keep-histo-atomic-private-row`, `keep-histo-dot-no-atomics` |
| recovered and new experiment scripts | `/home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/histgramming/experiments/` (with a `README.md`) |
| CUDA, full version (debug, test, perf) | `/home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/histogramming/histogramming_v0.cu`, log `run_log_all_v0.txt` |
| CUDA, minimal version (debug only) | `.../cuda/leetgpu/histogramming/histogramming_v1.cu`, log `run_log_debug_v1.txt` |
| loop-step simulation | `.../cuda/leetgpu/histogramming/loop_steps_demo.py` |
| strip the debug code from v1 and test the rest | `.../cuda/leetgpu/histogramming/strip_debug_and_test_v1.py` |

```text
export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH

# CUDA, full version
nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 -o histogramming_v0 histogramming_v0.cu
./histogramming_v0 [debug|test|perf|all]

# CUDA, minimal version
nvcc -O3 -std=c++17 -arch=sm_100 -o histogramming_v1 histogramming_v1.cu
./histogramming_v1
python strip_debug_and_test_v1.py          # strip the DEBUG code, test the rest at N up to 100M

# Python experiments (from the experiments folder)
python ones_demo.py
python ones_and_num_bins_demo.py
python bench_three_versions.py
python loop_steps_demo.py                  # (in the CUDA folder; no GPU needed)
```

Commits of Part 2, in order: `0c97335` (both versions kept), `a8e4d56` and `34552b2` (experiments recovered), `a52eb09`
(`histogramming_v0.cu`), `16018d1` (ones and `num_bins` demo), `f987880` (loop-step demo), `9c611c2` (`histogramming_v1.cu`),
`6e9057f` (barrier fix in the prototype), `2e19ec3` (comment fix in `histogramming_v0.cu`), `0a5eece` (strip script).


#endif