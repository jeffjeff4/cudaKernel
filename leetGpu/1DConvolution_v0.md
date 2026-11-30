#include <cuda_runtime.h>

__global__ void convolution_1d_kernel(const float* input, const float* kernel, float* output,
                                      int input_size, int kernel_size) 
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < input_size-kernel_size+1) {
        float sum = 0.0;
        for (int j=0; j<kernel_size; ++j) {
            sum += input[i+j] * kernel[j];
        }
        output[i] = sum;
    }

}

// input, kernel, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, const float* kernel, float* output, int input_size, int kernel_size) {
    int output_size = input_size - kernel_size + 1;
    int threadsPerBlock = 256;
    int blocksPerGrid = (output_size + threadsPerBlock - 1) / threadsPerBlock;

    convolution_1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, kernel, output, input_size, kernel_size);
    cudaDeviceSynchronize();
}

#if 0
# 1D Convolution (CUDA and Triton) - Full Session Notes

Topic: the LeetGPU-style "1D convolution" problem, solved with several CUDA
strategies and with Triton, with worked examples, step-by-step traces,
cost models and measured performance.

Project folders this document covers:

- CUDA sources:   `kernel/cuda/leetgpu/1DConvolution/`
- This document:  `kernel/triton/leetgpu/1DConvolutio/1DConvolution_v0.md`
  (the folder name is spelled without the "n", exactly as requested)

No LaTeX is used anywhere. All math is written in plain text. The file is UTF-8.

## How this document was built (please read once)

- The chat transcript of the early 1D-convolution sessions is not stored anywhere I
  can read. What survives is: the source files, their run logs, the benchmark text
  files, and a few notes in the project memory.
- So the question list below is **reconstructed in the order the files were created**
  (file timestamps, Nov 20 to Nov 21), not copied word for word from the chat.
  The very first question is reconstructed as "what is a 1D convolution, and how do I
  write the tiled CUDA kernel for it?".
- Every number in this document comes from a run done while writing it, or from a log
  file that is named next to the number. Nothing is made up.
- Code blocks marked **(verified)** were compiled and run while writing this document.
- The Triton part is new: it did not exist in the project before this document.
  It was written, tested and benchmarked on the same GPU.

---

## List of Questions / Topics Covered

1. [What is a 1D convolution?](#1-what-is-a-1d-convolution)
   - The formula, the mask, the radius, ghost cells
   - Convolution versus correlation (does the mask get flipped?)
2. [Two worked numeric examples](#2-two-worked-numeric-examples)
   - Tiny example: Width = 10, mask `[1 2 3 2 1]`
   - Larger example: Width = 24, N = 100..123 (the one used by the Python twins)
3. [The first CUDA kernel: naive version](#3-the-first-cuda-kernel-naive-version)
   - Thread-to-output mapping, grid size, bounds checks
   - Why the mask goes in `__constant__` memory
   - Why this problem is memory bound (arithmetic intensity)
4. [Why tile? Halo cells and shared memory](#4-why-tile-halo-cells-and-shared-memory)
   - What a tile is, what a halo is, and the traffic arithmetic
5. [Strategy 0: the textbook tiled kernel with left halo, center, right halo](#5-strategy-0-the-textbook-tiled-kernel-with-left-halo-center-right-halo)
   - Full code of `1DConvolution_v0.cu`
   - Line-by-line walkthrough and the index proof (why `N_ds[threadIdx.x + j]`)
   - `__syncthreads()` and the ragged last block
   - Real output of the program
6. [The Python twin: thread-by-thread emulation](#6-the-python-twin-thread-by-thread-emulation)
   - Tables for each kernel step, with real excerpts
7. [Naive vs strategy 1 vs strategy 2: first benchmark, and compile-time masks](#7-naive-vs-strategy-1-vs-strategy-2-first-benchmark-and-compile-time-masks)
   - Names used in the early files, runtime mask (rt) vs compile-time mask (ct)
8. [Alternative strategy 1: one uniform load rule for the whole window](#8-alternative-strategy-1-one-uniform-load-rule-for-the-whole-window)
   - Why `TILE_SIZE >= MASK_WIDTH - 1` is required
9. [Alternative strategy 3: tiled plus caching, shared memory holds only the tile](#9-alternative-strategy-3-tiled-plus-caching-shared-memory-holds-only-the-tile)
   - Shared, halo and ghost taps; real debug trace; Python twin tables
10. [Counters and cost model](#10-counters-and-cost-model)
    - Closed-form formulas, checked against software counters
11. [Performance: strategy 1 vs strategy 3, and what the numbers mean](#11-performance-strategy-1-vs-strategy-3-and-what-the-numbers-mean)
12. [Triton: the same problem without threads or shared memory](#12-triton-the-same-problem-without-threads-or-shared-memory)
    - Kernel A (tap loop), kernel B (2D gather), traces, tests, benchmark
13. [CUDA to Triton mapping table](#13-cuda-to-triton-mapping-table)
14. [How the code was tested](#14-how-the-code-was-tested)
15. [Build, run and toolchain notes for this machine](#15-build-run-and-toolchain-notes-for-this-machine)
16. [File inventory, naming map, caveats and ideas for next steps](#16-file-inventory-naming-map-caveats-and-ideas-for-next-steps)
17. [Triton ports of the CUDA strategies (v0, v1 and v2)](#17-triton-ports-of-the-cuda-strategies-v0-v1-and-v2)
    - The three Triton files, their modes, test results, perf tables, counters
18. [Sizes of N, P and N_ds in class Buffers (Triton v0 and v1)](#18-sizes-of-n-p-and-n_ds-in-class-buffers-triton-v0-and-v1)
    - Formulas, a verified tiny example, the memory layout, real-scale sizes, the canaries
19. [Does each block have its own N_ds, or do all blocks share one?](#19-does-each-block-have-its-own-n_ds-or-do-all-blocks-share-one)
    - Private rows in one global array, the halo duplication, what the barrier covers
20. [Triton v2: why only one data load, and why is the P calculation different?](#20-triton-v2-why-only-one-data-load-and-why-is-the-p-calculation-different)
    - Tile-only N_ds, the three-way decision per tap, traces, a debug-print gotcha
21. [CUDA v2: a simple one-file version of alternative strategy 3](#21-cuda-v2-a-simple-one-file-version-of-alternative-strategy-3)
    - Requirements, full kernel, plain counters, debug/test/perf results, mutation check, the runtime-flag lesson
22. [Update: file inventory, naming map and caveats for sections 17 to 21](#22-update-file-inventory-naming-map-and-caveats-for-sections-17-to-21)

---

## 1. What is a 1D convolution?

Given

- an input array `N` with `Width` elements: `N[0] .. N[Width-1]`
- a mask (also called filter or kernel) `M` with `Mask_Width` elements, normally odd
- `radius = Mask_Width / 2` (integer division; for Mask_Width = 5, radius = 2)

the output array `P` also has `Width` elements, and

```
P[i] = sum over j = 0 .. Mask_Width-1 of   N[i - radius + j] * M[j]
```

In words: put the middle of the mask on element `i`, multiply each mask value with the
input value underneath it, add everything up. That sum is `P[i]`.

```
index:      i-2    i-1     i     i+1    i+2
N:          N[i-2] N[i-1] N[i]  N[i+1] N[i+2]
M:          M[0]   M[1]   M[2]  M[3]   M[4]       (Mask_Width = 5, radius = 2)
products:   N[i-2]*M[0] + N[i-1]*M[1] + N[i]*M[2] + N[i+1]*M[3] + N[i+2]*M[4]  = P[i]
```

### Ghost cells (the edges)

Near the ends of the array some taps point outside `[0, Width)`. Those positions are
called **ghost cells** and they are treated as **zero**, so they add nothing:

```
N =        [ g g | 100 101 102 103 ... 122 123 | g g ]      g = ghost = 0
             ^ index -2, -1                       ^ index Width, Width+1
```

All the code in this document uses that rule (also called "same" padding with zeros).

### Convolution versus correlation

Strictly, mathematical convolution flips the mask: `P[i] = sum N[i - j + radius] * M[j]`.
The GPU courses and LeetGPU use the **unflipped** form written above (technically a
cross-correlation, which is also what deep-learning libraries call "convolution").
The two give identical results whenever the mask is symmetric, like `[1 2 3 2 1]`.

Everything below uses the unflipped form, and the CPU reference used by every test
does the same, so all kernels are compared against one definition.

### Quick vocabulary

| Word | Meaning |
|---|---|
| `Width` | number of elements in `N` and in `P` |
| `Mask_Width`, `K` | number of taps in the mask |
| tap | one multiply-add: one mask value times one input value |
| `radius` | `Mask_Width / 2`, how far the mask reaches to each side |
| ghost cell | a position outside `[0, Width)`, value 0 |
| tile | the chunk of outputs one thread block is responsible for |
| halo | the `radius` inputs on each side of a tile that belong to the neighbours |

---

## 2. Two worked numeric examples

### 2.1 Tiny example (used by the strategy 3 debug trace)

```
Width = 10     N = [1 2 3 4 5 6 7 8 9 10]     M = [1 2 3 2 1]     radius = 2
```

By hand, element 0 (taps at N[-2] N[-1] N[0] N[1] N[2]):

```
P[0] = g*1 + g*2 + N[0]*3 + N[1]*2 + N[2]*1
     = 0   + 0   + 1*3    + 2*2    + 3*1      = 3 + 4 + 3 = 10
```

Element 4 (taps at N[2] .. N[6]):

```
P[4] = 3*1 + 4*2 + 5*3 + 6*2 + 7*1 = 3 + 8 + 15 + 12 + 7 = 45
```

Element 9, the last one (taps at N[7] N[8] N[9] g g):

```
P[9] = 8*1 + 9*2 + 10*3 + 0 + 0 = 8 + 18 + 30 = 56
```

Full result (checked by CPU and by all kernels):

```
P = [10 18 27 36 45 54 63 72 70 56]
```

### 2.2 Larger example (used by the Python twins and by `1DConvolution_v0.cu`)

```
Width = 24     N[i] = 100 + i  (so 100 .. 123)     M = [1 2 3 2 1]
blockDim.x = TILE_SIZE = 8     gridDim.x = ceil(24 / 8) = 3 blocks
```

Block ownership of the input (each block "owns" 8 consecutive outputs):

```
i      : 0   1   2   3   4   5   6   7 | 8   9  10  11  12  13  14  15 | 16  17  18  19  20  21  22  23
N[i]   :100 101 102 103 104 105 106 107|108 109 110 111 112 113 114 115 |116 117 118 119 120 121 122 123
block  :         0                      |            1                   |            2
```

Because the data is a straight ramp, every interior output is easy to predict:
sum of mask = 9, centre value = 100 + i, so `P[i] = 9 * (100 + i)` away from the edges.
For i = 10 that is 9 * 110 = 990, and the program prints 990.

Edge values need the ghost rule:

```
P[0]  = 0*1 + 0*2 + 100*3 + 101*2 + 102*1 = 300 + 202 + 102 = 604
P[1]  = 0*1 + 100*2 + 101*3 + 102*2 + 103*1 = 200 + 303 + 204 + 103 = 810
P[22] = 120*1 + 121*2 + 122*3 + 123*2 + 0 = 120 + 242 + 366 + 246 = 974
P[23] = 121*1 + 122*2 + 123*3 + 0 + 0 = 121 + 244 + 369 = 734
```

Complete expected output (every CUDA and Triton program in this document prints this):

```
P = [604 810 918 927 936 945 954 963 972 981 990 999 1008 1017 1026
     1035 1044 1053 1062 1071 1080 1089 974 734]
```

---

## 3. The first CUDA kernel: naive version

### 3.1 Thread-to-output mapping

One thread computes one output element.

```
i = blockIdx.x * blockDim.x + threadIdx.x          // global thread id == output index
number of blocks = ceil(Width / blockDim.x) = (Width + blockDim.x - 1) / blockDim.x
```

The last block may have more threads than there are outputs left (Width is rarely a
multiple of the block size), so the kernel must guard with `if (i >= Width) return;`.

### 3.2 Code (verified)

```cuda
#define TILE_SIZE      64
#define MAX_MASK_WIDTH 33
__constant__ float M[MAX_MASK_WIDTH];     // the mask lives in constant memory

__global__ void conv_naive(const float* N, float* P, int Mask_Width, int Width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Width) return;
    int start = i - Mask_Width / 2;
    float acc = 0.0f;
    for (int j = 0; j < Mask_Width; j++) {
        int src = start + j;
        if (src >= 0 && src < Width) acc += N[src] * M[j];   // ghost cells are skipped
    }
    P[i] = acc;
}
```

Launch:

```cuda
conv_naive<<<(Width + TILE_SIZE - 1) / TILE_SIZE, TILE_SIZE>>>(d_N, d_P, K, Width);
```

### 3.3 Why `__constant__` for the mask?

In a warp, all 32 threads read the **same** `M[j]` at the **same** time (every thread
is at the same loop iteration). Constant memory has a cache with a broadcast path built
for exactly that pattern: one read serves the whole warp. The mask is also tiny and
read-only, which is the other requirement.

The host fills it with `cudaMemcpyToSymbol(M, h_M, K * sizeof(float))`.

### 3.4 Why the problem is memory bound

Per output element:

- work: K multiplies and K adds = 2K flops
- ideal memory traffic: read 4 bytes of N once + write 4 bytes of P once = 8 bytes

```
arithmetic intensity = 2K flops / 8 bytes = K / 4 flops per byte
K = 5   ->  1.25 flops per byte          (this exact number is printed by the perf mode)
K = 31  ->  7.75 flops per byte
```

A GB200 does tens of teraflops per second of fp32 math against a few terabytes per
second of HBM bandwidth, so it needs roughly 10 flops per byte before compute becomes
the limit. Small masks are therefore firmly **bandwidth bound**: the speed limit is "how
fast can I stream N in and P out", which the code measures with a plain copy kernel.
(See section 11 for the measured ceilings.)

The naive kernel reads each input element up to K times, but the repeated reads are
served by L1/L2, so it is often not as slow as it looks (section 7 shows real numbers).

---

## 4. Why tile? Halo cells and shared memory

Neighbouring threads read overlapping inputs. For thread t and thread t+1 the windows
`N[i-r .. i+r]` and `N[i+1-r .. i+1+r]` share all but one element. Shared memory is
a fast, on-chip, programmer-controlled scratchpad that every thread of a block can see.
The tiling idea:

1. The block copies the inputs it needs from global memory into shared memory **once**.
2. `__syncthreads()` so everybody sees the finished copy.
3. Every thread computes from shared memory.

### 4.1 What the block needs

To produce a tile of `TILE_SIZE` outputs, a block needs `TILE_SIZE + Mask_Width - 1`
inputs: its own tile plus `radius` extra elements on each side. Those extra elements
belong to the neighbouring tiles and are called the **halo**.

```
                 left halo        tile (TILE_SIZE elements)        right halo
              <-- radius -->  <-------------------------------->  <-- radius -->
N:        ... [ n n ]         [ t t t t t t t t ]                  [ n n ] ...
                    ^ belongs to the previous block                    ^ belongs to the next block
```

### 4.2 Global-memory read arithmetic

For the textbook layout (tile and both halos staged in shared memory):

```
global reads per block        = TILE_SIZE + Mask_Width - 1      (interior block)
read amplification            = (TILE_SIZE + Mask_Width - 1) / TILE_SIZE
```

| TILE_SIZE | Mask_Width | amplification |
|---|---|---|
| 256 | 5 | 260 / 256 = 1.0156 |
| 256 | 31 | 286 / 256 = 1.1172 |
| 32 | 31 | 62 / 32 = 1.9375 |
| 1024 | 9 | 1032 / 1024 = 1.0078 |

Those four numbers are the "amp" column of the real perf run in section 11, to the
digit (1.016, 1.117, 1.937, 1.008). A tile much bigger than the mask wastes almost
nothing; a tile about as big as the mask nearly doubles the global traffic.

The naive kernel, for comparison, issues about K global read requests per output
(most of them cache hits).

---

## 5. Strategy 0: the textbook tiled kernel with left halo, center, right halo

File: `kernel/cuda/leetgpu/1DConvolution/1DConvolution_v0.cu` (84 lines, the first CUDA file
of the project). It runs the Width = 24 example from section 2.2.

### 5.1 Full code

```cuda
// 1D convolution, "strategy 1": tiled, with halo (ghost) cells loaded into shared memory.
//
// Build & run:  nvcc -O2 -o 1DConvolution_v0 1DConvolution_v0.cu && ./1DConvolution_v0
#include <cstdio>
#include <cuda_runtime.h>

#define TILE_SIZE      8   // == blockDim.x
#define MAX_MASK_WIDTH 5

__constant__ float M[MAX_MASK_WIDTH];

__global__ void convolution_1D_tiled_kernel(const float* N, float* P, int Mask_Width, int Width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float N_ds[TILE_SIZE + MAX_MASK_WIDTH - 1];

    int radius = Mask_Width / 2;

    // 1) left halo: the last `radius` threads fetch the tail of the PREVIOUS block
    int halo_index_left = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (threadIdx.x >= (blockDim.x - radius)) {
        N_ds[threadIdx.x - (blockDim.x - radius)] = (halo_index_left < 0) ? 0.0f : N[halo_index_left];
    }

    // 2) center: every thread loads its own element (bounds-checked for a ragged last block)
    N_ds[radius + threadIdx.x] = (i < Width) ? N[i] : 0.0f;

    // 3) right halo: the first `radius` threads fetch the head of the NEXT block
    int halo_index_right = (blockIdx.x + 1) * blockDim.x + threadIdx.x;
    if (threadIdx.x < radius) {
        N_ds[radius + blockDim.x + threadIdx.x] = (halo_index_right >= Width) ? 0.0f : N[halo_index_right];
    }

    __syncthreads();  // everyone must finish writing N_ds before anyone reads it

    float Pvalue = 0.0f;
    for (int j = 0; j < Mask_Width; j++) {
        Pvalue += N_ds[threadIdx.x + j] * M[j];
    }
    if (i < Width) P[i] = Pvalue;
}

int main() {
    const int Width = 24, Mask_Width = 5;
    float h_N[Width], h_P[Width], h_ref[Width];
    float h_M[Mask_Width] = {1, 2, 3, 2, 1};

    for (int k = 0; k < Width; k++) h_N[k] = 100.0f + k;  // 100 .. 123

    // CPU reference with zero padding at both ends
    const int radius = Mask_Width / 2;
    for (int k = 0; k < Width; k++) {
        float acc = 0.0f;
        for (int j = 0; j < Mask_Width; j++) {
            int src = k - radius + j;
            if (src >= 0 && src < Width) acc += h_N[src] * h_M[j];
        }
        h_ref[k] = acc;
    }

    float *d_N, *d_P;
    cudaMalloc(&d_N, Width * sizeof(float));
    cudaMalloc(&d_P, Width * sizeof(float));
    cudaMemcpy(d_N, h_N, Width * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(M, h_M, Mask_Width * sizeof(float));

    int blocks = (Width + TILE_SIZE - 1) / TILE_SIZE;
    convolution_1D_tiled_kernel<<<blocks, TILE_SIZE>>>(d_N, d_P, Mask_Width, Width);
    cudaMemcpy(h_P, d_P, Width * sizeof(float), cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int k = 0; k < Width; k++) {
        bool ok = h_P[k] == h_ref[k];
        bad += !ok;
        printf("P[%2d] = %8.1f   ref = %8.1f   %s\n", k, h_P[k], h_ref[k], ok ? "ok" : "MISMATCH");
    }
    printf(bad ? "FAILED (%d mismatches)\n" : "PASSED\n", bad);

    cudaFree(d_N);
    cudaFree(d_P);
    return bad != 0;
}
```

(The first comment in the file calls this "strategy 1". In later files this same algorithm
is called "strategy 1" too, and a newer, different one is called "alternative strategy 1".
Section 16 has the naming map. In this document the textbook kernel is called
**halo** or **strategy 0**.)

### 5.2 The shared array layout

```
N_ds index:  0 .. radius-1   |  radius .. radius+TILE_SIZE-1  |  radius+TILE_SIZE .. TILE_SIZE+2*radius-1
             left halo       |  center (the tile itself)      |  right halo
             (radius slots)  |  (TILE_SIZE slots)             |  (radius slots)
```

For TILE_SIZE = 8, radius = 2: 12 slots. For the three blocks of the Width = 24 example:

```
block 0:  N_ds = [   0   0 | 100 101 102 103 104 105 106 107 | 108 109 ]   left = ghost zeros
block 1:  N_ds = [ 106 107 | 108 109 110 111 112 113 114 115 | 116 117 ]
block 2:  N_ds = [ 114 115 | 116 117 118 119 120 121 122 123 |   0   0 ]   right = ghost zeros
```

### 5.3 Which thread loads what

There are three separate load steps. Only some threads take part in the halo ones:

| Step | Which threads | Source in N | Destination in N_ds |
|---|---|---|---|
| left halo | `threadIdx.x >= blockDim.x - radius` (the last 2 threads: 6, 7) | `(blockIdx.x-1)*blockDim.x + threadIdx.x` (tail of the previous tile) | `threadIdx.x - (blockDim.x - radius)` = slots 0, 1 |
| center | all threads | `i` | `radius + threadIdx.x` = slots 2 .. 9 |
| right halo | `threadIdx.x < radius` (the first 2 threads: 0, 1) | `(blockIdx.x+1)*blockDim.x + threadIdx.x` (head of the next tile) | `radius + blockDim.x + threadIdx.x` = slots 10, 11 |

Worked example for block 1 (from the Python twin, STEP 1): thread 6 has
`halo_index_left = (1-1)*8 + 6 = 6`, so it copies `N[6] = 106` into slot `6 - (8-2) = 0`.
Thread 7 copies `N[7] = 107` into slot 1. For block 0 the left index is negative
(-2, -1), so those two slots become 0: ghost cells.

Right side for block 2: thread 0 has `halo_index_right = 3*8 + 0 = 24 >= Width`, so slot 10
becomes 0; thread 1 gives index 25, slot 11 becomes 0.

### 5.4 Why the compute loop reads `N_ds[threadIdx.x + j]` (index proof)

Slot `s` of the shared array holds `N[blockIdx.x * blockDim.x + s - radius]`
(check: slot `radius` holds the first element of the tile).

Thread `t` needs the input at index `i - radius + j = blockIdx.x*blockDim.x + t - radius + j`.
That input is in slot `s = t + j`. So thread `t` simply reads slots `t .. t+Mask_Width-1`,
a sliding window, with no branches and no bounds checks in the hot loop. All the
ghost-cell logic was paid for once, during the load.

### 5.5 `__syncthreads()` and the ragged last block

- `__syncthreads()` is a barrier for the whole block. The shared array is written by
  many different threads (thread 6 writes slot 0, thread 0 writes slot 10 ...), so
  nobody may read it before **all** writes are done. Without the barrier a thread could
  read a slot that has not been written yet (a read-after-write race).
- Every thread of the block must reach the barrier, so the loads are written as
  conditional **stores** and the barrier sits outside every `if`.
- The center load has `(i < Width) ? N[i] : 0` because in the last block some
  threads have `i >= Width` (Width not a multiple of the block size). Without the guard
  they would read past the end of `N`.
- The final store has `if (i < Width)` for the same reason with `P`.
- Requirement of this layout: `TILE_SIZE >= radius`, otherwise a thread index cannot
  cover all halo slots with one thread per slot.
- The shared array is sized with `MAX_MASK_WIDTH` (compile time), but the loops use the
  runtime `Mask_Width`. Any mask up to MAX_MASK_WIDTH works with the same array.

### 5.6 Real output (compiled and run while writing this document, GB200)

```
P[ 0] =    604.0   ref =    604.0   ok
P[ 1] =    810.0   ref =    810.0   ok
P[ 2] =    918.0   ref =    918.0   ok
...
P[21] =   1089.0   ref =   1089.0   ok
P[22] =    974.0   ref =    974.0   ok
P[23] =    734.0   ref =    734.0   ok
PASSED
```

---

## 6. The Python twin: thread-by-thread emulation

File: `1DConvolution_v0.py` (270 lines, no GPU needed). It replays the CUDA kernel in plain
Python, one thread at a time, for the same Width = 24 example, and prints every
variable. Run: `python3 1DConvolution_v0.py`.

The key design point: `run_block()` executes each kernel step for **all** threads of a block
before it moves to the next step. That is exactly what `__syncthreads()` guarantees on a
real GPU, so the emulation can never show a result the GPU could not produce.

The report has three parts:

- **Part A, fixed values**: a constants table (`gridDim.x` = 3, `blockDim.x` = 8,
  `TILE_SIZE` = 8, `Width` = 24, `Mask_Width` = 5, `radius` = 2,
  `blockDim.x - radius` = 6, `N_ds size` = 12), the input array with its block row, and the mask.
- **Part B, one table per kernel step** (STEP 0 .. STEP 5, listed below).
- **Part C, results**: `P[i]` next to the CPU reference with `ok` marks. Ends with `PASSED`.

| Step | What the table shows | Columns |
|---|---|---|
| STEP 0 | per-thread setup | `blockIdx.x`, `threadIdx.x`, `i`, `halo_index_left`, `halo_index_right` |
| STEP 1 | left halo | the condition, the source index, the value, the destination slot |
| STEP 2 | center | `i < Width`, `N[i]`, destination slot `radius + threadIdx.x` |
| STEP 3 | right halo | same as STEP 1 for the right side |
| STEP 4 | convolution loop, one row per (thread, j) | `threadIdx.x + j`, `N_ds[...]`, `M[j]`, the product, `Pvalue` before and after |
| STEP 5 | the store | `i < Width`, `Pvalue`, `P[i]` |

Excerpts from `python3 1DConvolution_v0.py`. Some columns are dropped and the headers are
shortened so the tables fit here; every value shown is the real one.

STEP 0, first rows (block 0):

```
| blockIdx.x | threadIdx.x |  i   | halo_index_left | halo_index_right |
|     0      |      0      |  0   |        -8       |        8         |
|     0      |      1      |  1   |        -7       |        9         |
|     0      |      2      |  2   |        -6       |        10        |
```

STEP 1, left halo, block 1 (only threads 6 and 7 do anything; "-" means not applicable):

```
| blockIdx.x | threadIdx.x | halo_index_left | threadIdx.x >= blockDim.x - radius | N[halo_index_left] | slot |
|     1      |      5      |        5        |       False       |         -          |   -  |
|     1      |      6      |        6        |       True        |        106         |   0  |
|     1      |      7      |        7        |       True        |        107         |   1  |
```

For block 0, threads 6 and 7 show
`halo_index_left` = -2 and -1, the condition `halo_index_left < 0` is True, and the
stored value is 0.

STEP 4, thread 0 of block 0 (the five taps of `P[0]`):

```
| j | threadIdx.x + j | N_ds[threadIdx.x + j] | M[j] | product | Pvalue before | Pvalue after |
| 0 |        0        |           0           |  1   |    0    |       0       |      0       |
| 1 |        1        |           0           |  2   |    0    |       0       |      0       |
| 2 |        2        |          100          |  3   |   300   |       0       |     300      |
| 3 |        3        |          101          |  2   |   202   |      300      |     502      |
| 4 |        4        |          102          |  1   |   102   |      502      |     604      |
```

Slots 0 and 1 hold the left ghost zeros, so the first two taps add nothing, and the
last value, 604, is `P[0]`. That is the same 604 computed by hand in section 2.2.

STEP 5 ends with all 24 rows equal to the reference, for example block 1:
`972 981 990 999 1008 1017 1026 1035`.

---

## 7. Naive vs strategy 1 vs strategy 2: first benchmark, and compile-time masks

Files: `1DConvolution_v3.cu` (three kernels, correctness suite, benchmark; Nov 20 18:08) and
`1DConvolution_v4.cu` (adds the ct/rt comparison; Nov 20 18:18). Their output was saved in
`bench_v1.txt` and `bench_v2.txt`. (The version numbers inside the files are older than the
file names: v3.cu calls itself "v1" and v4.cu calls itself "v2".)

Three kernels, all in `conv1d_all.cu` of this document (section 14.1):

| Name in these files | Algorithm | Shared memory | Name in this document |
|---|---|---|---|
| naive | every thread reads K inputs from global memory | none | naive |
| strategy1 | tile and both halos in shared memory | `TILE_SIZE + MAX_MASK_WIDTH - 1` floats | halo (strategy 0) |
| strategy2 | tile in shared memory, halo taps read from global memory | `TILE_SIZE` floats | cache (strategy 3, see section 9) |

### 7.1 First result: `bench_v1.txt` (TILE_SIZE = 256, Width = 2^26, GB200)

Correctness: 105/105 checks passed (7 widths x 5 masks x 3 kernels, including 1, 7, 255, 256,
257, 1000 and 2^20 + 13 elements). D2D memcpy ceiling: 0.082 ms (6514 GB/s).
Each kernel shows milliseconds and GB/s of ideal traffic (read N once, write P once):

| mask | naive ms | naive GB/s | strategy1 ms | strategy1 GB/s | strategy2 ms | strategy2 GB/s |
|---|---|---|---|---|---|---|
| 3 | 0.242 | 2219 | 0.254 | 2114 | 0.295 | 1818 |
| 5 | 0.235 | 2280 | 0.266 | 2020 | 0.382 | 1404 |
| 9 | 0.322 | 1667 | 0.398 | 1350 | 0.590 | 910 |
| 15 | 0.423 | 1270 | 0.349 | 1538 | 0.665 | 807 |
| 31 | 0.690 | 778 | 0.430 | 1250 | 1.176 | 456 |

What it says:

- For small masks the **naive kernel is as fast as, or faster than, the tiled ones**. The
  repeated reads hit L1/L2, and the tiled kernels pay for `__syncthreads()`, extra
  loads and extra shared-memory traffic.
- Tiling starts to win only for big masks (K = 15 and K = 31): at K = 31 strategy 1 is
  1.6x faster than naive (0.430 ms against 0.690 ms).
- strategy 2 (tile + global halo) was the slowest in this first run at every mask size.

### 7.2 Runtime mask width (rt) vs compile-time mask width (ct)

In `1DConvolution_v4.cu` every kernel is a template on the mask width `MW`:

```cuda
template <int MW>
__device__ __forceinline__ int resolve_mask_width(int runtime_value) { return MW ? MW : runtime_value; }

template <int MW>
__global__ void conv_naive(const float* N, float* P, int Mask_Width, int Width) {
    const int mask_w = resolve_mask_width<MW>(Mask_Width);   // MW == 0 means: use the runtime value
    ...
#pragma unroll
    for (int j = 0; j < mask_w; j++) { ... }                 // with MW > 0 the loop fully unrolls
}
```

- **rt** (`MW = 0`): the trip count is only known at run time; the compiler cannot unroll.
- **ct** (`MW = 5`, `9`, ...): the trip count is a compile-time constant, so the loop
  unrolls completely, `M[j]` addresses become constants, and the compiler can overlap the loads.

Result (`bench_v2.txt`; each cell is ms and the percent of the speed of a plain
1-float-per-thread copy kernel, which took 0.180 ms = 2977 GB/s, while a float4 copy took
0.082 ms = 6556 GB/s). Correctness: 210/210.

| mask | naive rt | naive ct | strategy1 rt | strategy1 ct | strategy2 rt | strategy2 ct |
|---|---|---|---|---|---|---|
| 3 | 0.242 (74%) | 0.191 (95%) | 0.253 (71%) | 0.256 (71%) | 0.336 (54%) | 0.329 (55%) |
| 5 | 0.277 (65%) | 0.235 (77%) | 0.355 (51%) | 0.265 (68%) | 0.382 (47%) | 0.313 (58%) |
| 9 | 0.318 (57%) | 0.238 (76%) | 0.303 (60%) | 0.274 (66%) | 0.482 (37%) | 0.404 (45%) |
| 15 | 0.375 (48%) | 0.266 (68%) | 0.307 (59%) | 0.264 (68%) | 0.590 (31%) | 0.473 (38%) |
| 31 | 0.615 (29%) | 0.477 (38%) | 0.394 (46%) | 0.339 (53%) | 1.029 (18%) | 0.900 (20%) |

Lesson: a compile-time mask width helps most cells (naive at K = 31: 0.615 to 0.477 ms;
strategy 1 at K = 5: 0.355 to 0.265 ms), though not all of them (strategy 1 at K = 3 is
0.253 against 0.256, a tie, and run-to-run noise is of that size). Only the `naive/ct` column gets within 5% of a
plain copy (K = 3, 95%), which tells you that for tiny masks the kernel is a copy with a bit
of arithmetic, and that extra machinery cannot make it faster than the copy.
The later one-file programs (sections 8 and 9) take `TILE_SIZE` and `MASK_WIDTH` as
template parameters for this reason.

---

## 8. Alternative strategy 1: one uniform load rule for the whole window

File: `1DConvolution_v1.cu` (662 lines: debug, tests, perf in one file) with the Python twin
`1DConvolution_v1.py`.

The textbook kernel (section 5) has three different load steps (left halo, center, right
halo), each with its own `if` and its own index formula. The alternative loads the **whole
window** with the same rule for every slot, so there is no separate left/right code.

### 8.1 The idea

A block needs `TILE_SIZE + MASK_WIDTH - 1` inputs, starting `radius` elements **before**
its tile. Define the window:

```
window slot s   <-->   N[ blockIdx.x * TILE_SIZE + s - radius ]      s = 0 .. TILE_SIZE + MASK_WIDTH - 2
```

The same layout as the textbook kernel (left halo, center, right halo are just parts of
this window), but filled differently:

```
load 1 (ALL threads):  thread t loads slot t           (slots 0 .. TILE_SIZE-1)
    start = i - radius;   N_ds[t] = (0 <= start < Width) ? N[start] : 0

load 2 (SOME threads): the first MASK_WIDTH-1 threads load one more slot, TILE_SIZE slots to the right
    if (t < MASK_WIDTH - 1) { start += TILE_SIZE;  N_ds[t + TILE_SIZE] = (start < Width) ? N[start] : 0 }

__syncthreads()

compute: Pvalue = sum over j of N_ds[t + j] * M[j]       (same sliding window as before)
```

Code (verified, kernel `conv_window` in `conv1d_all.cu`):

```cuda
__global__ void conv_window(const float* N, float* P, int Mask_Width, int Width) {
    __shared__ float N_ds[TILE_SIZE + MAX_MASK_WIDTH - 1];
    int t      = threadIdx.x;
    int i      = blockIdx.x * blockDim.x + t;
    int radius = Mask_Width / 2;

    int start = i - radius;                                   // load 1: every thread, slot t
    N_ds[t] = (0 <= start && start < Width) ? N[start] : 0.0f;

    if (t < Mask_Width - 1) {                                 // load 2: first K-1 threads, slot t + TILE_SIZE
        start += TILE_SIZE;
        N_ds[t + TILE_SIZE] = (start < Width) ? N[start] : 0.0f;   // start >= 0 is guaranteed here
    }
    __syncthreads();

    float acc = 0.0f;
    for (int j = 0; j < Mask_Width; j++) acc += N_ds[t + j] * M[j];
    if (i < Width) P[i] = acc;
}
```

### 8.2 Why it is correct

- Load 1, slot `t`: its source index is `blockIdx.x*TILE_SIZE + t - radius = i - radius = start`. OK.
- Load 2, slot `t + TILE_SIZE`: source is `blockIdx.x*TILE_SIZE + t + TILE_SIZE - radius = start + TILE_SIZE`. OK.
- Coverage: the window has `TILE_SIZE + MASK_WIDTH - 1` slots; load 1 fills `TILE_SIZE`; that
  leaves `MASK_WIDTH - 1` slots, one per thread for threads `0 .. MASK_WIDTH-2`.
  This works only if there are enough threads: **TILE_SIZE >= MASK_WIDTH - 1**. It is
  checked with a `static_assert` in the file.
- Why load 2 only tests `start < Width` and not `0 <= start`: its start is
  `i - radius + TILE_SIZE >= TILE_SIZE - radius >= 0` whenever `TILE_SIZE >= radius`,
  and the requirement above (`TILE_SIZE >= 2*radius`) implies that.

### 8.3 Worked example (TILE_SIZE = 4, MASK_WIDTH = 5, Width = 10, the tiny example)

```
block 0: window = N[-2..5] = [0 0 1 2 | 3 4 5 6]       first 4 from load 1, last 4 from load 2
block 1: window = N[2..9]  = [3 4 5 6 | 7 8 9 10]
block 2: window = N[6..13] = [7 8 9 10 | 0 0 0 0]      right ghosts: start >= Width

thread t of block 0 sums slots t .. t+4:
   P[0] = 0*1 + 0*2 + 1*3 + 2*2 + 3*1 = 10     P[1] = 18   P[2] = 27   P[3] = 36
block 1:  P[4..7] = 45 54 63 72           block 2:  P[8] = 70, P[9] = 56  (threads 10, 11 compute but do not store)
```

Exact expected counters for this case (the debug mode checks measured against these):
`global loads 18, ghost fills 6, shared stores 24, shared loads 60, FMAs 60, global stores 10`.
(3 blocks x 8 slots = 24 stores; 6 of the slots are ghosts, so 18 are real loads.)

### 8.4 Textbook halo vs window

| | halo (section 5) | window (this section) |
|---|---|---|
| load steps | 3 (left, center, right) | 2 (all threads, then some threads) |
| index formulas | 3 | 1 (plus `+ TILE_SIZE`) |
| requirement | `TILE_SIZE >= radius` | `TILE_SIZE >= MASK_WIDTH - 1` (= 2*radius) |
| shared memory | `TILE_SIZE + MAX_MASK_WIDTH - 1` floats | the same |
| global loads per interior block | `TILE_SIZE + MASK_WIDTH - 1` | the same |
| result | identical | identical |

Both give bit-identical output in all 140 checks of `conv1d_all.cu`.

---

## 9. Alternative strategy 3: tiled plus caching, shared memory holds only the tile

File: `1DConvolution_v2.cu` (703 lines: debug, tests, perf and software counters in one file)
with the Python twin `1DConvolution_v2.py` (it was first written as `1DConvolutio_v2.py`,
spelled exactly as in the original request; the file in the folder now has the "n").
The kernel follows the pseudo-code you pasted; the Box link in the request could not be
opened, so the pseudo-code in the chat was the only specification.

### 9.1 The idea

Strategy 1 and the textbook kernel store the tile **plus both halos** in shared memory.
Strategy 3 keeps shared memory at exactly `TILE_SIZE` slots and lets the hardware caches
handle the halo:

```
load (ALL threads, one rule):   N_ds[t] = N[i]                    i = blockIdx.x * blockDim.x + t
__syncthreads()                 every slot is written before anyone reads
compute: for each tap j, the source index is   N_index = i - radius + j
   * N_index outside [0, Width)            -> ghost cell, contributes nothing: skip
   * N_index inside THIS tile             -> shared memory:  N_ds[t - radius + j]   (== N_index - tile_start)
   * N_index inside Width but in a
     NEIGHBOUR tile (the halo)            -> global memory:  N[N_index]
```

Why is reading the halo from global memory acceptable? The neighbouring block loaded those
very elements into **its** tile a moment ago, so they are very likely still in L2 and often
in L1. That is the "cache" in the name. The price: halo taps are slower than shared taps,
and the tap loop needs a branch per tap.

Benefit: **no constraint** between tile and mask size. A halo tap simply reads global
memory, even if it lies several tiles away. The tests include a mask of 33 taps (radius 16)
with a tile of 8 elements, a shape that strategy 1 cannot do.

### 9.2 Code (verified, kernel `conv_cache` in `conv1d_all.cu`)

```cuda
__global__ void conv_cache(const float* N, float* P, int Mask_Width, int Width) {
    __shared__ float N_ds[TILE_SIZE];                         // just the tile, no halo slots
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    N_ds[t] = (i < Width) ? N[i] : 0.0f;
    __syncthreads();

    int tile_start = blockIdx.x * blockDim.x;
    int tile_end   = tile_start + blockDim.x;
    int start      = i - Mask_Width / 2;

    float acc = 0.0f;
    for (int j = 0; j < Mask_Width; j++) {
        int src = start + j;
        if (src < 0 || src >= Width) continue;                // ghost cell contributes nothing
        float v = (src >= tile_start && src < tile_end) ? N_ds[src - tile_start]   // shared
                                                        : N[src];                  // halo: global (L1/L2)
        acc += v * M[j];
    }
    if (i < Width) P[i] = acc;
}
```

In the 703-line file the same logic uses the pseudo-code's names
(`This_tile_start_point`, `Next_tile_start_point`, `N_start_point`, `N_index`) and is
wrapped in template flags for debug printing and counters.

### 9.3 Two deviations from the pseudo-code (both bounds guards)

The pseudo-code reads `N[i]` and stores `P[i]` without a guard. In the ragged last block
(Width not a multiple of TILE_SIZE) both would run past the end of the arrays:

1. load: `N_ds[t] = (i < Width) ? N[i] : 0` (the zero is never used: taps with
   `N_index >= Width` are skipped anyway).
2. store: `if (i < Width) P[i] = Pvalue`.

The tests put a poisoned canary after `P` to prove guard 2 works.

### 9.4 Real debug trace (case 1: TILE_SIZE = 4, MASK_WIDTH = 5, Width = 10)

Output of `./1DConvolution_v2 debug`, compiled and run while writing this document. Thread 0
of block 1 (`i = 4`) has `N_index = 2, 3, 4, 5, 6`, so its first two taps are halo and the
last three are shared. The debug mode prints taps in loop order (every thread's tap for
`j = 0`, then for `j = 1`, ...), so the five lines of one thread are spread out; collected:

```
  tap t=0 j=0: N_index= 2  HALO   N   [ 2]=  3.0 * M[0]= 1.0 =   3.0
  tap t=0 j=1: N_index= 3  HALO   N   [ 3]=  4.0 * M[1]= 2.0 =   8.0
  tap t=0 j=2: N_index= 4  SHARED N_ds[ 0]=  5.0 * M[2]= 3.0 =  15.0
  tap t=0 j=3: N_index= 5  SHARED N_ds[ 1]=  6.0 * M[3]= 2.0 =  12.0
  tap t=0 j=4: N_index= 6  SHARED N_ds[ 2]=  7.0 * M[4]= 1.0 =   7.0     Pvalue 38.0 -> 45.0    => P[4] = 45
```

(A running sum: 3, 11, 26, 38, 45.) The last block (block 2, tile N[8..11], only 8 and 9 are
real) shows all three kinds of tap:

```
  load    t=0: i= 8  (i<Width)=yes -> N_ds[0] =   9.0 (N[i])
  load    t=1: i= 9  (i<Width)=yes -> N_ds[1] =  10.0 (N[i])
  load    t=2: i=10  (i<Width)=no  -> N_ds[2] =   0.0 (ghost 0)
  load    t=3: i=11  (i<Width)=no  -> N_ds[3] =   0.0 (ghost 0)
  tap     t=0 j=0: N_index= 6  HALO   N   [ 6]=  7.0 * M[0]= 1.0 =     7.0   Pvalue     0.0 ->     7.0
  tap     t=2 j=0: N_index= 8  SHARED N_ds[ 0]=  9.0 * M[0]= 1.0 =     9.0   Pvalue     0.0 ->     9.0
  tap     t=3 j=1: N_index=10  GHOST  (outside [0,Width)) -> skipped
  tap     t=0 j=4: N_index=10  GHOST  (outside [0,Width)) -> skipped
  store   t=0: i= 8  (i<Width)=yes -> P[i] written
  store   t=2: i=10  (i<Width)=no  -> NOT written
```

and the result section ends with `P[8] = 70.0 cpu = 70.0 ok`, `P[9] = 56.0 cpu = 56.0 ok`,
`debug case PASSED`. There are four debug cases (this one, a radius-1 case with Width = 11,
a single-element case, and the Width = 24 example, whose output must equal the Python twin).

### 9.5 The Python twin `1DConvolution_v2.py`

Same three-part report as in section 6, but for this kernel. Tables:

- **Part A:** constants (`gridDim.x` = 3, `blockDim.x` = 8, `TILE_WIDTH` = 8, `Width` = 24,
  `Mask_Width` = 5, `radius` = 2), a tile-boundary table (block 0 covers 0..8, block 1
  covers 8..16, block 2 covers 16..24), the 24 input values with their block row, the mask.
- **Part B:** Step 1 the load (`i`, `N[i]`, `N_ds[threadIdx.x]`), then a snapshot of `N_ds`
  after the barrier (the tile only, no halo), Step 2 the per-thread variables (`radius`,
  `This_tile_start_point`, `Next_tile_start_point`, `N_start_point`), Step 3 the loop with one
  row per (thread, j) pair, 120 rows in total, Step 4 the store.
- **Part C:** each thread's `P[i]` next to the reference, plus a count of where the taps
  came from.

The loop table has 17 columns (about 190 characters wide, so use a wide terminal): the
indices, two yes/no decisions (inside Width? inside the tile?), the **source** (shared
`N_ds`, global `N`, or skip), and the arithmetic. A rule line separates threads.
Thread 0 of block 0:

```
j=0  N_index=-2  no   skip (ghost)                                  Pvalue 0   -> 0
j=1  N_index=-1  no   skip (ghost)                                  Pvalue 0   -> 0
j=2  N_index= 0  yes  shared N_ds  N_ds[0]=100 * M[2]=3 = 300       Pvalue 0   -> 300
j=3  N_index= 1  yes  shared N_ds  N_ds[1]=101 * M[3]=2 = 202       Pvalue 300 -> 502
j=4  N_index= 2  yes  shared N_ds  N_ds[2]=102 * M[4]=1 = 102       Pvalue 502 -> 604   => P[0] = 604
```

Thread 7 of block 0 reads two cells from global memory, because `N[8]` and `N[9]` belong
to block 1. Totals over the 24 threads: **102 taps from shared memory, 12 from the halo,
6 ghosts, 102 + 12 + 6 = 120 = 24 x 5.** The ghosts: 3 at the left end (thread 0 has two,
thread 1 has one) and 3 at the right end. The 12 halo taps: block 0 has 3 (right side
only), block 1 has 6 (both sides, radius * (radius + 1) = 6), block 2 has 3 (left side only).
These counts equal those of the CUDA debug case with the same input, and `P` is identical.
The twin emulates the kernel text exactly, with no bounds guards, because Width = 24 is a
multiple of blockDim.x = 8 and the guards would never fire.

The mask `[1 2 3 2 1]` was not given in the request; it was chosen to be symmetric.

---

## 10. Counters and cost model

The 703-line CUDA file counts what happens, per tap, with software counters (each thread
keeps a private tally and adds it with `atomicAdd` once at the end; with the counter flag
off the code is compiled away). The counts are compared with a closed-form model
(`model_counts`, O(K) work per block), and the program fails if any counter differs.

### 10.1 Formulas (plain text)

For an **interior** block with `TILE_SIZE = T >= radius = r` and `Mask_Width = K = 2r + 1`:

```
strategy 3 (cache)
  tile loads (global -> shared)      = T
  shared stores                      = T
  halo loads (global, inside taps)   = r * (r + 1)
  shared loads (taps)                = T*K - r*(r + 1)
  FMAs                               = T*K
  global-read requests per element   = (T + r*(r + 1)) / T = 1 + r*(r + 1)/T

strategy 1 / textbook (halo, window)
  global loads            = T + K - 1
  shared stores           = T + K - 1
  shared loads = FMAs     = T*K
  global-read requests per element = (T + K - 1) / T
```

Why `r*(r+1)` halo taps: on the left, thread `t` (for `t < r`) has `r - t` taps that fall
before the tile, so the left side has `r + (r-1) + ... + 1 = r*(r+1)/2` taps, and the right side
has the same, total `r*(r+1)`. The general closed form in the code also covers ghost
edges, ragged tiles, and `r > T`.

### 10.2 Check against the debug case (T = 4, K = 5, Width = 10)

| counter | strategy 3 | how it comes about |
|---|---|---|
| tile loads | 10 | 10 real elements |
| tile ghost fills | 2 | threads 10 and 11 of the last block |
| shared stores | 12 | 3 blocks x 4 |
| shared loads (taps) | 35 | |
| global halo loads | 12 | 6 for block 1, 3 for block 0, 3 for block 2 |
| ghost skips | 13 | 3 at the left end, 10 at the right (threads 8..11; threads 10 and 11 are pad threads) |
| FMAs | 47 | 35 + 12 = 47 = 12 threads x 5 taps - 13 ghost skips |
| global stores | 10 | only i < Width |

### 10.3 Measured vs model on the big case (perf run, T = 256, K = 5, Width = 2^26)

```
    counter                          measured            model
    tile loads (N->N_ds)             67108864         67108864
    tile ghost (i>=Width)                   0                0
    shared stores                    67108864         67108864
    shared loads (tap)              333971456        333971456
    global halo loads (tap)           1572858          1572858
    ghost skips (tap)                       6                6
    FMAs executed                   335544314        335544314
    global stores (P)                67108864         67108864
    global-read requests per element = (tile loads + halo loads) / Width = 1.0234   (ideal 1.0)
    taps served from shared memory = 99.5%   from global halo = 0.5%
```

Measured and model agree exactly. `1 + 6/256 = 1.0234` matches the printed 1.0234. The
naive count of `Width * K` is 335544320; the kernel executes 335544314, the difference
being the 6 ghost skips.

A software counter counts **requests**, not cache hits; the hit rates of L1 and L2 need
Nsight Compute, which does not work on this machine (section 15).

---

## 11. Performance: strategy 1 vs strategy 3, and what the numbers mean

GB200, 152 SMs, L2 129 MB, `Width = 2^26` floats (256 MB per array, 537 MB ideal traffic),
CUDA events, 10 warm-up runs and 30 timed runs, median. Both programs were run while writing
this document. Reference ceilings from the same runs:

| baseline | time | bandwidth |
|---|---|---|
| D2D `cudaMemcpy` | 0.0840 ms | 6389 GB/s |
| plain copy kernel, 1 float per thread | 0.1821 ms | 2948 GB/s |
| plain copy kernel, 1 float4 per thread | 0.0821 ms | 6541 GB/s |

The 1-float-per-thread copy is the realistic ceiling for these kernels: they also move one
float per thread and do no vector loads.

| TILE / MASK | | strategy 1 (halo/window) | strategy 3 (cache) |
|---|---|---|---|
| 256 / 5 | time | 0.2477 ms | 0.2902 ms |
| | bandwidth | 2167 GB/s | 1850 GB/s |
| | GFLOP/s | 2709 | 2312 |
| | global reads per element | 1.016 | 1.023 |
| | registers | 16 | 10 |
| 256 / 9 | time | 0.2558 ms | 0.3664 ms |
| | bandwidth | 2098 GB/s | 1465 GB/s |
| | global reads per element | 1.031 | 1.078 |
| | registers | 22 | 10 |
| 256 / 31 | time | 0.3404 ms | 0.9605 ms |
| | bandwidth | 1577 GB/s | 559 GB/s |
| | GFLOP/s | 12223 | 4332 |
| | global reads per element | 1.117 | 1.937 |
| | registers | 23 | 18 |
| 32 / 31 (tile about as big as the mask) | time | 1.1021 ms | 1.7028 ms |
| | bandwidth | 487 GB/s | 315 GB/s |
| | global reads per element | 1.937 | 8.500 |
| | occupancy | 50% | 50% |
| 1024 / 9 | time | 0.3031 ms | 0.4240 ms |
| | bandwidth | 1771 GB/s | 1266 GB/s |
| | global reads per element | 1.008 | 1.020 |

Every "global reads per element" number equals the formula of section 10 (for example
`1 + 15*16/32 = 8.5` for strategy 3 at 32 / 31, and `(32 + 30)/32 = 1.9375` for strategy 1).

### 11.1 What the numbers say

- **Strategy 1 beats strategy 3 in every case**, by 1.17x at K = 5 and by 2.8x at K = 31
  (0.3404 against 0.9605 ms). In the first benchmark (section 7) the "strategy 2"
  kernel, which is the same algorithm as strategy 3, was also the slowest.
- **Small masks**: at K = 5 strategy 1 reaches 74 percent and strategy 3 reaches 63 percent
  of the speed of the plain copy kernel (0.1821 ms), so both are bandwidth bound. Strategy 3
  has fewer registers (10 against 16), but that does not help when memory is the limit.
- **Large masks** (K = 31): strategy 1 reaches 12 TFLOP/s and is clearly doing more useful
  work per byte, while strategy 3 stays at 4.3 TFLOP/s.
- **Tile about as big as the mask** (32 / 31): both are slow, because the halo is as large as
  the tile. Strategy 1 loads each input about 1.9 times; strategy 3 issues 8.5 global read
  requests per element. Occupancy also drops to 50 percent.
- **Larger tile (1024 / 9)** is slower than 256 / 9 for both strategies (0.3031 against
  0.2558 ms for strategy 1). I did not investigate why.

### 11.2 Why is strategy 3 slower? (a hypothesis, not a measurement)

The tap loop of strategy 3 has a branch per tap (ghost? in tile? else global), the
address arithmetic has to be done for every tap, and the halo taps are global loads **inside**
a loop whose accumulation depends on the previous iteration, so the load latency is exposed
at tile edges. Warps whose lanes take different branches at the tile edge run both paths.
Strategy 1 pays its irregular work once, in the load phase, and then runs a branch-free
loop over shared memory.

I could not confirm any of this with hardware counters (Nsight Compute hangs on this
machine), so treat it as the most likely explanation, not as a result.

The strategy-3 kernel is still the right choice when `Mask_Width - 1 > TILE_SIZE`, where
strategy 1 cannot run at all.

---

## 12. Triton: the same problem without threads or shared memory

This part is new: there was no Triton 1D convolution in the project before. The code below
was written, tested (132/132 checks) and benchmarked on the same GB200 (Triton 3.8.0,
PyTorch 2.14.0+cu130). Save it as `conv1d_triton_demo.py` to run it.

### 12.1 How Triton thinks differently

| CUDA | Triton |
|---|---|
| you write what **one thread** does | you write what **one program** (a block) does, on whole vectors |
| `threadIdx.x` picks the element | `tl.arange(0, BLOCK)` is a vector of all lanes at once |
| `blockIdx.x` | `tl.program_id(0)` |
| `if (i < Width)` per thread | a boolean **mask** vector on `tl.load` / `tl.store` |
| ghost cell: `(cond) ? N[idx] : 0` | `tl.load(ptr, mask=cond, other=0.0)` |
| `__shared__`, `__syncthreads()` | **not available**: the compiler decides about shared memory |
| `__constant__ float M[]` | an ordinary pointer; the loaded scalar is the same for all lanes |
| template parameters, `static_assert` | `tl.constexpr` arguments |

Consequence: **the textbook and window strategies (sections 5 and 8) cannot be written in
Triton**, because they explicitly stage data in shared memory. Triton only lets you write
the strategy-3 idea ("just read global memory, let L1/L2 do the reuse") and leave the rest
to the compiler. Kernel A is exactly that.

### 12.2 Full code (verified)

```python
"""1D convolution in Triton: two kernels + correctness + tiny benchmark.

P[i] = sum_{j=0}^{K-1} N[i - radius + j] * M[j],   zeros outside [0, Width)

Run:  python conv1d_triton_demo.py
"""
import torch
import triton
import triton.language as tl
import triton.testing


# ---------------------------------------------------------------- kernel A
@triton.jit
def conv1d_tap_loop_kernel(
    N_ptr, M_ptr, P_ptr,
    Width, Mask_Width,            # runtime ints
    BLOCK: tl.constexpr,          # outputs per program (the "tile")
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)          # output indices of this tile
    radius = Mask_Width // 2
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in range(0, Mask_Width):                 # one tap per iteration
        src = i - radius + j                       # source index of tap j
        x = tl.load(N_ptr + src, mask=(src >= 0) & (src < Width), other=0.0)  # ghost = 0
        acc += x * tl.load(M_ptr + j)              # scalar mask value, same for all lanes
    tl.store(P_ptr + i, acc, mask=i < Width)


# ---------------------------------------------------------------- kernel B
@triton.jit
def conv1d_2d_gather_kernel(
    N_ptr, M_ptr, P_ptr,
    Width, Mask_Width,
    BLOCK: tl.constexpr,          # outputs per program
    MASK_PAD: tl.constexpr,       # Mask_Width rounded up to a power of two
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)          # [BLOCK]
    j = tl.arange(0, MASK_PAD)                     # [MASK_PAD]
    radius = Mask_Width // 2
    src = i[:, None] - radius + j[None, :]         # [BLOCK, MASK_PAD] all source indices at once
    ok = (src >= 0) & (src < Width) & (j[None, :] < Mask_Width)
    x = tl.load(N_ptr + src, mask=ok, other=0.0)   # [BLOCK, MASK_PAD]
    m = tl.load(M_ptr + j, mask=j < Mask_Width, other=0.0)   # [MASK_PAD]
    acc = tl.sum(x * m[None, :], axis=1)           # reduce over taps -> [BLOCK]
    tl.store(P_ptr + i, acc, mask=i < Width)


# ---------------------------------------------------------------- host side
def conv1d_tap_loop(N, M, BLOCK=256):
    P = torch.empty_like(N)
    grid = (triton.cdiv(N.numel(), BLOCK),)
    conv1d_tap_loop_kernel[grid](N, M, P, N.numel(), M.numel(), BLOCK=BLOCK)
    return P


def conv1d_2d_gather(N, M, BLOCK=128):
    P = torch.empty_like(N)
    grid = (triton.cdiv(N.numel(), BLOCK),)
    conv1d_2d_gather_kernel[grid](N, M, P, N.numel(), M.numel(),
                                  BLOCK=BLOCK, MASK_PAD=triton.next_power_of_2(M.numel()))
    return P


def reference(N, M):
    """float64 reference: zero padding, correlation (no mask flip)."""
    K = M.numel()
    out = torch.nn.functional.conv1d(N.double().view(1, 1, -1), M.double().view(1, 1, -1),
                                     padding=K // 2)
    return out.view(-1)


def show_example(title, width, mask, base):
    N = (base + torch.arange(width, dtype=torch.float32, device="cuda"))
    M = torch.tensor(mask, dtype=torch.float32, device="cuda")
    ref = reference(N, M)
    print(title)
    for name, fn in (("tap_loop", conv1d_tap_loop), ("2d_gather", conv1d_2d_gather)):
        P = fn(N, M)
        print(f"  {name:9s} P = {P.cpu().int().tolist()}  match={torch.equal(P.double(), ref)}")


def run_tests():
    torch.manual_seed(0)
    widths = [1, 2, 7, 8, 9, 255, 256, 257, 1000, 4097, (1 << 20) + 13]
    masks = [1, 3, 5, 9, 31, 33]
    total = bad = 0
    for w in widths:
        for k in masks:
            N = torch.randint(-8, 9, (w,), device="cuda").float()   # small ints -> exact fp32
            M = torch.randint(-3, 4, (k,), device="cuda").float()
            ref = reference(N, M)
            for fn in (conv1d_tap_loop, conv1d_2d_gather):
                total += 1
                if not torch.equal(fn(N, M).double(), ref):
                    bad += 1
                    print("  FAIL", fn.__name__, "width", w, "mask", k)
    print(f"tests: {total - bad}/{total} passed")
    return bad == 0


def run_bench():
    W = 1 << 26
    N = torch.randn(W, device="cuda")
    print(f"\nbenchmark Width=2^26 ({W}), ms per call (lower is better)")
    print(f"{'mask':>4} | {'tap_loop':>9} | {'2d_gather':>9} | {'torch.conv1d':>12}")
    for k in (3, 5, 9, 15, 31):
        M = torch.randn(k, device="cuda")
        t_loop = triton.testing.do_bench(lambda: conv1d_tap_loop(N, M))
        t_2d = triton.testing.do_bench(lambda: conv1d_2d_gather(N, M))
        N3, M3 = N.view(1, 1, -1), M.view(1, 1, -1)
        t_torch = triton.testing.do_bench(lambda: torch.nn.functional.conv1d(N3, M3, padding=k // 2))
        print(f"{k:>4} | {t_loop:>9.3f} | {t_2d:>9.3f} | {t_torch:>12.3f}")


if __name__ == "__main__":
    show_example("worked example 1: Width=10, N=1..10, M=[1 2 3 2 1]", 10, [1, 2, 3, 2, 1], 1)
    show_example("worked example 2: Width=24, N=100..123, M=[1 2 3 2 1]", 24, [1, 2, 3, 2, 1], 100)
    ok = run_tests()
    run_bench()
    print("PASSED" if ok else "FAILED")
```

Run it with `/home/jupyter/envs/jeff_triton/bin/python conv1d_triton_demo.py`.
(A harmless `pynvml` FutureWarning is printed at import.)

### 12.3 Kernel A line by line (the tap loop)

```
pid = tl.program_id(0)                       which tile am I?  (CUDA: blockIdx.x)
i = pid*BLOCK + tl.arange(0, BLOCK)          a VECTOR of BLOCK output indices (CUDA: every thread's i, at once)
acc = tl.zeros((BLOCK,), float32)            one accumulator per output, as a vector
for j in range(0, Mask_Width):               a normal runtime loop over the taps
    src = i - radius + j                     a vector: the source index of tap j for every output
    x = tl.load(N_ptr + src, mask=(src>=0)&(src<Width), other=0.0)
                                             masked lanes do not touch memory and read as 0: ghost cells
    acc += x * tl.load(M_ptr + j)            M[j] is ONE number shared by all lanes
tl.store(P_ptr + i, acc, mask=i < Width)     the ragged last tile is masked off
```

There is no `__syncthreads()`, no shared array, no halo code: every program simply loads
the (shifted) windows it needs. Neighbouring tiles read overlapping addresses, which the
L1/L2 caches serve.

**Trace** (Width = 10, N = 1..10, M = [1 2 3 2 1], BLOCK = 4; the same numbers as the CUDA
debug trace of section 9.4). Program 1 owns outputs i = 4..7:

```
 j   src (4 lanes)    x = N[src]        M[j]   acc after the tap (4 lanes)
 0   2  3  4  5       3  4  5  6          1       3   4   5   6
 1   3  4  5  6       4  5  6  7          2      11  14  17  20
 2   4  5  6  7       5  6  7  8          3      26  32  38  44
 3   5  6  7  8       6  7  8  9          2      38  46  54  62
 4   6  7  8  9       7  8  9 10          1      45  54  63  72      -> P[4..7] = 45 54 63 72
```

The first lane runs 3, 11, 26, 38, 45, the same running sum as thread 0 of block 1 in the
CUDA trace. Program 2 owns i = 8..11, of which 10 and 11 do not exist:

```
 j   src (4 lanes)    x = N[src]            M[j]   acc after the tap
 0   6  7  8  9       7  8  9 10              1       7   8   9  10
 1   7  8  9 10       8  9 10  g              2      23  26  29  10      (g = ghost, masked, reads 0)
 2   8  9 10 11       9 10  g  g              3      50  56  29  10
 3   9 10 11 12      10  g  g  g              2      70  56  29  10
 4  10 11 12 13       g  g  g  g              1      70  56  29  10
                                    store mask i < 10:  P[8] = 70, P[9] = 56, lanes 10 and 11 not stored
```

### 12.4 Kernel B (2D gather): one shot instead of a loop

Kernel B builds a matrix of every source index, `[BLOCK, MASK_PAD]`, loads it in one masked
`tl.load`, multiplies by the mask vector (broadcast over rows) and reduces over the tap axis
with `tl.sum(axis=1)`.

- `MASK_PAD` is `Mask_Width` rounded up to a power of two, because Triton's `tl.arange` needs a
  power-of-two length. The extra columns are masked off by `j < Mask_Width`, and the loaded mask
  vector is 0 there as well.
- BLOCK is 128 here (instead of 256) so the 2D tile stays a reasonable size.

Same trace, program 1 (BLOCK = 4, MASK_PAD = 8, K = 5, radius 2), `src` matrix:

```
          j=0 j=1 j=2 j=3 j=4 | j=5 j=6 j=7      (columns 5..7 are padding: masked off, read as 0)
 lane 0    2   3   4   5   6  |  7   8   9      x = 3 4 5 6 7 0 0 0   x*m = 3 8 15 12 7 0 0 0   sum = 45
 lane 1    3   4   5   6   7  |  8   9  10      -> 54
 lane 2    4   5   6   7   8  |  9  10  11      -> 63
 lane 3    5   6   7   8   9  | 10  11  12      -> 72
```

m = `[1 2 3 2 1 0 0 0]`, so the padding columns contribute 0.

### 12.5 Results

Both kernels print exactly the expected arrays (`match=True` against the float64 reference):

```
worked example 1: Width=10, N=1..10, M=[1 2 3 2 1]
  tap_loop  P = [10, 18, 27, 36, 45, 54, 63, 72, 70, 56]  match=True
  2d_gather P = [10, 18, 27, 36, 45, 54, 63, 72, 70, 56]  match=True
worked example 2: Width=24, N=100..123, M=[1 2 3 2 1]
  tap_loop  P = [604, 810, 918, 927, 936, 945, 954, 963, 972, 981, 990, 999, 1008, 1017, 1026, 1035, 1044, 1053, 1062, 1071, 1080, 1089, 974, 734]  match=True
  2d_gather P = [604, 810, 918, ... 1089, 974, 734]  match=True
tests: 132/132 passed
```

132 = 11 widths x 6 mask sizes x 2 kernels (widths 1, 2, 7, 8, 9, 255, 256, 257, 1000, 4097,
2^20 + 13; masks 1, 3, 5, 9, 31, 33), random small-integer data so float32 sums are exact
and the comparison is bit for bit.

Benchmark (`Width = 2^26`, random float data, `triton.testing.do_bench` default settings,
which clears the L2 cache before each timing):

| mask | tap_loop (kernel A) | 2d_gather (kernel B) | `torch.nn.functional.conv1d` |
|---|---|---|---|
| 3 | 0.143 ms | 0.281 ms | 2.432 ms |
| 5 | 0.146 ms | 0.283 ms | 0.555 ms |
| 9 | 0.209 ms | 0.448 ms | 3.668 ms |
| 15 | 0.298 ms | 0.451 ms | 4.064 ms |
| 31 | 0.575 ms | 0.927 ms | 6.382 ms |

What it says:

- Kernel A (the simple loop) is **faster than kernel B** at every size: kernel B loads a
  `BLOCK x MASK_PAD` matrix, and for K = 5 three of the eight columns (37 percent) are
  padding, for K = 9 seven of sixteen (44 percent), and the whole matrix has to be
  materialised before the reduction.
- Kernel A at K = 5 takes 0.146 ms, which is **faster than every CUDA kernel in this
  document** (0.248 ms for strategy 1, 0.290 ms for strategy 3). The harnesses differ
  (CUDA events with no L2 flush and median of 30 runs against `do_bench`), so compare
  loosely. I did not profile Triton's code. One candidate: the CUDA kernels move one float
  per thread, and in section 11 the 1-float-per-thread copy kernel takes 0.182 ms while the
  float4 copy takes 0.082 ms, so a compiler that vectorises loads and stores can be worth
  about 2x at this size.
- The `torch.conv1d` column is only a sanity reference (a single-channel 1D problem is a
  poor fit for a general convolution library); it is not a fair library baseline.
- Not tried: making `Mask_Width` a `tl.constexpr` and looping with `tl.static_range`, the
  Triton equivalent of the compile-time mask (ct) in section 7.2. It should unroll the tap
  loop. This is an idea, not a result.

---

## 13. CUDA to Triton mapping table

| Idea | CUDA (textbook / window / cache) | Triton |
|---|---|---|
| output index | `i = blockIdx.x*blockDim.x + threadIdx.x` | `i = pid*BLOCK + tl.arange(0, BLOCK)` |
| tile size | `TILE_SIZE == blockDim.x` | `BLOCK` (`tl.constexpr`) |
| number of blocks | `(Width + TILE_SIZE - 1) / TILE_SIZE` | `triton.cdiv(Width, BLOCK)` |
| ghost cells | `cond ? N[idx] : 0.0f` | `tl.load(..., mask=cond, other=0.0)` |
| ragged last block | `if (i < Width)` | `mask=i < Width` on the store |
| mask in fast memory | `__constant__ float M[]` | `tl.load(M_ptr + j)` (scalar) or a `[MASK_PAD]` vector |
| tap loop | `for (j...) Pvalue += N_ds[t+j]*M[j]` | `for j in range(...)` over whole vectors, or one 2D gather + `tl.sum` |
| halo handling | explicit halo slots in `__shared__` | none: neighbouring tiles overlap in address space, caches serve it |
| barrier | `__syncthreads()` | not needed, no shared memory is exposed |
| compile-time mask width | template `<int MW>` + `#pragma unroll` | `tl.constexpr` + `tl.static_range` (not tried here) |
| accumulate | `float Pvalue` per thread | `tl.zeros((BLOCK,), tl.float32)` per program |
| padding to a power of two | not needed | needed for `tl.arange` (`MASK_PAD`) |
| which strategy fits | all of them | only the strategy-3 "let the cache do it" idea |

---

## 14. How the code was tested

The same ideas are used in the Triton, the CUDA one-file programs and the Python twins.

- **One definition of correct:** a CPU loop with zero padding, in double precision, over the
  unflipped formula of section 1.
- **Exact arithmetic:** data and mask are small integers, so every partial sum is exactly
  representable in float32 and results are compared bit for bit with no tolerance. (The
  early `1DConvolution_v3.cu` of section 7 uses random floats and a relative-error limit of
  1e-5 instead, which is why its check says `105/105 checks passed` against a tolerance.)
- **Edge widths:** 1, 2, 7, tile - 1, tile, tile + 1, 1000, 4097, 2^20 + 13 and so on, which
  exercise the ragged last block and widths smaller than a tile.
- **Width sweep 0..300** for three (tile, mask) pairs in the 703-line file: 301/301 each.
- **Mask sizes** 1 (identity-like), 3, 5, 9, 31, 33, including `radius > TILE_SIZE`
  (mask 33 with tile 8) for strategy 3.
- **Poison:** the output buffer is filled with `0xFF` bytes (NaN) before every launch, so a
  missed store shows up as a mismatch. A canary region after `P` catches stores out of bounds.
- **Impulse input** (a single 1 in zeros): the output is the mask laid out around that
  position (reversed, for the unflipped formula), so every tap lands in the right place.
- **Counters vs closed-form model** (section 10), exact equality.
- **Hand-checked traces:** the debug traces were compared by hand with the worked examples
  (`P[4] = 45`, `P[0] = 604`), and the CUDA debug case 4 equals the Python twin.

Results of the runs done while writing this document:

| Program | Result |
|---|---|
| `1DConvolution_v0.cu` | `PASSED`, all 24 outputs equal the reference |
| `1DConvolution_v2 test` (strategy 3, 703 lines) | `ALL CHECKS PASSED` including the three sweeps, 301/301 each |
| `1DConvolution_v2 debug` | 4 debug cases `PASSED` |
| `conv1d_all.cu` (below) | `140/140 checks passed (4 kernels x 7 widths x 5 masks)` |
| `conv1d_triton_demo.py` | `tests: 132/132 passed`, `PASSED` |

### 14.1 The four CUDA kernels in one compact file (verified)

This is the program behind the `140/140` line. The four kernels are the code of sections 3,
5, 8 and 9 (with the runtime mask width), so the file is a convenient single place to
compare them.

```cuda
// conv1d_all.cu -- the four 1D-convolution kernels side by side, plus a correctness check.
//
//   naive     : every thread reads all Mask_Width inputs from global memory
//   halo      : "textbook" tiling: left halo | center | right halo, all in shared memory
//   window    : same shared layout as halo, but filled with ONE uniform load rule (+1 extra load)
//   cache     : shared memory holds only the tile; halo taps are read from global memory (L1/L2)
//
// Build:  /home/jupyter/envs/jeff_triton/bin/nvcc -O3 -std=c++17 -arch=sm_100 -o conv1d_all conv1d_all.cu
// Run:    ./conv1d_all
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define TILE_SIZE      64     // == blockDim.x
#define MAX_MASK_WIDTH 33     // size of the __constant__ mask and of the shared halo padding

__constant__ float M[MAX_MASK_WIDTH];

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(2);                                                                  \
        }                                                                             \
    } while (0)

// ------------------------------------------------------------------ 1) naive
__global__ void conv_naive(const float* N, float* P, int Mask_Width, int Width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Width) return;
    int start = i - Mask_Width / 2;
    float acc = 0.0f;
    for (int j = 0; j < Mask_Width; j++) {
        int src = start + j;
        if (src >= 0 && src < Width) acc += N[src] * M[j];   // ghost cells are skipped
    }
    P[i] = acc;
}

// ------------------------------------------------------------------ 2) halo (textbook)
// N_ds = [ left halo (radius) | center (TILE_SIZE) | right halo (radius) ]
__global__ void conv_halo(const float* N, float* P, int Mask_Width, int Width) {
    __shared__ float N_ds[TILE_SIZE + MAX_MASK_WIDTH - 1];
    int i      = blockIdx.x * blockDim.x + threadIdx.x;
    int radius = Mask_Width / 2;

    int left = (blockIdx.x - 1) * blockDim.x + threadIdx.x;              // tail of the previous tile
    if (threadIdx.x >= blockDim.x - radius)
        N_ds[threadIdx.x - (blockDim.x - radius)] = (left < 0) ? 0.0f : N[left];

    N_ds[radius + threadIdx.x] = (i < Width) ? N[i] : 0.0f;              // my own element

    int right = (blockIdx.x + 1) * blockDim.x + threadIdx.x;             // head of the next tile
    if (threadIdx.x < radius)
        N_ds[radius + blockDim.x + threadIdx.x] = (right >= Width) ? 0.0f : N[right];

    __syncthreads();

    float acc = 0.0f;
    for (int j = 0; j < Mask_Width; j++) acc += N_ds[threadIdx.x + j] * M[j];
    if (i < Width) P[i] = acc;
}

// ------------------------------------------------------------------ 3) window (uniform load)
// Same N_ds layout as conv_halo.  Slot s holds N[blockIdx.x*TILE_SIZE + s - radius].
// Needs TILE_SIZE >= Mask_Width - 1 so that ONE extra load per thread covers the rest.
__global__ void conv_window(const float* N, float* P, int Mask_Width, int Width) {
    __shared__ float N_ds[TILE_SIZE + MAX_MASK_WIDTH - 1];
    int t      = threadIdx.x;
    int i      = blockIdx.x * blockDim.x + t;
    int radius = Mask_Width / 2;

    int start = i - radius;                                   // load 1: every thread, slot t
    N_ds[t] = (0 <= start && start < Width) ? N[start] : 0.0f;

    if (t < Mask_Width - 1) {                                 // load 2: first K-1 threads, slot t + TILE_SIZE
        start += TILE_SIZE;
        N_ds[t + TILE_SIZE] = (start < Width) ? N[start] : 0.0f;   // start >= 0 is guaranteed here
    }
    __syncthreads();

    float acc = 0.0f;
    for (int j = 0; j < Mask_Width; j++) acc += N_ds[t + j] * M[j];
    if (i < Width) P[i] = acc;
}

// ------------------------------------------------------------------ 4) cache (tile + global halo)
__global__ void conv_cache(const float* N, float* P, int Mask_Width, int Width) {
    __shared__ float N_ds[TILE_SIZE];                         // just the tile, no halo slots
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    N_ds[t] = (i < Width) ? N[i] : 0.0f;
    __syncthreads();

    int tile_start = blockIdx.x * blockDim.x;
    int tile_end   = tile_start + blockDim.x;
    int start      = i - Mask_Width / 2;

    float acc = 0.0f;
    for (int j = 0; j < Mask_Width; j++) {
        int src = start + j;
        if (src < 0 || src >= Width) continue;                // ghost cell contributes nothing
        float v = (src >= tile_start && src < tile_end) ? N_ds[src - tile_start]   // shared
                                                        : N[src];                  // halo: global (L1/L2)
        acc += v * M[j];
    }
    if (i < Width) P[i] = acc;
}

// ------------------------------------------------------------------ host side
typedef void (*ConvKernel)(const float*, float*, int, int);
struct Variant { const char* name; ConvKernel fn; };
static const Variant kVariants[] = {
    {"naive", conv_naive}, {"halo", conv_halo}, {"window", conv_window}, {"cache", conv_cache},
};

int main() {
    const int widths[]  = {1, 7, TILE_SIZE - 1, TILE_SIZE, TILE_SIZE + 1, 1000, 100003};
    const int mask_ws[] = {1, 3, 5, 9, 31};
    int checks = 0, failures = 0;

    for (int width : widths) {
        std::vector<float> h_N(width), h_P(width);
        for (auto& v : h_N) v = (float)(rand() % 17 - 8);           // small ints -> exact float sums
        float *d_N, *d_P;
        CUDA_CHECK(cudaMalloc(&d_N, width * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_P, width * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_N, h_N.data(), width * sizeof(float), cudaMemcpyHostToDevice));

        for (int K : mask_ws) {
            std::vector<float> h_M(K);
            for (auto& v : h_M) v = (float)(rand() % 7 - 3);
            CUDA_CHECK(cudaMemcpyToSymbol(M, h_M.data(), K * sizeof(float)));

            for (const Variant& v : kVariants) {
                CUDA_CHECK(cudaMemset(d_P, 0xFF, width * sizeof(float)));   // NaN poison
                v.fn<<<(width + TILE_SIZE - 1) / TILE_SIZE, TILE_SIZE>>>(d_N, d_P, K, width);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(h_P.data(), d_P, width * sizeof(float), cudaMemcpyDeviceToHost));

                bool ok = true;
                for (int k = 0; k < width && ok; k++) {                     // CPU reference, zero padding
                    double acc = 0.0;
                    for (int j = 0; j < K; j++) {
                        int src = k - K / 2 + j;
                        if (src >= 0 && src < width) acc += (double)h_N[src] * h_M[j];
                    }
                    ok = (acc == h_P[k]);
                }
                checks++;
                if (!ok) { failures++; printf("FAIL %-6s width=%d mask=%d\n", v.name, width, K); }
            }
        }
        cudaFree(d_N);
        cudaFree(d_P);
    }
    printf("%d/%d checks passed (%d kernels x %d widths x %d masks)\n", checks - failures, checks,
           (int)(sizeof kVariants / sizeof kVariants[0]), (int)(sizeof widths / sizeof widths[0]),
           (int)(sizeof mask_ws / sizeof mask_ws[0]));
    printf(failures ? "FAILED\n" : "PASSED\n");
    return failures != 0;
}
```

---

## 15. Build, run and toolchain notes for this machine

- GPU: NVIDIA GB200 (compute capability 10.0, so `-arch=sm_100`), 152 SMs, L2 129 MB,
  peak HBM bandwidth about 7928 GB/s (figure from an earlier session on this machine).
- `nvcc` is **not** on the default PATH. It lives in the `jeff_triton` environment (nvcc 13.0).
  Use the full path, or put `/home/jupyter/envs/jeff_triton/bin` at the front of PATH.
- Triton 3.8.0, PyTorch 2.14.0+cu130, Python 3.13 are in the same environment.

Build and run the project programs:

```bash
cd /home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/1DConvolution
/home/jupyter/envs/jeff_triton/bin/nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 -o 1DConvolution_v2 1DConvolution_v2.cu
./1DConvolution_v2 debug     # 4 tiny cases, every thread prints every step
./1DConvolution_v2 test      # correctness only
./1DConvolution_v2 perf      # correctness, then benchmark and counters
./1DConvolution_v2 all       # debug, test, perf (default)
```

The strategy 1 program (`1DConvolution_v1.cu`) has the same four modes.
The single-example programs build with plain `nvcc -O2 -arch=sm_100`.

The Python twins need no GPU: `python3 1DConvolution_v0.py`, `python3 1DConvolution_v2.py`.

Things that went wrong on this machine, so you do not repeat them:

- **Nsight Compute (`ncu`) hangs** here (the driver setting `RmProfilingAdminOnly=1`), so
  there are no hardware counters, no L1/L2 hit rates, and no per-instruction profile. That is
  why the analysis in sections 10 and 11 uses software counters and timing only. Elsewhere:
  `ncu --set full ./1DConvolution_v2 perf`.
- A printf-heavy debug run under `compute-sanitizer` hung for over 270 seconds on the
  prefix-sum project (a different kernel, same machine). It was not tried on the convolution.
- Do not run `pkill -f <pattern>` inside the shell tool: the pattern also matches the shell
  itself and kills it.
- Device `printf` is slow and its buffer is limited, which is why the debug mode uses tiny
  cases and launches one block at a time.

---

## 16. File inventory, naming map, caveats and ideas for next steps

### 16.1 Files in `kernel/cuda/leetgpu/1DConvolution/` (by creation time)

| File | Created | Lines | What it is |
|---|---|---|---|
| `1DConvolution_v0.cu` | Nov 20 03:27 | 84 | textbook halo kernel, Width = 24 example (section 5) |
| `1DConvolution_v0.py` | Nov 20 04:59 | 270 | Python twin of it (section 6); log: `run_log.txt`, `tmp0.txt` |
| `1DConvolution_v3.cu` | Nov 20 18:08 | 218 | naive vs strategy 1 vs strategy 2, tests and benchmark (section 7.1); output `bench_v1.txt` |
| `1DConvolution_v4.cu` | Nov 20 18:18 | 286 | the same with rt/ct mask widths (section 7.2); output `bench_v2.txt` |
| `1DConvolution_v1.cu` | Nov 20 22:57 | 662 | alternative strategy 1: uniform window load, debug, tests, perf (section 8) |
| `1DConvolution_v1.py` | Nov 20 22:56 | 295 | its Python twin; log `run_log_v3.txt`, `tmp1.txt` |
| `1DConvolution_v2.cu` | Nov 21 01:59 | 703 | alternative strategy 3: tiled plus caching (section 9) |
| `1DConvolution_v2.py` | Nov 21 02:08 | 314 | its Python twin; log `tmp2.txt` |

The binaries `1DConvolution_v1` and `1DConvolution_v2` are build products.
(`1DConvolution_v2` was rebuilt over an older binary that had no matching source file.)

### 16.2 The naming map (it is confusing, so here it is once)

| Algorithm | Where it is called what |
|---|---|
| textbook: left halo, center, right halo | "strategy 1" in `v0.cu`, `v3.cu`, `v4.cu`; "halo" or "strategy 0" in this document |
| uniform window load (T >= K - 1) | "alternative strategy 1" in `v1.cu`; "window" here |
| tile in shared memory, halo from global | "strategy 2" in `v3.cu` and `v4.cu`; "alternative strategy 3 (tiled + caching)" in `v2.cu`; "cache" here |
| every thread reads global memory | "naive" everywhere |

The tile-in-shared / halo-from-global kernel is the same algorithm in `v3.cu`, `v4.cu` and
`v2.cu`; only the amount of instrumentation differs.

### 16.3 Caveats

- **Reconstructed history:** the early chat is not stored (see the top of this document). The
  question order follows file creation times.
- **File size:** `v1.cu` (662 lines) and `v2.cu` (703 lines) are over the 600-line guideline. They
  were kept as single files on purpose (one path was requested, and they mirror each other),
  but the benchmark and report code could move to a shared header, as was done for the
  prefix-sum project.
- **This document is also long** (over 600 lines) because it was requested as one file.
- **No git:** the project folder is not a git repository, so none of this is versioned.
- **Benchmarks vary:** CUDA events with 30 runs, median, but different runs differ by a few
  percent (strategy 1 at 256 / 31 printed 0.3418 ms in one run and 0.3404 ms in another). The
  different harnesses of CUDA and Triton (section 12.5) make cross-comparisons loose.
- **No hardware counters:** the explanation of why strategy 3 is slower (11.2) is a
  hypothesis. The cache-hit story is supported by timing only.
- **Input data in the benchmarks:** the early benchmark (section 7) timed a zero-filled input.
  The 662- and 703-line programs use small-integer input patterns and a triangle mask
  (K = 5 gives `[1 2 3 2 1]`), so every sum is exact. The kernels have no data-dependent
  branches on the values, so the memory traffic does not depend on the data.
- **The Box link** in the strategy 3 request could not be opened; the kernel follows the
  pseudo-code pasted in the chat.

### 16.4 Ideas for next steps (none of these is done)

1. A vectorised CUDA kernel (float4 per thread). The copy-kernel numbers (0.182 ms against
   0.082 ms) say vectorising is worth about 2x, which would also explain the Triton lead.
2. A Triton version with `tl.constexpr` mask width and `tl.static_range` (the ct idea).
3. Run Nsight Compute on a machine where it works, to test the strategy-3 hypothesis
   (branch efficiency, L1 hit rate of the halo loads).
4. `git init` the project so that all of this can be rolled back and forward.
5. Move the benchmark and report code of the 600-plus-line files to a shared header.
6. 2D convolution: the same tile and halo idea in two dimensions.

---

End of session notes.

---

## 17. Triton ports of the CUDA strategies (v0, v1 and v2)

Sections 1 to 16 describe the CUDA strategies and a first, simple Triton approach (section 12,
kernels A and B). After that, three single-file Triton programs were written, one per CUDA
strategy. They are the subject of sections 17 to 20. All three live in
`kernel/triton/leetgpu/1DConvolution/`.

### 17.1 The three files

| File | Algorithm | N_ds size per program | Mask width | CUDA twin |
|---|---|---|---|---|
| `1DConvolution_v0.py` | textbook three-step load: left halo, center, right halo | BLOCK + 2*radius | runtime argument | strategy 0 (section 5, `1DConvolution_v0.cu`) |
| `1DConvolution_v1.py` | one uniform window rule, two loads | BLOCK + K - 1 | `tl.constexpr` (compile time) | alternative strategy 1 (section 8) |
| `1DConvolution_v2.py` | tile only in N_ds, halo read straight from global N | BLOCK | runtime argument | alternative strategy 3 (section 9, and the new simple file in section 21) |

Naming warning: the header of `1DConvolution_v2.py` calls its algorithm "alternative strategy 2"
(it was the second alternative in the Triton series). It is the same algorithm that the CUDA files
call "alternative strategy 3 (tiled plus caching)". Section 22.2 has the full naming map.

Every file has the same layout, top to bottom:

1. the kernel (plus two tiny reference kernels used only by `perf`)
2. a float64 reference and the exact counter model
3. one launcher and one "run it and compare" function (`check_case`)
4. the debug suite, the test suite, the perf suite and `main()`

### 17.2 The four modes

```text
/home/jupyter/envs/jeff_triton/bin/python 1DConvolution_v2.py [debug|test|perf|all]    (default: all)
```

| Mode | What it does |
|---|---|
| `debug` | tiny cases under `TRITON_INTERPRET=1` (Triton's CPU interpreter), so `tl.device_print` prints WHOLE tensors, one line per step. Staged tiles are compared with tiles built on the host. |
| `test` | correctness only, on the real GPU: many (tile, mask) pairs x many inputs, plus three width sweeps 1..300. Checks out-of-bounds reads and writes (canaries) and the counters. |
| `perf` | correctness first, then 10 warm-up + 30 timed runs for 5 big cases (Width = 2^26), next to an idiomatic "no staging" Triton kernel, with counters. |
| `all` | debug, then test, then perf. Each mode runs in its own process, because the interpreter switch must be set before `import triton`. |

### 17.3 What had to change from CUDA to Triton

| CUDA | Triton |
|---|---|
| `threadIdx.x` | `t = tl.arange(0, BLOCK)`, a vector holding ALL lanes at once |
| `blockIdx.x` | `pid = tl.program_id(0)` |
| `blockDim.x` / `TILE_SIZE` | `BLOCK` (a `tl.constexpr`) |
| `if (cond) a[x] = v` | `tl.store(a + x, v, mask=cond)` (no per-thread branches) |
| `(c) ? 0 : N[idx]` | `tl.load(N + idx, mask=c, other=0.0)` |
| `if (cond) acc += v` | a masked load that returns 0 where cond is false, then `acc += v * M[j]` (adding 0 is the same as skipping) |
| `(in tile) ? A : B` | `tl.where(in_tile, A, B)`, with each load masked so it touches only memory it needs |
| `__shared__ N_ds[...]` | no shared-memory handle exists: N_ds is a per-program scratch ROW in global memory (see section 19) |
| `__syncthreads()` | `tl.debug_barrier()` |
| `__constant__ M[]` | an ordinary pointer; `tl.load(M + j)` gives one value shared by all lanes |
| `printf` | `tl.device_print` (whole tensors, only readable in interpreter mode) |

Honest note: in CUDA the point of N_ds is that it lives in fast on-chip shared memory. In these
Triton ports it lives in global memory (L1/L2 may hold it), so the staging is extra traffic, not a
speed-up. The perf tables below show exactly that.

### 17.4 Test results (real GPU, run while writing this section)

| File | Test result |
|---|---|
| `1DConvolution_v0.py test` | all (tile, mask) groups pass, sweeps `W = 1..300` pass: `ALL CHECKS PASSED` |
| `1DConvolution_v1.py test` | all groups pass, sweeps pass, and `launch()` rejects `BLOCK=4, K=7` (BLOCK < K - 1): `ALL CHECKS PASSED` |
| `1DConvolution_v2.py test` | all groups pass, including radius > tile, sweeps pass: `ALL CHECKS PASSED` |
| `1DConvolution_v2.py debug` | 4 debug cases `PASSED` |

Case counts quoted in the file headers: v0 143 cases (11 pairs x 13 inputs) + 3 sweeps; v1 144 cases
(11 pairs x 13 inputs + one rejection check) + 3 sweeps; v2 156 cases (12 pairs x 13 inputs) + 3 sweeps.

### 17.5 Performance, Width = 2^26 (GB200, 10 warm-up + 30 timed runs)

Time in milliseconds. `min` is the fastest of the 30 runs, `median` the middle one.

| BLOCK / K | v0 min | v0 median | v1 min | v1 median | v2 min | v2 median |
|---|---|---|---|---|---|---|
| 256 / 5 | 0.3585 | 0.3608 | 0.3072 | 0.3092 | 0.3952 | 0.4586 |
| 256 / 9 | 0.3691 | 0.4030 | 0.3333 | 0.3345 | 0.5591 | 0.5736 |
| 256 / 31 | 0.5816 | 0.6837 | 0.5345 | 0.5588 | 1.4719 | 3.8868 |
| 32 / 31 | 1.1038 | 2.2935 | 1.1018 | 2.2957 | 1.4598 | 3.8527 |
| 1024 / 9 | 0.4260 | 0.4935 | 0.3973 | 0.4694 | 0.5819 | 0.6139 |

Same cases, next to the idiomatic kernel with NO N_ds (every tap loaded straight from N). That
kernel is measured inside each file with its own median, so the three files show slightly different
values for the same kernel:

| BLOCK / K | no-N_ds (in v0 run) | no-N_ds (in v1 run) | no-N_ds (in v2 run) |
|---|---|---|---|
| 256 / 5 | 0.2502 | 0.2150 | 0.2724 |
| 256 / 9 | 0.2830 | 0.2316 | 0.2829 |
| 256 / 31 | 0.7011 | 0.5823 | 0.7011 |
| 32 / 31 | 2.2914 | 2.2798 | 3.4521 |
| 1024 / 9 | 0.3231 | 0.2724 | 0.4060 |

Global read requests per element (counters, same for v0 and v1; v2 is different):

| BLOCK / K | v0 and v1: global loads / Width | v2: (tile loads + halo taps) / Width |
|---|---|---|
| 256 / 5 | 1.0156 = (T+K-1)/T | 1.0234 = 1 + r(r+1)/T |
| 256 / 9 | 1.0312 | 1.0781 |
| 256 / 31 | 1.1172 | 1.9375 |
| 32 / 31 | 1.9375 | 8.5000 |
| 1024 / 9 | 1.0078 | 1.0195 |

Registers per thread from the kernel attributes: v0 20 (24 at BLOCK=32), v1 19 / 26 / 31 / 64 / 26
(by case), v2 31 (30 at BLOCK=32, 26 at BLOCK=1024). None spills, and none uses shared memory
(N_ds is global scratch).

### 17.6 Reading the numbers

- **Ranking at small masks:** v1 is the fastest, then v0, then v2. v1 loads the window with two
  uniform loads; v0 has three load phases; v2 has one load phase but a three-way decision on every
  tap.
- **v0 and v1 against no staging:** at K = 5 and K = 9 the staged kernels are about 1.4x slower
  than the no-staging kernel (their median ratio is printed in the perf output: 1.44x and 1.42x for
  v0, 1.44x and 1.44x for v1). At K = 31 they tie (0.98x and 0.96x). Staging is pure overhead in
  Triton, and it only stops hurting when the mask is large enough that the arithmetic dominates.
- **v2 is the slowest:** 5.54x the no-staging time at 256 / 31 (median), 2.03x at 256 / 9. Reason in
  section 20: per tap it computes two compares for the range, two for the tile, runs two masked
  loads and a select, and at K = 31 it issues r(r+1) = 240 halo taps per block (3% of all taps) as
  global loads.
- **BLOCK = 32, K = 31:** v0, v1 and the no-staging kernel tie (their median ratios are 1.00x and
  1.01x). The halo is as large as the tile, so every program loads almost twice its tile: 1.94
  global reads per element for v0 and v1, 8.5 for v2 (every halo tap is a separate global read
  request).
- **Noise:** the medians of the 32 / 31 and 256 / 31 (v2) cases are 2x to 3x their minima in this
  run, so those medians are not trustworthy; the minima are stable between runs to a few percent
  (v0 at 256 / 5 measured 0.340 ms in an earlier run, 0.3585 ms now).
- **All counters match the model exactly** in every case (printed side by side by `perf`).

Exact counters of v2 for 256 / 9 (the model and the measurement agree):

```text
tile loads (N->N_ds)        67108864     = Width
tile ghost (i>=Width)               0
N_ds stores                  67108864
N_ds loads (shared taps)    598736896
global halo taps (N)          5242860    = 262144 blocks * r(r+1) = 20, minus the edge blocks
ghost skips (taps)                 20
FMAs executed               603979756
global stores (P)            67108864
```

---

## 18. Sizes of N, P and N_ds in class Buffers (Triton v0 and v1)

The question: in `1DConvolution_v0.py` and `1DConvolution_v1.py`, in `class Buffers`, what are the
sizes of `self.N`, `self.P` and `self.N_ds`?

### 18.1 The short answer

Let W = Width (number of elements), T = BLOCK (the tile), K = Mask_Width, r = K // 2,
GUARD = 256.

| Buffer | Size (in floats) | What it is |
|---|---|---|
| `self.N` | W + GUARD = W + 256 | the input, followed by 256 canary slots holding 777.0 |
| `self.P` | W + GUARD = W + 256 | the output, followed by 256 canary slots holding NaN |
| `self.N_ds` | ceil(W / T) * (T + 2*r) | one private scratch row per program, each T + 2*r floats |

For odd K, T + 2*r = T + K - 1, so v0 and v1 allocate **exactly the same size**. They only write the
formula differently. All three are `float32` (checked: `b.N.dtype == torch.float32`).

### 18.2 The code

```python
# GUARD = 256       N_CANARY = 777.0       (module constants in both files)

class Buffers:
    def __init__(self, h_N, T, K):
        self.W = W = h_N.numel()
        self.N = torch.full((W + GUARD,), N_CANARY, device=DEVICE)
        self.N[:W] = h_N
        self.P = torch.full((W + GUARD,), float("nan"), device=DEVICE)

        # v0 (line about 304):  stride = T + 2*(K//2)
        self.N_ds = torch.full((max(1, triton.cdiv(W, T)) * (T + 2 * (K // 2)),), float("nan"), device=DEVICE)
        # v1 (line about 320):  stride = T + K - 1
        self.N_ds = torch.full((max(1, triton.cdiv(W, T)) * (T + K - 1),),       float("nan"), device=DEVICE)

        self.counters = torch.zeros(5, dtype=torch.int64, device=DEVICE)
```

`max(1, ...)` only protects the W = 0 edge case (a zero-size tensor would be awkward).

Constraints on (T, K) that `launch()` enforces:

| File | Rule | Why |
|---|---|---|
| v0 | K odd and r <= T | the left halo is loaded by the last r lanes and the right halo by the first r lanes, so a block must have at least r lanes |
| v1 | K odd and K - 1 <= T | load 2 uses the first K - 1 lanes, so there must be K - 1 lanes |

### 18.3 A verified tiny example

W = 10, T = 4, K = 5 (so r = 2), N = [1 2 3 4 5 6 7 8 9 10]. The real `Buffers` classes were
instantiated and their sizes printed:

```text
v0 W=10 T=4 K=5: N 266  P 266  N_ds 24   dtype torch.float32
v1 W=10 T=4 K=5: N 266  P 266  N_ds 24   dtype torch.float32
v2 W=10 T=4 K=5: N 266  P 266  N_ds 12   dtype torch.float32     (for contrast, section 20)
```

The arithmetic: nblocks = ceil(10 / 4) = 3; stride = T + 2r = 8; N_ds = 3 * 8 = 24;
N = P = 10 + 256 = 266.

### 18.4 Memory layout of that example

```text
self.N  (266 floats):  [ 1 2 3 4 5 6 7 8 9 10 | 777 777 777 ... 777 ]
                         |<----- W = 10 ----->|<---- GUARD = 256 --->|
                         real data              a read past the end returns 777,
                                                so the answer becomes visibly wrong

self.P  (266 floats):  [ p0 p1 ... p9 | NaN NaN ... NaN ]
                                         if any of these stops being NaN, a store went
                                         past the end of P (compare_output reports it)

self.N_ds (24 floats): [ row 0: 8 slots | row 1: 8 slots | row 2: 8 slots ]
                         offset 0         offset 8         offset 16
                         (all NaN until the kernel writes it)
```

What each N_ds row holds: slot s of block b holds `N[b*T + s - r]`; anything outside [0, W) is a
ghost cell and is stored as 0. Slots 0..r-1 are the left halo, slots r..r+T-1 the tile, slots
r+T..r+T+r-1 the right halo.

```text
 slot s:        0   1 | 2   3   4   5 | 6   7
                left    center T = 4    right
                halo    (the tile)      halo
                (r=2)                   (r=2)

 row 0 (b=0): N index  -2  -1 |  0   1   2   3 |  4   5
              value     0   0 |  1   2   3   4 |  5   6        (-2, -1 are ghost cells)

 row 1 (b=1): N index   2   3 |  4   5   6   7 |  8   9
              value     3   4 |  5   6   7   8 |  9  10

 row 2 (b=2): N index   6   7 |  8   9  10  11 | 12  13
              value     7   8 |  9  10   0   0 |  0   0        (10..13 are >= Width: ghost)

 flat array:  [0 0 1 2 3 4 5 6 | 3 4 5 6 7 8 9 10 | 7 8 9 10 0 0 0 0]
```

v0 and v1 fill the rows with identical contents by different routes:

- **v0** (three loads): left halo (`slot = t - (BLOCK - r)`, lanes t >= BLOCK - r), center
  (`slot = r + t`, all lanes), right halo (`slot = r + BLOCK + t`, lanes t < r).
- **v1** (two loads): load 1 puts all lanes into slots 0..T-1 (`start = i - r`), load 2 puts the
  first K - 1 lanes into slots T..T+K-2 (`start += BLOCK`).

### 18.5 Real-scale sizes (W = 2^26, T = 256, K = 9)

| Buffer | Floats | Size |
|---|---|---|
| `self.N` | 67,109,120 (= 2^26 + 256) | 256.0 MiB (plus 1 KiB of canary) |
| `self.P` | 67,109,120 | 256.0 MiB |
| `self.N_ds` (v0 and v1) | 69,206,016 = 262,144 blocks * 264 | 264.0 MiB |
| `self.N_ds` (v2, for contrast) | 67,108,864 = 262,144 blocks * 256 | 256.0 MiB |

N_ds is a bit bigger than N: the ratio is (T + K - 1) / T = 264 / 256, so 3% extra for the halo.
That is also why the staging is mostly overhead in Triton: it writes a full copy of the input to
global memory and then reads it back K times.

### 18.6 Why the buffers are pre-filled with NaN and 777

| Buffer | Fill | Bug it catches |
|---|---|---|
| `N_ds` | NaN | a slot that is never written spreads NaN into P, so the test fails |
| `N` canary | 777.0 | an unmasked read past the end puts 777-flavoured garbage into P |
| `P` canary | NaN | `compare_output` checks that `P[W:]` is still all NaN; if not, a store went past the end |
| `poison_output()` | NaN into P and N_ds | between the plain run and the counting run, so the second run cannot pass on stale data from the first |

### 18.7 Flow chart

```text
launch(): nblocks = ceil(W / T)
        |
        v
Buffers.__init__
  |- N    = [777]*(W+256);  N[:W] = h_N          size W + 256
  |- P    = [NaN]*(W+256)                        size W + 256
  '- N_ds  = [NaN]*(nblocks*(T+2r))              size nblocks * (T + 2r)
        |
        v
kernel runs, one program per pid in [0, nblocks)
        |
        v
  row = N_ds_ptr + pid * (T + 2r)                each program finds its own row
        |
        v
  fill row (ghost = 0)                           v0: left/center/right   v1: 2 uniform loads
        |
        v
  tl.debug_barrier()                             the __syncthreads()
        |
        v
  for j in 0..K-1:  Pvalue += N_ds[row + t + j] * M[j]
        |
        v
  store P[i] where i < W
        |
        v
compare_output: P[:W] == reference?   P[W:] still all NaN?
```

---

## 19. Does each block have its own N_ds, or do all blocks share one?

The question, for `1DConvolution_v0.py` and `1DConvolution_v1.py`: does each block of threads have
its own `N_ds`, or do all blocks share the same `N_ds`?

### 19.1 The short answer

**Each block (program) has its own private N_ds. Blocks never share one.** The threads (lanes)
inside one block share that block's copy.

It can look shared because Triton has no `__shared__` keyword. The port allocates ONE big flat
array in global memory and gives every program a private slice of it:

```python
# v0   (DS_STRIDE = BLOCK + 2*radius, passed as a runtime argument)
N_ds = N_ds_ptr + pid.to(tl.int64) * DS_STRIDE

# v1   (DS_SIZE = BLOCK + MASK_WIDTH - 1, a constexpr)
N_ds = N_ds_ptr + pid.to(tl.int64) * DS_SIZE
```

The offset `pid * stride` is what makes each slice private. The variable `N_ds` inside the kernel is
a pointer to THIS program's row, not to the whole array.

```text
Host allocates ONE tensor:   self.N_ds   (nblocks * stride floats)

 +------------ row 0 -----------+------------ row 1 -----------+------------ row 2 -----------+
 | s0 s1 s2 s3 s4 s5 s6 s7      | s0 s1 s2 s3 s4 s5 s6 s7      | s0 s1 s2 s3 s4 s5 s6 s7      |
 +------------------------------+------------------------------+------------------------------+
   offset 0                       offset 8                       offset 16
   ^                              ^                              ^
   | only pid = 0 reads/writes    | only pid = 1                 | only pid = 2
```

### 19.2 Compared with CUDA

| | CUDA | Triton port |
|---|---|---|
| declaration | `__shared__ float N_ds[T + 2r];` | `N_ds_ptr + pid * stride` |
| copies | one per BLOCK | one row per PROGRAM |
| where it lives | on chip (the SM's shared memory) | global memory (L1/L2 may keep it) |
| can a block see another block's copy? | no | by construction no, the rows are disjoint |

The semantics are the same. Only the memory type differs, and that is why this is not a speed-up in
Triton.

### 19.3 Who shares what

| Scope | Shares N_ds? | How |
|---|---|---|
| lanes `t` inside the same block | yes, the same row | lane t writes some slots, then reads slots t..t+K-1 written by other lanes |
| different blocks (`pid`) | no, disjoint rows | each has its own offset `pid * stride` |

The barrier covers one block only:

```python
tl.debug_barrier()      # the __syncthreads(): waits for the lanes of THIS program only
```

There is no way to synchronise across blocks inside a kernel. If all blocks shared one N_ds, block 1
could read a slot before block 0 had written it: a data race. Private rows avoid that.

### 19.4 Worked example (W = 10, T = 4, K = 5, r = 2, stride = 8, 3 blocks)

```text
N (input):    idx:  0  1  2  3  4  5  6  7  8  9
                    1  2  3  4  5  6  7  8  9  10
                    |- block 0 -|- block 1 -|- b2 -|
```

After the kernel fills the rows:

```text
row 0 (pid = 0, base = 0):   [ 0  0 | 1  2  3  4 |  5  6 ]
row 1 (pid = 1, base = 8):   [ 3  4 | 5  6  7  8 |  9 10 ]
row 2 (pid = 2, base = 16):  [ 7  8 | 9 10  0  0 |  0  0 ]
                               halo    center        halo
```

The values REPEAT across rows: `5, 6` appear at the end of row 0 (right halo) and in the center of
row 1; `3, 4` appear at the start of row 1 (left halo) and in the center of row 0. Each block fetches
its own copy of its neighbours' boundary values. This duplication is the price of private rows, and
CUDA's shared memory has exactly the same duplication.

Which flat addresses does each program touch? With `N_ds = N_ds_ptr + pid * 8`:

| pid | slots written | absolute flat indices |
|---|---|---|
| 0 | 0..7 | 0..7 |
| 1 | 0..7 | 8..15 |
| 2 | 0..7 | 16..23 |

The ranges never overlap, so there are no races between programs.

### 19.5 Flow chart

```text
                  launch: grid = (nblocks,)
                           |
         +-----------------+-----------------+
         v                 v                 v
     program 0         program 1         program 2          run independently, any order
         |                 |                 |
  row = base + 0*8   row = base + 1*8   row = base + 2*8    each picks its OWN row
         |                 |                 |
  lanes fill row 0   lanes fill row 1   lanes fill row 2    the lanes of one block cooperate
         |                 |                 |
  debug_barrier()    debug_barrier()    debug_barrier()     syncs the lanes of ITS block only
         |                 |                 |
  read row 0 only    read row 1 only    read row 2 only
         |                 |                 |
  store P[0..3]      store P[4..7]      store P[8..9]
```

### 19.6 Same in v0 and v1; and what it costs

Both versions use the same per-program row; they differ only in how the row is filled (v0: left
halo, center, right halo; v1: two uniform loads). The row contents are identical, as in the example.

Because N_ds is global memory, each program writes its row to global memory and then reads it back
for every tap. The extra traffic is roughly one more copy of the input plus the halo overhead (3% at
T = 256, K = 9). That is why `conv1d_direct_kernel` in the same files, which skips N_ds and lets
L1/L2 do the reuse, is faster at small masks (section 17.6).

---

## 20. Triton v2: why only one data load, and why is the P calculation different?

The questions, for `1DConvolution_v2.py`:

1. why is there only one data-load phase?
2. why is the P value calculation different from v0 and v1?

Both answers have the same root cause: in v2, `N_ds` is smaller. It holds only the tile and has
no halo slots.

### 20.1 The worked example (the file header, debug case 1)

BLOCK = 4, K = 5 (radius 2), Width = 10, N = [1 2 3 4 5 6 7 8 9 10], M = [1 2 3 2 1]. That gives 3
programs, and the last one is ragged. The expected output is
`P = 10 18 27 36 | 45 54 63 72 | 70 56`.

### 20.2 What each version stages

```text
v0  N_ds = [ left halo | tile | right halo ]   3 load phases   size T + 2r
v1  N_ds = [ window of T + K - 1 slots      ]  2 load phases   size T + K - 1
v2  N_ds = [ tile ]                            1 load phase    size T
```

### 20.3 Question 1: the one load

```python
tile_real = i < Width
tl.store(N_ds + t, tl.load(N_ptr + i, mask=tile_real, other=0.0))     # N_ds[t] = N[i]
tl.debug_barrier()
```

Lane t copies `N[i]` into slot t. That is the whole staging phase. v0 also needed a left-halo load
and a right-halo load.

```text
N (global):   idx  0  1  2  3 | 4  5  6  7 | 8  9 10 11
                   1  2  3  4 | 5  6  7  8 | 9 10  .  .
                   |- block 0 -||- block 1 -||--- block 2 ---|

N_ds rows (each row = JUST its tile, BLOCK slots):
  row 0 = [ 1  2  3  4]
  row 1 = [ 5  6  7  8]
  row 2 = [ 9 10  0  0]     lanes with i >= Width load 0 (guard 1)
```

There is no halo to fetch because the halo is not staged at all. It is read straight from global
`N` at tap time (section 20.4). The comment in the file gives the reason: the neighbouring block
loaded those very elements into ITS tile a moment ago, so they are probably still in L2 (often
L1).

Honest caveat: "only one load" means only one STAGING phase, not one global read per element. The
halo is still read from global memory, once per halo tap:

```text
global read requests per element = 1 (tile load) + r*(r+1)/BLOCK (halo taps)
```

For the example that is 10 tile loads plus 12 halo taps = 22 global read requests (the counters
`tile loads 10` and `global halo taps 12`).

| Strategy | Staging loads | Halo handling |
|---|---|---|
| v0 | 3 phases | copied into N_ds |
| v1 | 2 phases | copied into N_ds |
| v2 | 1 phase | NOT copied; read from N later (relies on the cache) |

### 20.4 Question 2: why the P calculation is different

**v0 and v1: one rule for every tap.** N_ds already holds the halo and the ghost zeros:

```python
for j in range(Mask_Width):
    x = tl.load(N_ds + t + j)            # always N_ds, never a decision
    Pvalue += x * tl.load(M_ptr + j)
```

**v2: a three-way decision per tap.** N_ds has only the tile, so each tap must ask where its value
lives:

```python
for j in range(0, Mask_Width):
    N_index  = N_start_point + j                                    # N_start_point = i - radius
    in_range = (N_index >= 0) & (N_index < Width)                   # inside the real data?
    in_tile  = (N_index >= This_tile_start_point) & (N_index < Next_tile_start_point)
    from_shared = in_range & in_tile                                # case A
    from_global = in_range & (in_tile == 0)                         # case B (halo)
                                                                    # neither -> case C (ghost)
    x_shared = tl.load(N_ds + (t - radius + j), mask=from_shared, other=0.0)
    x_global = tl.load(N_ptr + N_index,         mask=from_global, other=0.0)
    x = tl.where(in_tile, x_shared, x_global)       # a ghost tap is 0 (both loads masked off)
    Pvalue += x * tl.load(M_ptr + j)
```

Decision flow chart:

```text
                     tap j of lane t
                           |
                 N_index = i - radius + j
                           |
               +-- 0 <= N_index < Width ? --+
               | no                         | yes
               v                            v
         C) GHOST                  N_index in [tile_start, tile_end) ?
         skip the tap                | yes                    | no
         (adds 0)                    v                        v
                              A) N_ds[t - radius + j]    B) N[N_index]
                                 (staged tile)              (halo, from global memory,
                                                             L1/L2 hopefully)
                           |
                           v
                     Pvalue += x * M[j]
```

Why the N_ds index is `t - radius + j` and not `t + j`: in v0, slot 0 held `N[tile_start - radius]`,
so lane t, tap j read slot t + j. In v2, slot 0 holds `N[tile_start]`, so the index shifts down by
the radius:

```text
slot = N_index - tile_start = (i - radius + j) - pid*BLOCK = t - radius + j
```

The slot is negative or >= BLOCK exactly when the tap lies in a neighbour tile (the halo case), and
the mask `from_shared` stops those lanes from touching memory.

Why two loads plus `tl.where`, not an `if`: Triton works on all lanes at once and has no per-lane
branches. Different lanes need different sources in the same tap, so both loads run with masks. A
masked-off lane never touches memory and returns 0. `tl.where` then picks one. A ghost lane has both
masks off, so x = 0, and `0 * M[j]` adds nothing, which is the same as skipping the tap.

### 20.5 Traces (the example, checked against the real debug output)

Block 1 (tile [4, 8), `N_ds = [5 6 7 8]`), lane 0 (i = 4):

| j | N_index | in range? | in tile? | source | value | times M[j] | running sum |
|---|---|---|---|---|---|---|---|
| 0 | 2 | yes | no | global N[2] | 3 | x 1 | 3 |
| 1 | 3 | yes | no | global N[3] | 4 | x 2 | 11 |
| 2 | 4 | yes | yes | N_ds[0] | 5 | x 3 | 26 |
| 3 | 5 | yes | yes | N_ds[1] | 6 | x 2 | 38 |
| 4 | 6 | yes | yes | N_ds[2] | 7 | x 1 | 45 |

So P[4] = 45.

Block 0, lane 0 (i = 0, ghost cells on the left):

| j | N_index | source | value | times M[j] | running sum |
|---|---|---|---|---|---|
| 0 | -2 | ghost, skip | 0 | 0 | 0 |
| 1 | -1 | ghost, skip | 0 | 0 | 0 |
| 2 | 0 | N_ds[0] | 1 | x 3 | 3 |
| 3 | 1 | N_ds[1] | 2 | x 2 | 7 |
| 4 | 2 | N_ds[2] | 3 | x 1 | 10 |

So P[0] = 10. Block 1, lane 3 (i = 7, halo on the right): taps 5, 6, 7 come from N_ds[1..3], taps 8
and 9 come from global N: 6 + 14 + 24 + 18 + 10 = 72.

Real debug output of the file (`1DConvolution_v2.py debug`, case 1, block 1, taps 0 and 1). Every
line is a whole 4-lane vector; `source` is 0 for ghost, 1 for N_ds, 2 for global N:

```text
(1, 0, 0)  ==== block (pid):  [1]
(1, 0, 0)   N_ds after barrier = the tile    :  [5. 6. 7. 8.]
(1, 0, 0)   tap j:  [0]
(1, 0, 0)     N_index                      :  [2 3 4 5]
(1, 0, 0)     in_tile                      :  [False False  True  True]
(1, 0, 0)     from_shared                   :  [False False  True  True]
(1, 0, 0)     from_global                   :  [ True  True False False]
(1, 0, 0)     N_ds index                    :  [-2 -1  0  1]
(1, 0, 0)     N_ds value (-999 = not a slot of this tile):  [-999. -999.    5.    6.]
(1, 0, 0)     N value    (-999 = ghost, outside [0, Width)):  [3. 4. 5. 6.]
(1, 0, 0)     source (0 ghost, 1 N_ds, 2 N):  [2 2 1 1]
(1, 0, 0)     value read                   :  [3. 4. 5. 6.]
(1, 0, 0)     M[j]                         :  [1.]
(1, 0, 0)     Pvalue                       :  [3. 4. 5. 6.]
(1, 0, 0)   tap j:  [1]
(1, 0, 0)     N_index                      :  [3 4 5 6]
(1, 0, 0)     source (0 ghost, 1 N_ds, 2 N):  [2 1 1 1]
(1, 0, 0)     value read                   :  [4. 5. 6. 7.]
(1, 0, 0)     M[j]                         :  [2.]
(1, 0, 0)     Pvalue                       :  [11. 14. 17. 20.]
```

Lane 0 of the vector reads: tap 0 from global N[2] = 3, tap 1 from global N[3] = 4, running sum 3
then 11, as in the first table.

### 20.6 Overall comparison

| | v0 / v1 | v2 |
|---|---|---|
| N_ds size | T + 2r (tile + halos) | T (tile only) |
| staging phases | 3 / 2 | 1 |
| tap source | always N_ds | N_ds OR global N OR ghost skip |
| per-tap work | 1 load | 2 masked loads, 4 compares, 1 select |
| slot index | t + j | t - radius + j |
| ghost cells | pre-filled with 0 in N_ds | skipped at tap time (masked loads return 0) |
| constraint between BLOCK and K | r <= T (v0), K - 1 <= T (v1) | none (a halo tap can be several tiles away) |

### 20.7 Why v2 is the slowest in Triton

Measured (section 17.5): v2 is 0.56 ms against 0.33 ms (v1) at 256 / 9, and 2.03x the no-staging
kernel. The reasons:

- N_ds is global scratch, so the staging is a write plus a read-back with no speed benefit.
- The halo taps also read global memory, so nothing is saved there either.
- Every tap does extra compare and select work: two masked loads, four compares and a select.

v2 is a good way to understand the CUDA algorithm. It is not a good Triton kernel.

### 20.8 A debug-print gotcha (interpreter mode)

When extra prints were added inside the tap loop of v2, two lines were invalid Triton:

```python
tl.device_print("    N_ds value  ", N_ds[t - radius + j])    # invalid: pointers cannot be subscripted
tl.device_print("    N value     ", N_ptr[N_index])          # invalid
```

`N_ds` and `N_ptr` are pointers, and Triton cannot subscript a pointer. The interpreter reported it as
the unhelpful `TypeError('int' object is not iterable)`. The fix reads through `tl.load`, with a mask
and a sentinel so ghost and halo lanes never read out of bounds:

```python
n_ds_slot = t - radius + j
tl.device_print("    N_ds value (-999 = not a slot of this tile)",
                tl.load(N_ds + n_ds_slot, mask=(n_ds_slot >= 0) & (n_ds_slot < BLOCK), other=-999.0))
tl.device_print("    N value    (-999 = ghost, outside [0, Width))",
                tl.load(N_ptr + N_index, mask=in_range, other=-999.0))
```

Rule of thumb: any value read from memory in a Triton kernel, even for a debug print, goes through
`tl.load(ptr + index, mask=..., other=...)`, never `ptr[index]`. The interpreter is stricter about
this than the compiled path.

---

## 21. CUDA v2: a simple one-file version of alternative strategy 3

Section 9 describes alternative strategy 3 (tiled plus caching) and a 703-line CUDA file for it.
That file carried a lot of machinery (compile-time flags, a counter enum, a tally structure). A new,
simpler file was written for the same algorithm:

`kernel/cuda/leetgpu/1DConvolution/1DConvolution_v2.cu`  (619 lines, one file)

The old 703-line file now has the name `1DConvolution_v2_1.cu` (section 22.2 explains the rename).

### 21.1 The requirements it was written against

1. Generate the CUDA file at the path above.
2. Follow the exact logic of "alternative strategy 3" (the pseudo-code in section 9.1).
3. Add detailed comments.
4. Add debug code and debug test cases.
5. Add correctness test cases and a performance check.
6. Print the perf counter values.
7. Everything in one file (no shared headers), simple logic, in the format of the prefix-sum
   `prefixSum_kogge_stone_v0_debug.cu` (a long header comment, modes, numbered sections).
8. The kernel is the pseudo-code `convolution_1D_tiled_cache_kernel` (tile-only shared array,
   `Mask_Width` as a runtime argument).
9. Plain data structures only: no counter enum, no tally structure.

### 21.2 How the file is organised

| Section | Contents |
|---|---|
| header comment | the pseudo-code, build and run lines, the algorithm, the worked example, the counter list |
| Configuration | `#define`s: `MAX_MASK_WIDTH 33`, `GUARD 256`, `N_CANARY 777.0f`, `NUM_COUNTERS 8`, `WARMUP_RUNS 10`, `TIMED_RUNS 30`; the `counter_names[]` string array; `CUDA_CHECK` |
| 1. kernels | `convolution_1D_tiled_cache_kernel<DEBUG>`, the `conv1d_direct_kernel` baseline, the `copy_kernel` ceiling |
| 2. host helpers | `make_input`, `make_mask`, `reference`, `overlap`, `model_counts` |
| 3. buffers, launch, compare | `device_N`, `device_P`, `poison`, `launch`, `compare_output`, `check_case` |
| 4a. debug suite | `run_debug`: 4 tiny cases, every step printed |
| 4b. test suite | `run_test`: 12 (tile, mask) pairs x 9 widths + 3 sweeps |
| 4c. perf suite | `time_kernel`, `print_row`, `run_perf` |
| main | `debug`, `test`, `perf`, `all` |

### 21.3 The kernel (verbatim from the file)

```cuda
__constant__ float M[MAX_MASK_WIDTH];      // the mask: every thread reads the same M[j] at the same time

template <bool DEBUG>
__global__ void convolution_1D_tiled_cache_kernel(const float *N, float *P, int Mask_Width, int Width,
                                                  unsigned long long *counters, int debug_block)
{
    extern __shared__ float N_ds[];                            // blockDim.x floats: JUST the tile
    __shared__ unsigned int tally[NUM_COUNTERS];               // this block's share of the counters

    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    bool print = DEBUG && (blockIdx.x == debug_block);

    if (counters != NULL)                                      // zero the tally (before the barrier below)
        for (int c = t; c < NUM_COUNTERS; c += blockDim.x) tally[c] = 0;

    // ---- load: ALL threads, slot t (guard 1: the ragged last block has i >= Width) ----
    N_ds[t] = (i < Width) ? N[i] : 0.0f;
    if (print)
        printf("  [load] t=%d  i=%d  N_ds[%d] = %g%s\n", t, i, t, N_ds[t], i < Width ? "" : "   (ghost: i >= Width)");
    __syncthreads();                                           // the tile is fully written

    int radius = Mask_Width / 2;
    int This_tile_start_point = blockIdx.x * blockDim.x;
    int Next_tile_start_point = (blockIdx.x + 1) * blockDim.x;
    int N_start_point = i - radius;                            // source index of tap j = 0

    if (print && t == 0) {
        printf("  N_ds after __syncthreads = the tile [%d, %d):", This_tile_start_point, Next_tile_start_point);
        for (int s = 0; s < blockDim.x; s++) printf(" %g", N_ds[s]);
        printf("\n");
    }

    float Pvalue = 0;
    int n_shared = 0, n_halo = 0;                              // tap tallies, only used by the counters
    for (int j = 0; j < Mask_Width; j++) {
        int N_index = N_start_point + j;
        const char *kind = "GHOST ";                           // kind/from/from_index/x: for the debug print only
        const char *from = "ghost";
        int from_index = N_index;
        float x = 0;                                           // value this tap reads (0 for a ghost)
        if (N_index >= 0 && N_index < Width) {
            if ((N_index >= This_tile_start_point) && (N_index < Next_tile_start_point)) {
                x = N_ds[t - radius + j];                      // in my tile: shared memory
                Pvalue += x * M[j];
                n_shared++;
                kind = "SHARED"; from = "N_ds"; from_index = t - radius + j;
            } else {
                x = N[N_index];                                // in a neighbour tile: global memory (the halo)
                Pvalue += x * M[j];
                n_halo++;
                kind = "HALO  "; from = "N"; from_index = N_index;
            }
        }
        // ONE printf that every lane reaches, so the lanes of one tap print in lane order (a printf
        // inside the branches above would come out in branch order instead).
        if (print)
            printf("  [tap]  j=%d t=%d i=%d  N_index=%3d  %s  %s[%d]=%g * M[%d]=%g  Pvalue=%g\n",
                   j, t, i, N_index, kind, from, from_index, x, j, M[j], Pvalue);
    }

    if (i < Width) P[i] = Pvalue;                              // guard 2: no store past the end of P

    if (counters != NULL) {                                    // every thread of every block takes this branch
        atomicAdd(&tally[0], (unsigned int)(i < Width));
        atomicAdd(&tally[1], (unsigned int)(i >= Width));
        atomicAdd(&tally[2], 1u);
        atomicAdd(&tally[3], (unsigned int)n_shared);
        atomicAdd(&tally[4], (unsigned int)n_halo);
        atomicAdd(&tally[5], (unsigned int)(Mask_Width - n_shared - n_halo));
        atomicAdd(&tally[6], (unsigned int)(n_shared + n_halo));
        atomicAdd(&tally[7], (unsigned int)(i < Width));
        __syncthreads();
        for (int c = t; c < NUM_COUNTERS; c += blockDim.x) atomicAdd(&counters[c], (unsigned long long)tally[c]);
    }
}
```

The launch passes the tile size as the block size and the shared-memory size at launch time:

```cuda
int blocks = (W + T - 1) / T;
convolution_1D_tiled_cache_kernel<false><<<blocks, T, T * sizeof(float)>>>(d_N, d_P, K, W, NULL, -1);
```

The baseline and ceiling kernels used by `perf`:

```cuda
// no N_ds at all: every tap read straight from global N (L1/L2 do the reuse)
__global__ void conv1d_direct_kernel(const float *N, float *P, int Mask_Width, int Width)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Width) return;
    int radius = Mask_Width / 2;
    float Pvalue = 0;
    for (int j = 0; j < Mask_Width; j++) {
        int N_index = i - radius + j;
        if (N_index >= 0 && N_index < Width) Pvalue += N[N_index] * M[j];
    }
    P[i] = Pvalue;
}

// zero math, one float in and one float out per thread
__global__ void copy_kernel(const float *N, float *P, int Width)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Width) P[i] = N[i];
}
```

Differences from the pseudo-code, all small:

1. **Guard 1** on the load: `N_ds[t] = (i < Width) ? N[i] : 0`. The pseudo-code reads `N[i]` past the end.
   The zero is never used, because taps with `N_index >= Width` are skipped.
2. **Guard 2** on the store: `if (i < Width) P[i] = Pvalue`. Otherwise `P` is written past its end.
3. **Cosmetic:** the value is first put in a local `x` (so the debug print can show it), then
   `Pvalue += x * M[j]`. The arithmetic is the same.
4. **Dynamic shared memory:** `extern __shared__` sized `blockDim.x` floats at launch, instead of a
   compile-time `TILE_WIDTH`, so the tile size can differ per test without recompiling.

### 21.4 The design choices (and why)

**Plain counters.** The eight counters are an `unsigned long long[8]` and a `const char *counter_names[8]`
array; the index of each counter is written in a comment (and in the header table). No enum, no
struct. The same two arrays (`measured[]` and `model[]`) are compared with one `memcmp`.

| Index | Counter | Example value (debug case 1) |
|---|---|---|
| 0 | tile loads (N -> N_ds), threads with i < Width | 10 |
| 1 | tile ghost fills, threads with i >= Width | 2 |
| 2 | N_ds stores (one per thread) | 12 |
| 3 | shared taps (served by N_ds) | 35 |
| 4 | halo taps (served by global N) | 12 |
| 5 | ghost skips (taps outside [0, Width)) | 13 |
| 6 | FMAs (= shared taps + halo taps) | 47 |
| 7 | global stores (P) | 10 |

**Cheap counting.** Each block keeps its own `__shared__ unsigned int tally[8]`, every thread adds to
it with shared-memory atomics, and then the block adds the tally to the global counters once. That is
8 global atomics per block, not 8 per thread. A thread-level atomic on every one of the 2^26 threads
would be far slower (not measured). The counting run is separate from the timed runs.

**One kernel, run three ways.** `check_case` runs the plain kernel (counters = NULL) and compares,
then (in debug mode) one block at a time with printing, then the counting kernel and compares again
plus the counters against the model.

**Debug prints one block at a time.** `debug_block` selects which block prints; the host loops over
the blocks, calls `cudaDeviceSynchronize` after each launch (which flushes the device `printf`), and
`fflush(stdout)` before each launch (so the host lines and device lines do not swap order when stdout
is piped to a file).

**One printf for the taps.** Lanes of a warp that take different branches execute the branches one
after the other, so a `printf` inside the branches comes out in branch order (for example lanes
t = 2, 3, 0, 1). The kernel instead records `kind`, `from`, `from_index` and `x` inside the branches
and has ONE `printf` after them, which every lane reaches together, so the lanes of one tap print in
lane order.

**Exact counter model on the host (`model_counts`).** For thread i in a block with tile
[tile_lo, tile_hi] (tile_hi = tile_lo + T - 1), the taps are the window [i - r, i + r]:

```text
in_range = |window  intersect  [0, W-1]|
shared   = |window  intersect  [max(tile_lo, 0), min(tile_hi, W-1)]|
halo     = in_range - shared
ghost    = K - in_range
```

where `|X|` is the number of integers in X. It sums these over every thread of every block, including
the ragged threads with i >= W (they run the tap loop too). Check on the worked example, thread
i = 4 (block 1, tile [4, 7]): window [2, 6], in_range 5, shared = |[4, 6]| = 3, halo 2, ghost 0.
That matches the trace in section 21.6.

For an interior block with T >= r: shared taps = T*K - r*(r+1) and halo taps = r*(r+1). At
T = 256, K = 9 (r = 4) that is 20 halo taps per block; times 262,144 blocks minus the edge effect
gives the measured 5,242,860.

**The input data.** Small integers (so every sum is exact in float and results compare exactly):
pattern 0 pseudo-random in -8..8, pattern 1 a ramp 1..13, pattern 2 an impulse. Mask kind 0 is a
symmetric triangle (1 2 3 2 1 ...), kind 1 is asymmetric (so a flipped mask is caught).

**Canaries.** N is followed by 256 floats of 777.0, P is pre-filled with NaN (`cudaMemset(..., 0xFF, ...)`,
and 0xFFFFFFFF is a NaN) and after the run the 256 floats after P must still be NaN.

### 21.5 Build and run

```text
export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 -o 1DConvolution_v2 1DConvolution_v2.cu
./1DConvolution_v2 [debug|test|perf|all]        (default: all)
```

### 21.6 Debug output (real, case 1: TILE = 4, K = 5, Width = 10)

The four debug cases:

| Case | TILE | K | Width | What it exercises |
|---|---|---|---|---|
| 1 | 4 | 5 | 10 | the worked example: 3 blocks, last one ragged |
| 2 | 4 | 3 | 8 | Width a multiple of the tile, asymmetric mask [1 2 3] |
| 3 | 2 | 7 | 7 | radius 3 > tile 2: halo taps reach the next-but-one tile |
| 4 | 8 | 5 | 5 | one ragged block: 5 real elements, 3 threads past the end |

Block 1 of case 1 (tile [4, 8)), exactly as printed:

```text
---- block 1  (tile [4, 8)) ----
  [load] t=0  i=4  N_ds[0] = 5
  [load] t=1  i=5  N_ds[1] = 6
  [load] t=2  i=6  N_ds[2] = 7
  [load] t=3  i=7  N_ds[3] = 8
  N_ds after __syncthreads = the tile [4, 8): 5 6 7 8
  [tap]  j=0 t=0 i=4  N_index=  2  HALO    N[2]=3 * M[0]=1  Pvalue=3
  [tap]  j=0 t=1 i=5  N_index=  3  HALO    N[3]=4 * M[0]=1  Pvalue=4
  [tap]  j=0 t=2 i=6  N_index=  4  SHARED  N_ds[0]=5 * M[0]=1  Pvalue=5
  [tap]  j=0 t=3 i=7  N_index=  5  SHARED  N_ds[1]=6 * M[0]=1  Pvalue=6
  [tap]  j=1 t=0 i=4  N_index=  3  HALO    N[3]=4 * M[1]=2  Pvalue=11
  [tap]  j=1 t=1 i=5  N_index=  4  SHARED  N_ds[0]=5 * M[1]=2  Pvalue=14
  [tap]  j=1 t=2 i=6  N_index=  5  SHARED  N_ds[1]=6 * M[1]=2  Pvalue=17
  [tap]  j=1 t=3 i=7  N_index=  6  SHARED  N_ds[2]=7 * M[1]=2  Pvalue=20
  [tap]  j=2 t=0 i=4  N_index=  4  SHARED  N_ds[0]=5 * M[2]=3  Pvalue=26
  [tap]  j=2 t=1 i=5  N_index=  5  SHARED  N_ds[1]=6 * M[2]=3  Pvalue=32
  [tap]  j=2 t=2 i=6  N_index=  6  SHARED  N_ds[2]=7 * M[2]=3  Pvalue=38
  [tap]  j=2 t=3 i=7  N_index=  7  SHARED  N_ds[3]=8 * M[2]=3  Pvalue=44
  [tap]  j=3 t=0 i=4  N_index=  5  SHARED  N_ds[1]=6 * M[3]=2  Pvalue=38
  [tap]  j=3 t=1 i=5  N_index=  6  SHARED  N_ds[2]=7 * M[3]=2  Pvalue=46
  [tap]  j=3 t=2 i=6  N_index=  7  SHARED  N_ds[3]=8 * M[3]=2  Pvalue=54
  [tap]  j=3 t=3 i=7  N_index=  8  HALO    N[8]=9 * M[3]=2  Pvalue=62
  [tap]  j=4 t=0 i=4  N_index=  6  SHARED  N_ds[2]=7 * M[4]=1  Pvalue=45
  [tap]  j=4 t=1 i=5  N_index=  7  SHARED  N_ds[3]=8 * M[4]=1  Pvalue=54
  [tap]  j=4 t=2 i=6  N_index=  8  HALO    N[8]=9 * M[4]=1  Pvalue=63
  [tap]  j=4 t=3 i=7  N_index=  9  HALO    N[9]=10 * M[4]=1  Pvalue=72
```

The first lane's final value is 45 (the same P[4] = 45 as in the trace of section 20.5), and lane 3's
is 72. Note that the lines are grouped by tap j and, inside a tap, ordered by lane t.

Result and counters of case 4 (3 threads past the end), as printed:

```text
---- result ----
  P (GPU) = -13 -5 10 4 17
  P (CPU) = -13 -5 10 4 17
  counters (measured == model):
    0 tile loads (N -> N_ds)         5
    1 tile ghost fills (i >= Width)  3
    2 N_ds stores                    8
    3 shared taps (N_ds)             22
    4 halo taps (global N)           0
    5 ghost skips (taps)             18
    6 FMAs                           22
    7 global stores (P)              5
  debug case 4: PASSED
```

Case 1's counters equal the header example exactly: 10 / 2 / 12 / 35 / 12 / 13 / 47 / 10.

### 21.7 Test results

`./1DConvolution_v2 test`: **1008 cases, 0 failures** (`ALL CHECKS PASSED`).

| Group | Cases |
|---|---|
| (tile, mask) pairs (4,1) (4,3) (4,13) (8,5) (8,33) (32,3) (32,9) (32,33) (64,31) (128,9) (256,9) (1024,31), each with widths 1, 2, T-1, T, T+1, 3T, 3T+1, 1000, 4097 | 12 x 9 = 108 |
| sweeps over every Width 1..300: (8,5), (4,13), (32,9) | 3 x 300 = 900 |

The pairs include radius > tile: (4,13) has r = 6 > 4, (8,33) has r = 16 > 8, (32,33) has r = 16 < 32
for contrast. The inputs and masks cycle through the patterns of section 21.4.

**Mutation check.** To be sure the tests can fail, seven deliberately broken copies of the kernel
were compiled and run against `test`:

| Mutation | Result |
|---|---|
| tile end moved by one (`Next_tile_start_point + 1`) | caught (`SOME CHECKS FAILED`) |
| tile start made exclusive (`N_index > This_tile_start_point`) | caught |
| no store guard (`P[i] = Pvalue` unconditionally) | caught |
| no load guard (`N_ds[t] = N[i]`) | **not caught** |
| flipped slot index (`N_ds[t + radius - j]`) | caught |
| ghost lower bound `N_index > 0` | caught |
| ghost upper bound `N_index <= Width` | caught |

The surviving mutant is an equivalent mutant for the output: without the load guard, ghost lanes
(i >= Width) copy the 777.0 canary into their `N_ds` slot, but that slot is never read (taps with
`N_index >= Width` are skipped), and the read stays inside the canary region, so neither the result
nor the memory check can see it. It is a memory-safety guard, observable only with a tool that tracks
reads past the logical end. (A first attempt at the mutation run replaced the pseudo-code in the
header COMMENT instead of the kernel line and reported a false "not caught"; mutation scripts must
match the code line, not the comment.)

### 21.8 Performance (Width = 2^26, GB200, 10 warm-up + 30 timed runs, minimum time)

| TILE / K | copy ms | direct ms | v2 ms | v2 GB/s | v2 GFLOP/s | v2 as % of copy | global reads per element |
|---|---|---|---|---|---|---|---|
| 256 / 5 | 0.183 | 0.242 | 0.340 | 1577.1 | 1971.4 | 54% | 1.0234 |
| 256 / 9 | 0.184 | 0.313 | 0.430 | 1247.5 | 2806.8 | 43% | 1.0781 |
| 256 / 31 | 0.181 | 0.901 | 1.022 | 525.4 | 4072.1 | 18% | 1.9375 |
| 32 / 31 | 1.102 | 1.104 | 1.857 | 289.1 | 2240.2 | 59% | 8.5000 |
| 1024 / 9 | 0.211 | 0.345 | 0.497 | 1079.3 | 2428.4 | 42% | 1.0195 |

GB/s counts one float in and one float out per element (8 bytes); GFLOP/s counts 2*K per element.
"copy" is the ceiling (no math), "direct" is the kernel with no N_ds.

Kernel resources (from `cudaFuncGetAttributes`): 23 registers per thread, 0 B local memory, 32 B
static shared (the tally) + T*4 B dynamic shared. Occupancy: 8 blocks per SM = 100% at T = 256, 32
blocks per SM = 50% at T = 32, 2 blocks per SM = 100% at T = 1024.

Software counters for 256 / 9 (all checked against the model):

```text
  0 tile loads (N -> N_ds)             67108864          1.0000 per element
  1 tile ghost fills (i >= Width)             0
  2 N_ds stores                        67108864          1.0000
  3 shared taps (N_ds)                598736896          8.9219
  4 halo taps (global N)                5242860          0.0781
  5 ghost skips (taps)                       20          0.0000
  6 FMAs                              603979756          9.0000
  7 global stores (P)                  67108864          1.0000
  global read requests per element = (tile loads + halo taps) / Width = 1.0781
```

**Cross-check with Triton.** The counters of this CUDA file and of the Triton `1DConvolution_v2.py`
are identical for every perf case that was compared (256 / 5, 256 / 9, 256 / 31): for example at
256 / 31 both print shared taps 2,017,460,224, halo taps 62,914,320, ghost skips 240, FMAs
2,080,374,544. The same algorithm, counted by two independent implementations, gives the same numbers.

Ranking: the direct kernel (no N_ds) beats this kernel at the small masks (0.242 against 0.340 at
256 / 5), and the two are close at K = 31 (0.901 against 1.022). So in CUDA too, strategy 3 is the
slowest of the strategies here, as it is in Triton. Reading of the cause (a hypothesis, no hardware
counters available): extra branching per tap and halo taps that are global loads.

### 21.9 The lesson: the debug flag must be a compile-time switch

The first version of this file made the debug print a RUNTIME condition (`bool print = (blockIdx.x ==
debug_block)` with no template). Everything passed, but the perf numbers were wrong in a useful way:

| Case | Runtime debug flag | Compile-time `template <bool DEBUG>` |
|---|---|---|
| 256 / 5, time | 0.787 ms | 0.340 ms |
| 256 / 9, time | 1.242 ms | 0.430 ms |
| 256 / 31, time | 6.347 ms | 1.022 ms |
| 32 / 31, time | 6.508 ms | 1.857 ms |
| registers per thread | 35 | 23 |
| local memory | 72 B | 0 B |
| occupancy at T = 256 | 75% | 100% |

With a runtime flag the compiler cannot remove the `printf` calls from the compiled kernel. The
measured differences (more registers, 72 B of local memory, lower occupancy) are consistent with the
loop carrying the printf argument buffer and the extra `kind` / `from` string selections (the cause
is inferred, not inspected in the assembly). The timed kernel was then up to 7x slower than the
no-staging kernel (6.347 ms against 0.901 ms at 256 / 31) instead of 1.13x (1.022 ms against
0.901 ms). Making `DEBUG` a template parameter (`launch()` uses `<true>` when `debug_block >= 0`,
otherwise `<false>`) compiles all of that away, and the timed kernel is the kernel without any debug
cost. This is the only template in the kernel; it is there for a measured reason.

### 21.10 CUDA v2 against Triton v2

| | CUDA `1DConvolution_v2.cu` | Triton `1DConvolution_v2.py` |
|---|---|---|
| N_ds | `extern __shared__`, T floats, on chip | a row of T floats in global scratch per program |
| halo taps | a divergent branch per tap in each thread | two masked loads and `tl.where` for all lanes |
| ghost taps | `if (N_index >= 0 && N_index < Width)`: really skipped | masked loads return 0, so 0 * M[j] is added |
| debug | device `printf`, one block at a time, lanes in order | `tl.device_print` of whole vectors (interpreter) |
| min time 256 / 5 | 0.340 ms | 0.3952 ms |
| min time 256 / 9 | 0.430 ms | 0.5591 ms |
| min time 256 / 31 | 1.022 ms | 1.4719 ms |
| min time 32 / 31 | 1.857 ms | 1.4598 ms |
| min time 1024 / 9 | 0.497 ms | 0.5819 ms |
| counters | identical (where compared) | identical |

The two harnesses differ (each file times with its own code), so the time comparison is loose; the
equal counters are the exact part.

---

## 22. Update: file inventory, naming map and caveats for sections 17 to 21

### 22.1 New and changed files

| File | Lines | Modified | What it is |
|---|---|---|---|
| `kernel/triton/leetgpu/1DConvolution/1DConvolution_v0.py` | 530 | Nov 21 21:07 | Triton port of the textbook three-step halo kernel (section 17) |
| `kernel/triton/leetgpu/1DConvolution/1DConvolution_v1.py` | 555 | Nov 21 22:52 | Triton port of alternative strategy 1, uniform window (section 17) |
| `kernel/triton/leetgpu/1DConvolution/1DConvolution_v2.py` | 580 | Nov 22 01:14 | Triton port of tile-only plus caching (sections 17, 20) |
| `kernel/cuda/leetgpu/1DConvolution/1DConvolution_v2.cu` | 619 | Nov 22 05:34 | the NEW simple one-file CUDA strategy 3 (section 21) |
| `kernel/cuda/leetgpu/1DConvolution/1DConvolution_v2_1.cu` | 703 | Nov 21 01:59 | the OLD strategy 3 file of section 9 (it used to be called `1DConvolution_v2.cu`) |
| `kernel/triton/leetgpu/1DConvolution/1DConvolution_v0.md` | this file | - | these notes |

### 22.2 The naming map, extended

| Algorithm | CUDA name | Triton name |
|---|---|---|
| textbook: left halo, center, right halo | strategy 0 here; "strategy 1" in the early files | `1DConvolution_v0.py` ("alternative strategy 1 (tile + halo staged)" in its header) |
| uniform window load, two loads (T >= K - 1) | "alternative strategy 1" (`v1.cu`) | `1DConvolution_v1.py` |
| tile only in N_ds, halo from global memory | "alternative strategy 3": `1DConvolution_v2.cu` (new, simple) and `1DConvolution_v2_1.cu` (old) | `1DConvolution_v2.py` ("alternative strategy 2" in its header) |
| every thread reads global memory | "naive", and `conv1d_direct_kernel` | `conv1d_direct_kernel` in each Triton file |

Section 16.1 above lists `1DConvolution_v2.cu` (703 lines, Nov 21 01:59) as the strategy 3 file. That
file is now `1DConvolution_v2_1.cu`; the name `1DConvolution_v2.cu` belongs to the new 619-line file.
The binary `1DConvolution_v2` in the CUDA folder was rebuilt from the new file.

### 22.3 Caveats

- **Folder name:** this document lives in `kernel/triton/leetgpu/1DConvolution/` (with the "n"). The
  path in the request was written without the "n", and no folder of that spelling exists, so the
  existing file was appended to in place.
- **File length:** the new `1DConvolution_v2.cu` is 619 lines, slightly over the 600-line guideline;
  about 110 of them are the header comment, and one file was requested. The three Triton files are
  530, 555 and 580 lines.
- **No git:** the project folder is still not a git repository, so none of this is versioned.
- **Timing noise:** the medians of some Triton cases (32 / 31, and v2 at 256 / 31) are 2x to 3x their
  minima in the run recorded here, so the tables use minimum times for comparisons; minima repeat to a
  few percent between runs.
- **Different harnesses:** the CUDA and Triton files time with their own code, so comparing a CUDA
  number with a Triton number is a rough guide only. Comparing counters is exact.
- **The equivalent mutant:** removing the load guard in the CUDA v2 kernel is not detected (section
  21.7). It is a memory-safety guard for reads past the end, invisible to the output check.
- **No hardware counters:** Nsight Compute does not work on this machine, so "the halo probably hits in
  L2" is supported by timing and request counts only.

### 22.4 Ideas for next steps (none of these is done)

1. `git init` the project and commit the three Triton files and the two CUDA strategy 3 files.
2. Retire `1DConvolution_v2_1.cu` once nothing refers to it, or fold its extra perf reporting into
   the simple file only if it is really missing.
3. Try a Triton v2 variant that loads the halo as one extra masked block load per tile edge instead of
   one masked load per tap, to see whether the per-tap select is the real cost.
4. Check the Triton v0 and v1 ports with a vectorised (float4-like) tile width, as suggested for CUDA
   in section 16.4.

---

End of the appended notes (sections 17 to 22).


#endif