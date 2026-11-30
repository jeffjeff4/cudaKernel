#include <cuda_runtime.h>

#define cdiv(a, b) (a+b+1) / b

#define BLOCK 256
#define SIZE 10000

//prefixsum
//---------------------------------------------------------------------------------------------------
//method0
//correct
/*
__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {
    int n = threadIdx.x + blockDim.x * blockIdx.x;
    int t = threadIdx.x;
    if (n >= N) return;
    __shared__ float sh[BLOCK];
    sh[t] = input[n];
    __syncthreads();

    int step = 1;
    while (step < BLOCK) {
        float tmp = sh[t];
        if (t >= step) {
            tmp += sh[t-step];
        }
        step *= 2;
        __syncthreads();
        sh[t] = tmp;
        __syncthreads();
    }
    output[n] = sh[t];
    if (t == BLOCK-1) {
        block_sums[blockIdx.x] = sh[t];
    }
}

__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    int n = threadIdx.x + blockDim.x * (b+1);
    if (n >= N) return;
    output[n] += block_sums[b];
}

void scan(const float* input, float* output, int N) {
    float* block_sums;
    int block_sums_len = cdiv(N, BLOCK);

    cudaMalloc((void**)&block_sums, block_sums_len * sizeof(float));
    scanBlock<<<cdiv(N, BLOCK), BLOCK>>>(input, output, N, block_sums);
    if (N <= BLOCK) return;
    scan(block_sums, block_sums, block_sums_len);
    mergeWithBlockSums<<<cdiv(N-BLOCK, BLOCK), BLOCK>>>(output, N, block_sums);
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    scan(input, output, N);
} 
*/

//---------------------------------------------------------------------------------------------------
//method1
//correct
/*
__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {
    int n = threadIdx.x + blockDim.x * blockIdx.x;
    int t = threadIdx.x;
    if (n >= N) return;
    __shared__ float sh[BLOCK];
    sh[t] = input[n];
    __syncthreads();

    int step = 1;
    while (step < BLOCK) {
    //while (step <= t) {
        float tmp = sh[t];
        if (t >= step) {
            tmp += sh[t-step];
        }
        step *= 2;
        __syncthreads();
        sh[t] = tmp;
        __syncthreads();
    }
    output[n] = sh[t];
    if (t == BLOCK-1) {
        block_sums[blockIdx.x] = sh[t];
    }
}

__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    int n = threadIdx.x + blockDim.x * (b+1);
    if (n >= N) return;
    output[n] += block_sums[b];
}

void scan(const float* input, float* output, int N) {
    float* block_sums;
    int block_sums_len = cdiv(N, BLOCK);

    cudaMalloc((void**)&block_sums, block_sums_len * sizeof(float));
    scanBlock<<<cdiv(N, BLOCK), BLOCK>>>(input, output, N, block_sums);
    if (N <= BLOCK) return;
    scan(block_sums, block_sums, block_sums_len);
    mergeWithBlockSums<<<cdiv(N-BLOCK, BLOCK), BLOCK>>>(output, N, block_sums);
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    scan(input, output, N);
} 
*/




//---------------------------------------------------------------------------------------------------
//method2
//correct
/*

#include <cuda_runtime.h>

// A more standard and correct ceiling division macro
#define cdiv(a, b) (a + b - 1) / b 

#define BLOCK 256

//
// * This kernel implements a two-phase (up-sweep and down-sweep)
// * parallel scan.

__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {
    int n = threadIdx.x + blockDim.x * blockIdx.x;
    int t = threadIdx.x;

    // Use a temporary variable to hold this thread's original value
    float my_val = 0.0f;
    if (n < N) {
        my_val = input[n];
    }
    
    __shared__ float sh[BLOCK];
    sh[t] = my_val;
    __syncthreads();

    // --- PHASE 1: Up-Sweep (Reduce Phase) ---
    // This builds a "summation tree" in shared memory.
    // We use step *= 2.
    int step = 1;
    while (step < BLOCK) {
        // Threads at the end of each segment add the sum 
        // from the end of the previous segment.
        if (t % (2 * step) == (2 * step) - 1) {
            sh[t] += sh[t - step];
        }
        step *= 2;
        __syncthreads(); // Sync at each level of the tree
    }

    // --- Save Total Sum and Clear Last Element ---
    float block_sum_val = 0.0f;
    if (t == BLOCK - 1) {
        block_sum_val = sh[t]; // Save the block's total sum
        sh[t] = 0.0f;          // Clear the last element for the down-sweep
    }
    __syncthreads();

    // --- PHASE 2: Down-Sweep (Scan Phase) ---
    // This is the step /= 2 part you asked for!
    // It walks back down the tree, propagating partial sums.
    step = BLOCK / 2;
    while (step >= 1) {
        // Check if thread 't' is at the end of the *first*
        // half of a segment (e.g., t=1, 3, 5... or t=1, 5... etc.)
        if (t % (2 * step) == step - 1) {
            // Swap the "left" and "right" sums and
            // propagate the sum to the "right" element.
            float tmp = sh[t];           // Save left (e.g., sh[step-1])
            sh[t] = sh[t + step];        // Set left = right (e.g., sh[2*step-1])
            sh[t + step] = tmp + sh[t + step]; // Set right = left_original + right
        }
        step /= 2;
        __syncthreads(); // Sync at each level
    }

    // --- Final Step: Inclusive Scan ---
    // At this point, sh[t] holds the *exclusive* scan
    // (the sum of all elements *before* t).
    // To get the inclusive scan, we add the original value.
    if (n < N) {
        output[n] = sh[t] + my_val;
    }

    // The last thread writes the total sum it saved earlier.
    if (t == BLOCK - 1) {
        block_sums[blockIdx.x] = block_sum_val;
    }
}

// NO CHANGES to this kernel. It's correct.
__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    int n = threadIdx.x + blockDim.x * (b+1);
    if (n >= N) return;
    output[n] += block_sums[b];
}

// NO CHANGES to this host function.
// (Added cudaFree for correctness)
void scan(const float* input, float* output, int N) {
    float* block_sums;
    int block_sums_len = cdiv(N, BLOCK);

    cudaMalloc((void**)&block_sums, block_sums_len * sizeof(float));
    scanBlock<<<cdiv(N, BLOCK), BLOCK>>>(input, output, N, block_sums);
    
    if (N <= BLOCK) {
        cudaFree(block_sums);
        return;
    }
    
    scan(block_sums, block_sums, block_sums_len);
    mergeWithBlockSums<<<cdiv(N-BLOCK, BLOCK), BLOCK>>>(output, N, block_sums);
    
    cudaFree(block_sums); // Free the temporary memory
}

// NO CHANGES to this function.
extern "C" void solve(const float* input, float* output, int N) {
    scan(input, output, N);
}

*/

//---------------------------------------------------------------------------------------------------
//method3
//correct
///*

#include <cuda_runtime.h>

// A more standard and correct ceiling division macro
#define cdiv(a, b) ((a + b - 1) / b)

#define BLOCK 256

//
// * @brief This kernel implements a correct two-phase (up-sweep and down-sweep)
// * parallel Blelloch scan within a block.
// *
// * It correctly calculates two things:
// * 1. The INCLUSIVE scan of its local chunk, which it writes to 'output'.
// * 2. The TOTAL SUM of its local chunk, which it writes to 'block_sums'.
//

__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {
    int n = threadIdx.x + blockDim.x * blockIdx.x;
    int t = threadIdx.x;

    // Use a standard name for shared memory
    __shared__ float sh[BLOCK];
    float my_val; // To store the original value

    // 1. Load data safely
    // Each thread loads its original value and also stores it in shared mem
    if (n < N) {
        my_val = input[n];
        sh[t] = my_val;
    } else {
        // Use 0.0 (identity for +) for out-of-bounds threads
        my_val = 0.0f; 
        sh[t] = 0.0f;
    }
    __syncthreads();

    // --- PHASE 1: Up-Sweep (Reduction / Build Sum Tree) ---
    // This builds the tree of partial sums in shared memory
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        // A thread at 't' adds the value from 't - stride'
        // We only need to check if 't' is a "right-child" index
        if ((t + 1) % (2 * stride) == 0) {
            sh[t] += sh[t - stride];
        }
        __syncthreads(); // Wait for all sums at this level
    }

    // --- Save Total Block Sum ---
    // The total sum for the entire block is now in the last element
    if (t == (blockDim.x - 1)) {
        block_sums[blockIdx.x] = sh[t];
        // Set the last element to 0 (identity) for the down-sweep
        sh[t] = 0.0f; 
    }
    __syncthreads();

    // --- PHASE 2: Down-Sweep (Distribute Exclusive Sums) ---
    // Now we "push" the exclusive prefix sums down the tree
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        // This thread is a "parent" (a right-child one)
        if ((t + 1) % (2 * stride) == 0) {
            // Save its left child's partial sum
            float left_child_val = sh[t - stride];
            // Pass its own exclusive sum (from "above") to its left child
            sh[t - stride] = sh[t];
            // Its own value becomes the inclusive sum for its right child
            sh[t] = sh[t] + left_child_val;
        }
        __syncthreads(); // Wait for this level to finish
    }

    // --- Final Write ---
    // sh[t] now holds the EXCLUSIVE scan of the block.
    // We add the thread's original value to make it INCLUSIVE.
    if (n < N) {
        output[n] = sh[t] + my_val;
    }
}

// NO CHANGES to this kernel. It's correct.
__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    // Start at the *second* block (index 1)
    int n = threadIdx.x + blockDim.x * (b + 1);
    if (n >= N) return;
    
    // Add the total sum of the *previous* block
    // (which is at block_sums[b], since the scan of sums is inclusive)
    output[n] += block_sums[b];
}

// Host function to perform the full, multi-block scan
void scan(const float* input, float* output, int N) {
    float* block_sums;
    int block_sums_len = cdiv(N, BLOCK);

    cudaMalloc((void**)&block_sums, block_sums_len * sizeof(float));
    
    // 1. Run scanBlock on all blocks
    // This calculates the local inclusive scan for each block
    // and stores each block's total sum in 'block_sums'
    scanBlock<<<cdiv(N, BLOCK), BLOCK>>>(input, output, N, block_sums);
    cudaDeviceSynchronize(); // Wait for it to finish

    // If we only had one block, we're done!
    if (N <= BLOCK) {
        cudaFree(block_sums);
        return;
    }
    
    // 2. Recursively scan the block sums
    // This turns [sumB0, sumB1, sumB2] into
    // [sumB0, sumB0+sumB1, sumB0+sumB1+sumB2]
    scan(block_sums, block_sums, block_sums_len);
    
    // 3. Add the scanned sums to the local block scans
    // We skip the first block (which needs no offset)
    mergeWithBlockSums<<<cdiv(N-BLOCK, BLOCK), BLOCK>>>(output, N, block_sums);
    cudaDeviceSynchronize(); // Wait for merge
    
    cudaFree(block_sums); // Free the temporary memory
}

// NO CHANGES to this function.
extern "C" void solve(const float* input, float* output, int N) {
    scan(input, output, N);
}
//*/

//---------------------------------------------------------------------------------------------------
//below are wrong methods
//---------------------------------------------------------------------------------------------------


//---------------------------------------------------------------------------------------------------
//method10
//wrong
/*
__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {
    int n = threadIdx.x + blockDim.x * blockIdx.x;
    int t = threadIdx.x;
    if (n >= N) return;
    __shared__ float sh[BLOCK];
    sh[t] = input[n];
    __syncthreads();

    int step = t;
    while (step >= 1) {
    //while (step <= t) {
        float tmp = sh[t];
        if (t >= step) {
            tmp += sh[t-step];
        }
        step /= 2;
        __syncthreads();
        sh[t] = tmp;
        __syncthreads();
    }
    output[n] = sh[t];
    if (t == BLOCK-1) {
        block_sums[blockIdx.x] = sh[t];
    }
}

__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    int n = threadIdx.x + blockDim.x * (b+1);
    if (n >= N) return;
    output[n] += block_sums[b];
}

void scan(const float* input, float* output, int N) {
    float* block_sums;
    int block_sums_len = cdiv(N, BLOCK);

    cudaMalloc((void**)&block_sums, block_sums_len * sizeof(float));
    scanBlock<<<cdiv(N, BLOCK), BLOCK>>>(input, output, N, block_sums);
    if (N <= BLOCK) return;
    scan(block_sums, block_sums, block_sums_len);
    mergeWithBlockSums<<<cdiv(N-BLOCK, BLOCK), BLOCK>>>(output, N, block_sums);
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    scan(input, output, N);
} 
*/

//---------------------------------------------------------------------------------------------------
//method11
//wrong
//need to debug
/*

#include <cuda_runtime.h>

// A more standard and correct ceiling division macro
#define cdiv(a, b) (a + b - 1) / b 

#define BLOCK 256

__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {
    int n = threadIdx.x + blockDim.x * blockIdx.x;
    int t = threadIdx.x;

    if (n >= N) return;
    __shared__ float sh[BLOCK];
    float my_val; // To store the original value

    // 1. Load data safely
    // Each thread loads its original value and also stores it in shared mem
    if (n < N) {
        my_val = input[n];
        sh[t] = my_val;
    } else {
        // Use 0.0 (identity for +) for out-of-bounds threads
        my_val = 0.0f; 
        sh[t] = 0.0f;
    }
    __syncthreads();

    for (unsigned int step=1; step<blockDim.x; step *= 2) {
        if (t % (2 * step) == 0) {
            sh[t] += sh[t+step];
        }
        __syncthreads();
    }

    if (t == 0) {
        output[n] = sh[t];
        block_sums[blockIdx.x] = sh[t];
    }
}

// NO CHANGES to this kernel. It's correct.
__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    int n = threadIdx.x + blockDim.x * (b+1);
    if (n >= N) return;
    output[n] += block_sums[b];
}

// NO CHANGES to this host function.
// (Added cudaFree for correctness)
void scan(const float* input, float* output, int N) {
    float* block_sums;
    int block_sums_len = cdiv(N, BLOCK);

    cudaMalloc((void**)&block_sums, block_sums_len * sizeof(float));
    scanBlock<<<cdiv(N, BLOCK), BLOCK>>>(input, output, N, block_sums);
    
    if (N <= BLOCK) {
        cudaFree(block_sums);
        return;
    }
    
    scan(block_sums, block_sums, block_sums_len);
    mergeWithBlockSums<<<cdiv(N-BLOCK, BLOCK), BLOCK>>>(output, N, block_sums);
    
    cudaFree(block_sums); // Free the temporary memory
}

// NO CHANGES to this function.
extern "C" void solve(const float* input, float* output, int N) {
    scan(input, output, N);
}
*/


//---------------------------------------------------------------------------------------------------
//method12
//wrong
//need to debug
/*

#include <cuda_runtime.h>

// A more standard and correct ceiling division macro
#define cdiv(a, b) (a + b - 1) / b 

#define BLOCK 256

__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {
    int n = threadIdx.x + blockDim.x * blockIdx.x;
    int t = threadIdx.x;

    if (n >= N) return;
    __shared__ float sh[BLOCK];
    float my_val; // To store the original value

    // 1. Load data safely
    // Each thread loads its original value and also stores it in shared mem
    if (n < N) {
        my_val = input[n];
        sh[t] = my_val;
    } else {
        // Use 0.0 (identity for +) for out-of-bounds threads
        my_val = 0.0f; 
        sh[t] = 0.0f;
    }
    __syncthreads();

    for (unsigned int step=blockDim.x/2; step>0; step>>=1) {
        if (t < step) {
            sh[t] += sh[t+step];
        }
        __syncthreads();
    }

    if (t == 0) {
        output[n] = sh[t];
        block_sums[blockIdx.x] = sh[t];
    }
}

// NO CHANGES to this kernel. It's correct.
__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    int n = threadIdx.x + blockDim.x * (b+1);
    if (n >= N) return;
    output[n] += block_sums[b];
}

// NO CHANGES to this host function.
// (Added cudaFree for correctness)
void scan(const float* input, float* output, int N) {
    float* block_sums;
    int block_sums_len = cdiv(N, BLOCK);

    cudaMalloc((void**)&block_sums, block_sums_len * sizeof(float));
    scanBlock<<<cdiv(N, BLOCK), BLOCK>>>(input, output, N, block_sums);
    
    if (N <= BLOCK) {
        cudaFree(block_sums);
        return;
    }
    
    scan(block_sums, block_sums, block_sums_len);
    mergeWithBlockSums<<<cdiv(N-BLOCK, BLOCK), BLOCK>>>(output, N, block_sums);
    
    cudaFree(block_sums); // Free the temporary memory
}

// NO CHANGES to this function.
extern "C" void solve(const float* input, float* output, int N) {
    scan(input, output, N);
}
//*/


//---------------------------------------------------------------------------------------------------
//method13
//wrong
/*

__device__ void warpReduce(volatile float* sdata, int tid) {
    sdata[tid] += sdata[tid + 32];
    sdata[tid] += sdata[tid + 16];
    sdata[tid] += sdata[tid + 8];
    sdata[tid] += sdata[tid + 4];
    sdata[tid] += sdata[tid + 2];
    sdata[tid] += sdata[tid + 1];
}

__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {
    int n = threadIdx.x + blockDim.x * blockIdx.x;
    int t = threadIdx.x;
    if (n >= N) return;
    volatile __shared__ float sh[BLOCK];
    sh[t] = input[n];
    __syncthreads();

    for (unsigned int step=blockDim.x/2; step>32; step>>=1) {
        if (t < step) {
            sh[t] += sh[t+step];
        }
        __syncthreads();
    }

    if (t < 32) {
        warpReduce(sh, t);
    }

    if (t == 0) {
        output[n] = sh[t];
        block_sums[blockIdx.x] = sh[t];
    }
}

__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    int n = threadIdx.x + blockDim.x * (b+1);
    if (n >= N) return;
    output[n] += block_sums[b];
}

void scan(const float* input, float* output, int N) {
    float* block_sums;
    int block_sums_len = cdiv(N, BLOCK);

    cudaMalloc((void**)&block_sums, block_sums_len * sizeof(float));
    scanBlock<<<cdiv(N, BLOCK), BLOCK>>>(input, output, N, block_sums);
    if (N <= BLOCK) return;
    scan(block_sums, block_sums, block_sums_len);
    mergeWithBlockSums<<<cdiv(N-BLOCK, BLOCK), BLOCK>>>(output, N, block_sums);
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    scan(input, output, N);
} 
*/


//------------------------------------------------------------------------------
//question 0:
/*
please explain in /home/z0s06al/cuda/leet/prefixSumV0/prefixSumV0.cu, method0

Read [](file:///home/z0s06al/cuda/leet/prefixSumV0/prefixSumV0.cu#1-1), lines 1 to 400

## Method 0 — Hillis-Steele block scan + recursive block-sums scan + merge

Method 0 implements an **inclusive prefix sum** using three coordinated kernels/steps:

1. **`scanBlock`** — Each block does an inclusive scan over its 256 elements using the **Hillis-Steele** (naïve parallel) algorithm, and outputs the block's grand total to `block_sums[blockIdx.x]`.
2. **Recursive `scan(block_sums, ...)`** — Prefix-sum the block totals themselves.
3. **`mergeWithBlockSums`** — Add each block's cumulative offset to the elements of the *next* block.

Result: a global inclusive prefix sum across all N elements.

---

## Step 1 — `scanBlock`: the Hillis-Steele algorithm

```cpp
__shared__ float sh[BLOCK];
sh[t] = input[n];
__syncthreads();

int step = 1;
while (step < BLOCK) {
    float tmp = sh[t];
    if (t >= step) tmp += sh[t-step];
    step *= 2;
    __syncthreads();      // (a)
    sh[t] = tmp;
    __syncthreads();      // (b)
}
output[n] = sh[t];
```

### The Hillis-Steele idea

In each pass with `step = 1, 2, 4, 8, …`, every thread `t` (with `t ≥ step`) does:

$$\text{sh}[t] \leftarrow \text{sh}[t] + \text{sh}[t-\text{step}]$$

After `log₂(BLOCK)` passes, `sh[t]` holds the sum of `input[0..t]` — the inclusive prefix sum.

### Why the doubling works

At pass with `step = k`, thread `t` combines its current value (which already represents the sum of `k` elements ending at `t`) with the value at `t-k` (also `k` elements ending at `t-k`). The result covers `2k` elements ending at `t`. So each pass doubles the "reach" of each cell:
- After `step=1`: each cell covers 2 elements.
- After `step=2`: each cell covers 4 elements.
- After `step=4`: 8 elements. …
- After the final pass: `BLOCK` elements — the full prefix.

### Worked example — `BLOCK = 8`, `input = [1, 2, 3, 4, 5, 6, 7, 8]`

| Pass | sh[0] | sh[1] | sh[2] | sh[3] | sh[4] | sh[5] | sh[6] | sh[7] |
|---|---|---|---|---|---|---|---|---|
| init | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| step=1 | 1 | **3** | **5** | **7** | **9** | **11** | **13** | **15** |
| step=2 | 1 | 3 | **6** | **10** | **14** | **18** | **22** | **26** |
| step=4 | 1 | 3 | 6 | 10 | **15** | **21** | **28** | **36** |

Final row = `[1, 3, 6, 10, 15, 21, 28, 36]` — the inclusive prefix sum ✓.

Notice at each pass, only cells with `t ≥ step` are updated (the guard `if (t >= step)`), so cells 0..step-1 stay unchanged.

### Why two `__syncthreads()` and the `tmp` variable

Look at pass `step=1`:
- Thread 2 needs to compute `sh[2] = sh[2] + sh[1]`.
- Thread 1 needs to compute `sh[1] = sh[1] + sh[0]`.
- If thread 1 **writes** to `sh[1]` before thread 2 **reads** it, thread 2 gets the wrong value.

The fix is the classic **read-compute-then-write** pattern:

```
1. Every thread reads sh[t] and sh[t-step]  into a local tmp.
2. __syncthreads()  ← barrier (a): everyone finished reading.
3. Every thread writes tmp back to sh[t].
4. __syncthreads()  ← barrier (b): everyone finished writing.
```

Barrier (a) ensures no thread's *write* races with another's *read*.
Barrier (b) ensures the next iteration's reads see the up-to-date values.

Without both barriers, you get data races and wrong prefix sums.

### Cost analysis

- Passes: `log₂(BLOCK) = log₂(256) = 8`.
- Total shared-memory adds: **`BLOCK × log₂(BLOCK) = 256 × 8 = 2048`** — more than the theoretical minimum `BLOCK - 1 = 255` (which Blelloch achieves), but simpler code and shorter dependency chains.
- Hillis-Steele is "work-inefficient" but has **low span** (short critical path) — often faster on GPUs for small BLOCK sizes.

### Publishing the block total

```cpp
output[n] = sh[t];
if (t == BLOCK-1) {
    block_sums[blockIdx.x] = sh[t];
}
```

- Every thread writes its per-thread inclusive scan to `output`.
- The **last** thread in the block also writes the block's grand total (`sh[BLOCK-1]`) to `block_sums[blockIdx.x]` — this is what step 2 will scan.

---

## Step 2 — recursive `scan(block_sums, block_sums, block_sums_len)`

After step 1, `output` looks like:

```
block 0:  [ prefix_0[0], prefix_0[1], ..., prefix_0[255] ]     — correct for block 0 only
block 1:  [ prefix_1[0], prefix_1[1], ..., prefix_1[255] ]     — needs + total(block 0)
block 2:  [ prefix_2[0], prefix_2[1], ..., prefix_2[255] ]     — needs + total(blocks 0..1)
...
```

And `block_sums = [T_0, T_1, T_2, ..., T_{B-1}]` where `T_i` = sum of block `i`.

To offset each block correctly, we need `[T_0, T_0+T_1, T_0+T_1+T_2, ...]` — the **inclusive prefix sum of the block totals**. That's exactly what recursive `scan` computes:

```cpp
scan(block_sums, block_sums, block_sums_len);   // in-place
```

**Base case:** when `N ≤ BLOCK`, only one block exists → no offsets needed → early return.

**Recursion depth:** each level shrinks by a factor of `BLOCK = 256`. For `N = 10 000`, we get `⌈10000/256⌉ = 40` block sums → next level does one block scan → done. For `N = 10⁸`, three levels.

---

## Step 3 — `mergeWithBlockSums`

```cpp
__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    int n = threadIdx.x + blockDim.x * (b+1);   // note: b+1 !
    if (n >= N) return;
    output[n] += block_sums[b];
}
```

For each element in **block b+1** (i.e. every block except block 0), add `block_sums[b]`.

After step 2, `block_sums[b]` = `T_0 + T_1 + ... + T_b` — the sum of *all* preceding blocks including block b. That's exactly the offset elements in block b+1 need.

### Example — 3 blocks, block sums `[T_0=15, T_1=25, T_2=40]`

After step 2: `block_sums = [15, 40, 80]`.

- Block 1 elements each get `+block_sums[0] = +15`.
- Block 2 elements each get `+block_sums[1] = +40`.
- (Block 0 is skipped — its local scan is already the global scan for that range.)

`cdiv(N-BLOCK, BLOCK)` blocks are launched — one per "block that needs an offset."

---

## Putting it all together — full flow for `input = [1..10]`, `BLOCK = 4`

**Step 1** — `scanBlock` produces:
```
output      = [1, 3, 6, 10, | 5, 11, 18, 26, | 9, 19, ?, ?]
block_sums  = [ 10,          |  26,           |  (partial)]
```

**Step 2** — recursively scan `block_sums`:
```
block_sums  = [10, 36, ...]   // inclusive scan of totals
```

**Step 3** — `mergeWithBlockSums` adds `block_sums[b]` to block `b+1`:
- Block 1 (indices 4..7): `+10` → `[15, 21, 28, 36]`
- Block 2 (indices 8..9): `+36` → `[45, 55]`

Final `output = [1, 3, 6, 10, 15, 21, 28, 36, 45, 55]` — inclusive prefix sum of `1..10` ✓.

---

## Known issues in this specific code (worth noting)

Two subtle bugs that don't necessarily bite the `SIZE=10000` test case but are fragile:

**Bug 1 — buggy `cdiv` macro:**
```cpp
#define cdiv(a, b) (a+b+1) / b
```
Standard ceiling division is `(a+b-1)/b`. The `+1` overcounts: `cdiv(10000, 256)` gives `10257/256 = 40` (should be 39). This launches one extra block whose threads mostly fall past `N`.

**Bug 2 — deadlock on the tail block:**
```cpp
if (n >= N) return;
...
__syncthreads();
```
`__syncthreads()` **requires all threads in the block to reach it**. If some threads exit early via `return`, the survivors wait forever. For `N=10000, BLOCK=256`, the last "real" block (block 39) has indices 9984..10239 — threads 16..255 fall past N and `return` before the barriers. Those blocks would deadlock.

Method 2 and method 3 (further down the file) fix this by using an `if (n < N)`-guarded load rather than early return — every thread still reaches every `__syncthreads()`.

The `//correct` comment on method 0 is likely wrong for `N` not divisible by `BLOCK`; methods 2/3 are the correct references.
*/
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 1:
/*
please explain why we need this function with detailed examples, also explain if without this function, what will happend: mergeWithBlockSums

# Why `mergeWithBlockSums` is needed

## The core problem: block-local scans are only correct for block 0

`scanBlock` runs independently on each block. Each block sees **only its own 256 elements** and computes an inclusive prefix sum **starting from 0**, as if its chunk were the entire array. Blocks have no way to know what came before them, because CUDA blocks cannot cheaply communicate mid-kernel.

So after step 1, `output` contains "**local** inclusive scans" — correct within each block, but each block after block 0 is missing the sum of all preceding blocks as an offset.

`mergeWithBlockSums` is the fixup pass that **adds the missing offset** to every element in blocks 1, 2, 3, …

---

## Detailed example — `BLOCK = 4`, `input = [1..12]`

Blocks:
- Block 0: `[1, 2, 3, 4]`
- Block 1: `[5, 6, 7, 8]`
- Block 2: `[9, 10, 11, 12]`

### After `scanBlock` (step 1)

Each block scans independently:

| Block | local input | local inclusive scan | block total |
|---|---|---|---|
| 0 | 1, 2, 3, 4 | **1, 3, 6, 10** | 10 |
| 1 | 5, 6, 7, 8 | **5, 11, 18, 26** | 26 |
| 2 | 9, 10, 11, 12 | **9, 19, 30, 42** | 42 |

```
output     = [1, 3, 6, 10 | 5, 11, 18, 26 | 9, 19, 30, 42]
block_sums = [10, 26, 42]
```

The correct global inclusive prefix sum should be:
```
correct    = [1, 3, 6, 10 | 15, 21, 28, 36 | 45, 55, 66, 78]
```

Comparing:
- Block 0: `[1, 3, 6, 10]` ✓ already correct (no preceding blocks).
- Block 1: `[5, 11, 18, 26]` — each is short by **10** (the total of block 0).
- Block 2: `[9, 19, 30, 42]` — each is short by **36** (totals of blocks 0 + 1 = 10 + 26).

### After the recursive `scan(block_sums)` (step 2)

`block_sums` is scanned in-place:
```
block_sums = [10, 36, 78]   // inclusive prefix sum of block totals
```

Now `block_sums[b]` = **sum of all elements in blocks 0..b**, which is exactly the offset that **block b+1** needs.

### `mergeWithBlockSums` (step 3)

```cpp
__global__ void mergeWithBlockSums(float* output, int N, float* block_sums) {
    int b = blockIdx.x;
    int n = threadIdx.x + blockDim.x * (b+1);   // note: b+1
    if (n >= N) return;
    output[n] += block_sums[b];
}
```

Launched with `cdiv(N-BLOCK, BLOCK)` blocks — one per "block that needs an offset" (blocks 1, 2, …). The `b+1` shift means:
- `blockIdx.x = 0` writes into **output block 1**, adding `block_sums[0] = 10`.
- `blockIdx.x = 1` writes into **output block 2**, adding `block_sums[1] = 36`.

Result:

| output block | before merge | offset added | after merge |
|---|---|---|---|
| 0 | 1, 3, 6, 10 | (none) | **1, 3, 6, 10** |
| 1 | 5, 11, 18, 26 | +10 | **15, 21, 28, 36** |
| 2 | 9, 19, 30, 42 | +36 | **45, 55, 66, 78** |

Final `output = [1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78]` ✓ — matches the correct global prefix sum.

---

## Why `block_sums[b]` (not `b-1`) is the right offset for block `b+1`

After step 2, `block_sums` is an **inclusive** scan of totals:
$$\text{block\_sums}[b] = T_0 + T_1 + \dots + T_b$$

Block `b+1`'s elements need to be offset by "sum of everything before block b+1," which is exactly $T_0 + T_1 + \dots + T_b$ = `block_sums[b]`. That's why the kernel uses `blockDim.x * (b+1)` for the target index and `block_sums[b]` for the value — they're paired.

If step 2 had produced an **exclusive** scan instead, the code would read `block_sums[b+1]` and the merge kernel would touch all blocks including block 0. Either convention works; this code chose "inclusive scan of totals + skip block 0."

---

## What happens **without** `mergeWithBlockSums`

The output is left as the raw per-block local scans:

```
output = [1, 3, 6, 10 | 5, 11, 18, 26 | 9, 19, 30, 42]
```

Every block after block 0 is **wrong** — each element in block `k` is short by $T_0 + T_1 + \dots + T_{k-1}$.

Concrete errors for the example:
- Position 4: got `5`, should be `15` (off by 10).
- Position 7: got `26`, should be `36` (off by 10).
- Position 8: got `9`, should be `45` (off by 36).
- Position 11: got `42`, should be `78` (off by 36).

The error **grows with block index** — the further right you look, the more preceding-block totals are missing. For `N = 10000` and `BLOCK = 256`, block 39's elements would be missing the sum of blocks 0..38 — potentially thousands of missing units per element.

Also, the recursive `scan(block_sums, ...)` call in step 2 becomes **useless work**: it computes the prefix sum of the block totals but nobody consumes the result. The whole three-level structure of the algorithm collapses — you're left with a "block-local scan" that's only a correct answer for `N ≤ BLOCK` (the single-block case, which is exactly why the code early-returns before the recursion and merge in that case).

---

## Summary

- `scanBlock` gives you the right answer **within each block, starting from 0** — but blocks don't know their global offset.
- The recursive `scan` on `block_sums` computes the **cumulative offset each block needs**.
- `mergeWithBlockSums` **applies those offsets**, converting local scans into a global scan.
- Without it, blocks 1..B-1 are all wrong, with error equal to the sum of all preceding blocks' totals. Only block 0 (or the entire array when `N ≤ BLOCK`) would happen to be correct.
*/
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 2:
/*
please explain this function in method2:
__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {

# Method 2 — `scanBlock`: the Blelloch (work-efficient) scan

Method 2 replaces Hillis-Steele with the **Blelloch scan**, a two-phase tree algorithm that does only $O(N)$ work (vs Hillis-Steele's $O(N \log N)$). It builds a "sum tree" going up, then walks the tree back down distributing exclusive prefix sums, and finally adds each thread's original value to convert exclusive → inclusive.

---

## The kernel at a glance

```cpp
__global__ void scanBlock(const float* input, float* output, int N, float* block_sums) {
    // 1. Safe load
    float my_val = 0.0f;
    if (n < N) my_val = input[n];
    __shared__ float sh[BLOCK];
    sh[t] = my_val;
    __syncthreads();

    // 2. PHASE 1 — Up-sweep (build sum tree)
    int step = 1;
    while (step < BLOCK) {
        if (t % (2*step) == (2*step) - 1)
            sh[t] += sh[t - step];
        step *= 2;
        __syncthreads();
    }

    // 3. Save total, clear last cell
    float block_sum_val = 0.0f;
    if (t == BLOCK - 1) {
        block_sum_val = sh[t];
        sh[t] = 0.0f;
    }
    __syncthreads();

    // 4. PHASE 2 — Down-sweep (distribute exclusive sums)
    step = BLOCK / 2;
    while (step >= 1) {
        if (t % (2*step) == step - 1) {
            float tmp = sh[t];
            sh[t]        = sh[t + step];
            sh[t + step] = tmp + sh[t + step];
        }
        step /= 2;
        __syncthreads();
    }

    // 5. Exclusive → inclusive, publish block total
    if (n < N) output[n] = sh[t] + my_val;
    if (t == BLOCK - 1) block_sums[blockIdx.x] = block_sum_val;
}
```

Five parts: safe load, up-sweep, root save & clear, down-sweep, final write.

---

## Step 1 — Safe load (fixes method 0's deadlock bug)

```cpp
float my_val = 0.0f;
if (n < N) my_val = input[n];
sh[t] = my_val;
__syncthreads();
```

Two key ideas:

1. **`my_val` is a per-thread register copy** of the input. We need it later (step 5) because the shared-memory cell `sh[t]` will be overwritten many times and eventually will hold the **exclusive** scan (which excludes this thread's own value). Keeping `my_val` in a register lets us convert exclusive→inclusive cheaply at the end.
2. **`if (n < N)` guard, not early `return`.** Out-of-range threads store `0.0f` (the additive identity) and continue participating in every `__syncthreads()`. Method 0's `if (n >= N) return;` would deadlock the tail block because barriers require **all** threads to arrive. Zeros are safe because adding 0 changes nothing.

---

## Step 2 — Up-sweep (build the sum tree)

```cpp
int step = 1;
while (step < BLOCK) {
    if (t % (2*step) == (2*step) - 1)   // I am a "right child" at this level
        sh[t] += sh[t - step];
    step *= 2;
    __syncthreads();
}
```

### The idea

Think of the block as leaves of a binary tree. At each level, pairs of siblings combine their sums into the right-hand sibling. After `log₂(BLOCK)` levels, the last cell `sh[BLOCK-1]` holds the total sum of the block.

### Who is a "right child"?

`t % (2*step) == (2*step) - 1` selects the **odd-indexed** siblings at that level:

- `step = 1`: matches `t ∈ {1, 3, 5, 7, …}` → `sh[t] += sh[t-1]`
- `step = 2`: matches `t ∈ {3, 7, 11, 15, …}` → `sh[t] += sh[t-2]`
- `step = 4`: matches `t ∈ {7, 15, 23, 31, …}` → `sh[t] += sh[t-4]`
- …

Only **half** the previously-active threads work at each level, so total work is $N/2 + N/4 + \dots + 1 = N-1$ adds — the work-efficient bound.

### Worked example — `BLOCK = 8`, `input = [3, 1, 7, 0, 4, 1, 6, 3]`

Notation: after each level, the **modified cells are bold**.

| Level | Active `t` | sh[0] | sh[1] | sh[2] | sh[3] | sh[4] | sh[5] | sh[6] | sh[7] |
|---|---|---|---|---|---|---|---|---|---|
| init | — | 3 | 1 | 7 | 0 | 4 | 1 | 6 | 3 |
| step=1 | 1,3,5,7 | 3 | **4** | 7 | **7** | 4 | **5** | 6 | **9** |
| step=2 | 3,7 | 3 | 4 | 7 | **11** | 4 | 5 | 6 | **14** |
| step=4 | 7 | 3 | 4 | 7 | 11 | 4 | 5 | 6 | **25** |

`sh[7] = 25` = total of the input ✓. Notice each active cell at level `step` holds the sum of a segment of length `2·step` ending at that position — that's the "sum tree" stored in-place.

---

## Step 3 — Save the total and plant a 0 at the root

```cpp
if (t == BLOCK - 1) {
    block_sum_val = sh[t];   // save total in a register
    sh[t] = 0.0f;            // seed for down-sweep
}
__syncthreads();
```

The down-sweep computes the **exclusive** prefix scan. By definition the exclusive scan at position 0 is 0 (nothing precedes it). The Blelloch trick is to place a 0 at the **root of the tree** (which lives in `sh[BLOCK-1]` after up-sweep) and then let the down-sweep push zeros to the left-most positions and partial sums to the right-most positions.

Before overwriting, we stash the block total in the register `block_sum_val`, so we can still publish it to `block_sums` at the end.

---

## Step 4 — Down-sweep (distribute exclusive sums)

```cpp
step = BLOCK / 2;
while (step >= 1) {
    if (t % (2*step) == step - 1) {           // I am a "left node" at this level
        float tmp = sh[t];
        sh[t]        = sh[t + step];          // left gets right's old value
        sh[t + step] = tmp + sh[t + step];    // right gets left_old + right
    }
    step /= 2;
    __syncthreads();
}
```

### The rule at each pair

For each active pair `(sh[t], sh[t+step])`:

- `left_new  = right_old`
- `right_new = left_old + right_old`

Read it as: "the right sibling gives away its accumulated sum to the left sibling (which is the exclusive prefix for the right's subtree), and the right sibling accumulates left's subtree total into itself (extending the exclusive prefix over both subtrees)."

### Who is active?

`t % (2*step) == step - 1` selects **left siblings** at this level:

- `step = 4`: `t = 3` → pair `(sh[3], sh[7])`
- `step = 2`: `t = 1, 5` → pairs `(sh[1], sh[3])`, `(sh[5], sh[7])`
- `step = 1`: `t = 0, 2, 4, 6` → pairs `(sh[0], sh[1])`, `(sh[2], sh[3])`, `(sh[4], sh[5])`, `(sh[6], sh[7])`

Same halving pattern as up-sweep, again $N-1$ operations total.

### Continuing the `BLOCK = 8` example

State after step 3 (up-sweep result with root cleared):
```
sh = [ 3, 4, 7, 11, 4, 5, 6, 0 ]
```

**Level step=4** — pair `(sh[3]=11, sh[7]=0)`:
- tmp = 11
- sh[3] = sh[7] = 0
- sh[7] = 11 + 0 = 11

```
sh = [ 3, 4, 7, 0, 4, 5, 6, 11 ]
```

**Level step=2** — pairs `(sh[1]=4, sh[3]=0)` and `(sh[5]=5, sh[7]=11)`:
- t=1: tmp=4; sh[1]=0; sh[3]=4+0=4
- t=5: tmp=5; sh[5]=11; sh[7]=5+11=16

```
sh = [ 3, 0, 7, 4, 4, 11, 6, 16 ]
```

**Level step=1** — pairs `(sh[0],sh[1])`, `(sh[2],sh[3])`, `(sh[4],sh[5])`, `(sh[6],sh[7])`:
- t=0: tmp=3; sh[0]=0; sh[1]=3+0=3
- t=2: tmp=7; sh[2]=4; sh[3]=7+4=11
- t=4: tmp=4; sh[4]=11; sh[5]=4+11=15
- t=6: tmp=6; sh[6]=16; sh[7]=6+16=22

```
sh = [ 0, 3, 4, 11, 11, 15, 16, 22 ]
```

Compare to input `[3, 1, 7, 0, 4, 1, 6, 3]`:

| i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| exclusive prefix (expected) | 0 | 3 | 4 | 11 | 11 | 15 | 16 | 22 |
| sh after down-sweep | 0 | 3 | 4 | 11 | 11 | 15 | 16 | 22 |

Exact match — `sh` now holds the **exclusive** prefix scan.

---

## Step 5 — Exclusive → inclusive, publish block total

```cpp
if (n < N) output[n] = sh[t] + my_val;
if (t == BLOCK - 1) block_sums[blockIdx.x] = block_sum_val;
```

- **Inclusive = exclusive + own value.** Because `my_val` was stashed in a register at load time, this add is free — we don't need to reload from global memory.
- Only threads with `n < N` write to `output` (skip padding).
- Thread `BLOCK-1` writes the block's total, which it saved in `block_sum_val` before overwriting `sh[BLOCK-1]` with 0.

Continuing the example (`my_val = input`):
```
inclusive = exclusive + my_val
          = [0+3, 3+1, 4+7, 11+0, 11+4, 15+1, 16+6, 22+3]
          = [3, 4, 11, 11, 15, 16, 22, 25]
```
That's the inclusive scan of `[3,1,7,0,4,1,6,3]` ✓, and `block_sums[blockIdx.x] = 25`.

---

## Comparison to method 0 (Hillis-Steele)

| Property | Method 0 (Hillis-Steele) | Method 2 (Blelloch) |
|---|---|---|
| Total adds per block | $B \log_2 B$ (2048 for B=256) | $2(B-1)$ (510 for B=256) |
| Depth / span | $\log_2 B$ | $2 \log_2 B$ |
| Native output | Inclusive | Exclusive (converted with `+ my_val`) |
| Safe load with `if (n<N)` | ❌ uses early `return` (deadlock risk) | ✅ pads with 0.0 |
| Divergence pattern | Uniform `if (t >= step)` | Modulo-based, only "right children" active |

**Work-efficient but with a caveat:** Blelloch does fewer total operations, but the modulo predicate `t % (2*step) == …` means at each level only a small, sparse set of threads work while the rest are idle inside `__syncthreads()`. In practice on GPUs, cheap adds and heavy divergence can offset the theoretical work advantage — which is exactly why method 3 in the same file exists to explore a slightly cleaner formulation using `(t+1) % (2*stride) == 0`.

---

## Why the two `__syncthreads()` are placed where they are

- **After up-sweep write** (`step *= 2; __syncthreads();`): the next level reads sums produced at this level; without the barrier, other warps might read stale values.
- **After clearing the root** (`sh[t] = 0.0f; __syncthreads();`): the whole block must see the cleared root before down-sweep begins.
- **After down-sweep write** (`step /= 2; __syncthreads();`): same reason as up-sweep — next level reads what this level produced.

There's no read-then-write hazard within a single level because at each level, the pairs `(sh[t], sh[t+step])` are disjoint across active threads — each cell is written by at most one thread.

*/
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 3:
/*
I totally lost, please use a detailed example to explain phase 1 to 5, thanks

# Blelloch scan — end-to-end walkthrough

Let's do a single complete example. I'll show **every phase, every thread, every shared-memory cell** so nothing is hidden.

**Setup:** `BLOCK = 8`, `input = [1, 2, 3, 4, 5, 6, 7, 8]`, `N = 8` (one full block, nothing out of range).

**Goal (expected inclusive scan):** `[1, 3, 6, 10, 15, 21, 28, 36]`.

Threads `t = 0..7`. Since `N = 8`, `n = t` here (one block).

---

## Phase 1 — Safe load

```cpp
float my_val = 0.0f;
if (n < N) my_val = input[n];
sh[t] = my_val;
__syncthreads();
```

Every thread reads its own input value and stores it **in two places**:
- A private register `my_val` — kept for the very end.
- Shared memory `sh[t]` — will be overwritten many times.

**State after phase 1:**

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `my_val` (register, frozen) | **1** | **2** | **3** | **4** | **5** | **6** | **7** | **8** |
| `sh[t]` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |

Remember: `my_val` never changes again. `sh[t]` will change a lot.

---

## Phase 2 — Up-sweep (build the sum tree)

```cpp
int step = 1;
while (step < BLOCK) {
    if (t % (2*step) == (2*step) - 1)
        sh[t] += sh[t - step];
    step *= 2;
    __syncthreads();
}
```

The predicate `t % (2*step) == (2*step) - 1` picks the **right sibling** in each pair at that tree level.

### Level `step = 1` — pair up adjacent cells

Predicate: `t % 2 == 1` → active `t ∈ {1, 3, 5, 7}`.

Each active `t` does `sh[t] += sh[t-1]`:

| Thread | Action | Computation |
|---|---|---|
| t=1 | sh[1] += sh[0] | 2 + 1 = **3** |
| t=3 | sh[3] += sh[2] | 4 + 3 = **7** |
| t=5 | sh[5] += sh[4] | 6 + 5 = **11** |
| t=7 | sh[7] += sh[6] | 8 + 7 = **15** |

Threads 0, 2, 4, 6 do nothing.

**State after level step=1:**

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `sh[t]` | 1 | **3** | 3 | **7** | 5 | **11** | 7 | **15** |

Interpretation: each bold cell now holds the sum of a **length-2 segment** ending at that position.
- `sh[1]=3` = sum of `input[0..1]`
- `sh[3]=7` = sum of `input[2..3]`
- `sh[5]=11` = sum of `input[4..5]`
- `sh[7]=15` = sum of `input[6..7]`

### Level `step = 2` — pair up the length-2 segments

Predicate: `t % 4 == 3` → active `t ∈ {3, 7}`.

| Thread | Action | Computation |
|---|---|---|
| t=3 | sh[3] += sh[1] | 7 + 3 = **10** |
| t=7 | sh[7] += sh[5] | 15 + 11 = **26** |

**State after level step=2:**

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `sh[t]` | 1 | 3 | 3 | **10** | 5 | 11 | 7 | **26** |

Now the bold cells hold length-4 segment sums:
- `sh[3]=10` = sum of `input[0..3]`
- `sh[7]=26` = sum of `input[4..7]`

### Level `step = 4` — pair up the length-4 segments

Predicate: `t % 8 == 7` → active `t = 7`.

| Thread | Action | Computation |
|---|---|---|
| t=7 | sh[7] += sh[3] | 26 + 10 = **36** |

**State after level step=4 (end of phase 2):**

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `sh[t]` | 1 | 3 | 3 | 10 | 5 | 11 | 7 | **36** |

`sh[7] = 36` = total sum of the whole block ✓.

### The "tree" you just built

Even though it's stored flat in `sh[]`, this is a binary tree:

```
                 sh[7] = 36    ← sum of [0..7]
              /              \
        sh[3] = 10           sh[7-half] = 26      (stored at sh[7] before final add)
        /       \             /       \
   sh[1]=3   sh[3-half]=7  sh[5]=11  sh[7-half]=15  (stored at odd positions after step=1)
    /  \      /  \          /  \      /  \
  1    2    3    4        5    6    7    8       (leaves = input, at sh[0..7] initially)
```

The **odd-indexed cells** hold partial sums; the **even-indexed cells** still hold their original input values from phase 1. Only the odd cells matter for what comes next.

---

## Phase 3 — Save total, plant a 0 at the root

```cpp
if (t == BLOCK - 1) {          // only thread 7
    block_sum_val = sh[t];     // register: 36
    sh[t] = 0.0f;              // wipe root
}
__syncthreads();
```

Only thread 7 acts:
- Stashes `sh[7] = 36` into a private register `block_sum_val` (will be published to `block_sums[blockIdx.x]` at the very end).
- Overwrites `sh[7]` with 0. This 0 is the **seed** for the down-sweep — it's the "prefix sum of nothing," which is what belongs before position 0 in an exclusive scan.

**State after phase 3:**

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `sh[t]` | 1 | 3 | 3 | 10 | 5 | 11 | 7 | **0** |

Thread 7 also holds `block_sum_val = 36` in its register.

---

## Phase 4 — Down-sweep (walk the tree back down)

```cpp
step = BLOCK / 2;   // starts at 4, then 2, then 1
while (step >= 1) {
    if (t % (2*step) == step - 1) {          // left sibling at this level
        float tmp = sh[t];
        sh[t]        = sh[t + step];         // left  ← right's old value
        sh[t + step] = tmp + sh[t + step];   // right ← left_old + right_old
    }
    step /= 2;
    __syncthreads();
}
```

The rule for each active pair `(L, R)`:
- **L (left)** gets **R's old value** — this is the exclusive prefix sum for R's subtree.
- **R (right)** gets **L_old + R_old** — this extends the prefix sum to cover L's subtree too.

Now active threads are **left siblings** (indices `step-1, 3·step-1, 5·step-1, …`).

### Level `step = 4` — split the whole block into two halves

Predicate: `t % 8 == 3` → active `t = 3`.

Pair: `(sh[3]=10, sh[7]=0)`.

| Thread | tmp | New sh[3] | New sh[7] |
|---|---|---|---|
| t=3 | 10 | sh[7]_old = **0** | 10 + 0 = **10** |

**State after step=4:**

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `sh[t]` | 1 | 3 | 3 | **0** | 5 | 11 | 7 | **10** |

Meaning:
- `sh[3] = 0` → exclusive prefix for the **left half** (nothing before position 0).
- `sh[7] = 10` → exclusive prefix for the **right half** (sum of positions 0..3 = 1+2+3+4 = 10). ✓

### Level `step = 2` — split each half into quarters

Predicate: `t % 4 == 1` → active `t ∈ {1, 5}`.

Pairs: `(sh[1]=3, sh[3]=0)` and `(sh[5]=11, sh[7]=10)`.

| Thread | tmp | New sh[t] | New sh[t+2] |
|---|---|---|---|
| t=1 | 3 | sh[3]_old = **0** | 3 + 0 = **3** |
| t=5 | 11 | sh[7]_old = **10** | 11 + 10 = **21** |

**State after step=2:**

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `sh[t]` | 1 | **0** | 3 | **3** | 5 | **10** | 7 | **21** |

Meaning:
- `sh[1] = 0` → exclusive prefix at position 1 (before pos 0..1: nothing).
- `sh[3] = 3` → exclusive prefix at position 3 (before pos 2..3: 1+2=3). ✓
- `sh[5] = 10` → exclusive prefix at position 5 (before pos 4..5: 1+2+3+4=10). ✓
- `sh[7] = 21` → exclusive prefix at position 7 (before pos 6..7: 1+2+3+4+5+6=21). ✓

### Level `step = 1` — split each quarter into individual cells

Predicate: `t % 2 == 0` → active `t ∈ {0, 2, 4, 6}`.

Pairs: `(sh[0],sh[1])`, `(sh[2],sh[3])`, `(sh[4],sh[5])`, `(sh[6],sh[7])`.

| Thread | Pair before | tmp | New sh[t] | New sh[t+1] |
|---|---|---|---|---|
| t=0 | (1, 0) | 1 | sh[1]_old = **0** | 1 + 0 = **1** |
| t=2 | (3, 3) | 3 | sh[3]_old = **3** | 3 + 3 = **6** |
| t=4 | (5, 10) | 5 | sh[5]_old = **10** | 5 + 10 = **15** |
| t=6 | (7, 21) | 7 | sh[7]_old = **21** | 7 + 21 = **28** |

**State after step=1 (end of phase 4):**

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `sh[t]` | **0** | **1** | **3** | **6** | **10** | **15** | **21** | **28** |

This is now the **exclusive prefix scan** of the input. Verify:

| position i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| sum of input[0..i-1] | 0 | 1 | 3 | 6 | 10 | 15 | 21 | 28 |
| `sh[t]` | 0 | 1 | 3 | 6 | 10 | 15 | 21 | 28 |

Exact match ✓.

---

## Phase 5 — Exclusive → inclusive, publish block total

```cpp
if (n < N) output[n] = sh[t] + my_val;
if (t == BLOCK - 1) block_sums[blockIdx.x] = block_sum_val;
```

Add the frozen register `my_val` to the exclusive scan:

| t | `sh[t]` (exclusive) | `my_val` (register) | `output[n]` (inclusive) |
|---|---|---|---|
| 0 | 0 | 1 | **1** |
| 1 | 1 | 2 | **3** |
| 2 | 3 | 3 | **6** |
| 3 | 6 | 4 | **10** |
| 4 | 10 | 5 | **15** |
| 5 | 15 | 6 | **21** |
| 6 | 21 | 7 | **28** |
| 7 | 28 | 8 | **36** |

Final `output = [1, 3, 6, 10, 15, 21, 28, 36]` ✓ — matches the expected inclusive scan.

Thread 7 also writes `block_sums[blockIdx.x] = block_sum_val = 36` — the block total we saved way back in phase 3.

---

## The big picture

```
Phase 1: Load
    sh = input  ,  my_val = input   (frozen in registers)

Phase 2: Up-sweep
    Pack the array into a binary sum tree, in place.
    Odd positions hold partial sums of increasing power-of-2 segments.
    sh[BLOCK-1] ends up = total sum of the block.

Phase 3: Save & clear root
    Stash the total in block_sum_val register.
    Overwrite sh[BLOCK-1] with 0  (the "identity" seed).

Phase 4: Down-sweep
    Walk the tree back down. At each pair (L, R):
        L_new = R_old      ← R's stored value IS the exclusive prefix for R's subtree
        R_new = L_old + R  ← L's stored value IS the sum of L's subtree; add it in
    After all levels, sh[t] = exclusive prefix scan (sum of input[0..t-1]).

Phase 5: Fix up
    output[n] = sh[t] + my_val   → inclusive scan
    block_sums[blockIdx.x] = block_sum_val
```

The **key mental model** for the down-sweep pair-swap rule:

- Before the swap: `sh[R]` already holds "sum of everything to the *left* of R's subtree" (the exclusive prefix that reached R from above). `sh[L]` holds "sum of L's own subtree."
- After the swap: `sh[L]` should hold "sum of everything to the left of L's subtree" — which is the same as what R had (nothing between L's subtree and R's exclusive prefix). And `sh[R]` should hold "sum of everything to the left of R's subtree, PLUS L's whole subtree" — that's `L_old + R_old`.

That single swap simultaneously **pushes the exclusive prefix down to L** and **extends the exclusive prefix at R to include L**. Repeat at every tree level and every `sh[t]` ends up with its own exclusive prefix. Adding `my_val` converts it to inclusive.

*/
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//question 4:
/*
in method3, please explain this code with examples:
__global__ void scanBlock(const float* input, float* output, int N, float* block_sums)

# Method 3 — `scanBlock`: cleaner Blelloch scan

Method 3 is the **same Blelloch algorithm** as method 2, but with a nicer predicate and slightly different bookkeeping. Both phases (up-sweep and down-sweep) use the **same** predicate `(t + 1) % (2 * stride) == 0`, which picks the "right-child" indices at each tree level.

---

## What the predicate `(t + 1) % (2 * stride) == 0` selects

It picks the **last index of every `2*stride`-sized segment**:

| stride | predicate | active `t` (BLOCK=8) |
|---|---|---|
| 1 | `(t+1) % 2 == 0` | 1, 3, 5, 7 |
| 2 | `(t+1) % 4 == 0` | 3, 7 |
| 4 | `(t+1) % 8 == 0` | 7 |

These are exactly the same threads method 2's up-sweep selected — the formulation is just cleaner (it's equivalent to `t % (2*stride) == 2*stride - 1`, just rewritten).

---

## Setup for the walkthrough

**BLOCK = 8**, `input = [1, 2, 3, 4, 5, 6, 7, 8]`, `N = 8`.

Expected inclusive scan: `[1, 3, 6, 10, 15, 21, 28, 36]`.

---

## Phase 1 — Safe load

```cpp
if (n < N) {
    my_val = input[n];
    sh[t] = my_val;
} else {
    my_val = 0.0f;
    sh[t] = 0.0f;
}
__syncthreads();
```

Same as method 2: register copy in `my_val`, shared-memory copy in `sh[t]`, out-of-range threads pad with 0.

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `my_val` (frozen) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| `sh[t]` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |

---

## Phase 2 — Up-sweep

```cpp
for (int stride = 1; stride < blockDim.x; stride *= 2) {
    if ((t + 1) % (2 * stride) == 0) {
        sh[t] += sh[t - stride];
    }
    __syncthreads();
}
```

Right-child absorbs left-child's sum. Identical result to method 2.

**stride = 1** → active `t ∈ {1, 3, 5, 7}`:

| Thread | Op | Result |
|---|---|---|
| t=1 | sh[1] += sh[0] | 2+1 = **3** |
| t=3 | sh[3] += sh[2] | 4+3 = **7** |
| t=5 | sh[5] += sh[4] | 6+5 = **11** |
| t=7 | sh[7] += sh[6] | 8+7 = **15** |

State: `[1, 3, 3, 7, 5, 11, 7, 15]`

**stride = 2** → active `t ∈ {3, 7}`:

| Thread | Op | Result |
|---|---|---|
| t=3 | sh[3] += sh[1] | 7+3 = **10** |
| t=7 | sh[7] += sh[5] | 15+11 = **26** |

State: `[1, 3, 3, 10, 5, 11, 7, 26]`

**stride = 4** → active `t = 7`:

| Thread | Op | Result |
|---|---|---|
| t=7 | sh[7] += sh[3] | 26+10 = **36** |

State: `[1, 3, 3, 10, 5, 11, 7, 36]` — `sh[7] = 36` is the block total ✓.

---

## Phase 3 — Publish block total + plant a 0 at the root

```cpp
if (t == (blockDim.x - 1)) {
    block_sums[blockIdx.x] = sh[t];   // write total to global memory
    sh[t] = 0.0f;                     // seed for down-sweep
}
__syncthreads();
```

Small style difference from method 2: method 3 writes to `block_sums` **immediately** here, while method 2 stashed the value in a register and wrote at the end. Both are correct; method 3 is one line shorter.

State: `[1, 3, 3, 10, 5, 11, 7, 0]`

---

## Phase 4 — Down-sweep (the interesting part)

```cpp
for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if ((t + 1) % (2 * stride) == 0) {          // ← same predicate as up-sweep!
        float left_child_val = sh[t - stride];  // save left's value
        sh[t - stride] = sh[t];                 // left ← right
        sh[t] = sh[t] + left_child_val;         // right ← right + left_old
    }
    __syncthreads();
}
```

### Key insight: same predicate, but reaches **backward**

In method 2, the **left sibling** was the active thread and reached `+step` forward. In method 3, the **right sibling** is the active thread and reaches `-stride` backward. The pair `(sh[t-stride], sh[t])` is manipulated **identically** — it's the same swap, just done from the other side.

Rule for each active thread `t`:
- `L = sh[t - stride]` (left child position)
- `R = sh[t]`         (right child position, = the active thread)
- `L_new = R_old` — the right's stored value **is** the exclusive prefix for the right subtree; hand it to the left.
- `R_new = R_old + L_old` — extend that prefix to also cover the left subtree.

### stride = 4 → active `t = 7`

Pair: `(sh[3]=10, sh[7]=0)`.
- `left_child_val = sh[3] = 10`
- `sh[3] = sh[7] = 0`
- `sh[7] = sh[7] + left_child_val = 0 + 10 = 10`

State: `[1, 3, 3, 0, 5, 11, 7, 10]`

Meaning:
- `sh[3] = 0` → exclusive prefix of the **left half** (nothing before position 0).
- `sh[7] = 10` → exclusive prefix of the **right half** (positions 0..3 sum to 10).

### stride = 2 → active `t ∈ {3, 7}`

| t | left_child_val (= sh[t-2]) | sh[t-2] ← sh[t] | sh[t] ← sh[t] + left_child_val |
|---|---|---|---|
| 3 | sh[1] = 3 | sh[1] = 0 | sh[3] = 0 + 3 = **3** |
| 7 | sh[5] = 11 | sh[5] = 10 | sh[7] = 10 + 11 = **21** |

State: `[1, 0, 3, 3, 5, 10, 7, 21]`

Verify:
- `sh[1] = 0` → exclusive prefix at pos 1 (before pos 0..1: nothing).
- `sh[3] = 3` → before pos 2..3: 1+2 = 3 ✓
- `sh[5] = 10` → before pos 4..5: 1+2+3+4 = 10 ✓
- `sh[7] = 21` → before pos 6..7: 1+2+3+4+5+6 = 21 ✓

### stride = 1 → active `t ∈ {1, 3, 5, 7}`

| t | left_child_val (= sh[t-1]) | sh[t-1] ← sh[t] | sh[t] ← sh[t] + left_child_val |
|---|---|---|---|
| 1 | sh[0] = 1 | sh[0] = 0 | sh[1] = 0 + 1 = **1** |
| 3 | sh[2] = 3 | sh[2] = 3 | sh[3] = 3 + 3 = **6** |
| 5 | sh[4] = 5 | sh[4] = 10 | sh[5] = 10 + 5 = **15** |
| 7 | sh[6] = 7 | sh[6] = 21 | sh[7] = 21 + 7 = **28** |

State: `[0, 1, 3, 6, 10, 15, 21, 28]` — exclusive scan ✓.

---

## Phase 5 — Exclusive → inclusive

```cpp
if (n < N) output[n] = sh[t] + my_val;
```

Note: method 3 does **not** re-touch `block_sums` here — that was done in phase 3.

| t | exclusive (sh[t]) | my_val | inclusive |
|---|---|---|---|
| 0 | 0 | 1 | **1** |
| 1 | 1 | 2 | **3** |
| 2 | 3 | 3 | **6** |
| 3 | 6 | 4 | **10** |
| 4 | 10 | 5 | **15** |
| 5 | 15 | 6 | **21** |
| 6 | 21 | 7 | **28** |
| 7 | 28 | 8 | **36** |

`output = [1, 3, 6, 10, 15, 21, 28, 36]` ✓.

---

## Method 3 vs Method 2 — what actually differs

| Aspect | Method 2 | Method 3 |
|---|---|---|
| Up-sweep predicate | `t % (2*step) == (2*step)-1` | `(t+1) % (2*stride) == 0` |
| Down-sweep predicate | `t % (2*step) == step-1` (**left** sibling) | `(t+1) % (2*stride) == 0` (**right** sibling) |
| Down-sweep reach | `sh[t + step]` (forward) | `sh[t - stride]` (backward) |
| `block_sums` write | End of kernel, from stashed register | During phase 3, right after up-sweep |
| Safe load | Guard only around read; sh[t] always assigned | Explicit if/else with 0.0f in else branch |
| Result | Identical | Identical |

The two predicates in method 3 being **the same** is the elegant part — you can literally think of it as "the same set of threads that built the tree also tear it back down." The active-thread pattern:

```
up-sweep:    stride=1: {1,3,5,7}   stride=2: {3,7}   stride=4: {7}
down-sweep:  stride=4: {7}         stride=2: {3,7}   stride=1: {1,3,5,7}
```

Perfect mirror image — the down-sweep visits exactly the tree nodes the up-sweep created, in reverse order.

---

## One subtle correctness note

Method 3's approach of writing `block_sums[blockIdx.x]` **inside** `scanBlock` (rather than later) makes phase 3 cleaner but couples the write to the "clear root" step. The `__syncthreads()` after that block is still required so that the down-sweep sees `sh[BLOCK-1] = 0`, not the old total.

Also, method 3 does `cudaDeviceSynchronize()` explicitly in the host `scan()` function between kernel launches, which isn't strictly necessary (kernels on the default stream are serialized) but makes the recursion easier to reason about when debugging.
*/
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//question 5:
/*
please explain why method 10 is not correct, using examples

Read [](file:///home/z0s06al/cuda/leet/prefixSumV0/prefixSumV0.cu#1-1), lines 1 to 400

Read [](file:///home/z0s06al/cuda/leet/prefixSumV0/prefixSumV0.cu#395-395), lines 395 to 450

Looking at method 10 in prefixSumV0.cu:

```cpp
int step = t;                 // (A) per-thread starting step
while (step >= 1) {            // (B) loop condition
    float tmp = sh[t];
    if (t >= step) {
        tmp += sh[t-step];
    }
    step /= 2;                 // (C) halving instead of doubling
    __syncthreads();
    sh[t] = tmp;
    __syncthreads();
}
```

There are **two independent bugs**. Either one alone makes it wrong.

## Bug 1 — Deadlock from divergent `__syncthreads()`

`step` is initialized to `t`, so every thread runs the loop a different number of times, and **thread 0 skips the loop entirely** (step = 0 fails `step >= 1`).

CUDA requires that *every* thread in the block reaches the same `__syncthreads()` barrier. Thread 0 never enters the loop, so it never executes the barriers inside. Threads 1..255 sit forever at the first `__syncthreads()` waiting for thread 0. Result: undefined behavior / hang.

Compare with the correct method 1, where `step = 1` is the same for all threads and the loop count is uniform.

## Bug 2 — The algorithm doesn't compute a prefix sum

Even if we patched the sync problem (say, give thread 0 a dummy step), the arithmetic is wrong. A correct Hillis–Steele scan **doubles** the reach each iteration (`step *= 2`, starts at 1). Method 10 **halves** the reach, and each thread starts at a different reach. Values written by "small-t" threads get consumed by "large-t" threads mid-flight, producing junk.

### Worked example: BLOCK = 8, input = [1,1,1,1,1,1,1,1]

Expected inclusive prefix sum: `[1, 2, 3, 4, 5, 6, 7, 8]`.

Trace (pretending thread 0 doesn't deadlock, and iterations run in lock-step):

| Thread `t` | Iterations (step values) | Reads from `sh` | Final `sh[t]` | Expected |
|---:|---|---|---:|---:|
| 0 | — (skipped) | — | 1 | 1 |
| 1 | step=1 | sh[0]=1 → tmp = 1+1 | **2** | 2 ✓ |
| 2 | step=2, then 1 | sh[0]=1, then sh[1]=**2** (already updated) | 1+1+2 = **4** | 3 ✗ |
| 3 | step=3, 1 | sh[0]=1, sh[2]=**4** | 1+1+4 = **6** | 4 ✗ |
| 4 | step=4, 2, 1 | sh[0]=1, sh[2]=4, sh[3]=6 | 1+1+4+6 = **12** | 5 ✗ |
| 5 | step=5, 2, 1 | sh[0], sh[3]=6, sh[4]=12 | 1+1+6+12 = **20** | 6 ✗ |
| 6 | step=6, 3, 1 | sh[0], sh[3]=6, sh[5]=20 | 1+1+6+20 = **28** | 7 ✗ |
| 7 | step=7, 3, 1 | sh[0], sh[4]=12, sh[6]=28 | 1+1+12+28 = **42** | 8 ✗ |

Two structural problems visible in the trace:

1. **Each thread reads a different subset of neighbors** (thread 4 reads offsets 4, 2, 1; thread 5 reads offsets 5, 2, 1). There is no schedule of offsets whose union equals "all indices ≤ t", which is what a prefix sum requires.
2. **Values written in earlier iterations are re-read** as if they were still original inputs. In Hillis–Steele the doubling schedule guarantees each partial sum is combined exactly once; the shrinking schedule here double-counts.

## Why the "step *= 2, starting at 1" pattern is required

In the correct method 1, after iteration `k` each `sh[t]` holds the sum of `2^k` consecutive original inputs ending at `t`. Doubling `step` merges two adjacent length-`2^k` runs into a length-`2^(k+1)` run — a clean binary reduction that terminates when the run covers `[0..t]`. Reversing the direction (`step /= 2`) or starting from `t` breaks that invariant on the very first iteration.

### Minimal fix

Either use method 1's pattern:

```cpp
int step = 1;
while (step < BLOCK) { ... step *= 2; ... }
```

or, if you want a down-sweep style, use the Blelloch two-phase scan shown in method 3 (up-sweep with `step *= 2`, then down-sweep with `step /= 2` on an *exclusive* scan built from the reduction tree — not on the raw inputs).
*/
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//question 6:
/*

// ============================================================================
// Kogge-Stone (Hillis-Steele) inclusive prefix sum in CUDA -- debug + tests + perf.
//
// CUDA port of kernel/triton/leetgpu/prefixSum/prefixSum_kogge_stone_v0_debug.py
// (same problem as https://leetgpu.com/challenges/prefix-sum: inclusive cumsum).
//
// FILE LAYOUT (shared code is written once, see the two headers):
//   prefixSum_common.cuh   kernels 1 & 3, kernel-2 copy/subtract body, debug
//                          printers, op counters, timers, hierarchical_solve()
//   prefixSum_harness.cuh  test data, verification, benchmark, perf counters,
//                          reports, main()
//   THIS FILE              only what is Kogge-Stone specific: the scan rounds,
//                          the two kernel-2 flavours, and the `KoggeStone` policy.
//
// Build (nvcc lives in the jeff_triton env; GB200 = sm_100):
//   export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
//   nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 \
//        -o prefixSum_kogge_stone_v0_debug prefixSum_kogge_stone_v0_debug.cu
//
// Run:
//   ./prefixSum_kogge_stone_v0_debug [debug|test|perf|all]     (default: all)
//     debug : the Triton debug scenario -- BLOCK=4, input [4..11], every
//             intermediate tensor printed -- plus a ragged input, a 1-element
//             input and the loop-path variant of kernel 2.
//     test  : correctness only: 19 cases (13 from the Triton file) + a
//             ragged-size sweep n=0..300 through both kernel-2 paths.
//     perf  : correctness + benchmark + perf counters + metrics, every case.
//     all   : debug, then test, then perf.
//
// Perf counters printed by `perf` (all measured by this program itself):
//   * CUDA-event GPU time, total and per kernel
//   * effective bandwidth, %peak, %memcpy, speed vs cub::DeviceScan
//   * software counters: adds / loads / stores executed (and checked against
//     the exact count the algorithm implies)
//   * per-kernel registers, shared/local memory, occupancy (cudaFuncGetAttributes)
//   NOTE: Nsight Compute (`ncu`) and compute-sanitizer hang on this machine
//   (RmProfilingAdminOnly=1), so SM hardware counters are not available here.
//   On a box where they work:  ncu --set full ./prefixSum_kogge_stone_v0_debug perf
// ============================================================================

#include "prefixSum_common.cuh"
#include "prefixSum_harness.cuh"

// ============================================================================
// THE ALGORITHM
// ============================================================================
//
// Kogge-Stone (a.k.a. Hillis-Steele) computes an inclusive scan in log2(SIZE)
// rounds. In round r the distance is d = 2^r, and EVERY lane i that has a
// neighbour d positions to its left adds that neighbour's value to its own:
//
//          x[i]  <-  x[i] + x[i - d]          (only for lanes with i >= d)
//
// After round r, lane i holds the sum of the 2^(r+1) elements ending at i
// (fewer near the left edge). After log2(SIZE) rounds that window covers
// everything on the left: the inclusive prefix sum.
//
// Worked example, the Triton debug input (BLOCK=4, N=8):  [4 5 6 7 | 8 9 10 11]
//
//   block 0 (lanes 0..3)                     block 1 (lanes 0..3)
//   start   [ 4  5  6  7]                    [ 8  9 10 11]
//   d=1     current  [ 4  5  6  7]           [ 8  9 10 11]
//           shifted  [ 0  4  5  6]           [ 0  8  9 10]     (lane 0 has no left neighbour)
//           result   [ 4  9 11 13]           [ 8 17 19 21]
//   d=2     current  [ 4  9 11 13]           [ 8 17 19 21]
//           shifted  [ 0  0  4  9]           [ 0  0  8 17]     (lanes 0,1 have none)
//           result   [ 4  9 15 22]           [ 8 17 27 38]     <- inclusive scan of each block
//
//   kernel 1 also records block totals:       sums = [22, 38]
//   kernel 2 scans sums (1 round, d=1):       [22, 38] -> shifted [0, 22] -> [22, 60]
//            then subtracts the originals:    exclusive = [22-22, 60-38] = [0, 22]
//   kernel 3 adds exclusive[block] to every element of that block:
//            [4 9 15 22 | 30 39 49 60]   == cumsum([4..11])
//
// COST (per window of B lanes): B*log2(B) - (B-1) additions -- that is
// O(n log n) work, versus Brent-Kung's ~2n. What you buy with the extra work
// is DEPTH: only log2(B) rounds, every lane busy in every round, no up/down
// phases. (The perf table prints both formulas next to the measured counters.)
//
// ----------------------------------------------------------------------------
// WHY TWO BARRIERS PER ROUND (the one thing that bites in-place Kogge-Stone)
// ----------------------------------------------------------------------------
// The scan runs IN PLACE in global memory, and in each round lane i reads
// x[i] and x[i-d] while lane i-d is simultaneously about to overwrite x[i-d].
// Unlike Brent-Kung (whose writers never touch anything another writer reads),
// here almost every cell is both read by one lane and written by another.
//
//     lane 5 reads x[4] ...............  lane 4 writes x[4]     <- WAR hazard
//
// So each round is split into a READ phase and a WRITE phase:
//
//     1. every lane loads current = x[i], shifted = x[i-d]   (into registers)
//     2. __syncthreads()   WAR: all reads finished before ANY write starts
//     3. every lane stores x[i] = current + shifted
//     4. __syncthreads()   RAW: all writes visible before the NEXT round reads
//
// Triton gets step 1's "registers" for free: `current` and `shifted` are whole
// tensors. In CUDA they are per-thread values, which is fine when there is one
// thread per lane ...
//
//   ks_round_in_registers   kernel 1 (BLOCK lanes, BLOCK threads) and the
//                           unrolled kernel 2 (PADDED lanes, PADDED threads).
//
// ... but NOT when one thread owns several lanes (kernel 2 with more than 1024
// block sums: up to 131072 lanes for 100M elements, only 1024 threads). A
// thread cannot keep 128 `current + shifted` values in registers across a
// barrier, so that variant STAGES the sums in a scratch array instead:
//
//   ks_round_staged         phase 1: staged[i] = x[i] + x[i-d]   (reads x only)
//                           barrier  (WAR: nobody writes x until all reads done)
//                           phase 2: x[i] = staged[i]
//                           barrier  (RAW)
//
// Same two-barrier structure and same arithmetic; the register tensor simply
// lives in memory. (Brent-Kung's `originals` scratch is the same idea.)
// ============================================================================

// ----------------------------------------------------------------------------
// Debug printers shared by both round flavours (Triton's `if DEBUG: print(...)`)
// ----------------------------------------------------------------------------

// A lane has a left neighbour inside this window iff it is real and i >= d.
// (Triton: shift_mask = mask & (local_idx >= d))
__device__ __forceinline__ bool shift_valid(const Window& w, int i, int d) {
    return lane_valid(w, i) && i >= d;
}

// Printed BEFORE the round writes anything, so thread 0 sees the stable,
// pre-round memory. Every thread of the block must call it (dbg_once barriers).
template <int FLAGS>
__device__ void dbg_round_inputs(const Window& w, int d) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("            d = %d\n", d);
            dbg_vec("            current", w.size, [&](int i) {
                return load_or_zero(w.ptr, w.base + i, lane_valid(w, i)); });
            dbg_vec("            shift_mask", w.size, [&](int i) { return shift_valid(w, i, d); });
            dbg_vec("            shifted", w.size, [&](int i) {
                return load_or_zero(w.ptr, w.base + i - d, shift_valid(w, i, d)); });
        });
    }
}

// Printed after the round's closing barrier (Triton's `tmp`).
template <int FLAGS>
__device__ void dbg_round_result(const Window& w) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] { dbg_memory(w, "            tmp"); });
    }
}

// ----------------------------------------------------------------------------
// One Kogge-Stone round, flavour 1: one thread == one lane, values in registers
// ----------------------------------------------------------------------------
//
// Requires blockDim.x == w.size (thread i owns lane i). Op counts per round:
//   adds   = lanes that really add   (valid && i >= d)  -- the textbook count
//   loads  = current (every valid lane) + shifted (adding lanes)
//   stores = every valid lane (lanes with i < d store current + 0 unchanged,
//            exactly as the Triton tl.store does)

template <int FLAGS>
__device__ __forceinline__ void ks_round_in_registers(const Window& w, int d) {
    const int  i     = threadIdx.x;
    const bool mask  = lane_valid(w, i);
    const bool shift = shift_valid(w, i, d);

    dbg_round_inputs<FLAGS>(w, d);

    // READ phase: both values go into registers before anyone writes.
    const float current = load_or_zero(w.ptr, w.base + i, mask);
    const float shifted = load_or_zero(w.ptr, w.base + i - d, shift);

    __syncthreads();   // WAR: every lane has read before any lane writes

    // WRITE phase.
    if (mask) w.ptr[w.base + i] = current + shifted;
    count_ops<FLAGS>(shift, mask + shift, mask);

    __syncthreads();   // RAW: this round's stores are visible to the next round
    dbg_round_result<FLAGS>(w);
}

// ----------------------------------------------------------------------------
// One Kogge-Stone round, flavour 2: threads walk several lanes, values staged
// ----------------------------------------------------------------------------
//
// Any blockDim.x works: thread t owns lanes t, t+blockDim, t+2*blockDim, ...
// (a grid-stride loop over "virtual lanes"). `staged` is a scratch array with
// at least w.size entries; lane i only ever touches staged[i], and the same
// thread owns lane i in both phases, so staged[] itself needs no barrier.

template <int FLAGS>
__device__ __forceinline__ void ks_round_staged(const Window& w, int d, float* staged) {
    const int lanes = valid_lanes(w);

    dbg_round_inputs<FLAGS>(w, d);

    // PHASE 1 (reads x only): staged[i] = x[i] + x[i-d].
    unsigned mine = 0, adding = 0;
    for (int i = threadIdx.x; i < lanes; i += blockDim.x) {
        const bool shift = i >= d;                       // i < lanes, so the lane is valid
        const float current = w.ptr[w.base + i];
        const float shifted = shift ? w.ptr[w.base + i - d] : 0.0f;
        staged[i] = current + shifted;
        ++mine; adding += shift;
    }
    count_ops<FLAGS>(adding, mine + adding, mine);

    __syncthreads();   // WAR: every read of x is done before any x[] is overwritten

    // PHASE 2: commit.
    for (int i = threadIdx.x; i < lanes; i += blockDim.x) w.ptr[w.base + i] = staged[i];
    count_ops<FLAGS>(0, mine, mine);

    __syncthreads();   // RAW
    dbg_round_result<FLAGS>(w);
}

// ----------------------------------------------------------------------------
// The two scan drivers (Triton: _manual_inclusive_scan_unrolled / _loop)
// ----------------------------------------------------------------------------
//
// Why two separate drivers instead of one with a branch? Same reason as in
// Triton: they differ in how a lane maps to a thread (and so where values live
// across the barrier), and keeping them separate means neither carries dead code.

// Driver 1: compile-time round count, fully unrolled (tl.static_range).
// One thread per lane. Use for SIZE <= kUnrollThreshold.
template <int NUM_ROUNDS, int FLAGS>
__device__ void ks_scan_unrolled(const Window& w, const char* name) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_scan_header(w, name);
        dbg_once([&] { printf("            NUM_ROUNDS = %d\n", NUM_ROUNDS); });
    }
    #pragma unroll
    for (int r = 0; r < NUM_ROUNDS; ++r) ks_round_in_registers<FLAGS>(w, 1 << r);

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n   after %s\n", name);
            dbg_memory(w, "            tmp");
        });
    }
}

// Driver 2: runtime `while d < SIZE` loop (Triton: _manual_inclusive_scan_loop).
// Threads walk several lanes each. Use for SIZE > kUnrollThreshold.
template <int FLAGS>
__device__ void ks_scan_loop(const Window& w, float* staged) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) dbg_scan_header(w, "_manual_inclusive_scan_loop");
    for (int d = 1; d < w.size; d *= 2) ks_round_staged<FLAGS>(w, d, staged);

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n   after _manual_inclusive_scan_loop done\n");
            dbg_memory(w, "            tmp");
        });
    }
}

// ============================================================================
// Kernel 2 flavours: scan the per-block sums (the shared copy -> scan ->
// subtract body is block_sums_to_exclusive in prefixSum_common.cuh)
// ============================================================================

// Use when padded <= kUnrollThreshold: PADDED threads, one lane each, rounds unrolled.
template <int PADDED, int FLAGS>
__global__ void scan_block_sums_kernel_unrolled(float* sums, float* originals, int num_blocks) {
    block_sums_to_exclusive<FLAGS>(sums, originals, num_blocks, PADDED,
        "scan_block_sums_kernel_unrolled",
        [](const Window& w) { ks_scan_unrolled<ilog2(PADDED), FLAGS>(w, "_manual_inclusive_scan_unrolled"); });
}

// Use when padded > kUnrollThreshold: 1024 threads walk the lanes; `staged` is
// the scratch that holds each round's `current + shifted` across the barrier.
template <int FLAGS>
__global__ void scan_block_sums_kernel_loop(float* sums, float* originals, float* staged,
                                            int num_blocks, int padded) {
    block_sums_to_exclusive<FLAGS>(sums, originals, num_blocks, padded,
        "scan_block_sums_kernel_loop",
        [=](const Window& w) { ks_scan_loop<FLAGS>(w, staged); });
}

// Pick the unrolled kernel instance whose PADDED matches at run time. Kernel
// template arguments must be compile-time constants but `padded` is only known
// at run time, so walk PADDED = 1, 2, 4 ... kUnrollThreshold (11 instances).
template <int PADDED, int FLAGS>
void launch_sums_unrolled(float* workspace, int num_blocks, int padded) {
    if (padded == PADDED) {
        float* sums      = workspace;
        float* originals = workspace + num_blocks;
        scan_block_sums_kernel_unrolled<PADDED, FLAGS><<<1, PADDED>>>(sums, originals, num_blocks);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (has_flag(FLAGS, kFlagDebug)) CUDA_CHECK(cudaDeviceSynchronize());
    } else if constexpr (PADDED < kUnrollThreshold) {
        launch_sums_unrolled<PADDED * 2, FLAGS>(workspace, num_blocks, padded);
    }
}

// ============================================================================
// The policy hierarchical_solve<> / run_main<> are instantiated with
// ============================================================================

struct KoggeStone {
    static constexpr const char* kName = "Kogge-Stone";

    // Workspace, in units of num_blocks floats: [ sums | originals | staged ].
    // `staged` is only used by the loop flavour of kernel 2.
    static constexpr int kWorkspaceArrays = 3;

    // Kernel-1 policy: scan one BLOCK-lane window, one thread per lane, unrolled.
    template <int BLOCK, int FLAGS>
    struct BlockScan {
        static constexpr const char* kName = "_manual_inclusive_scan_unrolled";
        __device__ static void run(const Window& w) { ks_scan_unrolled<ilog2(BLOCK), FLAGS>(w, kName); }
    };

    template <int FLAGS>
    static void launch_block_sums_unrolled(float* workspace, int num_blocks, int padded) {
        launch_sums_unrolled<1, FLAGS>(workspace, num_blocks, padded);
    }

    template <int FLAGS>
    static void launch_block_sums_loop(float* workspace, int num_blocks, int padded) {
        scan_block_sums_kernel_loop<FLAGS><<<1, kMaxThreads>>>(
            workspace, workspace + num_blocks, workspace + 2 * (size_t)num_blocks, num_blocks, padded);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (has_flag(FLAGS, kFlagDebug)) CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Exact additions of one Kogge-Stone scan over `valid` real lanes in a
    // window of `size`: round d adds on every real lane i >= d, i.e. valid-d
    // lanes. For valid == size == B this telescopes to B*log2(B) - (B-1).
    static unsigned long long scan_adds(int valid, int size) {
        unsigned long long adds = 0;
        for (int d = 1; d < size; d <<= 1)
            if (valid > d) adds += valid - d;
        return adds;
    }

    // ---- debug inputs ----
    // Case 1 is the Triton debug case verbatim: n=8, [4..11], BLOCK=4.
    static std::vector<TestCase> debug_cases() {
        return {
            {8,  "Small input",          DataType::Fixed, {4, 5, 6, 7, 8, 9, 10, 11}},
            {10, "Ragged tail (10)",     DataType::Fixed, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}},   // 3 blocks, padded 4: masks + padding lane
            {1,  "Single element",       DataType::Fixed, {42}},                                // 1 block: kernels 2 & 3 skipped
        };
    }
    // Same inputs, but unroll_threshold=1 sends kernel 2 down the staged/loop path.
    static std::vector<TestCase> debug_loop_cases() {
        return {
            {8,  "Small input (loop)",   DataType::Fixed, {4, 5, 6, 7, 8, 9, 10, 11}},
            {10, "Ragged tail (loop)",   DataType::Fixed, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}},
            {16, "4 blocks (loop)",      DataType::Fixed, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}},
        };
    }

    // Resources of the heaviest kernel-2 flavour (the 1024-thread loop kernel).
    static KernelResources kernel2_resources() {
        return query_kernel("scan_block_sums_kernel_loop (k2)", scan_block_sums_kernel_loop<0>, kMaxThreads);
    }
};

int main(int argc, char** argv) { return run_main<KoggeStone>(argc, argv); }

*/
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 7:
/*
// ============================================================================
// Kogge-Stone (Hillis-Steele) inclusive prefix sum in CUDA -- ONE FILE, debug + tests + perf.
//
// CUDA port of kernel/triton/leetgpu/prefixSum/prefixSum_kogge_stone_v0_debug.py
// (same problem as https://leetgpu.com/challenges/prefix-sum: inclusive cumsum).
// v1 = the v0 port folded into a single self-contained file with simpler logic:
// ONE scan routine (instead of an unrolled + a loop flavour) and ONE kernel 2.
//
// Build (nvcc lives in the jeff_triton env; GB200 = sm_100):
//   export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
//   nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 \
//        -o prefixSum_kogge_stone_v1_debug prefixSum_kogge_stone_v1_debug.cu
//
// Run:
//   ./prefixSum_kogge_stone_v1_debug [debug|test|perf|all]     (default: all)
//     debug : the Triton debug scenario -- BLOCK=4, input [4..11], every
//             intermediate tensor printed -- plus a ragged input, a 1-element
//             input, and kernel 2 squeezed onto 2 threads so each thread has
//             to walk several lanes.
//     test  : correctness only: 19 cases + a ragged-size sweep n=0..300.
//     perf  : correctness + benchmark + perf counters, every case.
//     all   : debug, then test, then perf.
//
// Perf counters printed by `perf` (all measured by this program itself):
//   * CUDA-event GPU time, total and per kernel; effective bandwidth; speed
//     relative to a D2D memcpy and to cub::DeviceScan
//   * software counters: adds / loads / stores executed, checked against the
//     exact count the algorithm implies
//   * per-kernel registers, shared/local memory, occupancy (cudaFuncGetAttributes)
//   NOTE: Nsight Compute (`ncu`) and compute-sanitizer hang on this machine
//   (RmProfilingAdminOnly=1), so SM hardware counters are not available here.
//
// ----------------------------------------------------------------------------
// THE ALGORITHM
// ----------------------------------------------------------------------------
// Kogge-Stone (a.k.a. Hillis-Steele) computes an inclusive scan in log2(SIZE)
// rounds. In round r the distance is d = 2^r, and EVERY lane i that has a
// neighbour d positions to its left adds that neighbour's value to its own:
//
//          x[i]  <-  x[i] + x[i - d]          (only for lanes with i >= d)
//
// After round r, lane i holds the sum of the 2^(r+1) elements ending at i
// (fewer near the left edge). After log2(SIZE) rounds that covers everything
// to the left: the inclusive prefix sum.
//
// Worked example, the Triton debug input (BLOCK=4, N=8):  [4 5 6 7 | 8 9 10 11]
//
//   block 0 (lanes 0..3)                     block 1 (lanes 0..3)
//   start   [ 4  5  6  7]                    [ 8  9 10 11]
//   d=1     current  [ 4  5  6  7]           [ 8  9 10 11]
//           shifted  [ 0  4  5  6]           [ 0  8  9 10]     (lane 0 has no left neighbour)
//           result   [ 4  9 11 13]           [ 8 17 19 21]
//   d=2     current  [ 4  9 11 13]           [ 8 17 19 21]
//           shifted  [ 0  0  4  9]           [ 0  0  8 17]     (lanes 0,1 have none)
//           result   [ 4  9 15 22]           [ 8 17 27 38]     <- inclusive scan of each block
//
//   kernel 1 also records block totals:       sums = [22, 38]
//   kernel 2 scans sums (1 round, d=1):       [22, 38] -> shifted [0, 22] -> [22, 60]
//            then subtracts the originals:    exclusive = [22-22, 60-38] = [0, 22]
//   kernel 3 adds exclusive[block] to every element of that block:
//            [4 9 15 22 | 30 39 49 60]   == cumsum([4..11])
//
// COST per window of B lanes: B*log2(B) - (B-1) additions -- O(n log n) work
// versus Brent-Kung's ~2n. What the extra work buys is DEPTH: only log2(B)
// rounds, every lane busy in every round, no separate up/down phases.
//
// The three-kernel recipe (same as the Triton file):
//   kernel 1  partial_sum_kernel       many blocks   scan each block, record its total
//   kernel 2  scan_block_sums_kernel   ONE block     scan the totals -> exclusive offsets
//   kernel 3  add_block_offsets_kernel many blocks   out[i] += offset[block(i)]
// Why three kernels? __syncthreads() only synchronizes ONE block, and blocks
// cannot wait for each other mid-kernel. The boundary between two launches in
// the same stream is the only cheap grid-wide barrier we have.
//
// ----------------------------------------------------------------------------
// WHY TWO BARRIERS PER ROUND, AND WHY VALUES ARE "STAGED"
// ----------------------------------------------------------------------------
// The scan runs IN PLACE in global memory, and in each round lane i reads x[i]
// and x[i-d] while lane i-d is about to overwrite x[i-d]:
//
//     lane 5 reads x[4] ...............  lane 4 writes x[4]       <- WAR hazard
//
// So every round has a READ phase and a WRITE phase with a barrier between:
//
//     phase 1: staged[i] = x[i] + x[i-d]      reads x, writes ONLY the scratch
//     __syncthreads()                         WAR: all reads done before any write
//     phase 2: x[i] = staged[i]               commit
//     __syncthreads()                         RAW: writes visible to the next round
//
// Triton gets `staged` for free (a whole-tensor temporary). In CUDA a thread can
// own MANY lanes (kernel 2 has up to 131072 lanes but only 1024 threads), and it
// cannot keep that many values in registers across a barrier, so the temporary
// lives in memory: shared memory in kernel 1, a global scratch array in kernel 2.
// Because every thread simply walks its lanes with a strided loop, ONE routine
// handles any lane-to-thread ratio -- that is the whole simplification vs v0.
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <random>
#include <stdexcept>

#include <cuda_runtime.h>
#include <cub/cub.cuh>

// ============================================================
// Configuration
// ============================================================

// Debug scenario == the constants at the top of the Triton debug file.
constexpr int kDebugBlockSize        = 4;
constexpr int kDebugMaxBlocksPadded  = 1 << 2;

// Test / perf scenario ("run each test case > 30 times, first 5-10 are warmup").
constexpr int kBlockSize             = 1024;
constexpr int kMaxBlocksPadded       = 1 << 20;   // ONE CTA scans the block sums (~1 billion elements)
constexpr int kWarmupRuns            = 10;
constexpr int kTimedRuns             = 30;
constexpr int kMaxThreads            = 1024;      // CUDA hard limit per block

// Template "feature flags" -- the analogue of `DEBUG: tl.constexpr`.
constexpr int kFlagDebug = 1;   // print every intermediate tensor
constexpr int kFlagCount = 2;   // software op counters (adds / loads / stores)
__host__ __device__ constexpr bool has_flag(int flags, int f) { return (flags & f) != 0; }

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            char msg_[512];                                                    \
            snprintf(msg_, sizeof msg_, "CUDA error %s at %s:%d",              \
                     cudaGetErrorString(err_), __FILE__, __LINE__);            \
            throw std::runtime_error(msg_);                                    \
        }                                                                      \
    } while (0)

constexpr bool is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }
static int ceil_div(int a, int b) { return (a + b - 1) / b; }
static int next_pow2(int x) { int p = 1; while (p < x) p <<= 1; return p; }

// ============================================================
// Debug helpers (device)
// ============================================================
//
// Each Triton program prints whole tensors. Here thread 0 prints a whole lane
// vector with a loop of printf calls; that only reads cleanly when a single
// block is in flight, which is why debug launches run block by block (see
// launch_per_block).

__device__ void dbg_elem(float v) { printf("%g", v); }
__device__ void dbg_elem(int v)   { printf("%d", v); }
__device__ void dbg_elem(bool v)  { printf(v ? "True" : "False"); }

// Print `label = [f(0), f(1), ... f(size-1)]` on one line.
template <class F>
__device__ void dbg_vec(const char* label, int size, F f) {
    printf("%s = [", label);
    for (int i = 0; i < size; ++i) {
        if (i) printf(", ");
        dbg_elem(f(i));
    }
    printf("]\n");
}

// Run `f` on thread 0, then barrier. EVERY thread of the block must call this
// (it contains a barrier), and earlier writes must already be visible. The
// trailing barrier keeps thread 0's reads from racing with the writes the
// other threads do next.
template <class F>
__device__ void dbg_once(F f) {
    if (threadIdx.x == 0) f();
    __syncthreads();
}

// ============================================================
// Software "perf counters" (device side)
// ============================================================
//
// Only compiled in with kFlagCount, and used for ONE untimed instrumented
// pass. They count elements touched by load/store/add *instructions* (global
// AND shared memory -- what the load-store unit sees), not DRAM traffic.

__device__ unsigned long long g_ops[3];   // [0]=adds [1]=loads [2]=stores

template <int FLAGS>
__device__ __forceinline__ void count_ops(unsigned adds, unsigned loads, unsigned stores) {
    if constexpr (has_flag(FLAGS, kFlagCount)) {
        if (adds)   atomicAdd(&g_ops[0], (unsigned long long)adds);
        if (loads)  atomicAdd(&g_ops[1], (unsigned long long)loads);
        if (stores) atomicAdd(&g_ops[2], (unsigned long long)stores);
    }
}

// ============================================================
// Scan window + lane helpers
// ============================================================
//
// A Window is the Triton tuple (ptr, offsets, local_idx, mask, N, SIZE):
//   lane i has local_idx = i and global offset = base + i;
//   its mask is (base + i < n).

struct Window {
    float* ptr;
    int base;   // global offset of local lane 0 (pid * BLOCK, or 0)
    int size;   // SIZE: lanes in this window (power of two)
    int n;      // N: true number of valid elements (global)
    int pid;    // program id, for debug prints only
};

__device__ __forceinline__ bool lane_valid(const Window& w, int i) { return w.base + i < w.n; }

// How many leading lanes are valid (lane_valid(i) is true exactly for i < this).
__device__ __forceinline__ int valid_lanes(const Window& w) {
    const int v = w.n - w.base;
    return v < 0 ? 0 : (v < w.size ? v : w.size);
}

// Triton: a lane has a left neighbour inside this window iff it is real and
// local_idx >= d  (shift_mask = mask & (local_idx >= d)).
__device__ __forceinline__ bool shift_valid(const Window& w, int i, int d) {
    return lane_valid(w, i) && i >= d;
}

// tl.load(ptr + idx, mask=m, other=0.0). Takes an INDEX (not a pointer) so an
// out-of-range address is never even formed for a masked-off lane.
__device__ __forceinline__ float load_or_zero(const float* ptr, int idx, bool m) {
    return m ? ptr[idx] : 0.0f;
}

// "memory after ..." snapshot: tl.load(ptr + offsets, mask=mask, other=0)
__device__ void dbg_memory(const Window& w, const char* label) {
    dbg_vec(label, w.size, [&](int i) { return load_or_zero(w.ptr, w.base + i, lane_valid(w, i)); });
}

// ============================================================
// The Kogge-Stone scan (Triton: _manual_inclusive_scan)
// ============================================================

// One round at distance d. `staged` is scratch with >= w.size floats (see the
// "WHY TWO BARRIERS" note at the top). Thread t owns lanes t, t+blockDim,
// t+2*blockDim, ... (a strided loop), so any blockDim.x works; when
// blockDim.x == w.size each thread owns exactly one lane.
//
// Counter bookkeeping per round (mine = valid lanes, adding = lanes with i >= d):
//   phase 1: adds=adding, loads=mine (current) + adding (shifted), stores=mine (staged)
//   phase 2: loads=mine (staged),                                  stores=mine (x)
template <int FLAGS>
__device__ void ks_round(const Window& w, int d, float* staged) {
    const int lanes = valid_lanes(w);

    if constexpr (has_flag(FLAGS, kFlagDebug)) {   // Triton's d / current / shift_mask / shifted prints
        dbg_once([&] {
            printf("            d = %d\n", d);
            dbg_vec("            current", w.size, [&](int i) {
                return load_or_zero(w.ptr, w.base + i, lane_valid(w, i)); });
            dbg_vec("            shift_mask", w.size, [&](int i) { return shift_valid(w, i, d); });
            dbg_vec("            shifted", w.size, [&](int i) {
                return load_or_zero(w.ptr, w.base + i - d, shift_valid(w, i, d)); });
        });
    }

    // PHASE 1 (reads x only): staged[i] = x[i] + x[i - d]
    unsigned mine = 0, adding = 0;
    for (int i = threadIdx.x; i < lanes; i += blockDim.x) {
        const bool shift    = i >= d;                                       // i < lanes: lane is valid
        const float current = w.ptr[w.base + i];
        const float shifted = shift ? w.ptr[w.base + i - d] : 0.0f;         // Triton: other=0.0
        staged[i] = current + shifted;
        ++mine; adding += shift;
    }
    count_ops<FLAGS>(adding, mine + adding, mine);

    __syncthreads();   // WAR: every read of x is done before any x[] is overwritten

    // PHASE 2: commit.
    for (int i = threadIdx.x; i < lanes; i += blockDim.x) w.ptr[w.base + i] = staged[i];
    count_ops<FLAGS>(0, mine, mine);

    __syncthreads();   // RAW: this round's stores are visible to the next round

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] { dbg_memory(w, "            tmp"); });
    }
}

// All log2(SIZE) rounds: d = 1, 2, 4, ... SIZE/2. Callers must have made the
// window's initial contents visible (barrier) before calling.
template <int FLAGS>
__device__ void ks_scan(const Window& w, float* staged) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n   _manual_inclusive_scan, pid = %d\n", w.pid);
            printf("            SIZE = %d\n", w.size);
            printf("            N = %d\n", w.n);
            dbg_vec("            local_idx", w.size, [&](int i) { return i; });
            dbg_vec("            offsets", w.size, [&](int i) { return w.base + i; });
            dbg_vec("            mask", w.size, [&](int i) { return lane_valid(w, i); });
        });
    }
    for (int d = 1; d < w.size; d *= 2) ks_round<FLAGS>(w, d, staged);
}

// ============================================================
// Kernel 1: local inclusive scan per block + block sum
// ============================================================
//
// `pid_base` lets the host launch blocks one at a time in debug mode
// (blockIdx.x is then always 0); it is 0 in normal launches.

template <int BLOCK, int FLAGS>
__global__ void partial_sum_kernel(const float* input, float* output, float* sums,
                                   int n, int pid_base) {
    using BlockReduce = cub::BlockReduce<float, BLOCK>;
    __shared__ typename BlockReduce::TempStorage reduce_tmp;
    __shared__ float staged[BLOCK];   // the scan's per-round temporary (thread == lane here)

    const int pid    = blockIdx.x + pid_base;
    const int offset = pid * BLOCK + threadIdx.x;
    const bool mask  = offset < n;
    const Window w{output, pid * BLOCK, BLOCK, n, pid};

    // Load input; invalid elements are zero.
    const float data = mask ? input[offset] : 0.0f;

    // Seed the output buffer -- it doubles as scratch for the in-place scan.
    if (mask) output[offset] = data;
    count_ops<FLAGS>(0, mask, mask);
    __syncthreads();   // every lane's seed value is visible

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n partial_sum_kernel, before _manual_inclusive_scan, pid = %d\n", pid);
            dbg_vec("            input_ptr + offsets", BLOCK, [&](int i) {
                return load_or_zero(input, pid * BLOCK + i, lane_valid(w, i)); });
            dbg_memory(w, "            output_ptr + offsets");
        });
    }

    ks_scan<FLAGS>(w, staged);

    // Block total, computed straight from the original data (independent of the scan).
    const float block_sum = BlockReduce(reduce_tmp).Sum(data);
    if (threadIdx.x == 0) sums[pid] = block_sum;
    count_ops<FLAGS>(0, 0, threadIdx.x == 0);

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        __syncthreads();   // sums[pid] store visible to thread 0's print
        dbg_once([&] {
            printf("\n partial_sum_kernel, after _manual_inclusive_scan, pid = %d\n", pid);
            dbg_memory(w, "            output_ptr + offsets");
            printf("            block_sum = %g\n", block_sum);
            printf("            sums_ptr = %g\n", sums[pid]);
        });
    }
}

// ============================================================
// Kernel 2: scan the (small) array of per-block sums, in ONE block
// ============================================================
//
// Turns `sums` into EXCLUSIVE prefix offsets so kernel 3 needs one O(1) scalar
// load per block (instead of every block re-summing all earlier ones):
//
//   exclusive = inclusive - original
//
// Triton keeps `original` as a register tensor of up to 131072 lanes; CUDA
// threads can't, so we first copy `sums` into the `originals` scratch array.
// `staged` is the scan's per-round temporary (global here: too big for smem).

template <int FLAGS>
__global__ void scan_block_sums_kernel(float* sums, float* originals, float* staged,
                                       int num_blocks, int padded) {
    const Window w{sums, 0, padded, num_blocks, 0};
    const int lanes = valid_lanes(w);

    // Step A: back up the originals (the scan destroys `sums` in place).
    unsigned mine = 0;
    for (int i = threadIdx.x; i < lanes; i += blockDim.x) { originals[i] = sums[i]; ++mine; }
    count_ops<FLAGS>(0, mine, mine);
    __syncthreads();

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n scan_block_sums_kernel, before _manual_inclusive_scan\n");
            dbg_vec("            original", padded, [&](int i) {
                return load_or_zero(originals, i, lane_valid(w, i)); });
        });
    }

    ks_scan<FLAGS>(w, staged);   // Step B: in-place inclusive scan (ends with a barrier)

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n scan_block_sums_kernel, after _manual_inclusive_scan\n");
            dbg_memory(w, "            inclusive");
        });
    }

    // Step C: inclusive -> exclusive. sums[k] = "total of every block before k".
    for (int i = threadIdx.x; i < lanes; i += blockDim.x) sums[i] = sums[i] - originals[i];
    count_ops<FLAGS>(mine, 2 * mine, mine);
    __syncthreads();

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] { dbg_memory(w, "            exclusive"); });
    }
}

// ============================================================
// Kernel 3: add each block's preceding-blocks offset
// ============================================================

template <int BLOCK, int FLAGS>
__global__ void add_block_offsets_kernel(float* output, const float* block_offsets,
                                         int n, int pid_base) {
    const int pid    = blockIdx.x + pid_base;
    const int offset = pid * BLOCK + threadIdx.x;
    const bool mask  = offset < n;

    // O(1): one scalar load instead of re-summing every preceding block.
    const float block_offset = block_offsets[pid];
    const float local_prefix = mask ? output[offset] : 0.0f;

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n add_block_offsets_kernel, before adding block offsets, pid = %d\n", pid);
            printf("            block_offset = %g\n", block_offset);
            dbg_vec("            local_prefix", BLOCK, [&](int i) {
                return load_or_zero(output, pid * BLOCK + i, pid * BLOCK + i < n); });
        });
    }

    if (mask) output[offset] = local_prefix + block_offset;
    count_ops<FLAGS>(mask, mask + (threadIdx.x == 0), mask);
    __syncthreads();

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n add_block_offsets_kernel, after adding block offsets, pid = %d\n", pid);
            dbg_vec("            output_ptr + offsets", BLOCK, [&](int i) {
                return load_or_zero(output, pid * BLOCK + i, pid * BLOCK + i < n); });
        });
    }
}

// ============================================================
// Host: launch helpers + solve()
// ============================================================

// Normal mode: one launch over the whole grid. Debug mode: one block per
// launch (+ sync, which also flushes device printf) so output isn't interleaved.
template <int FLAGS, class Kernel, class... Args>
void launch_per_block(Kernel kernel, int grid, int threads, Args... args) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        for (int pid = 0; pid < grid; ++pid) {
            kernel<<<1, threads>>>(args..., pid);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    } else {
        kernel<<<grid, threads>>>(args..., 0);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Optional GPU timestamps between the three kernels (perf counters).
struct KernelTimers {
    cudaEvent_t ev[4];
    int stamps = 0;
    void create()  { for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e)); }
    void destroy() { for (auto& e : ev) cudaEventDestroy(e); }
    void stamp()   { CUDA_CHECK(cudaEventRecord(ev[stamps++])); }
    // Milliseconds of segment k (0 = kernel 1, 1 = kernel 2, 2 = kernel 3).
    float segment_ms(int k) const {
        if (k + 1 >= stamps) return 0.0f;
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev[k], ev[k + 1]));
        return ms;
    }
    float total_ms() const { return stamps > 1 ? segment_ms(0) + segment_ms(1) + segment_ms(2) : 0.0f; }
};

struct SolveConfig {
    int max_blocks_padded;   // single-CTA block-sums scan capacity (power of two)
    int k2_threads;          // thread cap for kernel 2 (lanes beyond it are walked in a loop)
};

// Hierarchical inclusive prefix sum.   Input: [1, 2, 3, 4, 5]  Output: [1, 3, 6, 10, 15]
template <int BLOCK, int FLAGS>
void solve(const float* d_in, float* d_out, int n, const SolveConfig& cfg,
           KernelTimers* timers = nullptr) {
    static_assert(is_pow2(BLOCK) && BLOCK <= kMaxThreads, "BLOCK must be a power of two <= 1024");

    if (n < 0) throw std::runtime_error("n must be >= 0");
    if (n == 0) return;

    const int num_blocks = ceil_div(n, BLOCK);
    const int padded     = next_pow2(num_blocks);   // the Triton tl.arange needs a power of two; kept for parity
    if (padded > cfg.max_blocks_padded) {
        char msg[256];
        snprintf(msg, sizeof msg,
                 "Input too large for this single-CTA block-sums scan (num_blocks=%d). "
                 "Extend to a recursive multi-level scan for N beyond roughly %lld elements.",
                 num_blocks, (long long)cfg.max_blocks_padded * BLOCK);
        throw std::runtime_error(msg);
    }

    // Workspace (num_blocks floats each): sums | originals | staged.
    // `sums` becomes the offsets array after kernel 2. Stream-ordered
    // allocation is pool-backed, so it's cheap per call.
    float* workspace = nullptr;
    CUDA_CHECK(cudaMallocAsync(&workspace, 3 * (size_t)num_blocks * sizeof(float), 0));
    float* sums      = workspace;
    float* originals = workspace + num_blocks;
    float* staged    = workspace + 2 * (size_t)num_blocks;

    if (timers) { timers->stamps = 0; timers->stamp(); }

    // Step 1: local inclusive scan within each block.
    launch_per_block<FLAGS>(partial_sum_kernel<BLOCK, FLAGS>, num_blocks, BLOCK, d_in, d_out, sums, n);
    if (timers) timers->stamp();

    // Steps 2 & 3 only matter with more than one block: with a single block
    // the "preceding blocks" offset is zero, so kernel 1's output is final.
    if (num_blocks > 1) {
        const int k2_threads = std::min({padded, cfg.k2_threads, kMaxThreads});
        scan_block_sums_kernel<FLAGS><<<1, k2_threads>>>(sums, originals, staged, num_blocks, padded);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (has_flag(FLAGS, kFlagDebug)) CUDA_CHECK(cudaDeviceSynchronize());
        if (timers) timers->stamp();

        launch_per_block<FLAGS>(add_block_offsets_kernel<BLOCK, FLAGS>,
                                num_blocks, BLOCK, d_out, (const float*)sums, n);
        if (timers) timers->stamp();
    }

    CUDA_CHECK(cudaFreeAsync(workspace, 0));
}

// ============================================================
// Test data + verification
// ============================================================

enum class DataType { Random, Ones, Zeros, IntRandom, Fixed };

struct TestCase {
    int n;
    const char* name;
    DataType type;
    std::vector<float> fixed = {};   // only for DataType::Fixed (overrides n, like Triton's list)
};

static std::vector<float> make_input(const TestCase& tc) {
    std::vector<float> v;
    std::mt19937 rng(42);
    switch (tc.type) {
        case DataType::Ones:  v.assign(tc.n, 1.0f); break;
        case DataType::Zeros: v.assign(tc.n, 0.0f); break;
        case DataType::Random: {
            std::normal_distribution<float> dist(0.0f, 1.0f);
            v.resize(tc.n);
            for (auto& x : v) x = dist(rng);
            break;
        }
        case DataType::IntRandom: {
            // Small integers: every partial sum stays below 2^24, so float32
            // arithmetic is EXACT in any order -- lets us verify 100M elements
            // with zero tolerance games.
            std::uniform_int_distribution<int> dist(-3, 3);
            v.resize(tc.n);
            for (auto& x : v) x = (float)dist(rng);
            break;
        }
        case DataType::Fixed: v = tc.fixed; break;
    }
    return v;
}

struct Compare { double max_abs_err; bool pass; };

// allclose(atol=1e-3, rtol=1e-4) against a float64 running cumsum. NaN fails.
static Compare compare_with_cumsum(const std::vector<float>& in, const std::vector<float>& out) {
    const double atol = 1e-3, rtol = 1e-4;
    Compare c{0.0, true};
    double acc = 0.0;
    for (size_t i = 0; i < in.size(); ++i) {
        acc += in[i];
        const double err = std::fabs((double)out[i] - acc);
        if (!(err <= atol + rtol * std::fabs(acc))) c.pass = false;
        if (!(err <= c.max_abs_err)) c.max_abs_err = err;   // NaN-propagating max
    }
    return c;
}

template <class T>
struct DeviceBuffer {
    T* p = nullptr;
    explicit DeviceBuffer(size_t count) { CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(p); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// ============================================================
// Benchmark statistics + performance metrics
// ============================================================

struct Stats {
    std::string name;
    int n = 0, runs = 0;
    double mean = 0, median = 0, stdev = 0, min = 0, max = 0;
};

static Stats summarize(const std::string& name, int n, std::vector<double> v) {
    Stats s; s.name = name; s.n = n; s.runs = (int)v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double sum = 0; for (double x : v) sum += x;
    s.mean = sum / v.size();
    s.median = (v.size() % 2) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    double sq = 0; for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.stdev = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;   // sample stdev, like statistics.stdev
    s.min = v.front(); s.max = v.back();
    return s;
}

static double median_of(std::vector<double> v) { return summarize("", 0, std::move(v)).median; }

struct DeviceInfo {
    std::string name;
    int cc_major = 0, cc_minor = 0, sms = 0, max_threads_per_sm = 0;
    double peak_bw_gbs = 0;   // theoretical DRAM bandwidth, 0 if the driver won't say
};

static DeviceInfo query_device() {
    DeviceInfo d; int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    d.name = prop.name; d.cc_major = prop.major; d.cc_minor = prop.minor;
    d.sms = prop.multiProcessorCount; d.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    int clk_khz = 0, bus_bits = 0;
    if (cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess)
        d.peak_bw_gbs = 2.0 * clk_khz * 1e3 * (bus_bits / 8.0) / 1e9;   // DDR: 2 transfers / clock
    cudaGetLastError();   // clear any "unsupported attribute" error
    return d;
}

// solve() allocates its workspace with cudaMallocAsync. By default the pool
// hands memory back to the OS at every synchronize (release threshold = 0), so
// each call would pay for a real allocation (~ms) and drown the kernels in the
// wall-clock numbers. Let the pool keep what it has.
static void keep_async_allocations_cached() {
    int dev = 0; cudaMemPool_t pool;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, dev));
    uint64_t threshold = UINT64_MAX;
    CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
}

// Static, compiler-decided resources of one kernel -- the closest thing to
// "hardware counters" available without a working Nsight Compute.
struct KernelResources {
    std::string name;
    int threads = 0;
    cudaFuncAttributes attr{};
    int blocks_per_sm = 0;   // theoretical occupancy (resource-limited)
};

template <class K>
static KernelResources query_kernel(const char* name, K kernel, int threads) {
    KernelResources r; r.name = name; r.threads = threads;
    CUDA_CHECK(cudaFuncGetAttributes(&r.attr, kernel));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r.blocks_per_sm, kernel, threads, 0));
    return r;
}

// Everything we collected for one benchmarked case.
struct PerfRecord {
    std::string name;
    int n = 0, num_blocks = 0;
    double gpu_ms = 0;                   // first kernel start -> last kernel end (median)
    double k_ms[3] = {0, 0, 0};          // per-kernel medians
    double memcpy_ms = 0;                // cudaMemcpy D2D baseline: same 2N bytes minimum
    double cub_ms = 0;                   // cub::DeviceScan::InclusiveSum
    unsigned long long adds = 0, loads = 0, stores = 0;   // measured software counters
    unsigned long long model_adds = 0;                    // what the algorithm SHOULD do
};

// Median GPU time of f() using events a/b, with the same warmup/timed counts.
template <class F>
static double time_gpu_median(int warmup, int timed, cudaEvent_t a, cudaEvent_t b, F f) {
    for (int r = 0; r < warmup; ++r) f();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < timed; ++r) {
        CUDA_CHECK(cudaEventRecord(a));
        f();
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    return median_of(ms);
}

// Exact additions one Kogge-Stone scan performs on a window of `size` lanes of
// which `valid` are real: round d adds on every real lane i >= d, i.e. valid-d
// lanes. For valid == size == B this telescopes to B*log2(B) - (B-1).
static unsigned long long scan_adds(int valid, int size) {
    unsigned long long adds = 0;
    for (int d = 1; d < size; d <<= 1)
        if (valid > d) adds += valid - d;
    return adds;
}

// The exact number of additions the whole 3-kernel pipeline should perform --
// the measured counter must equal this.
static unsigned long long model_adds(int n, int block) {
    const int num_blocks = ceil_div(n, block);
    unsigned long long total = 0;
    for (int b = 0; b < num_blocks; ++b)                        // kernel 1: one scan per block
        total += scan_adds(std::min(block, n - b * block), block);
    if (num_blocks > 1)                                         // kernel 2 scan + subtract, kernel 3
        total += scan_adds(num_blocks, next_pow2(num_blocks)) + num_blocks + (unsigned long long)n;
    return total;
}

// ============================================================
// Test runner
// ============================================================

struct SuiteConfig { int warmup; int timed; SolveConfig solve; };

template <int BLOCK, int FLAGS>
void run_test(const TestCase& tc, const SuiteConfig& cfg, bool bench,
              std::vector<Stats>& latency_out, std::vector<PerfRecord>& perf_out) {
    std::vector<float> h_in = make_input(tc);
    const int n = (int)h_in.size();   // Fixed overrides tc.n, like Triton

    printf("\n%s\n", std::string(65, '-').c_str());
    printf("Test: %s\n", tc.name);
    printf("Input size: %d\n", n);

    DeviceBuffer<float> d_in(n), d_out(n);
    CUDA_CHECK(cudaMemcpy(d_in.p, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out.p, 0xFF, n * sizeof(float)));   // NaN fill: proves every output cell is written

    // ---- Correctness (one run against the float64 reference) ----
    solve<BLOCK, FLAGS>(d_in.p, d_out.p, n, cfg.solve);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(n);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    const Compare cmp = compare_with_cumsum(h_in, h_out);

    printf("Maximum absolute error: %.8f\n", cmp.max_abs_err);
    printf("Output shape: (%d,)\n", n);
    printf("Status: %s\n", cmp.pass ? "PASS" : "FAIL");
    if (!cmp.pass) throw std::runtime_error(std::string("Test failed: ") + tc.name);
    if (!bench) return;

    // ---- Performance benchmark: warmup runs, then timed runs ----
    KernelTimers timers; timers.create();
    cudaEvent_t ea, eb;
    CUDA_CHECK(cudaEventCreate(&ea)); CUDA_CHECK(cudaEventCreate(&eb));

    for (int r = 0; r < cfg.warmup; ++r) solve<BLOCK, FLAGS>(d_in.p, d_out.p, n, cfg.solve);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> wall_ms, gpu_ms, k1, k2, k3;
    for (int r = 0; r < cfg.timed; ++r) {
        CUDA_CHECK(cudaDeviceSynchronize());   // settle before starting the clock
        const auto t0 = std::chrono::steady_clock::now();
        solve<BLOCK, FLAGS>(d_in.p, d_out.p, n, cfg.solve, &timers);
        CUDA_CHECK(cudaDeviceSynchronize());   // wait for the GPU before stopping it
        wall_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        if (n > 0) {
            gpu_ms.push_back(timers.total_ms());
            k1.push_back(timers.segment_ms(0)); k2.push_back(timers.segment_ms(1)); k3.push_back(timers.segment_ms(2));
        }
    }

    Stats st = summarize(tc.name, n, wall_ms);
    printf("Latency over %d timed runs (+%d warmup): mean=%.4fms  median=%.4fms  "
           "std=%.4fms  min=%.4fms  max=%.4fms\n",
           cfg.timed, cfg.warmup, st.mean, st.median, st.stdev, st.min, st.max);
    latency_out.push_back(st);

    if (n > 0) {
        PerfRecord rec; rec.name = tc.name; rec.n = n; rec.num_blocks = ceil_div(n, BLOCK);
        rec.gpu_ms = median_of(gpu_ms);
        rec.k_ms[0] = median_of(k1); rec.k_ms[1] = median_of(k2); rec.k_ms[2] = median_of(k3);

        // Baseline 1: D2D memcpy -- reads N + writes N, the minimum any scan must move.
        rec.memcpy_ms = time_gpu_median(cfg.warmup, cfg.timed, ea, eb, [&] {
            CUDA_CHECK(cudaMemcpyAsync(d_out.p, d_in.p, n * sizeof(float), cudaMemcpyDeviceToDevice));
        });
        // Baseline 2: the library scan (single-pass decoupled look-back).
        size_t tmp_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes, d_in.p, d_out.p, n));
        DeviceBuffer<unsigned char> d_tmp(tmp_bytes);
        rec.cub_ms = time_gpu_median(cfg.warmup, cfg.timed, ea, eb, [&] {
            CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_tmp.p, tmp_bytes, d_in.p, d_out.p, n));
        });

        // Software counters: one extra, untimed, instrumented pass.
        unsigned long long zero[3] = {0, 0, 0}, got[3] = {0, 0, 0};
        CUDA_CHECK(cudaMemcpyToSymbol(g_ops, zero, sizeof zero));
        solve<BLOCK, FLAGS | kFlagCount>(d_in.p, d_out.p, n, cfg.solve);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpyFromSymbol(got, g_ops, sizeof got));
        rec.adds = got[0]; rec.loads = got[1]; rec.stores = got[2];
        rec.model_adds = model_adds(n, BLOCK);
        perf_out.push_back(rec);
    }
    timers.destroy(); cudaEventDestroy(ea); cudaEventDestroy(eb);
}

// Quiet correctness sweep: every n in [0, max_n] with a tiny BLOCK, once with
// kernel 2 at full width and once squeezed onto 2 threads (so each thread walks
// many lanes). Ragged tails, padding lanes and every round boundary get hit
// thousands of times faster than the big cases can. Integer data => bit-exact.
template <int BLOCK>
void run_sweep(int max_n) {
    printf("\n%s\nRAGGED-SIZE SWEEP (BLOCK=%d, n = 0..%d, kernel 2 on %d threads AND on 2 threads)\n%s\n",
           std::string(65, '=').c_str(), BLOCK, max_n, kMaxThreads, std::string(65, '=').c_str());
    int checked = 0;
    for (int k2_threads : {kMaxThreads, 2}) {
        for (int n = 0; n <= max_n; ++n) {
            const TestCase tc{n, "sweep", DataType::IntRandom};
            const std::vector<float> h_in = make_input(tc);
            DeviceBuffer<float> d_in(n), d_out(n);
            CUDA_CHECK(cudaMemcpy(d_in.p, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_out.p, 0xFF, n * sizeof(float)));
            solve<BLOCK, 0>(d_in.p, d_out.p, n, {kMaxBlocksPadded, k2_threads});
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_out(n);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, n * sizeof(float), cudaMemcpyDeviceToHost));
            const Compare c = compare_with_cumsum(h_in, h_out);
            if (!c.pass || c.max_abs_err != 0.0) {
                char msg[160];
                snprintf(msg, sizeof msg, "Sweep failed: n=%d, k2_threads=%d, max_err=%g", n, k2_threads, c.max_abs_err);
                throw std::runtime_error(msg);
            }
            ++checked;
        }
    }
    printf("%d runs, all bit-exact. Sweep PASSED!\n", checked);
}

// ============================================================
// Reporting
// ============================================================

static void print_latency_table(const std::vector<Stats>& results) {
    printf("\n%s\nEnd-to-End Latency Summary (host wall clock, includes launch + alloc)\n%s\n",
           std::string(95, '=').c_str(), std::string(95, '=').c_str());
    char header[256];
    snprintf(header, sizeof header, "%-24s%12s%7s%12s%12s%10s%10s%10s",
             "Test", "N", "Runs", "Mean(ms)", "Median(ms)", "Std(ms)", "Min(ms)", "Max(ms)");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& r : results)
        printf("%-24s%12d%7d%12.4f%12.4f%10.4f%10.4f%10.4f\n",
               r.name.c_str(), r.n, r.runs, r.mean, r.median, r.stdev, r.min, r.max);
    printf("%s\n", std::string(95, '=').c_str());
}

static void print_perf_report(const std::vector<PerfRecord>& recs, const DeviceInfo& dev, int block) {
    const double kb = 4.0;   // sizeof(float)
    printf("\n%s\nPerformance Metrics (GPU event time, median of timed runs) -- Kogge-Stone\n%s\n",
           std::string(118, '=').c_str(), std::string(118, '=').c_str());
    if (dev.peak_bw_gbs > 0) printf("Theoretical peak DRAM bandwidth: %.0f GB/s\n", dev.peak_bw_gbs);
    printf("Effective BW = 2*N*4 bytes (read input + write output, the algorithmic minimum) / time.\n"
           "%%memcpy = how close we get to a D2D cudaMemcpy of the same bytes. vsCUB = CUB time / our time.\n\n");

    char header[256];
    snprintf(header, sizeof header, "%-22s%12s%10s%11s%11s%8s%9s%8s",
             "Test", "N", "GPU(ms)", "GElem/s", "EffBW GB/s", "%peak", "%memcpy", "vsCUB");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& r : recs) {
        const double s = r.gpu_ms / 1e3;
        const double bw = 2.0 * r.n * kb / s / 1e9;
        printf("%-22s%12d%10.4f%11.3f%11.1f%8s%9.1f%8.2f\n",
               r.name.c_str(), r.n, r.gpu_ms, r.n / s / 1e9, bw,
               dev.peak_bw_gbs > 0 ? (std::to_string((int)std::lround(100.0 * bw / dev.peak_bw_gbs)) + "%").c_str() : "n/a",
               100.0 * r.memcpy_ms / r.gpu_ms, r.cub_ms / r.gpu_ms);
    }

    printf("\n%s\nPer-kernel breakdown (CUDA events between launches)\n%s\n",
           std::string(118, '-').c_str(), std::string(118, '-').c_str());
    snprintf(header, sizeof header, "%-22s%9s%9s%9s%8s%8s%8s%15s",
             "Test", "k1(ms)", "k2(ms)", "k3(ms)", "k1%", "k2%", "k3%", "model BW GB/s");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& r : recs) {
        const double tot = r.k_ms[0] + r.k_ms[1] + r.k_ms[2];
        // Modeled DRAM traffic: kernel 1 reads N + writes N; kernel 3 reads N + writes N
        // (kernel 2 and the scan's in-place rounds hit L1/L2). One block => kernel 1 only.
        const double model_bytes = (r.num_blocks > 1 ? 4.0 : 2.0) * r.n * kb;
        printf("%-22s%9.4f%9.4f%9.4f%7.1f%%%7.1f%%%7.1f%%%15.1f\n",
               r.name.c_str(), r.k_ms[0], r.k_ms[1], r.k_ms[2],
               100.0 * r.k_ms[0] / tot, 100.0 * r.k_ms[1] / tot, 100.0 * r.k_ms[2] / tot,
               model_bytes / (r.gpu_ms / 1e3) / 1e9);
    }

    printf("\n%s\nSoftware perf counters (one instrumented, untimed pass; element counts seen by load/store/add instructions)\n%s\n",
           std::string(118, '-').c_str(), std::string(118, '-').c_str());
    snprintf(header, sizeof header, "%-22s%14s%14s%14s%8s%8s%8s%9s%14s",
             "Test", "adds", "loads", "stores", "adds/N", "ld/N", "st/N", "LSU amp", "adds vs model");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    bool all_match = true;
    for (const auto& r : recs) {
        const double lsu_bytes = (double)(r.loads + r.stores) * kb;   // what the load/store instructions moved
        const double min_bytes = 2.0 * r.n * kb;
        const bool match = r.adds == r.model_adds;
        all_match &= match;
        printf("%-22s%14llu%14llu%14llu%8.2f%8.2f%8.2f%8.2fx%14s\n",
               r.name.c_str(), r.adds, r.loads, r.stores,
               (double)r.adds / r.n, (double)r.loads / r.n, (double)r.stores / r.n,
               lsu_bytes / min_bytes, match ? "MATCH" : "MISMATCH");
    }

    // Work efficiency: the textbook comparison between the two classic scans.
    const double lg = std::log2((double)block);
    printf("\nWork per %d-element window: Brent-Kung 2*B-2-log2(B) = %.0f adds (%.2f/elem), "
           "Kogge-Stone B*log2(B)-(B-1) = %.0f adds (%.2f/elem).\n",
           block, 2.0 * block - 2 - lg, (2.0 * block - 2 - lg) / block,
           block * lg - (block - 1), (block * lg - (block - 1)) / block);
    printf("'adds vs model': the measured in-kernel add counter %s the exact count Kogge-Stone's rounds imply.\n",
           all_match ? "EQUALS" : "DOES NOT EQUAL");
    printf("'LSU amp' = bytes moved by load/store instructions (global + shared staging) / minimum DRAM bytes.\n");
    printf("%s\n", std::string(118, '=').c_str());
}

static void print_kernel_resources(const std::vector<KernelResources>& ks, const DeviceInfo& dev) {
    printf("\n%s\nKernel resources (compiler-decided, via cudaFuncGetAttributes + occupancy API)\n%s\n",
           std::string(100, '=').c_str(), std::string(100, '=').c_str());
    char header[256];
    snprintf(header, sizeof header, "%-34s%9s%10s%13s%11s%9s%9s%8s",
             "Kernel", "threads", "regs/thr", "static smem", "local mem", "maxThr", "blk/SM", "occ%");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& k : ks) {
        const double occ = dev.max_threads_per_sm ? 100.0 * k.blocks_per_sm * k.threads / dev.max_threads_per_sm : 0.0;
        printf("%-34s%9d%10d%12zuB%10zuB%9d%9d%7.0f%%\n", k.name.c_str(), k.threads, k.attr.numRegs,
               k.attr.sharedSizeBytes, k.attr.localSizeBytes, k.attr.maxThreadsPerBlock, k.blocks_per_sm, occ);
    }
    printf("local mem > 0 means register spills / stack; maxThr = register-limited max block size;\n"
           "occ%% = resident threads / %d max per SM.\n", dev.max_threads_per_sm);
}

// ============================================================
// Suites
// ============================================================

template <int BLOCK, int FLAGS>
void run_suite(const char* title, const std::vector<TestCase>& cases, const SuiteConfig& cfg,
               bool bench, const DeviceInfo& dev) {
    printf("\n%s\n%s\n%s\n", std::string(65, '=').c_str(), title, std::string(65, '=').c_str());
    printf("BLOCK_SIZE: %d\nWarmup runs: %d, Timed runs: %d\nkernel-2 thread cap: %d\n",
           BLOCK, cfg.warmup, cfg.timed, cfg.solve.k2_threads);

    std::vector<Stats> latency;
    std::vector<PerfRecord> perf;
    for (const auto& tc : cases) run_test<BLOCK, FLAGS>(tc, cfg, bench, latency, perf);

    printf("\n%s\nALL TESTS PASSED!\n%s\n", std::string(65, '=').c_str(), std::string(65, '=').c_str());
    if (bench) print_latency_table(latency);
    if (bench && !perf.empty()) {
        print_perf_report(perf, dev, BLOCK);
        print_kernel_resources({
            query_kernel("partial_sum_kernel (k1)", partial_sum_kernel<BLOCK, 0>, BLOCK),
            query_kernel("scan_block_sums_kernel (k2)", scan_block_sums_kernel<0>, kMaxThreads),
            query_kernel("add_block_offsets_kernel (k3)", add_block_offsets_kernel<BLOCK, 0>, BLOCK)}, dev);
    }
}

// Triton non-debug test list, plus (marked) additions that hit paths it never reaches.
static const std::vector<TestCase> kCases = {
    {0,         "Empty input",            DataType::Zeros},
    {1,         "Single element",         DataType::Random},
    {16,        "Small input",            DataType::Random},
    {1024,      "Exactly one block",      DataType::Random},
    {1025,      "One block + 1",          DataType::Random},
    {2048,      "Exactly two blocks",     DataType::Random},
    {2049,      "Two blocks + 1",         DataType::Random},
    {4096,      "Exactly four blocks",    DataType::Random},
    {4097,      "Four blocks + 1",        DataType::Random},
    {100000,    "Large input",            DataType::Random},
    {1000000,   "One million elements",   DataType::Random},
    {100000,    "All ones",               DataType::Ones},
    {100000,    "All zeros",              DataType::Zeros},
    // --- additions beyond the Triton list ---
    {1023,      "One block - 1",          DataType::IntRandom},
    {5000,      "Ragged, 5 blocks",       DataType::IntRandom},
    {1048576,   "1024 blocks",            DataType::IntRandom},   // kernel 2: 1024 lanes, 1 per thread
    {1048577,   "1025 blocks",            DataType::IntRandom},   // kernel 2: 2048 lanes over 1024 threads
    {10000000,  "Ten million",            DataType::IntRandom},
    {100000000, "100M (LeetGPU max N)",   DataType::IntRandom},
};

// Debug case 1 is the Triton debug case verbatim: n=8, [4..11], BLOCK=4.
static const std::vector<TestCase> kDebugCases = {
    {8,  "Small input",        DataType::Fixed, {4, 5, 6, 7, 8, 9, 10, 11}},
    {10, "Ragged tail (10)",   DataType::Fixed, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}},   // 3 blocks, padded 4: padding lane + partial block
    {1,  "Single element",     DataType::Fixed, {42}},                                // 1 block: kernels 2 & 3 skipped
};
// Same idea, run with kernel 2 on only 2 threads: 4 lanes -> each thread walks 2 lanes.
static const std::vector<TestCase> kDebugWalkCases = {
    {10, "Ragged, 2 threads",  DataType::Fixed, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}},
    {16, "4 blocks, 2 threads", DataType::Fixed, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}},
};

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode != "debug" && mode != "test" && mode != "perf" && mode != "all") {
        fprintf(stderr, "usage: %s [debug|test|perf|all]\n", argv[0]);
        return 2;
    }

    try {
        printf("%s\nCUDA Prefix Sum Test (Kogge-Stone v1)\n%s\n", std::string(65, '=').c_str(), std::string(65, '=').c_str());
        int rt = 0, drv = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&rt)); CUDA_CHECK(cudaDriverGetVersion(&drv));
        const DeviceInfo dev = query_device();
        keep_async_allocations_cached();
        printf("CUDA runtime: %d.%d, driver: %d.%d\n", rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
        printf("GPU: %s (sm_%d%d, %d SMs)\nMode: %s\n", dev.name.c_str(), dev.cc_major, dev.cc_minor, dev.sms, mode.c_str());

        if (mode == "debug" || mode == "all") {
            // Device printf FIFO defaults to 1 MB; debug logs would overflow it.
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 64 << 20));
            // Debug runs are correctness-only: re-running a debug build for timing would just re-print.
            run_suite<kDebugBlockSize, kFlagDebug>("DEBUG scenario (BLOCK_SIZE=4, every intermediate tensor printed)",
                kDebugCases, {0, 0, {kDebugMaxBlocksPadded, kMaxThreads}}, false, dev);
            run_suite<kDebugBlockSize, kFlagDebug>("DEBUG scenario, kernel 2 limited to 2 threads (threads walk several lanes)",
                kDebugWalkCases, {0, 0, {kDebugMaxBlocksPadded, 2}}, false, dev);
        }
        if (mode == "test" || mode == "all") {
            run_suite<kBlockSize, 0>("CORRECTNESS tests", kCases,
                {kWarmupRuns, kTimedRuns, {kMaxBlocksPadded, kMaxThreads}}, false, dev);
            run_sweep<8>(300);
        }
        if (mode == "perf" || mode == "all")
            run_suite<kBlockSize, 0>("PERFORMANCE tests (correctness check, then benchmark)", kCases,
                {kWarmupRuns, kTimedRuns, {kMaxBlocksPadded, kMaxThreads}}, true, dev);
    } catch (const std::exception& e) {
        fprintf(stderr, "\nERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}


*/
//------------------------------------------------------------------------------


//------------------------------------------------------------------------------
//question 8:
/*

// ============================================================================
// prefixSum_common.cuh -- algorithm-agnostic CUDA building blocks for the
// hierarchical (3-kernel) inclusive prefix sum.
//
// Shared by every scan variant (Kogge-Stone today; Brent-Kung can migrate here
// later). A variant only has to supply the *in-block scan rounds* -- everything
// else (loading, block sums, offsets, debug printing, op counters, launching)
// lives here, so it is written exactly once (DRY).
//
// SINGLE-TRANSLATION-UNIT header: it defines a __device__ variable (g_ops), so
// include it from exactly one .cu file (no -rdc needed that way).
//
// The three-kernel recipe (same as the Triton files):
//
//   input  [1 2 3 4 | 5 6 7 8 | 9 10]       BLOCK = 4  -> 3 blocks
//
//   kernel 1  partial_sum_kernel        many blocks in parallel
//             each block scans itself          out  = [1 3 6 10 | 5 11 18 26 | 9 19]
//             and records its total            sums = [   10    |     26     |  19  ]
//   kernel 2  scan_block_sums_*         ONE block
//             scan `sums`, then make it        sums -> inclusive [10 36 55]
//             EXCLUSIVE (subtract originals)   sums -> exclusive [ 0 10 36]
//   kernel 3  add_block_offsets_kernel  many blocks in parallel
//             out[i] += sums[block(i)]         out  = [1 3 6 10 15 21 28 36 45 55]
//
// Why three kernels? __syncthreads() only synchronizes ONE block, and blocks
// cannot wait for each other mid-kernel. The boundary between two launches in
// the same stream is the only cheap grid-wide barrier we have.
//
// Triton -> CUDA mapping used throughout:
//   program (pid)            -> thread block
//   lane of a tl.arange      -> thread (or a strided "virtual lane" when a
//                               single block has more lanes than threads)
//   tl.load/tl.store + mask  -> `if (mask) ptr[..]`; masked-load other=0 -> 0
//   tl.debug_barrier()       -> __syncthreads()
//   tl.sum                   -> cub::BlockReduce
//   print(tensor)            -> thread 0 prints the whole lane vector
//   tl.constexpr             -> template parameter
// ============================================================================
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>

#include <cuda_runtime.h>
#include <cub/cub.cuh>

// ============================================================
// Configuration
// ============================================================

// Debug scenario == the constants at the top of the Triton debug files.
constexpr int kDebugBlockSize        = 4;
constexpr int kDebugMaxBlocksPadded  = 1 << 2;

// Test / perf scenario ("run each test case > 30 times, first 5-10 are warmup").
constexpr int kBlockSize             = 1024;
constexpr int kMaxBlocksPadded       = 1 << 20;   // ONE CTA scans the block sums
constexpr int kWarmupRuns            = 10;
constexpr int kTimedRuns             = 30;

// Block-sums scans up to this many (padded) lanes use the "one thread per
// lane, rounds unrolled" kernel; bigger ones use the "threads walk several
// lanes" loop kernel (same split as the Triton unrolled/loop pair).
constexpr int kUnrollThreshold       = 1024;
constexpr int kMaxThreads            = 1024;      // CUDA hard limit per block

// Template "feature flags" -- the analogue of `DEBUG: tl.constexpr`.
constexpr int kFlagDebug = 1;   // print every intermediate tensor
constexpr int kFlagCount = 2;   // software op counters (adds / loads / stores)
__host__ __device__ constexpr bool has_flag(int flags, int f) { return (flags & f) != 0; }

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            char msg_[512];                                                    \
            snprintf(msg_, sizeof msg_, "CUDA error %s at %s:%d",              \
                     cudaGetErrorString(err_), __FILE__, __LINE__);            \
            throw std::runtime_error(msg_);                                    \
        }                                                                      \
    } while (0)

// floor(log2(size)) == size.bit_length() - 1. In Triton this had to be
// computed on the host and passed as a constexpr; in C++ it's just constexpr.
__host__ __device__ constexpr int ilog2(int size) {
    int r = 0;
    for (int s = size; s > 1; s >>= 1) ++r;
    return r;
}
__host__ __device__ constexpr bool is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
inline int next_pow2(int x) { int p = 1; while (p < x) p <<= 1; return p; }

// ============================================================
// Debug helpers (device)
// ============================================================
//
// Each Triton program prints whole tensors. Here thread 0 prints a whole lane
// vector with a loop of printf calls; that only reads cleanly when a single
// block is in flight, which is why debug launches run block by block (see
// launch_per_block).

__device__ inline void dbg_elem(float v) { printf("%g", v); }
__device__ inline void dbg_elem(int v)   { printf("%d", v); }
__device__ inline void dbg_elem(bool v)  { printf(v ? "True" : "False"); }

// Print `label = [f(0), f(1), ... f(size-1)]` on one line.
template <class F>
__device__ void dbg_vec(const char* label, int size, F f) {
    printf("%s = [", label);
    for (int i = 0; i < size; ++i) {
        if (i) printf(", ");
        dbg_elem(f(i));
    }
    printf("]\n");
}

// Run `f` on thread 0, then barrier. The trailing barrier keeps thread 0's
// reads of global memory from racing with writes the other threads do next.
// Every thread of the block MUST call this (it contains a barrier), and
// earlier writes must already be visible (barrier before calling).
template <class F>
__device__ void dbg_once(F f) {
    if (threadIdx.x == 0) f();
    __syncthreads();
}

// ============================================================
// Software "perf counters" (device side)
// ============================================================
//
// Only compiled in with kFlagCount, and used for ONE untimed instrumented
// pass. They count elements touched by the load/store/add *instructions* (what
// the load-store unit sees), not DRAM traffic -- the host compares the two.

__device__ unsigned long long g_ops[3];   // [0]=adds [1]=loads [2]=stores

template <int FLAGS>
__device__ __forceinline__ void count_ops(unsigned adds, unsigned loads, unsigned stores) {
    if constexpr (has_flag(FLAGS, kFlagCount)) {
        if (adds)   atomicAdd(&g_ops[0], (unsigned long long)adds);
        if (loads)  atomicAdd(&g_ops[1], (unsigned long long)loads);
        if (stores) atomicAdd(&g_ops[2], (unsigned long long)stores);
    }
}

// ============================================================
// Scan window + lane helpers
// ============================================================
//
// A Window is the Triton tuple (ptr, offsets, local_idx, mask, N, SIZE):
//   lane i has local_idx = i and global offset = base + i;
//   its mask is (base + i < n).

struct Window {
    float* ptr;
    int base;   // global offset of local lane 0 (pid * BLOCK, or 0)
    int size;   // SIZE: lanes in this window (power of two)
    int n;      // N: true number of valid elements (global)
    int pid;    // program id, for debug prints only
};

__device__ __forceinline__ bool lane_valid(const Window& w, int i) {
    return w.base + i < w.n;
}
// How many leading lanes are valid (lane_valid is true exactly for i < this).
__device__ __forceinline__ int valid_lanes(const Window& w) {
    const int v = w.n - w.base;
    return v < 0 ? 0 : (v < w.size ? v : w.size);
}
// tl.load(ptr + idx, mask=m, other=0.0). Takes an INDEX (not a pointer) so an
// out-of-range address is never even formed for a masked-off lane.
__device__ __forceinline__ float load_or_zero(const float* ptr, int idx, bool m) {
    return m ? ptr[idx] : 0.0f;
}

// "memory after ..." snapshot: tl.load(ptr + offsets, mask=mask, other=0)
__device__ inline void dbg_memory(const Window& w, const char* label) {
    dbg_vec(label, w.size, [&](int i) {
        return load_or_zero(w.ptr, w.base + i, lane_valid(w, i));
    });
}

// Header printed at the start of every in-block scan (Triton's lane vectors).
__device__ inline void dbg_scan_header(const Window& w, const char* name) {
    dbg_once([&] {
        printf("\n   %s, pid = %d\n", name, w.pid);
        printf("            SIZE = %d\n", w.size);
        printf("            N = %d\n", w.n);
        dbg_vec("            local_idx", w.size, [&](int i) { return i; });
        dbg_vec("            offsets", w.size, [&](int i) { return w.base + i; });
        dbg_vec("            mask", w.size, [&](int i) { return lane_valid(w, i); });
    });
}

// ============================================================
// Kernel 1: local inclusive scan per block + block sum
// ============================================================
//
// `BlockScan` is the variant's policy: `BlockScan::run(const Window&)` scans
// the BLOCK lanes of this block in place (one thread per lane) and
// `BlockScan::kName` labels the debug output.
//
// `pid_base` lets the host launch blocks one at a time in debug mode
// (blockIdx.x is then always 0); it is 0 in normal launches.

template <int BLOCK, int FLAGS, class BlockScan>
__global__ void partial_sum_kernel(const float* input, float* output, float* sums,
                                   int n, int pid_base) {
    using BlockReduce = cub::BlockReduce<float, BLOCK>;
    __shared__ typename BlockReduce::TempStorage reduce_tmp;

    const int pid       = blockIdx.x + pid_base;
    const int local_idx = threadIdx.x;
    const int offset    = pid * BLOCK + local_idx;
    const bool mask     = offset < n;
    const Window w{output, pid * BLOCK, BLOCK, n, pid};

    // Load input; invalid elements are zero.
    const float data = mask ? input[offset] : 0.0f;

    // Seed the output buffer -- it doubles as scratch for the in-place scan.
    if (mask) output[offset] = data;
    count_ops<FLAGS>(0, mask, mask);
    __syncthreads();   // every lane's seed value is visible

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n partial_sum_kernel, before %s, pid = %d\n", BlockScan::kName, pid);
            dbg_vec("            input_ptr + offsets", BLOCK, [&](int i) {
                return load_or_zero(input, pid * BLOCK + i, lane_valid(w, i)); });
            dbg_memory(w, "            output_ptr + offsets");
        });
    }

    BlockScan::run(w);

    // Block total, computed straight from the original data (independent of the scan).
    const float block_sum = BlockReduce(reduce_tmp).Sum(data);
    if (threadIdx.x == 0) sums[pid] = block_sum;
    count_ops<FLAGS>(0, 0, threadIdx.x == 0);

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        __syncthreads();   // sums[pid] store visible to thread 0's print
        dbg_once([&] {
            printf("\n partial_sum_kernel, after %s, pid = %d\n", BlockScan::kName, pid);
            dbg_memory(w, "            output_ptr + offsets");
            printf("            block_sum = %g\n", block_sum);
            printf("            sums_ptr = %g\n", sums[pid]);
        });
    }
}

// ============================================================
// Kernel 2 body: scan the (small) array of per-block sums, in ONE block
// ============================================================
//
// Turns `sums` into EXCLUSIVE prefix offsets so kernel 3 needs one O(1) scalar
// load per block (instead of every block re-summing all earlier ones).
//
//   exclusive = inclusive - original
//
// Triton keeps `original` as a register tensor of up to 131072 lanes; CUDA
// threads can't, so we first copy `sums` into the `originals` scratch array.
// `scan(w)` is supplied by the variant (unrolled or loop flavour); the
// copy / subtract around it is identical for all of them, hence one function.

template <int FLAGS, class ScanFn>
__device__ void block_sums_to_exclusive(float* sums, float* originals, int num_blocks,
                                        int padded, const char* tag, ScanFn scan) {
    const Window w{sums, 0, padded, num_blocks, 0};
    const int lanes = valid_lanes(w);

    // Step A: back up the originals (the scan destroys `sums` in place).
    unsigned mine = 0;
    for (int i = threadIdx.x; i < lanes; i += blockDim.x) { originals[i] = sums[i]; ++mine; }
    count_ops<FLAGS>(0, mine, mine);
    __syncthreads();   // WAR guard: the scan's first round overwrites sums[]

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n %s, before scan\n", tag);
            dbg_vec("            original", padded, [&](int i) {
                return load_or_zero(originals, i, lane_valid(w, i)); });
        });
    }

    scan(w);   // Step B: in-place inclusive scan (ends with a barrier)

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n %s, after scan\n", tag);
            dbg_memory(w, "            inclusive");
        });
    }

    // Step C: inclusive -> exclusive. sums[k] = "total of every block before k".
    for (int i = threadIdx.x; i < lanes; i += blockDim.x) sums[i] = sums[i] - originals[i];
    count_ops<FLAGS>(mine, 2 * mine, mine);
    __syncthreads();

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] { dbg_memory(w, "            exclusive"); });
    }
}

// ============================================================
// Kernel 3: add each block's preceding-blocks offset
// ============================================================

template <int BLOCK, int FLAGS>
__global__ void add_block_offsets_kernel(float* output, const float* block_offsets,
                                         int n, int pid_base) {
    const int pid    = blockIdx.x + pid_base;
    const int offset = pid * BLOCK + threadIdx.x;
    const bool mask  = offset < n;

    // O(1): one scalar load instead of re-summing every preceding block.
    const float block_offset = block_offsets[pid];
    const float local_prefix = mask ? output[offset] : 0.0f;

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n add_block_offsets_kernel, before adding block offsets, pid = %d\n", pid);
            printf("            block_offset = %g\n", block_offset);
            dbg_vec("            local_prefix", BLOCK, [&](int i) {
                return load_or_zero(output, pid * BLOCK + i, pid * BLOCK + i < n); });
        });
    }

    if (mask) output[offset] = local_prefix + block_offset;
    count_ops<FLAGS>(mask, mask + (threadIdx.x == 0), mask);
    __syncthreads();

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n add_block_offsets_kernel, after adding block offsets, pid = %d\n", pid);
            dbg_vec("            output_ptr + offsets", BLOCK, [&](int i) {
                return load_or_zero(output, pid * BLOCK + i, pid * BLOCK + i < n); });
        });
    }
}

// ============================================================
// Host: launch helpers, timers, solve()
// ============================================================

// Normal mode: one launch over the whole grid. Debug mode: one block per
// launch (+ sync, which also flushes device printf) so output isn't interleaved.
template <int FLAGS, class Kernel, class... Args>
void launch_per_block(Kernel kernel, int grid, int threads, Args... args) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        for (int pid = 0; pid < grid; ++pid) {
            kernel<<<1, threads>>>(args..., pid);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    } else {
        kernel<<<grid, threads>>>(args..., 0);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Optional GPU timestamps between the three kernels (perf counters).
struct KernelTimers {
    cudaEvent_t ev[4];
    int stamps = 0;
    void create()  { for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e)); }
    void destroy() { for (auto& e : ev) cudaEventDestroy(e); }
    void stamp()   { CUDA_CHECK(cudaEventRecord(ev[stamps++])); }
    // Milliseconds of segment k (0 = kernel 1, 1 = kernel 2, 2 = kernel 3).
    float segment_ms(int k) const {
        if (k + 1 >= stamps) return 0.0f;
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev[k], ev[k + 1]));
        return ms;
    }
    float total_ms() const { return stamps > 1 ? segment_ms(0) + segment_ms(1) + segment_ms(2) : 0.0f; }
};

struct SolveLimits {
    int max_blocks_padded;   // single-CTA block-sums scan capacity (power of two)
    int unroll_threshold;    // padded <= this -> unrolled kernel, else loop kernel
};

// Hierarchical inclusive prefix sum.   Input: [1, 2, 3, 4, 5]  Output: [1, 3, 6, 10, 15]
//
// `Algo` must provide (see prefixSum_kogge_stone_v0_debug.cu):
//   Algo::kWorkspaceArrays                        per-block float arrays needed (>= 2)
//   Algo::BlockScan<BLOCK, FLAGS>                 kernel-1 policy (run + kName)
//   Algo::launch_block_sums_unrolled<FLAGS>(ws, num_blocks, padded)   kernel 2, padded small
//   Algo::launch_block_sums_loop<FLAGS>(ws, num_blocks, padded)       kernel 2, padded large
template <class Algo, int BLOCK, int FLAGS>
void hierarchical_solve(const float* d_in, float* d_out, int n, const SolveLimits& lim,
                        KernelTimers* timers = nullptr) {
    static_assert(is_pow2(BLOCK) && BLOCK <= kMaxThreads, "BLOCK must be a power of two <= 1024");
    using BlockScan = typename Algo::template BlockScan<BLOCK, FLAGS>;

    if (n < 0) throw std::runtime_error("n must be >= 0");
    if (n == 0) return;

    const int num_blocks = ceil_div(n, BLOCK);
    const int padded     = next_pow2(num_blocks);
    if (padded > lim.max_blocks_padded) {
        char msg[256];
        snprintf(msg, sizeof msg,
                 "Input too large for this single-CTA block-sums scan (num_blocks=%d). "
                 "Extend to a recursive multi-level scan for N beyond roughly %lld elements.",
                 num_blocks, (long long)lim.max_blocks_padded * BLOCK);
        throw std::runtime_error(msg);
    }

    // Workspace: array 0 = per-block sums (becomes the offsets array after
    // kernel 2); the other arrays are scratch for kernel 2. Stream-ordered
    // allocation is pool-backed, so it's cheap per call.
    float* workspace = nullptr;
    CUDA_CHECK(cudaMallocAsync(&workspace,
                               (size_t)Algo::kWorkspaceArrays * num_blocks * sizeof(float), 0));
    float* sums = workspace;

    if (timers) { timers->stamps = 0; timers->stamp(); }

    // Step 1: local inclusive scan within each block.
    launch_per_block<FLAGS>(partial_sum_kernel<BLOCK, FLAGS, BlockScan>,
                            num_blocks, BLOCK, d_in, d_out, sums, n);
    if (timers) timers->stamp();

    // Steps 2 & 3 only matter with more than one block: with a single block
    // the "preceding blocks" offset is zero, so kernel 1's output is final.
    if (num_blocks > 1) {
        if (padded <= std::min(lim.unroll_threshold, kUnrollThreshold))
            Algo::template launch_block_sums_unrolled<FLAGS>(workspace, num_blocks, padded);
        else
            Algo::template launch_block_sums_loop<FLAGS>(workspace, num_blocks, padded);
        if (timers) timers->stamp();

        launch_per_block<FLAGS>(add_block_offsets_kernel<BLOCK, FLAGS>,
                                num_blocks, BLOCK, d_out, (const float*)sums, n);
        if (timers) timers->stamp();
    }

    CUDA_CHECK(cudaFreeAsync(workspace, 0));
}

*/
//------------------------------------------------------------------------------


/*
// ============================================================================
// prefixSum_harness.cuh -- algorithm-agnostic host harness: test data,
// verification, benchmarking, perf counters and reports.
//
// Include AFTER prefixSum_common.cuh, from the same single .cu file. The
// harness is generic over an `Algo` policy (see hierarchical_solve in
// prefixSum_common.cuh for the required members) and additionally needs:
//
//   Algo::kName                          "Kogge-Stone", ...  (for banners)
//   Algo::scan_adds(valid, size)         exact number of useful additions one
//                                        in-block scan performs on a window of
//                                        `size` lanes of which `valid` are real
//                                        (lets us CHECK the measured counter)
//   Algo::debug_cases()                  tiny inputs for the printed-tensors run
//   Algo::debug_loop_cases()             same, but forced through the loop path
//   Algo::kernel2_resources()            KernelResources of the biggest kernel 2
//
// Modes (argv[1]):  debug | test | perf | all   (default: all)
//   debug : BLOCK=4, every intermediate tensor printed, blocks run one at a
//           time so the log reads top-to-bottom like the Triton interpreter's.
//   test  : correctness only -- every test case + a ragged-size sweep.
//   perf  : correctness + benchmark + perf counters + metrics, every case.
// ============================================================================
#pragma once

#include <chrono>
#include <cstring>
#include <random>

// ============================================================
// Test data + verification
// ============================================================

enum class DataType { Random, Ones, Zeros, IntRandom, Fixed };

struct TestCase {
    int n;
    const char* name;
    DataType type;
    std::vector<float> fixed = {};   // only for DataType::Fixed (overrides n, like Triton)
};

inline std::vector<float> make_input(const TestCase& tc) {
    std::vector<float> v;
    std::mt19937 rng(42);
    switch (tc.type) {
        case DataType::Ones:  v.assign(tc.n, 1.0f); break;
        case DataType::Zeros: v.assign(tc.n, 0.0f); break;
        case DataType::Random: {
            std::normal_distribution<float> dist(0.0f, 1.0f);
            v.resize(tc.n);
            for (auto& x : v) x = dist(rng);
            break;
        }
        case DataType::IntRandom: {
            // Small integers: every partial sum stays below 2^24, so float32
            // arithmetic is EXACT in any order -- lets us verify 100M elements
            // with zero tolerance games.
            std::uniform_int_distribution<int> dist(-3, 3);
            v.resize(tc.n);
            for (auto& x : v) x = (float)dist(rng);
            break;
        }
        case DataType::Fixed: v = tc.fixed; break;
    }
    return v;
}

struct Compare { double max_abs_err; bool pass; };

// allclose(atol=1e-3, rtol=1e-4) against a float64 running cumsum. NaN fails.
inline Compare compare_with_cumsum(const std::vector<float>& in, const std::vector<float>& out) {
    const double atol = 1e-3, rtol = 1e-4;
    Compare c{0.0, true};
    double acc = 0.0;
    for (size_t i = 0; i < in.size(); ++i) {
        acc += in[i];
        const double err = std::fabs((double)out[i] - acc);
        if (!(err <= atol + rtol * std::fabs(acc))) c.pass = false;
        if (!(err <= c.max_abs_err)) c.max_abs_err = err;   // NaN-propagating max
    }
    return c;
}

template <class T>
struct DeviceBuffer {
    T* p = nullptr;
    explicit DeviceBuffer(size_t count) { CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(p); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// ============================================================
// Benchmark statistics + device / kernel introspection
// ============================================================

struct Stats {
    std::string name;
    int n = 0, runs = 0;
    double mean = 0, median = 0, stdev = 0, min = 0, max = 0;
};

inline Stats summarize(const std::string& name, int n, std::vector<double> v) {
    Stats s; s.name = name; s.n = n; s.runs = (int)v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double sum = 0; for (double x : v) sum += x;
    s.mean = sum / v.size();
    s.median = (v.size() % 2) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    double sq = 0; for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.stdev = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;   // sample stdev, like statistics.stdev
    s.min = v.front(); s.max = v.back();
    return s;
}

inline double median_of(std::vector<double> v) { return summarize("", 0, std::move(v)).median; }

struct DeviceInfo {
    std::string name;
    int cc_major = 0, cc_minor = 0, sms = 0, max_threads_per_sm = 0;
    double peak_bw_gbs = 0;   // theoretical DRAM bandwidth, 0 if the driver won't say
};

inline DeviceInfo query_device() {
    DeviceInfo d; int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    d.name = prop.name; d.cc_major = prop.major; d.cc_minor = prop.minor;
    d.sms = prop.multiProcessorCount; d.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    int clk_khz = 0, bus_bits = 0;
    if (cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess)
        d.peak_bw_gbs = 2.0 * clk_khz * 1e3 * (bus_bits / 8.0) / 1e9;   // DDR: 2 transfers / clock
    cudaGetLastError();   // clear any "unsupported attribute" error
    return d;
}

// hierarchical_solve allocates its workspace with cudaMallocAsync. By default
// the pool hands memory back to the OS at every synchronize (release
// threshold = 0), so each call would pay for a real allocation (~ms) and drown
// the kernels in the wall-clock numbers. Let the pool keep what it has.
inline void keep_async_allocations_cached() {
    int dev = 0; cudaMemPool_t pool;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, dev));
    uint64_t threshold = UINT64_MAX;
    CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
}

// Static, compiler-decided resources of one kernel -- the closest thing to
// "hardware counters" available without a working Nsight Compute.
struct KernelResources {
    std::string name;
    int threads = 0;
    cudaFuncAttributes attr{};
    int blocks_per_sm = 0;   // theoretical occupancy (resource-limited)
};

template <class K>
KernelResources query_kernel(const char* name, K kernel, int threads) {
    KernelResources r; r.name = name; r.threads = threads;
    CUDA_CHECK(cudaFuncGetAttributes(&r.attr, kernel));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r.blocks_per_sm, kernel, threads, 0));
    return r;
}

// Everything we collected for one benchmarked case.
struct PerfRecord {
    std::string name;
    int n = 0, num_blocks = 0;
    double gpu_ms = 0;                   // first kernel start -> last kernel end (median)
    double k_ms[3] = {0, 0, 0};          // per-kernel medians
    double memcpy_ms = 0;                // cudaMemcpy D2D baseline: same 2N bytes minimum
    double cub_ms = 0;                   // cub::DeviceScan::InclusiveSum
    unsigned long long adds = 0, loads = 0, stores = 0;   // measured software counters
    unsigned long long model_adds = 0;                    // what the algorithm SHOULD do
};

// Median GPU time of f() using events a/b, with the same warmup/timed counts.
template <class F>
double time_gpu_median(int warmup, int timed, cudaEvent_t a, cudaEvent_t b, F f) {
    for (int r = 0; r < warmup; ++r) f();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < timed; ++r) {
        CUDA_CHECK(cudaEventRecord(a));
        f();
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    return median_of(ms);
}

// The exact number of additions the 3-kernel pipeline should perform, derived
// from Algo::scan_adds -- the measured counter must equal this.
template <class Algo>
unsigned long long model_adds(int n, int block) {
    const int num_blocks = ceil_div(n, block);
    unsigned long long total = 0;
    for (int b = 0; b < num_blocks; ++b)                        // kernel 1: one scan per block
        total += Algo::scan_adds(std::min(block, n - b * block), block);
    if (num_blocks > 1)                                         // kernel 2 scan + subtract, kernel 3
        total += Algo::scan_adds(num_blocks, next_pow2(num_blocks)) + num_blocks + (unsigned long long)n;
    return total;
}

// ============================================================
// Test runner
// ============================================================

struct SuiteConfig { int warmup; int timed; SolveLimits limits; };

template <class Algo, int BLOCK, int FLAGS>
void run_test(const TestCase& tc, const SuiteConfig& cfg, bool bench,
              std::vector<Stats>& latency_out, std::vector<PerfRecord>& perf_out) {
    std::vector<float> h_in = make_input(tc);
    const int n = (int)h_in.size();   // Fixed overrides tc.n, like Triton

    printf("\n%s\n", std::string(65, '-').c_str());
    printf("Test: %s\n", tc.name);
    printf("Input size: %d\n", n);

    DeviceBuffer<float> d_in(n), d_out(n);
    CUDA_CHECK(cudaMemcpy(d_in.p, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out.p, 0xFF, n * sizeof(float)));   // NaN fill: proves every output cell is written

    // ---- Correctness (one run against the float64 reference) ----
    hierarchical_solve<Algo, BLOCK, FLAGS>(d_in.p, d_out.p, n, cfg.limits);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(n);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    const Compare cmp = compare_with_cumsum(h_in, h_out);

    printf("Maximum absolute error: %.8f\n", cmp.max_abs_err);
    printf("Output shape: (%d,)\n", n);
    printf("Status: %s\n", cmp.pass ? "PASS" : "FAIL");
    if (!cmp.pass) throw std::runtime_error(std::string("Test failed: ") + tc.name);
    if (!bench) return;

    // ---- Performance benchmark: warmup runs, then timed runs ----
    KernelTimers timers; timers.create();
    cudaEvent_t ea, eb;
    CUDA_CHECK(cudaEventCreate(&ea)); CUDA_CHECK(cudaEventCreate(&eb));

    for (int r = 0; r < cfg.warmup; ++r) hierarchical_solve<Algo, BLOCK, FLAGS>(d_in.p, d_out.p, n, cfg.limits);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> wall_ms, gpu_ms, k1, k2, k3;
    for (int r = 0; r < cfg.timed; ++r) {
        CUDA_CHECK(cudaDeviceSynchronize());   // settle before starting the clock
        const auto t0 = std::chrono::steady_clock::now();
        hierarchical_solve<Algo, BLOCK, FLAGS>(d_in.p, d_out.p, n, cfg.limits, &timers);
        CUDA_CHECK(cudaDeviceSynchronize());   // wait for the GPU before stopping it
        wall_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        if (n > 0) {
            gpu_ms.push_back(timers.total_ms());
            k1.push_back(timers.segment_ms(0)); k2.push_back(timers.segment_ms(1)); k3.push_back(timers.segment_ms(2));
        }
    }

    Stats st = summarize(tc.name, n, wall_ms);
    printf("Latency over %d timed runs (+%d warmup): mean=%.4fms  median=%.4fms  "
           "std=%.4fms  min=%.4fms  max=%.4fms\n",
           cfg.timed, cfg.warmup, st.mean, st.median, st.stdev, st.min, st.max);
    latency_out.push_back(st);

    if (n > 0) {
        PerfRecord rec; rec.name = tc.name; rec.n = n; rec.num_blocks = ceil_div(n, BLOCK);
        rec.gpu_ms = median_of(gpu_ms);
        rec.k_ms[0] = median_of(k1); rec.k_ms[1] = median_of(k2); rec.k_ms[2] = median_of(k3);

        // Baseline 1: D2D memcpy -- reads N + writes N, the minimum any scan must move.
        rec.memcpy_ms = time_gpu_median(cfg.warmup, cfg.timed, ea, eb, [&] {
            CUDA_CHECK(cudaMemcpyAsync(d_out.p, d_in.p, n * sizeof(float), cudaMemcpyDeviceToDevice));
        });
        // Baseline 2: the library scan (single-pass decoupled look-back).
        size_t tmp_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes, d_in.p, d_out.p, n));
        DeviceBuffer<unsigned char> d_tmp(tmp_bytes);
        rec.cub_ms = time_gpu_median(cfg.warmup, cfg.timed, ea, eb, [&] {
            CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_tmp.p, tmp_bytes, d_in.p, d_out.p, n));
        });

        // Software counters: one extra, untimed, instrumented pass.
        unsigned long long zero[3] = {0, 0, 0}, got[3] = {0, 0, 0};
        CUDA_CHECK(cudaMemcpyToSymbol(g_ops, zero, sizeof zero));
        hierarchical_solve<Algo, BLOCK, FLAGS | kFlagCount>(d_in.p, d_out.p, n, cfg.limits);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpyFromSymbol(got, g_ops, sizeof got));
        rec.adds = got[0]; rec.loads = got[1]; rec.stores = got[2];
        rec.model_adds = model_adds<Algo>(n, BLOCK);
        perf_out.push_back(rec);
    }
    timers.destroy(); cudaEventDestroy(ea); cudaEventDestroy(eb);
}

// Quiet correctness sweep: every n in [0, max_n] through BOTH kernel-2 paths,
// with a tiny BLOCK so ragged tails, padding lanes and multi-round window
// boundaries are all hit thousands of times faster than the big cases can.
template <class Algo, int BLOCK>
void run_sweep(int max_n) {
    printf("\n%s\nRAGGED-SIZE SWEEP (BLOCK=%d, n = 0..%d, unrolled AND loop block-sums path)\n%s\n",
           std::string(65, '=').c_str(), BLOCK, max_n, std::string(65, '=').c_str());
    int checked = 0;
    for (int threshold : {kUnrollThreshold, 1}) {          // 1 => padded > 1 always takes the loop path
        for (int n = 0; n <= max_n; ++n) {
            const TestCase tc{n, "sweep", DataType::IntRandom};
            const std::vector<float> h_in = make_input(tc);
            DeviceBuffer<float> d_in(n), d_out(n);
            CUDA_CHECK(cudaMemcpy(d_in.p, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_out.p, 0xFF, n * sizeof(float)));
            hierarchical_solve<Algo, BLOCK, 0>(d_in.p, d_out.p, n, {kMaxBlocksPadded, threshold});
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_out(n);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, n * sizeof(float), cudaMemcpyDeviceToHost));
            const Compare c = compare_with_cumsum(h_in, h_out);
            if (!c.pass || c.max_abs_err != 0.0) {          // integers => must be bit-exact
                char msg[160];
                snprintf(msg, sizeof msg, "Sweep failed: n=%d, loop_path=%d, max_err=%g", n, threshold == 1, c.max_abs_err);
                throw std::runtime_error(msg);
            }
            ++checked;
        }
    }
    printf("%d runs, all bit-exact. Sweep PASSED!\n", checked);
}

// ============================================================
// Reporting
// ============================================================

inline void print_latency_table(const std::vector<Stats>& results) {
    printf("\n%s\nEnd-to-End Latency Summary (host wall clock, includes launch + alloc)\n%s\n",
           std::string(95, '=').c_str(), std::string(95, '=').c_str());
    char header[256];
    snprintf(header, sizeof header, "%-24s%12s%7s%12s%12s%10s%10s%10s",
             "Test", "N", "Runs", "Mean(ms)", "Median(ms)", "Std(ms)", "Min(ms)", "Max(ms)");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& r : results)
        printf("%-24s%12d%7d%12.4f%12.4f%10.4f%10.4f%10.4f\n",
               r.name.c_str(), r.n, r.runs, r.mean, r.median, r.stdev, r.min, r.max);
    printf("%s\n", std::string(95, '=').c_str());
}

inline void print_kernel_resources(const std::vector<KernelResources>& ks, const DeviceInfo& dev) {
    printf("\n%s\nKernel resources (compiler-decided, via cudaFuncGetAttributes + occupancy API)\n%s\n",
           std::string(100, '=').c_str(), std::string(100, '=').c_str());
    char header[256];
    snprintf(header, sizeof header, "%-34s%9s%10s%13s%11s%9s%9s%8s",
             "Kernel", "threads", "regs/thr", "static smem", "local mem", "maxThr", "blk/SM", "occ%");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& k : ks) {
        const double occ = dev.max_threads_per_sm ? 100.0 * k.blocks_per_sm * k.threads / dev.max_threads_per_sm : 0.0;
        printf("%-34s%9d%10d%12zuB%10zuB%9d%9d%7.0f%%\n", k.name.c_str(), k.threads, k.attr.numRegs,
               k.attr.sharedSizeBytes, k.attr.localSizeBytes, k.attr.maxThreadsPerBlock, k.blocks_per_sm, occ);
    }
    printf("local mem > 0 means register spills / stack; maxThr = register-limited max block size;\n"
           "occ%% = resident threads / %d max per SM.\n", dev.max_threads_per_sm);
}

template <class Algo>
void print_perf_report(const std::vector<PerfRecord>& recs, const DeviceInfo& dev, int block) {
    const double kb = 4.0;   // sizeof(float)
    printf("\n%s\nPerformance Metrics (GPU event time, median of timed runs) -- %s\n%s\n",
           std::string(118, '=').c_str(), Algo::kName, std::string(118, '=').c_str());
    if (dev.peak_bw_gbs > 0) printf("Theoretical peak DRAM bandwidth: %.0f GB/s\n", dev.peak_bw_gbs);
    printf("Effective BW = 2*N*4 bytes (read input + write output, the algorithmic minimum) / time.\n"
           "%%memcpy = how close we get to a D2D cudaMemcpy of the same bytes. vsCUB = CUB time / our time.\n\n");

    char header[256];
    snprintf(header, sizeof header, "%-22s%12s%10s%11s%11s%8s%9s%8s",
             "Test", "N", "GPU(ms)", "GElem/s", "EffBW GB/s", "%peak", "%memcpy", "vsCUB");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& r : recs) {
        const double s = r.gpu_ms / 1e3;
        const double bw = 2.0 * r.n * kb / s / 1e9;
        printf("%-22s%12d%10.4f%11.3f%11.1f%8s%9.1f%8.2f\n",
               r.name.c_str(), r.n, r.gpu_ms, r.n / s / 1e9, bw,
               dev.peak_bw_gbs > 0 ? (std::to_string((int)std::lround(100.0 * bw / dev.peak_bw_gbs)) + "%").c_str() : "n/a",
               100.0 * r.memcpy_ms / r.gpu_ms, r.cub_ms / r.gpu_ms);
    }

    printf("\n%s\nPer-kernel breakdown (CUDA events between launches)\n%s\n",
           std::string(118, '-').c_str(), std::string(118, '-').c_str());
    snprintf(header, sizeof header, "%-22s%9s%9s%9s%8s%8s%8s%15s",
             "Test", "k1(ms)", "k2(ms)", "k3(ms)", "k1%", "k2%", "k3%", "model BW GB/s");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& r : recs) {
        const double tot = r.k_ms[0] + r.k_ms[1] + r.k_ms[2];
        // Modeled DRAM traffic: kernel 1 reads N + writes N; kernel 3 reads N + writes N
        // (kernel 2 and the scan's in-place rounds hit L1/L2). One block => kernel 1 only.
        const double model_bytes = (r.num_blocks > 1 ? 4.0 : 2.0) * r.n * kb;
        printf("%-22s%9.4f%9.4f%9.4f%7.1f%%%7.1f%%%7.1f%%%15.1f\n",
               r.name.c_str(), r.k_ms[0], r.k_ms[1], r.k_ms[2],
               100.0 * r.k_ms[0] / tot, 100.0 * r.k_ms[1] / tot, 100.0 * r.k_ms[2] / tot,
               model_bytes / (r.gpu_ms / 1e3) / 1e9);
    }

    printf("\n%s\nSoftware perf counters (one instrumented, untimed pass; element counts seen by load/store/add instructions)\n%s\n",
           std::string(118, '-').c_str(), std::string(118, '-').c_str());
    snprintf(header, sizeof header, "%-22s%14s%14s%14s%8s%8s%8s%9s%14s",
             "Test", "adds", "loads", "stores", "adds/N", "ld/N", "st/N", "LSU amp", "adds vs model");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    bool all_match = true;
    for (const auto& r : recs) {
        const double lsu_bytes = (double)(r.loads + r.stores) * kb;   // what the load/store instructions moved
        const double min_bytes = 2.0 * r.n * kb;
        const bool match = r.adds == r.model_adds;
        all_match &= match;
        printf("%-22s%14llu%14llu%14llu%8.2f%8.2f%8.2f%8.2fx%14s\n",
               r.name.c_str(), r.adds, r.loads, r.stores,
               (double)r.adds / r.n, (double)r.loads / r.n, (double)r.stores / r.n,
               lsu_bytes / min_bytes, match ? "MATCH" : "MISMATCH");
    }

    // Work efficiency: the textbook comparison between the two classic scans.
    const double lg = std::log2((double)block);
    printf("\nWork per %d-element window: Brent-Kung 2*B-2-log2(B) = %.0f adds (%.2f/elem), "
           "Kogge-Stone B*log2(B)-(B-1) = %.0f adds (%.2f/elem).\n",
           block, 2.0 * block - 2 - lg, (2.0 * block - 2 - lg) / block,
           block * lg - (block - 1), (block * lg - (block - 1)) / block);
    printf("'adds vs model': the measured in-kernel add counter %s the exact count %s's rounds imply.\n",
           all_match ? "EQUALS" : "DOES NOT EQUAL", Algo::kName);
    printf("'LSU amp' = bytes moved by load/store instructions / minimum DRAM bytes: how much of the\n"
           "in-place global-memory scan is absorbed by L1/L2 instead of reaching DRAM.\n");
    printf("%s\n", std::string(118, '=').c_str());
}

// ============================================================
// Suites + main
// ============================================================

template <class Algo, int BLOCK, int FLAGS>
void run_suite(const char* title, const std::vector<TestCase>& cases, const SuiteConfig& cfg,
               bool bench, const DeviceInfo& dev) {
    printf("\n%s\n%s\n%s\n", std::string(65, '=').c_str(), title, std::string(65, '=').c_str());
    printf("BLOCK_SIZE: %d\nWarmup runs: %d, Timed runs: %d\nunroll_threshold: %d\n",
           BLOCK, cfg.warmup, cfg.timed, cfg.limits.unroll_threshold);

    std::vector<Stats> latency;
    std::vector<PerfRecord> perf;
    for (const auto& tc : cases) run_test<Algo, BLOCK, FLAGS>(tc, cfg, bench, latency, perf);

    printf("\n%s\nALL TESTS PASSED!\n%s\n", std::string(65, '=').c_str(), std::string(65, '=').c_str());
    if (bench) print_latency_table(latency);
    if (bench && !perf.empty()) {
        print_perf_report<Algo>(perf, dev, BLOCK);
        using BS = typename Algo::template BlockScan<BLOCK, 0>;
        std::vector<KernelResources> ks = {
            query_kernel("partial_sum_kernel (k1)", partial_sum_kernel<BLOCK, 0, BS>, BLOCK),
            Algo::kernel2_resources(),
            query_kernel("add_block_offsets_kernel (k3)", add_block_offsets_kernel<BLOCK, 0>, BLOCK)};
        print_kernel_resources(ks, dev);
    }
}

// Triton non-debug test list, plus (marked) additions that hit paths it never reaches.
inline const std::vector<TestCase>& standard_cases() {
    static const std::vector<TestCase> cases = {
        {0,         "Empty input",            DataType::Zeros},
        {1,         "Single element",         DataType::Random},
        {16,        "Small input",            DataType::Random},
        {1024,      "Exactly one block",      DataType::Random},
        {1025,      "One block + 1",          DataType::Random},
        {2048,      "Exactly two blocks",     DataType::Random},
        {2049,      "Two blocks + 1",         DataType::Random},
        {4096,      "Exactly four blocks",    DataType::Random},
        {4097,      "Four blocks + 1",        DataType::Random},
        {100000,    "Large input",            DataType::Random},
        {1000000,   "One million elements",   DataType::Random},
        {100000,    "All ones",               DataType::Ones},
        {100000,    "All zeros",              DataType::Zeros},
        // --- additions beyond the Triton list ---
        {1023,      "One block - 1",          DataType::IntRandom},
        {5000,      "Ragged, 5 blocks",       DataType::IntRandom},
        {1048576,   "Unroll edge (1024 blk)", DataType::IntRandom},   // padded == kUnrollThreshold
        {1048577,   "Loop path (1025 blk)",   DataType::IntRandom},   // padded 2048 -> loop scan
        {10000000,  "Ten million",            DataType::IntRandom},
        {100000000, "100M (LeetGPU max N)",   DataType::IntRandom},
    };
    return cases;
}

template <class Algo>
int run_main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode != "debug" && mode != "test" && mode != "perf" && mode != "all") {
        fprintf(stderr, "usage: %s [debug|test|perf|all]\n", argv[0]);
        return 2;
    }

    try {
        printf("%s\nCUDA Prefix Sum Test (%s)\n%s\n", std::string(65, '=').c_str(), Algo::kName, std::string(65, '=').c_str());
        int rt = 0, drv = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&rt)); CUDA_CHECK(cudaDriverGetVersion(&drv));
        const DeviceInfo dev = query_device();
        keep_async_allocations_cached();
        printf("CUDA runtime: %d.%d, driver: %d.%d\n", rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
        printf("GPU: %s (sm_%d%d, %d SMs)\nMode: %s\n", dev.name.c_str(), dev.cc_major, dev.cc_minor, dev.sms, mode.c_str());

        const SolveLimits normal_limits{kMaxBlocksPadded, kUnrollThreshold};
        if (mode == "debug" || mode == "all") {
            // Device printf FIFO defaults to 1 MB; debug logs would overflow it.
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 64 << 20));
            // Debug runs are correctness-only: re-running a debug build for timing would just re-print.
            run_suite<Algo, kDebugBlockSize, kFlagDebug>(
                "DEBUG scenario (BLOCK_SIZE=4, every intermediate tensor printed)", Algo::debug_cases(),
                {0, 0, {kDebugMaxBlocksPadded, kUnrollThreshold}}, false, dev);
            run_suite<Algo, kDebugBlockSize, kFlagDebug>(
                "DEBUG scenario, block-sums scan forced onto the LOOP path (unroll_threshold=1)", Algo::debug_loop_cases(),
                {0, 0, {kDebugMaxBlocksPadded, 1}}, false, dev);
        }
        if (mode == "test" || mode == "all") {
            run_suite<Algo, kBlockSize, 0>("CORRECTNESS tests", standard_cases(),
                                           {kWarmupRuns, kTimedRuns, normal_limits}, false, dev);
            run_sweep<Algo, 8>(300);
        }
        if (mode == "perf" || mode == "all")
            run_suite<Algo, kBlockSize, 0>("PERFORMANCE tests (correctness check, then benchmark)", standard_cases(),
                                           {kWarmupRuns, kTimedRuns, normal_limits}, true, dev);
    } catch (const std::exception& e) {
        fprintf(stderr, "\nERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}


*/

//--------------------------------------------------------------------------

/*
// ============================================================================
// Brent-Kung (work-efficient) inclusive prefix sum in CUDA -- debug + tests + perf.
//
// CUDA port of kernel/triton/leetgpu/prefixSum/prefixSum_brent_kung_v0_debug.py
// (same problem as https://leetgpu.com/challenges/prefix-sum: inclusive cumsum).
//
// Build (nvcc lives in the jeff_triton env; GB200 = sm_100):
//   export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
//   nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 \
//        -o prefixSum_brent_kung_v0_debug prefixSum_brent_kung_v0_debug.cu
//
// Run:
//   ./prefixSum_brent_kung_v0_debug [debug|test|perf|all]     (default: all)
//     debug : the Triton debug scenario -- BLOCK=4, input [10..18], every
//             intermediate tensor printed, blocks run one at a time so the
//             log reads top-to-bottom like the Triton interpreter's.
//     test  : correctness only, every test case (BLOCK=1024).
//     perf  : correctness + benchmark + perf counters + metrics, every case.
//     all   : debug, then test, then perf.
//
// Hardware counters (the things this program cannot see) via Nsight Compute:
//   ncu --set full ./prefixSum_brent_kung_v0_debug perf
// Memory-safety / race check (debug build prints are fine under it):
//   compute-sanitizer --tool racecheck ./prefixSum_brent_kung_v0_debug test
//
// Triton -> CUDA mapping (the algorithm is untouched):
//   program (pid)            -> thread block
//   lane of a tl.arange      -> thread (or, in the big single-CTA kernel, a
//                               strided "virtual lane" walked by each thread)
//   tl.load/tl.store+mask    -> `if (mask) ptr[..]` ; masked-load-other=0 -> 0
//   tl.debug_barrier()       -> __syncthreads()
//   tl.sum                   -> cub::BlockReduce
//   print(tensor)            -> thread 0 prints the whole lane vector
//   tl.constexpr             -> template parameter
//   tl.static_range / while  -> `#pragma unroll` for-loop / runtime while loop
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <random>
#include <stdexcept>

#include <cuda_runtime.h>
#include <cub/cub.cuh>

// ============================================================
// Configuration
// ============================================================

// Debug scenario == the constants at the top of the Triton debug file.
constexpr int kDebugBlockSize        = 4;
constexpr int kDebugMaxBlocksPadded  = 1 << 2;
constexpr int kDebugWarmupRuns       = 0;
constexpr int kDebugTimedRuns        = 0;

// Test / perf scenario == the constants in the non-debug Triton file
// ("run each test case > 30 times, first 5-10 are warmup").
constexpr int kBlockSize             = 1024;
constexpr int kMaxBlocksPadded       = 1 << 20;   // one CTA scans the block sums
constexpr int kWarmupRuns            = 10;
constexpr int kTimedRuns             = 30;

// Block-sums scans up to this many (padded) lanes use the fully-unrolled
// scan, bigger ones use the runtime while-loop scan (same split as Triton).
constexpr int kUnrollThreshold       = 1024;
constexpr int kMaxThreads            = 1024;      // CUDA hard limit per block

// Template "feature flags" -- the analogue of `DEBUG: tl.constexpr`.
constexpr int kFlagDebug = 1;   // print every intermediate tensor
constexpr int kFlagCount = 2;   // software op counters (adds / loads / stores)
__host__ __device__ constexpr bool has_flag(int flags, int f) { return (flags & f) != 0; }

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            char msg_[512];                                                    \
            snprintf(msg_, sizeof msg_, "CUDA error %s at %s:%d",              \
                     cudaGetErrorString(err_), __FILE__, __LINE__);            \
            throw std::runtime_error(msg_);                                    \
        }                                                                      \
    } while (0)

// Host AND device: number of up-sweep / down-sweep rounds for a
// (power-of-two) window. In Triton this had to be computed on the host as
// a constexpr argument; in C++ it is simply a constexpr function.
struct RoundCounts { int up; int down; };
__host__ __device__ constexpr RoundCounts scan_round_counts(int size) {
    int up = 0;
    for (int s = size; s > 1; s >>= 1) ++up;       // == size.bit_length() - 1
    return {up, up > 0 ? up - 1 : 0};
}

__host__ __device__ constexpr bool is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }

static int ceil_div(int a, int b) { return (a + b - 1) / b; }
static int next_pow2(int x) { int p = 1; while (p < x) p <<= 1; return p; }

// ============================================================
// Debug helpers (device)
// ============================================================
//
// Each Triton program prints whole tensors. Here thread 0 prints a whole
// lane vector with a loop of printf calls; that only reads cleanly when a
// single block is in flight, which is why debug launches run block by block
// (see launch_per_block).

__device__ void dbg_elem(float v) { printf("%g", v); }
__device__ void dbg_elem(int v)   { printf("%d", v); }
__device__ void dbg_elem(bool v)  { printf(v ? "True" : "False"); }

// Print `label = [f(0), f(1), ... f(size-1)]` on one line.
template <class F>
__device__ void dbg_vec(const char* label, int size, F f) {
    printf("%s = [", label);
    for (int i = 0; i < size; ++i) {
        if (i) printf(", ");
        dbg_elem(f(i));
    }
    printf("]\n");
}

// Run `f` on thread 0, then barrier. The trailing barrier keeps thread 0's
// reads of global memory from racing with writes the other threads do next.
// Callers must make sure earlier writes are already visible (barrier first).
template <class F>
__device__ void dbg_once(F f) {
    if (threadIdx.x == 0) f();
    __syncthreads();
}

// ============================================================
// Software "perf counters" (device side)
// ============================================================
//
// Only compiled in with kFlagCount; used for ONE untimed instrumented pass.
// They count elements touched by the load/store/add *instructions* (what the
// LSU sees), not DRAM traffic -- the host compares the two.

__device__ unsigned long long g_ops[3];   // [0]=adds [1]=loads [2]=stores

template <int FLAGS>
__device__ __forceinline__ void count_ops(unsigned adds, unsigned loads, unsigned stores) {
    if constexpr (has_flag(FLAGS, kFlagCount)) {
        if (adds)   atomicAdd(&g_ops[0], (unsigned long long)adds);
        if (loads)  atomicAdd(&g_ops[1], (unsigned long long)loads);
        if (stores) atomicAdd(&g_ops[2], (unsigned long long)stores);
    }
}

// ============================================================
// Scan window + lane predicates (shared by up-sweep, down-sweep, prints)
// ============================================================
//
// A Window is the Triton tuple (ptr, offsets, local_idx, mask, N, SIZE):
//   lane i has local_idx = i and global offset = base + i;
//   its mask is (base + i < n).

struct Window {
    float* ptr;
    int base;   // global offset of local lane 0 (pid * BLOCK, or 0)
    int size;   // SIZE: lanes in this window (power of two)
    int n;      // N: true number of valid elements (global)
    int pid;    // program id, for debug prints only
};

__device__ __forceinline__ bool lane_valid(const Window& w, int i) {
    return w.base + i < w.n;
}
// "checkpoint" lane for a round: (local_idx + 1) % (2 * stride) == 0
__device__ __forceinline__ bool is_checkpoint(int i, int stride) {
    return ((i + 1) % (2 * stride)) == 0;
}
__device__ __forceinline__ bool up_mask(const Window& w, int i, int stride) {
    return lane_valid(w, i) && is_checkpoint(i, stride);
}
// Down-sweep target is a DIFFERENT lane than the source, so it needs its own
// bounds check: inside the window and inside the real array.
__device__ __forceinline__ bool down_mask(const Window& w, int i, int stride) {
    return lane_valid(w, i) && is_checkpoint(i, stride)
        && (i + stride) < w.size && (w.base + i + stride) < w.n;
}
__device__ __forceinline__ float load_or_zero(const float* p, bool m) {
    return m ? *p : 0.0f;
}

// "memory after ... round" snapshot: tl.load(ptr + offsets, mask=mask, other=0)
__device__ void dbg_memory(const Window& w, const char* label) {
    dbg_vec(label, w.size, [&](int i) {
        return load_or_zero(w.ptr + w.base + i, lane_valid(w, i));
    });
}

// ============================================================
// Brent-Kung rounds (one function per round, shared by both drivers)
// ============================================================
//
// Why ONE __syncthreads per round (not two like Kogge-Stone): within a round
// the lanes that write (residue -1 mod 2*stride for the up-sweep; residue
// stride-1 for the down-sweep targets) are never read by any other writer,
// so there is no WAR hazard -- only the RAW hazard across rounds remains.
// That also makes it safe for one thread to walk several virtual lanes and
// do load-then-store per lane inside a round.

template <int FLAGS>
__device__ __forceinline__ void up_sweep_round(const Window& w, int round_i, int stride) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("            i = %d\n", round_i);
            printf("                stride = %d\n", stride);
            dbg_vec("                selector", w.size, [&](int i) { return is_checkpoint(i, stride); });
            dbg_vec("                round_mask", w.size, [&](int i) { return up_mask(w, i, stride); });
            dbg_vec("                offsets", w.size, [&](int i) { return w.base + i; });
            dbg_vec("                current", w.size, [&](int i) {
                return load_or_zero(w.ptr + w.base + i, up_mask(w, i, stride)); });
            dbg_vec("                addend", w.size, [&](int i) {
                return load_or_zero(w.ptr + w.base + i - stride, up_mask(w, i, stride)); });
        });
    }

    unsigned active = 0;
    for (int i = threadIdx.x; i < w.size; i += blockDim.x) {
        if (up_mask(w, i, stride)) {
            const int off = w.base + i;
            const float current = w.ptr[off];
            const float addend  = w.ptr[off - stride];
            w.ptr[off] = current + addend;
            ++active;
        }
    }
    count_ops<FLAGS>(active, 2 * active, active);

    __syncthreads();   // RAW barrier: this round's stores visible to the next round
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] { dbg_memory(w, "                memory after up-sweep round"); });
    }
}

template <int FLAGS>
__device__ __forceinline__ void down_sweep_round(const Window& w, int round_i, int stride) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("            i = %d\n", round_i);
            printf("                 stride = %d\n", stride);
            dbg_vec("                 selector", w.size, [&](int i) { return is_checkpoint(i, stride); });
            dbg_vec("                 offsets", w.size, [&](int i) { return w.base + i; });
            dbg_vec("                 target_offsets", w.size, [&](int i) { return w.base + i + stride; });
            dbg_vec("                 round_mask  ", w.size, [&](int i) { return down_mask(w, i, stride); });
            dbg_vec("                 source_val", w.size, [&](int i) {
                return load_or_zero(w.ptr + w.base + i, down_mask(w, i, stride)); });
            dbg_vec("                 target_val", w.size, [&](int i) {
                return load_or_zero(w.ptr + w.base + i + stride, down_mask(w, i, stride)); });
        });
    }

    unsigned active = 0;
    for (int i = threadIdx.x; i < w.size; i += blockDim.x) {
        if (down_mask(w, i, stride)) {
            const int off = w.base + i;
            const float source_val = w.ptr[off];
            const float target_val = w.ptr[off + stride];
            w.ptr[off + stride] = target_val + source_val;
            ++active;
        }
    }
    count_ops<FLAGS>(active, 2 * active, active);

    __syncthreads();
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] { dbg_memory(w, "                 memory after down-sweep round"); });
    }
}

// Triton's lane-vector header prints, shared by both drivers.
template <int FLAGS>
__device__ void dbg_scan_header(const Window& w, const char* name) {
    dbg_once([&] {
        printf("\n   %s, pid = %d\n", name, w.pid);
        printf("            SIZE = %d\n", w.size);
        printf("            N = %d\n", w.n);
        dbg_vec("            local_idx", w.size, [&](int i) { return i; });
        dbg_vec("            offsets", w.size, [&](int i) { return w.base + i; });
        dbg_vec("            mask", w.size, [&](int i) { return lane_valid(w, i); });
    });
}

// Driver 1: fully unrolled rounds (compile-time round counts) -- tl.static_range.
// Use for SIZE <= kUnrollThreshold.
template <int NUM_UP, int NUM_DOWN, int FLAGS>
__device__ void bk_scan_unrolled(const Window& w) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_scan_header<FLAGS>(w, "_brent_kung_inclusive_scan_unrolled");
        dbg_once([&] {
            printf("            NUM_UP_ROUNDS = %d\n", NUM_UP);
            printf("            NUM_DOWN_ROUNDS = %d\n", NUM_DOWN);
            printf("\n        starting UP-sweep\n");
        });
    }
    #pragma unroll
    for (int i = 0; i < NUM_UP; ++i) up_sweep_round<FLAGS>(w, i, 1 << i);

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] { printf("\n        starting DOWN-sweep\n"); });
    }
    #pragma unroll
    for (int i = 0; i < NUM_DOWN; ++i) down_sweep_round<FLAGS>(w, i, (w.size / 4) >> i);
}

// Driver 2: runtime while loops. Use for SIZE > kUnrollThreshold.
template <int FLAGS>
__device__ void bk_scan_loop(const Window& w) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_scan_header<FLAGS>(w, "_brent_kung_inclusive_scan_loop");
        dbg_once([&] { printf("            starting UP-sweep\n"); });
    }
    int round_i = 0;
    for (int stride = 1; stride < w.size; stride *= 2, ++round_i)
        up_sweep_round<FLAGS>(w, round_i, stride);

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] { printf("\n   starting DOWN-sweep\n"); });
    }
    round_i = 0;
    for (int stride = w.size / 4; stride > 0; stride /= 2, ++round_i)
        down_sweep_round<FLAGS>(w, round_i, stride);
}

// ============================================================
// Kernel 1: local inclusive scan per block + block sum
// ============================================================
//
// `pid_base` lets the host launch blocks one at a time in debug mode
// (blockIdx.x is then always 0); it is 0 in normal launches.

template <int BLOCK, int NUM_UP, int NUM_DOWN, int FLAGS>
__global__ void partial_sum_kernel(const float* input, float* output, float* sums,
                                   int n, int pid_base) {
    using BlockReduce = cub::BlockReduce<float, BLOCK>;
    __shared__ typename BlockReduce::TempStorage reduce_tmp;

    const int pid       = blockIdx.x + pid_base;
    const int local_idx = threadIdx.x;
    const int offset    = pid * BLOCK + local_idx;
    const bool mask     = offset < n;
    const Window w{output, pid * BLOCK, BLOCK, n, pid};

    // Load input; invalid elements are zero.
    const float data = mask ? input[offset] : 0.0f;

    // Seed the output buffer -- it doubles as scratch for the in-place scan.
    if (mask) output[offset] = data;
    count_ops<FLAGS>(0, mask, mask);
    __syncthreads();   // every lane's seed value is visible

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n partial_sum_kernel, before _brent_kung_inclusive_scan_unrolled, pid = %d\n", pid);
            dbg_vec("            input_ptr + offsets", BLOCK, [&](int i) {
                return load_or_zero(input + pid * BLOCK + i, lane_valid(w, i)); });
            dbg_memory(w, "            output_ptr + offsets");
        });
    }

    bk_scan_unrolled<NUM_UP, NUM_DOWN, FLAGS>(w);

    // Block total, computed straight from the original data (independent of the scan).
    const float block_sum = BlockReduce(reduce_tmp).Sum(data);
    if (threadIdx.x == 0) sums[pid] = block_sum;
    count_ops<FLAGS>(0, 0, threadIdx.x == 0);

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        __syncthreads();   // sums[pid] store visible to thread 0's print (same thread, but be explicit)
        dbg_once([&] {
            printf("\n partial_sum_kernel, after _brent_kung_inclusive_scan_unrolled, pid = %d\n", pid);
            dbg_memory(w, "            output_ptr + offsets");
            printf("            block_sum = %g\n", block_sum);
            printf("            sums_ptr = %g\n", sums[pid]);
        });
    }
}

// ============================================================
// Kernel 2: scan the (small) array of per-block sums, in ONE block
// ============================================================
//
// Turns `sums` into exclusive prefix offsets so kernel 3 needs a single O(1)
// scalar load per block (instead of every block re-summing all earlier ones).
//
// exclusive = inclusive - original. Triton keeps `original` as a register
// tensor of up to 131072 lanes; CUDA threads can't, so the kernel first
// copies `sums` into the `originals` scratch (the second half of the
// workspace allocated in solve()).

template <int FLAGS, class ScanFn>
__device__ void block_sums_to_exclusive(float* sums, float* originals, int num_blocks,
                                        int padded, const char* tag, ScanFn scan) {
    const Window w{sums, 0, padded, num_blocks, 0};

    unsigned valid = 0;
    for (int i = threadIdx.x; i < padded; i += blockDim.x)
        if (lane_valid(w, i)) { originals[i] = sums[i]; ++valid; }
    count_ops<FLAGS>(0, valid, valid);
    __syncthreads();

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n %s, before scan\n", tag);
            dbg_vec("            original", padded, [&](int i) {
                return load_or_zero(originals + i, lane_valid(w, i)); });
        });
    }

    scan(w);

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n %s, after scan\n", tag);
            dbg_memory(w, "            inclusive");
        });
    }

    // Inclusive -> exclusive: sums[k] = "total of every block before k".
    for (int i = threadIdx.x; i < padded; i += blockDim.x)
        if (lane_valid(w, i)) sums[i] = sums[i] - originals[i];
    count_ops<FLAGS>(valid, 2 * valid, valid);
    __syncthreads();

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] { dbg_memory(w, "            exclusive"); });
    }
}

// Use when padded <= kUnrollThreshold: one lane per thread, rounds unrolled.
template <int PADDED, int NUM_UP, int NUM_DOWN, int FLAGS>
__global__ void scan_block_sums_kernel_unrolled(float* sums, float* originals, int num_blocks) {
    block_sums_to_exclusive<FLAGS>(sums, originals, num_blocks, PADDED,
        "scan_block_sums_kernel_unrolled",
        [](const Window& w) { bk_scan_unrolled<NUM_UP, NUM_DOWN, FLAGS>(w); });
}

// Use when padded > kUnrollThreshold: 1024 threads walk the lanes in strides.
template <int FLAGS>
__global__ void scan_block_sums_kernel_loop(float* sums, float* originals,
                                            int num_blocks, int padded) {
    block_sums_to_exclusive<FLAGS>(sums, originals, num_blocks, padded,
        "scan_block_sums_kernel_loop",
        [](const Window& w) { bk_scan_loop<FLAGS>(w); });
}

// ============================================================
// Kernel 3: add each block's preceding-blocks offset
// ============================================================

template <int BLOCK, int FLAGS>
__global__ void add_block_offsets_kernel(float* output, const float* block_offsets,
                                         int n, int pid_base) {
    const int pid    = blockIdx.x + pid_base;
    const int offset = pid * BLOCK + threadIdx.x;
    const bool mask  = offset < n;

    // O(1): one scalar load instead of re-summing every preceding block.
    const float block_offset = block_offsets[pid];
    const float local_prefix = mask ? output[offset] : 0.0f;

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n add_block_offsets_kernel, before add_block_offsets_kernel, pid = %d\n", pid);
            printf("            block_offset = %g\n", block_offset);
            dbg_vec("            local_prefix", BLOCK, [&](int i) {
                return load_or_zero(output + pid * BLOCK + i, pid * BLOCK + i < n); });
        });
    }

    if (mask) output[offset] = local_prefix + block_offset;
    count_ops<FLAGS>(mask, mask + (threadIdx.x == 0), mask);
    __syncthreads();

    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        dbg_once([&] {
            printf("\n add_block_offsets_kernel, after add_block_offsets_kernel, pid = %d\n", pid);
            dbg_vec("            output_ptr + offsets", BLOCK, [&](int i) {
                return load_or_zero(output + pid * BLOCK + i, pid * BLOCK + i < n); });
        });
    }
}

// ============================================================
// Host: launch helpers + solve()
// ============================================================

// Normal mode: one launch over the whole grid. Debug mode: one block per
// launch (+ sync, which also flushes device printf) so output isn't interleaved.
template <int FLAGS, class Kernel, class... Args>
void launch_per_block(Kernel kernel, int grid, int threads, Args... args) {
    if constexpr (has_flag(FLAGS, kFlagDebug)) {
        for (int pid = 0; pid < grid; ++pid) {
            kernel<<<1, threads>>>(args..., pid);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    } else {
        kernel<<<grid, threads>>>(args..., 0);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Pick the unrolled block-sums kernel instance whose PADDED matches at run
// time: walk PADDED = 1, 2, 4 ... kUnrollThreshold at compile time.
template <int PADDED, int FLAGS>
void launch_sums_unrolled(float* sums, float* originals, int num_blocks, int padded) {
    if (padded == PADDED) {
        constexpr RoundCounts r = scan_round_counts(PADDED);
        scan_block_sums_kernel_unrolled<PADDED, r.up, r.down, FLAGS>
            <<<1, PADDED>>>(sums, originals, num_blocks);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (has_flag(FLAGS, kFlagDebug)) CUDA_CHECK(cudaDeviceSynchronize());
    } else if constexpr (PADDED < kUnrollThreshold) {
        launch_sums_unrolled<PADDED * 2, FLAGS>(sums, originals, num_blocks, padded);
    }
}

// Optional GPU timestamps between the three kernels (perf counters).
struct KernelTimers {
    cudaEvent_t ev[4];
    int stamps = 0;
    void create()  { for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e)); }
    void destroy() { for (auto& e : ev) cudaEventDestroy(e); }
    void stamp()   { CUDA_CHECK(cudaEventRecord(ev[stamps++])); }
    // Milliseconds of segment k (0 = kernel 1, 1 = kernel 2, 2 = kernel 3).
    float segment_ms(int k) const {
        if (k + 1 >= stamps) return 0.0f;
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev[k], ev[k + 1]));
        return ms;
    }
    float total_ms() const { return stamps > 1 ? segment_ms(0) + segment_ms(1) + segment_ms(2) : 0.0f; }
};

// Hierarchical inclusive prefix sum (Brent-Kung work-efficient scan).
//   Input:  [1, 2, 3, 4, 5]    Output: [1, 3, 6, 10, 15]
template <int BLOCK, int FLAGS>
void solve(const float* d_in, float* d_out, int n, int max_blocks_padded,
           KernelTimers* timers = nullptr) {
    static_assert(is_pow2(BLOCK) && BLOCK <= kMaxThreads, "BLOCK must be a power of two <= 1024");
    constexpr RoundCounts block_rounds = scan_round_counts(BLOCK);

    if (n < 0) throw std::runtime_error("n must be >= 0");
    if (n == 0) return;

    const int num_blocks = ceil_div(n, BLOCK);
    const int padded     = next_pow2(num_blocks);
    if (padded > max_blocks_padded) {
        char msg[256];
        snprintf(msg, sizeof msg,
                 "Input too large for this single-CTA block-sums scan (num_blocks=%d). "
                 "Extend to a recursive multi-level scan for N beyond roughly %lld elements.",
                 num_blocks, (long long)max_blocks_padded * BLOCK);
        throw std::runtime_error(msg);
    }

    // Workspace: [0, num_blocks) per-block sums (becomes the offsets array
    // after kernel 2), [num_blocks, 2*num_blocks) scratch copy for kernel 2.
    // Stream-ordered allocation is pool-backed, so it's cheap per call.
    float* workspace = nullptr;
    CUDA_CHECK(cudaMallocAsync(&workspace, 2 * (size_t)num_blocks * sizeof(float), 0));
    float* sums      = workspace;
    float* originals = workspace + num_blocks;

    if (timers) { timers->stamps = 0; timers->stamp(); }

    // Step 1: local inclusive scan within each block.
    launch_per_block<FLAGS>(
        partial_sum_kernel<BLOCK, block_rounds.up, block_rounds.down, FLAGS>,
        num_blocks, BLOCK, d_in, d_out, sums, n);
    if (timers) timers->stamp();

    // Steps 2 & 3 only matter with more than one block: with a single block
    // the "preceding blocks" offset is zero, so kernel 1's output is final.
    if (num_blocks > 1) {
        if (padded <= kUnrollThreshold)
            launch_sums_unrolled<1, FLAGS>(sums, originals, num_blocks, padded);
        else {
            scan_block_sums_kernel_loop<FLAGS><<<1, kMaxThreads>>>(sums, originals, num_blocks, padded);
            CUDA_CHECK(cudaGetLastError());
            if constexpr (has_flag(FLAGS, kFlagDebug)) CUDA_CHECK(cudaDeviceSynchronize());
        }
        if (timers) timers->stamp();

        launch_per_block<FLAGS>(add_block_offsets_kernel<BLOCK, FLAGS>,
                                num_blocks, BLOCK, d_out, (const float*)sums, n);
        if (timers) timers->stamp();
    }

    CUDA_CHECK(cudaFreeAsync(workspace, 0));
}

// ============================================================
// Test data + verification
// ============================================================

enum class DataType { Random, Ones, Zeros, IntRandom, DebugFixed };

struct TestCase { int n; const char* name; DataType type; };

// Mirrors the Triton debug file, where "random" is overridden by this list
// (and n by its length).
static const float kDebugFixedInput[] = {10, 11, 12, 13, 14, 15, 16, 17, 18};

static std::vector<float> make_input(const TestCase& tc) {
    std::vector<float> v;
    std::mt19937 rng(42);
    switch (tc.type) {
        case DataType::Ones:  v.assign(tc.n, 1.0f); break;
        case DataType::Zeros: v.assign(tc.n, 0.0f); break;
        case DataType::Random: {
            std::normal_distribution<float> dist(0.0f, 1.0f);
            v.resize(tc.n);
            for (auto& x : v) x = dist(rng);
            break;
        }
        case DataType::IntRandom: {
            // Small integers: every partial sum stays below 2^24, so float32
            // arithmetic is EXACT in any order -- lets us verify 100M elements
            // with zero tolerance games.
            std::uniform_int_distribution<int> dist(-3, 3);
            v.resize(tc.n);
            for (auto& x : v) x = (float)dist(rng);
            break;
        }
        case DataType::DebugFixed:
            v.assign(std::begin(kDebugFixedInput), std::end(kDebugFixedInput));
            break;
    }
    return v;
}

struct Compare { double max_abs_err; bool pass; };

// allclose(atol=1e-3, rtol=1e-4) against a float64 running cumsum. NaN fails.
static Compare compare_with_cumsum(const std::vector<float>& in, const std::vector<float>& out) {
    const double atol = 1e-3, rtol = 1e-4;
    Compare c{0.0, true};
    double acc = 0.0;
    for (size_t i = 0; i < in.size(); ++i) {
        acc += in[i];
        const double err = std::fabs((double)out[i] - acc);
        if (!(err <= atol + rtol * std::fabs(acc))) c.pass = false;
        if (!(err <= c.max_abs_err)) c.max_abs_err = err;   // NaN-propagating max
    }
    return c;
}

template <class T>
struct DeviceBuffer {
    T* p = nullptr;
    explicit DeviceBuffer(size_t count) { CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(p); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// ============================================================
// Benchmark statistics + performance metrics
// ============================================================

struct Stats {
    std::string name;
    int n = 0, runs = 0;
    double mean = 0, median = 0, stdev = 0, min = 0, max = 0;
};

static Stats summarize(const std::string& name, int n, std::vector<double> v) {
    Stats s; s.name = name; s.n = n; s.runs = (int)v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double sum = 0; for (double x : v) sum += x;
    s.mean = sum / v.size();
    s.median = (v.size() % 2) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    double sq = 0; for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.stdev = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;   // sample stdev, like statistics.stdev
    s.min = v.front(); s.max = v.back();
    return s;
}

static double median_of(std::vector<double> v) { return summarize("", 0, std::move(v)).median; }

struct DeviceInfo {
    std::string name;
    int cc_major = 0, cc_minor = 0, sms = 0;
    double peak_bw_gbs = 0;   // theoretical DRAM bandwidth, 0 if the driver won't say
};

static DeviceInfo query_device() {
    DeviceInfo d; int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    d.name = prop.name; d.cc_major = prop.major; d.cc_minor = prop.minor; d.sms = prop.multiProcessorCount;
    int clk_khz = 0, bus_bits = 0;
    if (cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess)
        d.peak_bw_gbs = 2.0 * clk_khz * 1e3 * (bus_bits / 8.0) / 1e9;   // DDR: 2 transfers / clock
    cudaGetLastError();   // clear any "unsupported attribute" error
    return d;
}

// solve() allocates its workspace with cudaMallocAsync. By default the pool
// hands memory back to the OS at every synchronize (release threshold = 0),
// so each call would pay for a real allocation (~ms) and drown the kernels
// in the wall-clock numbers. Let the pool keep what it has.
static void keep_async_allocations_cached() {
    int dev = 0; cudaMemPool_t pool;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, dev));
    uint64_t threshold = UINT64_MAX;
    CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
}

// Everything we collected for one benchmarked case.
struct PerfRecord {
    std::string name;
    int n = 0;
    double gpu_ms = 0;                   // first kernel start -> last kernel end (median)
    double k_ms[3] = {0, 0, 0};          // per-kernel medians
    double memcpy_ms = 0;                // cudaMemcpy D2D baseline: same 2N bytes minimum
    double cub_ms = 0;                   // cub::DeviceScan::InclusiveSum
    unsigned long long adds = 0, loads = 0, stores = 0;   // software counters
    int blocks_per_sm = 0;               // theoretical occupancy of kernel 1
    int num_blocks = 0;
};

// Median GPU time of f() using events a/b, with the same warmup/timed counts.
template <class F>
static double time_gpu_median(int warmup, int timed, cudaEvent_t a, cudaEvent_t b, F f) {
    for (int r = 0; r < warmup; ++r) f();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < timed; ++r) {
        CUDA_CHECK(cudaEventRecord(a));
        f();
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    return median_of(ms);
}

// ============================================================
// Test runner
// ============================================================

struct SuiteConfig { int warmup; int timed; int max_blocks_padded; };

template <int BLOCK, int FLAGS>
void run_test(const TestCase& tc, const SuiteConfig& cfg, bool bench, const DeviceInfo& dev,
              std::vector<Stats>& latency_out, std::vector<PerfRecord>& perf_out) {
    constexpr bool kDebug = has_flag(FLAGS, kFlagDebug);

    std::vector<float> h_in = make_input(tc);
    const int n = (int)h_in.size();   // DebugFixed overrides tc.n, like Triton

    printf("\n%s\n", std::string(65, '-').c_str());
    printf("Test: %s\n", tc.name);
    printf("Input size: %d\n", n);

    DeviceBuffer<float> d_in(n), d_out(n);
    CUDA_CHECK(cudaMemcpy(d_in.p, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out.p, 0xFF, n * sizeof(float)));   // NaN fill: proves every output cell is written

    // ---- Correctness (one run against the float64 reference) ----
    solve<BLOCK, FLAGS>(d_in.p, d_out.p, n, cfg.max_blocks_padded);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(n);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    const Compare cmp = compare_with_cumsum(h_in, h_out);

    printf("Maximum absolute error: %.8f\n", cmp.max_abs_err);
    printf("Output shape: (%d,)\n", n);
    printf("Status: %s\n", cmp.pass ? "PASS" : "FAIL");
    if (!cmp.pass)
        throw std::runtime_error(std::string("Test failed: ") + tc.name);
    if (!bench) return;

    // ---- Performance benchmark: warmup runs, then timed runs ----
    KernelTimers timers; timers.create();
    cudaEvent_t ea, eb;
    CUDA_CHECK(cudaEventCreate(&ea)); CUDA_CHECK(cudaEventCreate(&eb));

    for (int r = 0; r < cfg.warmup; ++r) solve<BLOCK, FLAGS>(d_in.p, d_out.p, n, cfg.max_blocks_padded);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> wall_ms, gpu_ms, k1, k2, k3;
    for (int r = 0; r < cfg.timed; ++r) {
        CUDA_CHECK(cudaDeviceSynchronize());   // settle before starting the clock
        const auto t0 = std::chrono::steady_clock::now();
        solve<BLOCK, FLAGS>(d_in.p, d_out.p, n, cfg.max_blocks_padded, &timers);
        CUDA_CHECK(cudaDeviceSynchronize());   // wait for the GPU before stopping it
        wall_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        if (n > 0) {
            gpu_ms.push_back(timers.total_ms());
            k1.push_back(timers.segment_ms(0)); k2.push_back(timers.segment_ms(1)); k3.push_back(timers.segment_ms(2));
        }
    }

    Stats st = summarize(tc.name, n, wall_ms);
    printf("Latency over %d timed runs (+%d warmup): mean=%.4fms  median=%.4fms  "
           "std=%.4fms  min=%.4fms  max=%.4fms\n",
           cfg.timed, cfg.warmup, st.mean, st.median, st.stdev, st.min, st.max);
    latency_out.push_back(st);

    // Debug runs stop here (Triton's debug file only has the latency table).
    if constexpr (!kDebug) {
        if (n > 0) {
            PerfRecord rec; rec.name = tc.name; rec.n = n;
            rec.num_blocks = ceil_div(n, BLOCK);
            rec.gpu_ms = median_of(gpu_ms);
            rec.k_ms[0] = median_of(k1); rec.k_ms[1] = median_of(k2); rec.k_ms[2] = median_of(k3);

            // Baseline 1: D2D memcpy -- reads N + writes N, the minimum any scan must move.
            rec.memcpy_ms = time_gpu_median(cfg.warmup, cfg.timed, ea, eb, [&] {
                CUDA_CHECK(cudaMemcpyAsync(d_out.p, d_in.p, n * sizeof(float), cudaMemcpyDeviceToDevice));
            });
            // Baseline 2: the library scan (single-pass decoupled look-back).
            size_t tmp_bytes = 0;
            CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes, d_in.p, d_out.p, n));
            DeviceBuffer<unsigned char> d_tmp(tmp_bytes);
            rec.cub_ms = time_gpu_median(cfg.warmup, cfg.timed, ea, eb, [&] {
                CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_tmp.p, tmp_bytes, d_in.p, d_out.p, n));
            });

            // Software counters: one extra, untimed, instrumented pass.
            unsigned long long zero[3] = {0, 0, 0}, got[3] = {0, 0, 0};
            CUDA_CHECK(cudaMemcpyToSymbol(g_ops, zero, sizeof zero));
            solve<BLOCK, FLAGS | kFlagCount>(d_in.p, d_out.p, n, cfg.max_blocks_padded);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpyFromSymbol(got, g_ops, sizeof got));
            rec.adds = got[0]; rec.loads = got[1]; rec.stores = got[2];

            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &rec.blocks_per_sm,
                partial_sum_kernel<BLOCK, scan_round_counts(BLOCK).up, scan_round_counts(BLOCK).down, FLAGS>,
                BLOCK, 0));
            perf_out.push_back(rec);
        }
    }
    (void)dev;
    timers.destroy(); cudaEventDestroy(ea); cudaEventDestroy(eb);
}

// ============================================================
// Reporting
// ============================================================

static void print_latency_table(const std::vector<Stats>& results) {
    printf("\n%s\nEnd-to-End Latency Summary (host wall clock, includes launch + alloc)\n%s\n",
           std::string(95, '=').c_str(), std::string(95, '=').c_str());
    char header[256];
    snprintf(header, sizeof header, "%-24s%12s%7s%12s%12s%10s%10s%10s",
             "Test", "N", "Runs", "Mean(ms)", "Median(ms)", "Std(ms)", "Min(ms)", "Max(ms)");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& r : results)
        printf("%-24s%12d%7d%12.4f%12.4f%10.4f%10.4f%10.4f\n",
               r.name.c_str(), r.n, r.runs, r.mean, r.median, r.stdev, r.min, r.max);
    printf("%s\n", std::string(95, '=').c_str());
}

static void print_perf_report(const std::vector<PerfRecord>& recs, const DeviceInfo& dev, int block) {
    const double kb = 4.0;   // sizeof(float)
    printf("\n%s\nPerformance Metrics (GPU event time, median of timed runs)\n%s\n",
           std::string(118, '=').c_str(), std::string(118, '=').c_str());
    if (dev.peak_bw_gbs > 0) printf("Theoretical peak DRAM bandwidth: %.0f GB/s\n", dev.peak_bw_gbs);
    printf("Effective BW = 2*N*4 bytes (read input + write output, the algorithmic minimum) / time.\n"
           "%%memcpy = how close we get to a D2D cudaMemcpy of the same bytes. vsCUB = CUB time / our time.\n\n");

    char header[256];
    snprintf(header, sizeof header, "%-22s%12s%10s%11s%11s%8s%9s%8s%8s",
             "Test", "N", "GPU(ms)", "GElem/s", "EffBW GB/s", "%peak", "%memcpy", "vsCUB", "adds/N");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& r : recs) {
        const double s = r.gpu_ms / 1e3;
        const double bw = 2.0 * r.n * kb / s / 1e9;
        printf("%-22s%12d%10.4f%11.3f%11.1f%8s%9.1f%8.2f%8.2f\n",
               r.name.c_str(), r.n, r.gpu_ms, r.n / s / 1e9, bw,
               dev.peak_bw_gbs > 0 ? (std::to_string((int)std::lround(100.0 * bw / dev.peak_bw_gbs)) + "%").c_str() : "n/a",
               100.0 * r.memcpy_ms / r.gpu_ms, r.cub_ms / r.gpu_ms, (double)r.adds / r.n);
    }

    printf("\n%s\nPer-case detail: kernel breakdown, modeled traffic, software counters\n%s\n",
           std::string(118, '-').c_str(), std::string(118, '-').c_str());
    snprintf(header, sizeof header, "%-22s%9s%9s%9s%8s%8s%8s%13s%11s%9s",
             "Test", "k1(ms)", "k2(ms)", "k3(ms)", "k1%", "k2%", "k3%", "model BW GB/s", "LSU amp", "blk/SM");
    printf("%s\n%s\n", header, std::string(strlen(header), '-').c_str());
    for (const auto& r : recs) {
        const double tot = r.k_ms[0] + r.k_ms[1] + r.k_ms[2];
        // Modeled DRAM traffic: kernel 1 reads N + writes N; kernel 3 reads N + writes N
        // (kernel 2 and the scan's in-place rounds hit L1/L2). One block => kernel 1 only.
        const double model_bytes = (r.num_blocks > 1 ? 4.0 : 2.0) * r.n * kb;
        const double min_bytes   = 2.0 * r.n * kb;
        const double lsu_bytes   = (double)(r.loads + r.stores) * kb;   // what the load/store instructions moved
        printf("%-22s%9.4f%9.4f%9.4f%7.1f%%%7.1f%%%7.1f%%%13.1f%10.2fx%9d\n",
               r.name.c_str(), r.k_ms[0], r.k_ms[1], r.k_ms[2],
               100.0 * r.k_ms[0] / tot, 100.0 * r.k_ms[1] / tot, 100.0 * r.k_ms[2] / tot,
               model_bytes / (r.gpu_ms / 1e3) / 1e9, lsu_bytes / min_bytes, r.blocks_per_sm);
    }

    // Work efficiency: the whole point of Brent-Kung over Kogge-Stone.
    const double lg = std::log2((double)block);
    printf("\nWork efficiency (per %d-element window): Brent-Kung needs 2*B-2-log2(B) = %.0f adds "
           "(%.2f/elem) vs Kogge-Stone B*log2(B)-(B-1) = %.0f (%.2f/elem).\n",
           block, 2.0 * block - 2 - lg, (2.0 * block - 2 - lg) / block,
           block * lg - (block - 1), (block * lg - (block - 1)) / block);
    printf("'adds/N' above is MEASURED in-kernel (scan rounds + block-offset adds + exclusive conversion).\n"
           "'LSU amp' = bytes moved by load/store instructions / minimum DRAM bytes: how much of the\n"
           "in-place global-memory scan is absorbed by L1/L2 instead of reaching DRAM.\n");
    printf("%s\n", std::string(118, '=').c_str());
}

// ============================================================
// Suites
// ============================================================

template <int BLOCK, int FLAGS>
void run_suite(const char* title, const std::vector<TestCase>& cases, const SuiteConfig& cfg,
               bool bench, const DeviceInfo& dev) {
    printf("\n%s\n%s\n%s\n", std::string(65, '=').c_str(), title, std::string(65, '=').c_str());
    printf("BLOCK_SIZE: %d\nWarmup runs: %d, Timed runs: %d\n", BLOCK, cfg.warmup, cfg.timed);

    std::vector<Stats> latency;
    std::vector<PerfRecord> perf;
    for (const auto& tc : cases) run_test<BLOCK, FLAGS>(tc, cfg, bench, dev, latency, perf);

    printf("\n%s\nALL TESTS PASSED!\n%s\n", std::string(65, '=').c_str(), std::string(65, '=').c_str());
    if (bench) print_latency_table(latency);
    if (bench && !perf.empty()) print_perf_report(perf, dev, BLOCK);
}

// Triton non-debug test list, plus (marked) additions that hit paths it never reaches.
static const std::vector<TestCase> kCases = {
    {0,         "Empty input",            DataType::Zeros},
    {1,         "Single element",         DataType::Random},
    {16,        "Small input",            DataType::Random},
    {1024,      "Exactly one block",      DataType::Random},
    {1025,      "One block + 1",          DataType::Random},
    {2048,      "Exactly two blocks",     DataType::Random},
    {2049,      "Two blocks + 1",         DataType::Random},
    {4096,      "Exactly four blocks",    DataType::Random},
    {4097,      "Four blocks + 1",        DataType::Random},
    {100000,    "Large input",            DataType::Random},
    {1000000,   "One million elements",   DataType::Random},
    {100000,    "All ones",               DataType::Ones},
    {100000,    "All zeros",              DataType::Zeros},
    // --- additions beyond the Triton list ---
    {1048576,   "Unroll edge (1024 blk)", DataType::IntRandom},   // padded == kUnrollThreshold
    {1048577,   "Loop path (1025 blk)",   DataType::IntRandom},   // padded 2048 -> while-loop scan
    {10000000,  "Ten million",            DataType::IntRandom},
    {100000000, "100M (LeetGPU max N)",   DataType::IntRandom},
};

static const std::vector<TestCase> kDebugCases = {
    {8, "Small input", DataType::DebugFixed},
};

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode != "debug" && mode != "test" && mode != "perf" && mode != "all") {
        fprintf(stderr, "usage: %s [debug|test|perf|all]\n", argv[0]);
        return 2;
    }

    try {
        printf("%s\nCUDA Prefix Sum Test (Brent-Kung)\n%s\n", std::string(65, '=').c_str(), std::string(65, '=').c_str());
        int rt = 0, drv = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&rt)); CUDA_CHECK(cudaDriverGetVersion(&drv));
        const DeviceInfo dev = query_device();
        keep_async_allocations_cached();
        printf("CUDA runtime: %d.%d, driver: %d.%d\n", rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
        printf("GPU: %s (sm_%d%d, %d SMs)\nMode: %s\n", dev.name.c_str(), dev.cc_major, dev.cc_minor, dev.sms, mode.c_str());

        if (mode == "debug" || mode == "all") {
            // Device printf FIFO defaults to 1 MB; debug logs for big N would overflow it.
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 64 << 20));
            run_suite<kDebugBlockSize, kFlagDebug>(
                "DEBUG scenario (BLOCK_SIZE=4, every intermediate tensor printed)", kDebugCases,
                {kDebugWarmupRuns, kDebugTimedRuns, kDebugMaxBlocksPadded}, true, dev);
        }
        if (mode == "test" || mode == "all")
            run_suite<kBlockSize, 0>("CORRECTNESS tests", kCases,
                {kWarmupRuns, kTimedRuns, kMaxBlocksPadded}, false, dev);
        if (mode == "perf" || mode == "all")
            run_suite<kBlockSize, 0>("PERFORMANCE tests (correctness check, then benchmark)", kCases,
                {kWarmupRuns, kTimedRuns, kMaxBlocksPadded}, true, dev);
    } catch (const std::exception& e) {
        fprintf(stderr, "\nERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}

*/