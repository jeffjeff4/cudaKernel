//method0
/*
#include <cuda_runtime.h>

#define FULL_MASK 0xffffffff
#define BLOCK 32

__global__ void matrixVecMultiply(const float* A, const float* x, float* y, int M, int N, int nnz) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i=tid; i<N; i+=BLOCK) {
        sum += A[row*N +i] * x[i];
    }
    for (int i = BLOCK/2; i>0; i>>=1) {
        sum += __shfl_down_sync(FULL_MASK, sum, i);
    }
    if (tid == 0) {
        y[row] = sum;
    }
}

// A, x, y are device pointers
extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz) {
    matrixVecMultiply<<<M, BLOCK>>>(A, x, y, M, N, nnz);
} 
*/

//---------------------------------------------------------------------------------------------------
//method1
/*
#include <cuda_runtime.h>

template<int WARP_SIZE = 32>
__forceinline__ __device__ float warpReduceSum(float val) {
    for (int mask = WARP_SIZE >> 1; mask >= 1; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}
        
__global__ void matrixVecMultiply(const float* __restrict__ A, const float* __restrict__ x, float* __restrict__ y, int M, int N, int nnz) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = threadIdx.x + blockDim.x * ty;

    int bx = blockIdx.x;
    const int WARP_SIZE = 32;
    int lane = tid % WARP_SIZE;
    int m = blockDim.y * bx + ty;
    const int pack_size = 4;
    int pack_num = N / pack_size;
    int pack_off = pack_size * pack_num;

    float4* a_f4_ptr = (float4*)(A + m * N);
    float4* x_f4_ptr = (float4*)x;

    if (m < M) {
        float val = 0.0f;

        #pragma unroll
        for (int i = tx; i < pack_num; i += blockDim.x) {
            float4 a_float4 = *(a_f4_ptr + i);
            float4 x_float4 = *(x_f4_ptr + i);

            val += a_float4.x * x_float4.x + 
                   a_float4.y * x_float4.y + 
                   a_float4.z * x_float4.z + 
                   a_float4.w * x_float4.w;
        }

        #pragma unroll
        for (int i = pack_off + tx; i < N; i += blockDim.x) {
            val += A[m * N + i] * x[i];
        }
        val = warpReduceSum<WARP_SIZE>(val);
        if (lane == 0) {
            y[m] = val;
        }
    }
}

// A, x, y are device pointers
extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz) {
    dim3 grid((M+3) / 4);
    dim3 block(32, 4);
    matrixVecMultiply<<<grid, block>>>(A, x, y, M, N, nnz);
} 
//*/


//---------------------------------------------------------------------------------------------------
//method2
/*
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cstddef>
#include <cstdio>

__global__ void csrSpMVKernel(const int* __restrict__ row_ptr,
                              const int* __restrict__ col_idx,
                              const float* __restrict__ values,
                              const float* __restrict__ x,
                              float* __restrict__ y,
                              int rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }

    float sum = 0.0f;
    int start = row_ptr[row];
    int end = row_ptr[row + 1];

    for (int i = start; i < end; ++i) {
        sum += values[i] * x[col_idx[i]];
    }

    y[row] = sum;
}

namespace {

template <typename T>
void copyToHostBuffer(const T* src, std::vector<T>& dst, size_t count) {
    if (src == nullptr) {
        dst.assign(count, T{});
        return;
    }

    cudaPointerAttributes attr;
    cudaError_t status = cudaPointerGetAttributes(&attr, src);
    if (status == cudaSuccess && attr.type == cudaMemoryTypeDevice) {
        cudaMemcpy(dst.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost);
    } else {
        std::copy(src, src + count, dst.begin());
    }
}

template <typename T>
void copyBuffer(const T* src, T* dst, size_t count) {
    if (src == nullptr || dst == nullptr) {
        return;
    }

    cudaPointerAttributes src_attr;
    cudaPointerAttributes dst_attr;

    bool src_is_device = cudaPointerGetAttributes(&src_attr, src) == cudaSuccess &&
                         src_attr.type == cudaMemoryTypeDevice;
    bool dst_is_device = cudaPointerGetAttributes(&dst_attr, dst) == cudaSuccess &&
                         dst_attr.type == cudaMemoryTypeDevice;

    if (src_is_device && dst_is_device) {
        cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDeviceToDevice);
    } else if (src_is_device && !dst_is_device) {
        cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost);
    } else if (!src_is_device && dst_is_device) {
        cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice);
    } else {
        cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToHost);
    }
}

}  // namespace

extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz) {
    if (M <= 0 || N <= 0) {
        return;
    }

    // Convert the dense row-major matrix A into CSR format on the host.
    // This keeps the kernel itself CSR-based while still accepting the
    // challenge's dense input pointer.
    std::vector<float> denseA(static_cast<size_t>(M) * static_cast<size_t>(N));
    std::vector<float> denseX(static_cast<size_t>(N));
    copyToHostBuffer(A, denseA, denseA.size());
    copyToHostBuffer(x, denseX, denseX.size());

    std::vector<int> row_ptr(M + 1, 0);
    std::vector<int> col_idx(static_cast<size_t>(std::max(nnz, 0)));
    std::vector<float> values(static_cast<size_t>(std::max(nnz, 0)));

    int nz_count = 0;
    row_ptr[0] = 0;

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float v = denseA[static_cast<size_t>(i) * static_cast<size_t>(N) + j];
            if (v != 0.0f) {
                if (nz_count >= nnz) {
                    // The input nnz hint can be smaller than the actual count of
                    // non-zero values in the matrix. In that case we still
                    // process what we have and stop safely.
                    break;
                }
                col_idx[nz_count] = j;
                values[nz_count] = v;
                ++nz_count;
            }
        }
        row_ptr[i + 1] = nz_count;
    }

    if (nz_count == 0) {
        // If the matrix contains no non-zero entries, just clear the output.
        std::vector<float> zero_y(static_cast<size_t>(M), 0.0f);
        copyBuffer(zero_y.data(), const_cast<float*>(y), zero_y.size());
        return;
    }

    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    float* d_values = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;

    cudaMalloc(&d_row_ptr, (M + 1) * sizeof(int));
    cudaMalloc(&d_col_idx, nz_count * sizeof(int));
    cudaMalloc(&d_values, nz_count * sizeof(float));
    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_y, M * sizeof(float));

    cudaMemcpy(d_row_ptr, row_ptr.data(), (M + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_idx, col_idx.data(), nz_count * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, values.data(), nz_count * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, denseX.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (M + threads - 1) / threads;
    csrSpMVKernel<<<blocks, threads>>>(d_row_ptr, d_col_idx, d_values, d_x, d_y, M);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_row_ptr);
        cudaFree(d_col_idx);
        cudaFree(d_values);
        cudaFree(d_x);
        cudaFree(d_y);
        return;
    }

    cudaDeviceSynchronize();
    copyBuffer(d_y, const_cast<float*>(y), M);

    cudaFree(d_row_ptr);
    cudaFree(d_col_idx);
    cudaFree(d_values);
    cudaFree(d_x);
    cudaFree(d_y);
}
//*/


//---------------------------------------------------------------------------------------------------
//method3
//Out of memory
/*

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include <algorithm>

// ══════════════════════════════════════════════════════════════════
// ELL SpMV Kernel
// ell_col, ell_val: column-major [num_rows × max_nnz_per_row]
// One thread per row
// ══════════════════════════════════════════════════════════════════
__global__ void spmv_ell_kernel(
    const int*   ell_col,    // [num_rows * max_nnz]  col-major
    const float* ell_val,    // [num_rows * max_nnz]  col-major
    const float* x,          // dense input vector [num_cols]
    float*       y,          // output vector      [num_rows]
    int          num_rows,
    int          max_nnz)    // max nonzeros per row
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    float sum = 0.0f;

    for (int k = 0; k < max_nnz; k++) {
        // Column-major index: element (row, k) is at [k * num_rows + row]
        int   col = ell_col[k * num_rows + row];
        float val = ell_val[k * num_rows + row];

        // col == -1 means padding — skip
        if (col >= 0) {
            sum += val * x[col];
        }
    }

    y[row] = sum;
}

// ══════════════════════════════════════════════════════════════════
// Host helper: CSR → ELL conversion
// ══════════════════════════════════════════════════════════════════
void csr_to_ell(
    // CSR inputs
    const int*   csr_row_ptr,  // [num_rows + 1]
    const int*   csr_col_idx,  // [nnz]
    const float* csr_val,      // [nnz]
    int          num_rows,
    // ELL outputs (caller allocates)
    int*         ell_col,      // [num_rows * max_nnz], col-major
    float*       ell_val,      // [num_rows * max_nnz], col-major
    int&         max_nnz)      // output: max nonzeros per row
{
    // Step 1: find max nonzeros per row
    max_nnz = 0;
    for (int i = 0; i < num_rows; i++) {
        int row_len = csr_row_ptr[i + 1] - csr_row_ptr[i];
        max_nnz = std::max(max_nnz, row_len);
    }

    // Step 2: fill ELL arrays (col-major)
    // Initialize with padding
    for (int i = 0; i < num_rows * max_nnz; i++) {
        ell_col[i] = -1;
        ell_val[i] = 0.0f;
    }

    for (int row = 0; row < num_rows; row++) {
        int start = csr_row_ptr[row];
        int end   = csr_row_ptr[row + 1];
        int k = 0;
        for (int j = start; j < end; j++, k++) {
            // column-major index: (row, k) → k * num_rows + row
            ell_col[k * num_rows + row] = csr_col_idx[j];
            ell_val[k * num_rows + row] = csr_val[j];
        }
        // remaining slots already padded with -1 / 0
    }
}

// ══════════════════════════════════════════════════════════════════
// Main entry point — called by LeetGPU
// Input:  CSR sparse matrix + dense vector x (all already on GPU)
// Output: dense vector y (on GPU)
//
// LeetGPU signature (adjust to match their exact interface):
// ══════════════════════════════════════════════════════════════════
extern "C" void solve(
    const int*   d_csr_row_ptr,   // device, [num_rows + 1]
    const int*   d_csr_col_idx,   // device, [nnz]
    const float* d_csr_val,       // device, [nnz]
    const float* d_x,             // device, [num_cols]
    float*       d_y,             // device, [num_rows]
    int          num_rows,
    int          num_cols,
    int          nnz)
{
    // ── Step 1: Copy CSR from device to host for conversion ──
    int*   h_csr_row_ptr = new int[num_rows + 1];
    int*   h_csr_col_idx = new int[nnz];
    float* h_csr_val     = new float[nnz];

    cudaMemcpy(h_csr_row_ptr, d_csr_row_ptr,
               (num_rows + 1) * sizeof(int),   cudaMemcpyDeviceToHost);
    cudaMemcpy(h_csr_col_idx, d_csr_col_idx,
               nnz * sizeof(int),               cudaMemcpyDeviceToHost);
    cudaMemcpy(h_csr_val,     d_csr_val,
               nnz * sizeof(float),             cudaMemcpyDeviceToHost);

    // ── Step 2: CSR → ELL on host ──
    int max_nnz = 0;

    // First pass: find max_nnz
    for (int i = 0; i < num_rows; i++) {
        int len = h_csr_row_ptr[i + 1] - h_csr_row_ptr[i];
        max_nnz = std::max(max_nnz, len);
    }

    int   ell_size = num_rows * max_nnz;
    int*   h_ell_col = new int[ell_size];
    float* h_ell_val = new float[ell_size];

    csr_to_ell(h_csr_row_ptr, h_csr_col_idx, h_csr_val,
               num_rows, h_ell_col, h_ell_val, max_nnz);

    // ── Step 3: Upload ELL to device ──
    int*   d_ell_col;
    float* d_ell_val;
    cudaMalloc(&d_ell_col, ell_size * sizeof(int));
    cudaMalloc(&d_ell_val, ell_size * sizeof(float));

    cudaMemcpy(d_ell_col, h_ell_col,
               ell_size * sizeof(int),   cudaMemcpyHostToDevice);
    cudaMemcpy(d_ell_val, h_ell_val,
               ell_size * sizeof(float), cudaMemcpyHostToDevice);

    // ── Step 4: Launch ELL kernel ──
    const int BLOCK = 256;
    int grid = (num_rows + BLOCK - 1) / BLOCK;

    spmv_ell_kernel<<<grid, BLOCK>>>(
        d_ell_col, d_ell_val, d_x, d_y, num_rows, max_nnz);

    cudaDeviceSynchronize();

    // ── Step 5: Cleanup ──
    cudaFree(d_ell_col);
    cudaFree(d_ell_val);

    delete[] h_csr_row_ptr;
    delete[] h_csr_col_idx;
    delete[] h_csr_val;
    delete[] h_ell_col;
    delete[] h_ell_val;
}
//*/


//---------------------------------------------------------------------------------------------------
//method4
//Out of memory
///*

#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cstddef>
#include <cstdio>

__global__ void cooSpMVKernel(const int* __restrict__ row_idx,
                              const int* __restrict__ col_idx,
                              const float* __restrict__ values,
                              const float* __restrict__ x,
                              float* __restrict__ y,
                              int nnz) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nnz) {
        return;
    }

    int row = row_idx[tid];
    int col = col_idx[tid];
    atomicAdd(&y[row], values[tid] * x[col]);
}

namespace {

template <typename T>
void copyToHostBuffer(const T* src, std::vector<T>& dst, size_t count) {
    if (src == nullptr) {
        dst.assign(count, T{});
        return;
    }

    cudaPointerAttributes attr;
    cudaError_t status = cudaPointerGetAttributes(&attr, src);
    if (status == cudaSuccess && attr.type == cudaMemoryTypeDevice) {
        cudaMemcpy(dst.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost);
    } else {
        std::copy(src, src + count, dst.begin());
    }
}

template <typename T>
void copyBuffer(const T* src, T* dst, size_t count) {
    if (src == nullptr || dst == nullptr) {
        return;
    }

    cudaPointerAttributes src_attr;
    cudaPointerAttributes dst_attr;

    bool src_is_device = cudaPointerGetAttributes(&src_attr, src) == cudaSuccess &&
                         src_attr.type == cudaMemoryTypeDevice;
    bool dst_is_device = cudaPointerGetAttributes(&dst_attr, dst) == cudaSuccess &&
                         dst_attr.type == cudaMemoryTypeDevice;

    if (src_is_device && dst_is_device) {
        cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDeviceToDevice);
    } else if (src_is_device && !dst_is_device) {
        cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost);
    } else if (!src_is_device && dst_is_device) {
        cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice);
    } else {
        cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToHost);
    }
}

}  // namespace

extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz) {
    if (M <= 0 || N <= 0) {
        return;
    }

    std::vector<float> denseA(static_cast<size_t>(M) * static_cast<size_t>(N));
    std::vector<float> denseX(static_cast<size_t>(N));
    copyToHostBuffer(A, denseA, denseA.size());
    copyToHostBuffer(x, denseX, denseX.size());

    std::vector<int> row_idx;
    std::vector<int> col_idx;
    std::vector<float> values;

    row_idx.reserve(std::max(nnz, 0));
    col_idx.reserve(std::max(nnz, 0));
    values.reserve(std::max(nnz, 0));

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float v = denseA[static_cast<size_t>(i) * static_cast<size_t>(N) + j];
            if (v != 0.0f) {
                row_idx.push_back(i);
                col_idx.push_back(j);
                values.push_back(v);
            }
        }
    }

    int nz_count = static_cast<int>(row_idx.size());
    if (nz_count == 0) {
        std::vector<float> zero_y(static_cast<size_t>(M), 0.0f);
        copyBuffer(zero_y.data(), const_cast<float*>(y), zero_y.size());
        return;
    }

    int* d_row_idx = nullptr;
    int* d_col_idx = nullptr;
    float* d_values = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;

    cudaMalloc(&d_row_idx, nz_count * sizeof(int));
    cudaMalloc(&d_col_idx, nz_count * sizeof(int));
    cudaMalloc(&d_values, nz_count * sizeof(float));
    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_y, M * sizeof(float));

    cudaMemset(d_y, 0, M * sizeof(float));

    cudaMemcpy(d_row_idx, row_idx.data(), nz_count * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_idx, col_idx.data(), nz_count * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_values, values.data(), nz_count * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, denseX.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (nz_count + threads - 1) / threads;
    cooSpMVKernel<<<blocks, threads>>>(d_row_idx, d_col_idx, d_values, d_x, d_y, nz_count);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_row_idx);
        cudaFree(d_col_idx);
        cudaFree(d_values);
        cudaFree(d_x);
        cudaFree(d_y);
        return;
    }

    cudaDeviceSynchronize();
    copyBuffer(d_y, const_cast<float*>(y), M);

    cudaFree(d_row_idx);
    cudaFree(d_col_idx);
    cudaFree(d_values);
    cudaFree(d_x);
    cudaFree(d_y);
}
//*/


#if 0
# Sparse Matrix-Vector Multiplication (SpMV) - from the question to the GPU kernels

A complete walk-through of the LeetGPU "Sparse Matrix-Vector Multiplication" challenge: the problem, the
sparse formats, the textbook CSR kernel, a CUDA implementation and a Triton port, the debug / test / perf
tooling, the perf counters, the results, and the lessons learned.

Files this document describes (all one-file programs, each with `debug | test | perf | all` modes):

| File | What it is |
|---|---|
| `kernel/cuda/leetgpu/sparseMatrixVectorMultiplication/sparseMatrixVectorMultiplication_v0.cu` | CUDA version (536 lines): kernel + `solve()` + debug + tests + perf + counters |
| `kernel/triton/leetgpu/sparseMatrixVectorMultiplication/sparseMatrixVectorMultiplication_v0.py` | Triton version (310 lines): same logic, same modes, same counters |
| `kernel/triton/leetgpu/sparseMatrixVectorMultiplication/sparseMatrixVectorMultiplication_v0.md` | this document |

Honesty note: I did not open the LeetGPU page or the Box slides while writing this. The problem statement in
section 1 is paraphrased from memory, and the kernel is the pseudo-code you pasted. Check section 1 against
the real page, especially the claim that `A` arrives DENSE.

---

## Questions and topics in this file

Questions this document answers:

1. [What problem are we solving?](#1-what-problem-are-we-solving)
2. [Why not just use a normal dense matrix?](#2-why-not-just-use-a-normal-dense-matrix)
3. [What sparse formats exist (COO, CSR, ELL)?](#3-sparse-formats-coo-csr-ell)
4. [What does CSR look like on a real example?](#4-csr-step-by-step)
5. [What is the plain serial algorithm?](#5-the-serial-algorithm)
6. [How does the textbook parallelise it on a GPU?](#6-the-parallel-csr-kernel)
7. [Why is that kernel sometimes slow?](#7-why-the-kernel-is-sometimes-slow)
8. [How does solve() cope with a DENSE input A?](#8-solve-the-leetgpu-entry-point)
9. [How is the CUDA file organised?](#9-the-cuda-implementation)
10. [How was it ported to Triton, and what had to change?](#10-the-triton-port)
11. [What are the perf counters and how are they checked?](#11-perf-counters)
12. [What does the debug output look like?](#12-debug-mode)
13. [How is correctness tested?](#13-correctness-tests)
14. [How fast is it?](#14-performance-results)
15. [What went wrong on the way, and what did we learn?](#15-lessons-learned)
16. [How do I build and run everything?](#16-how-to-build-and-run)
17. [What is not done yet (next versions)?](#17-what-is-not-done-yet)
18. [Glossary](#18-glossary)
19. [In the Triton CSR kernel, what does each `k` iteration do, and does the whole warp work in it?](#19-triton-csr-kernel-loop-and-what-each-k-iteration-does)
20. [In the Triton ELL kernel, what does `num_elem` mean (is it the number of rows?), and does the whole warp work in each `i` iteration?](#20-triton-ell-kernel-loop-and-what-num_elem-means)
21. [How do the CSR and ELL kernels compare side by side?](#21-csr-versus-ell-side-by-side)
22. [What does a full 32-row warp look like in the debug output (CSR and ELL)?](#22-the-32-row-debug-case-watching-a-full-warp-print)
23. [How is the CUDA ELL kernel written, and how does `solve()` turn the dense A into ELL on the GPU (ballot, popcount, `g_num_elem`, padding)?](#23-cuda-ell-kernel-and-the-dense-to-ell-conversion)
24. [How are the CUDA ELL counters, debug output and tests organised, and do the tests catch planted bugs?](#24-cuda-ell-debug-output-counters-tests-and-planted-bugs)
25. [How fast is the CUDA ELL file, how does it compare with CSR and with the Triton ELL, and how do I run it?](#25-cuda-ell-results-comparison-with-csr-and-triton-and-how-to-run)

Topics covered: sparse matrices, storage cost, COO, CSR, ELL, row pointers, one-thread-per-row mapping,
warps and lockstep, divergence, coalescing, memory-bound kernels, bytes-per-nonzero accounting, warp ballot
and popcount, prefix scan, cudaMalloc cost, template flags for zero-cost debugging, Triton masks and scalar
loop bounds, software performance counters and their closed-form model, exact integer testing, canary
guards, benchmarking with CUDA events and `triton.testing.do_bench`, the CSR `k` loop and the ELL `i` loop
(sections 19 to 21): `longest` versus `num_elem`, active masks and idle lanes, ELL slots and padding, the
`row + i*num_rows` layout, ELL efficiency, CSR versus ELL compared side by side, and the 32-row full-warp
debug case (section 22). Sections 23 to 25 (the CUDA ELL file): the textbook `SpMV_ELL` kernel, the GPU dense to
ELL conversion with `__ballot_sync` and `__popc`, the `atomicMax` for the longest row and the one host sync, the
zero-filled padding and the reused workspace, debug printing one block at a time, the closed-form counter model,
the 308 exact tests, planted-bug checks, ELL versus CSR timings, and CUDA ELL versus Triton ELL.

---

## 1. What problem are we solving?

Compute `y = A * x` where `A` is a matrix in which most entries are zero.

    A : M rows x N columns      (mostly zeros, nnz nonzero entries)
    x : vector of N floats
    y : vector of M floats      (the output)

    y[r] = sum over c = 0..N-1 of A[r][c] * x[c]

Because most `A[r][c]` are zero, almost all of those multiplications are wasted work. SpMV only touches the
nonzeros.

LeetGPU entry point (C ABI, all pointers are device pointers):

```c
extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz);
```

(The Triton version has the Python twin `solve(A, x, y, M, N, nnz)` with torch tensors.)

Paraphrased from memory, please verify on the page:

* `A` is passed as a DENSE row-major M x N array (mostly zeros). `nnz` is the number of nonzeros in it.
* `x` has N floats, `y` has M floats and is overwritten.
* The score is correctness plus speed, with a matrix around 10000 x 10000 and a few percent density.

Because `A` arrives dense but the textbook kernel wants CSR, `solve()` has to convert first (section 8).

---

## 2. Why not just use a normal dense matrix?

Two reasons: memory and time.

Dense storage costs 4 * M * N bytes. CSR costs 4 * (2 * nnz + M + 1) bytes (one float and one int per nonzero,
plus one int per row).

| Matrix | Density | Dense | CSR |
|---|---|---|---|
| 10000 x 10000 | 5% (5,000,000 nonzeros) | 400 MB | about 40 MB |
| 1,048,576 x 1,048,576 | 4 nonzeros per row | 4.4 TB (does not fit anywhere) | about 38 MB |
| 4 x 4 (our example) | 44% (7 of 16) | 64 B | 4*(14+5) = 76 B (CSR loses on tiny, dense-ish matrices) |

Rule of thumb: CSR wins when fewer than about half of the entries are nonzero, and wins hugely below a few
percent. This is why the performance tests build the 1M x 1M matrices directly in CSR form: a dense one cannot
exist.

Time: dense mat-vec does 2*M*N FLOPs, SpMV does 2*nnz. At 5% density that is 20x fewer.

---

## 3. Sparse formats: COO, CSR, ELL

All three describe this 4 x 4 matrix (row 1 is empty):

            col: 0 1 2 3
        row 0  [ 3 0 1 0 ]
        row 1  [ 0 0 0 0 ]
        row 2  [ 0 2 4 1 ]
        row 3  [ 1 0 0 1 ]

**COO (coordinate)**: one (row, col, value) triple per nonzero.

    row_index = [0 0 2 2 2 3 3]
    col_index = [0 2 1 2 3 0 3]
    data      = [3 1 2 4 1 1 1]

Simple, but stores the row number of every nonzero, so it is bigger than CSR.

**CSR (compressed sparse row)**: values and columns row after row, plus one pointer per row. This is what we use.

    data      = [3 1 | 2 4 1 | 1 1]        the nonzeros, row after row
    col_index = [0 2 | 1 2 3 | 0 3]        the column of each nonzero
    row_ptr   = [0 2 2 5 7]                row r owns data[row_ptr[r] .. row_ptr[r+1])

**ELL (ELLPACK)**: pad every row to the longest row and store column-major.

    longest row = 3, rows padded with * (an index/value that contributes nothing)
    data  rows: [3 1 *] [* * *] [2 4 1] [1 1 *]
    col   rows: [0 2 *] [* * *] [1 2 3] [0 3 *]

ELL gives perfectly coalesced access when row lengths are similar, but wastes space and time on skewed
matrices. It is one of the "next versions" in section 17.

| Format | Stores | Good for | Bad for |
|---|---|---|---|
| COO | 3 numbers per nonzero | building matrices, simple | size, needs atomics to parallelise by nonzero |
| CSR | 2 numbers per nonzero + 1 per row | general use, row-parallel kernels | uncoalesced when one thread owns a row |
| ELL | padded rows | uniform row lengths, coalescing | skewed row lengths (padding blow-up) |

---

## 4. CSR step by step

Same matrix, with `x = [1, 2, 3, 4]`.

    row 0 owns data[0..2) = {3, 1}      col {0, 2}        y[0] = 3*x[0] + 1*x[2] = 3*1 + 1*3 = 6
    row 1 owns data[2..2) = {}                            y[1] = 0
    row 2 owns data[2..5) = {2, 4, 1}   col {1, 2, 3}     y[2] = 2*x[1] + 4*x[2] + 1*x[3] = 4 + 12 + 4 = 20
    row 3 owns data[5..7) = {1, 1}      col {0, 3}        y[3] = 1*x[0] + 1*x[3] = 1 + 4 = 5

    y = [6, 0, 20, 5]

The key identity (plain text, no LaTeX):

    y[r] = sum over e in [row_ptr[r], row_ptr[r+1]) of data[e] * x[col_index[e]]

An empty row has `row_ptr[r] == row_ptr[r+1]`, the loop runs zero times, and `y[r]` is 0. The number of
nonzeros in row r is `row_ptr[r+1] - row_ptr[r]`, and `row_ptr[M] == nnz`.

---

## 5. The serial algorithm

```c
for (int row = 0; row < num_rows; row++) {
    float dot = 0;
    for (int elem = row_ptr[row]; elem < row_ptr[row + 1]; elem++)
        dot += data[elem] * x[col_index[elem]];
    y[row] = dot;
}
```

Rows are completely independent: each writes only its own `y[row]`. That independence is what the GPU
exploits. Within a row, the sum is a reduction, which the textbook kernel leaves serial.

---

## 6. The parallel CSR kernel

The textbook kernel ("A Parallel SpMV/CSR Kernel (CUDA)"), exactly as given:

```c
__global__ void SpMV_CSR(int num_rows, float *data, int *col_index, int *row_ptr, float *x, float *y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        int row_start = row_ptr[row];
        int row_end   = row_ptr[row+1];
        for (int elem = row_start; elem < row_end; elem++)
            dot += data[elem] * x[col_index[elem]];
        y[row] = dot;
    }
}
```

The idea: delete the outer `for (row ...)` loop and give each iteration to one thread.

    grid of blocks, each block = blockDim.x consecutive rows

    block 0                  block 1                  block 2
    +--------------------+   +--------------------+   +--------------------+
    | t0 t1 t2 ... t127  |   | t0 t1 t2 ... t127  |   | t0 t1 ...          |
    | r0 r1 r2 ... r127  |   | r128 ... r255      |   | r256 ...           |
    +--------------------+   +--------------------+   +--------------------+
    row = blockIdx.x * blockDim.x + threadIdx.x

* `if (row < num_rows)` guards the ragged last block (grid = ceil(num_rows / block) blocks).
* No atomics, no shared memory, no synchronisation: every thread owns one output element.
* Each thread does a serial dot product, left to right, so the float result equals the serial algorithm.

Line-by-line meaning:

| Line | Meaning | Memory traffic |
|---|---|---|
| `row = ...` | which row this thread owns | none |
| `row_ptr[row]`, `row_ptr[row+1]` | start and end of the row | 2 int reads (neighbours share the second) |
| `data[elem]` | the nonzero value | 4 B per nonzero, streaming |
| `col_index[elem]` | its column | 4 B per nonzero, streaming |
| `x[col_index[elem]]` | gather from x | 4 B per nonzero, random but cacheable |
| `y[row] = dot` | write the result | 4 B per row |

---

## 7. Why the kernel is sometimes slow

Three effects, all visible in the counters and the perf tables.

**Memory bound.** Each nonzero costs 2 FLOPs (multiply + add) and about 12 bytes of traffic. That is 0.17
FLOP/byte, far below what any GPU needs to be compute bound, so speed is set by memory.

    bytes moved per run  =  12 * nnz  +  8 * rows
                            (data + col_index + x gather, per nonzero)
                            (row_ptr + y, per row)

The perf mode reports GB/s using exactly this formula. It counts every `x` gather as a read, but `x` fits in
the L2 cache, so the figure can look higher than the DRAM bandwidth.

**Lockstep, idle lanes.** The 32 threads of a warp execute together. The loop runs until the LONGEST row in
the warp is done; threads with shorter rows sit idle. Example from the 4 x 4 case (one warp of 4 lanes):

    step   lane0  lane1  lane2  lane3
     k=0    e0     --     e2     e5        (e = which data[] element the lane touches, -- = idle)
     k=1    e1     --     e3     e6
     k=2    --     --     e4     --

    work done = 7 elements, lane-slots issued = 3 steps * 4 lanes = 12, utilisation = 7/12 = 0.58

With random row lengths in [0, 2*avg] about half the slots are idle (utilisation 0.50). With a few very long
rows (the skewed test: 0.1% of rows have 4096 entries) it collapses to 0.12 - 0.13, because every warp that
contains one long row waits for it.

**Uncoalesced loads.** Neighbouring lanes read `data[row_start_r + k]`, addresses a whole row apart.

    coalesced (ideal):    lane i reads data[base + i]       -> 32 lanes * 4 B = 128 B = 4 sectors
    this kernel:          lane i reads data[start_i + k]    -> up to 32 different sectors per request

The L1 cache softens this, because the same lane reads the next element of its row (same sector) on the next
step, but the kernel still issues far more memory transactions than a warp-per-row kernel would.

Why keep it? Because it is the simplest correct baseline, it matches the textbook, and it is excellent when
rows are short and uniform (see the first perf rows). Later textbook chapters fix the weak spots.

---

## 8. solve(): the LeetGPU entry point

LeetGPU hands over A DENSE. So `solve()` does four steps, all on the GPU:

    dense A --(1) count--> row_ptr[1..M] = nonzeros per row
            --(2) scan---> row_ptr = row offsets
            --(3) fill---> data[], col_index[]
            --(4) SpMV_CSR kernel ---> y

### 8.1 Count and fill with one warp per row

`dense_to_csr<FILL>` uses ONE WARP PER ROW. The 32 lanes walk the row 32 columns at a time (coalesced reads).
`__ballot_sync` returns a 32-bit mask with bit i set when lane i holds a nonzero. Two popcounts do the rest:

* `popc(mask)` = how many nonzeros in this 32-column chunk, so `out += popc(mask)` keeps a running count.
* `popc(mask & ((1 << lane) - 1))` = how many nonzeros sit in lanes BELOW me, which is my slot.

So lanes write their element at `out + slot`, and the order inside the row is preserved without atomics.

Tiny example, row 2 of the 4 x 4 matrix = [0 2 4 1] (N = 4, lanes 4..31 hold 0), and `row_ptr[2] = 2`
(after the scan, before the fill):

    lane:                0  1  2  3
    value:               0  2  4  1
    ballot mask bits:    0  1  1  1        = binary ...1110
    slot (lanes below):  -  0  1  2        (popc of the mask below each lane)
    write position:      -  2  3  4        (out = 2, plus slot)
    -> data[2..5) = {2, 4, 1}, col_index[2..5) = {1, 2, 3}

```cuda
template <bool FILL>
__global__ void dense_to_csr(const float *A, int M, int N, int *row_ptr, float *data, int *col_index) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;     // one warp per row
    int lane = threadIdx.x & 31;
    if (row >= M) return;                                       // the whole warp leaves together
    int out = FILL ? row_ptr[row] : 0;                          // next free slot (FILL) / running count
    for (int base = 0; base < N; base += 32) {
        int col = base + lane;
        float v = col < N ? A[(size_t)row * N + col] : 0.0f;
        unsigned nonzero = __ballot_sync(0xffffffffu, v != 0.0f);   // bit i = lane i holds a nonzero
        if (FILL && v != 0.0f) {
            int slot = out + __popc(nonzero & ((1u << lane) - 1));  // nonzeros of the lanes below me
            data[slot] = v;
            col_index[slot] = col;
        }
        out += __popc(nonzero);
    }
    if (!FILL && lane == 0) row_ptr[row + 1] = out;
}
```

`FILL = false` only counts and writes `row_ptr[row+1]`; `FILL = true` writes the data. One template, two
passes, no duplicated loop (DRY).

### 8.2 The scan

The counts must become offsets: row_ptr[r+1] = count of rows 0..r. This is an inclusive prefix scan over
`row_ptr[1..M]` (with `row_ptr[0] = 0`, giving the row offsets).

    counts       = [2 0 3 2]
    row_ptr[1..] = [2 2 5 7]      (inclusive scan)
    row_ptr      = [0 2 2 5 7]    (with row_ptr[0] = 0)

`scan_counts` does it in ONE block of 1024 threads: each thread sums a contiguous chunk, thread 0 scans the
1024 chunk sums, each thread re-walks its chunk adding its offset.

```cuda
__global__ void scan_counts(int *row_ptr, int M) {
    __shared__ int chunk_sum[1024];
    int *counts = row_ptr + 1;
    int chunk = (M + 1023) / 1024;
    int begin = min((int)threadIdx.x * chunk, M), end = min(begin + chunk, M);
    int sum = 0;
    for (int i = begin; i < end; i++) sum += counts[i];
    chunk_sum[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {                                     // exclusive scan of the chunk sums
        int running = 0;
        for (int t = 0; t < 1024; t++) { int s = chunk_sum[t]; chunk_sum[t] = running; running += s; }
    }
    __syncthreads();
    int running = chunk_sum[threadIdx.x];
    for (int i = begin; i < end; i++) { running += counts[i]; counts[i] = running; }
}
```

### 8.3 The solve() function

```cuda
static void *workspace = nullptr;
static size_t workspace_bytes = 0;

extern "C" void solve(const float *A, const float *x, float *y, int M, int N, int nnz) {
    size_t bytes = (M + 1 + 2 * (size_t)std::max(nnz, 1)) * 4;      // nnz sizes the CSR arrays: it must be exact
    if (bytes > workspace_bytes) {
        CUDA_CHECK(cudaFree(workspace));
        CUDA_CHECK(cudaMalloc(&workspace, bytes));
        workspace_bytes = bytes;
    }
    int *row_ptr = (int *)workspace;
    int *col_index = row_ptr + M + 1;
    float *data = (float *)(col_index + std::max(nnz, 1));
    CUDA_CHECK(cudaMemset(row_ptr, 0, sizeof(int)));                // row_ptr[0] = 0

    int rows_grid = (M + 7) / 8;                                    // 256 threads = 8 warps = 8 rows per block
    dense_to_csr<false><<<rows_grid, 256>>>(A, M, N, row_ptr, data, col_index);   // counts
    scan_counts<<<1, 1024>>>(row_ptr, M);                                         // counts -> offsets
    dense_to_csr<true><<<rows_grid, 256>>>(A, M, N, row_ptr, data, col_index);    // fill
    SpMV_CSR<false, false><<<(M + SPMV_BLOCK - 1) / SPMV_BLOCK, SPMV_BLOCK>>>(M, data, col_index, row_ptr, x, y, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
}
```

Design decisions worth knowing:

* ONE workspace holds `row_ptr | col_index | data`, and it is kept between calls (grown only for a bigger
  problem). Reason in section 15: on this GPU a `cudaMalloc` + `cudaFree` pair costs about 5 ms.
* `nnz` sizes the arrays, so it must equal the real nonzero count. LeetGPU supplies it; the tests pass the true
  value. If it were too small, the fill pass would write out of bounds.
* The Triton `solve()` does the same job with torch ops (`dense_to_csr` in Python: `A != 0`, a row sum, a
  cumsum, `nonzero()`), outside the Triton kernel.

---

## 9. The CUDA implementation

File: `kernel/cuda/leetgpu/sparseMatrixVectorMultiplication/sparseMatrixVectorMultiplication_v0.cu`.
Top to bottom:

| Part | Content |
|---|---|
| Header comment | pseudo-code, CSR picture, run modes, counter definitions, worked example |
| 1. Kernels | `SpMV_CSR<DEBUG, COUNT>`, `dense_to_csr<FILL>`, `scan_counts` |
| 2. Entry point | `solve()` and its static workspace |
| 3. Host helpers | `rnd`, `dense_to_csr_host`, `expected_counters`, `counters_ok`, `check_y`, `time_ms` |
| 4. Debug and test | `check_case` (one matrix, all checks), `run_debug`, `run_test` |
| 5. Perf | `run_perf`, then `main` |

Plain CUDA only: raw arrays, one counters array of `unsigned long long[7]`, no classes, no `run()` wrapper, no
buffer structs.

### 9.1 The kernel

```cuda
template <bool DEBUG, bool COUNT>
__global__ void SpMV_CSR(int num_rows, const float *data, const int *col_index, const int *row_ptr,
                         const float *x, float *y, unsigned long long *counters) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;       // one thread per row
    if (row < num_rows) {
        float dot = 0;
        int row_start = row_ptr[row];
        int row_end = row_ptr[row + 1];

        if constexpr (COUNT) {                             // warp-wide tallies; the first active lane adds them
            unsigned mask = __activemask();                // lanes with row < num_rows
            int len = row_end - row_start;
            int longest = __reduce_max_sync(mask, len);    // the warp runs `longest` loop steps
            int total = __reduce_add_sync(mask, len);
            if ((threadIdx.x & 31) == __ffs(mask) - 1) {
                unsigned long long rows = __popc(mask);
                atomicAdd(&counters[0], 1ull);
                atomicAdd(&counters[1], rows);
                atomicAdd(&counters[2], 2 * rows);
                atomicAdd(&counters[3], (unsigned long long)total);
                atomicAdd(&counters[4], (unsigned long long)longest);
                atomicAdd(&counters[5], longest * rows);
                atomicAdd(&counters[6], longest * rows - total);
            }
        }
        if constexpr (DEBUG) printf(...);                  // one line per thread: its row_ptr range

        for (int elem = row_start; elem < row_end; elem++) {
            dot += data[elem] * x[col_index[elem]];
            if constexpr (DEBUG) printf(...);              // one line per multiply-add
        }
        y[row] = dot;
        if constexpr (DEBUG) printf(...);                  // one line per finished row
    }
}
```

Strip the `if constexpr` blocks and what remains is the textbook kernel, line for line. `DEBUG` and `COUNT` are
TEMPLATE parameters, so when they are false the code does not exist in the compiled kernel: the timed kernel
uses 32 registers, 0 spills.

How the counters are collected: one atomic per counter per WARP (not per thread). `__reduce_max_sync` and
`__reduce_add_sync` combine the row lengths across the lanes that have a real row, and the first active lane
posts the totals.

### 9.2 Launch helper logic (inside `check_case`)

    grid = ceil(M / block)
    plain run   : SpMV_CSR<false,false>   -> check y exactly + canary
    counted run : SpMV_CSR<false,true>    -> check y again + check the 7 counters against the model
    debug run   : SpMV_CSR<true,true>     -> prints, then the same checks
    if block == SPMV_BLOCK : also call solve() on the dense matrix and check y

---

## 10. The Triton port

File: `kernel/triton/leetgpu/sparseMatrixVectorMultiplication/sparseMatrixVectorMultiplication_v0.py`.

### 10.1 What changes from CUDA

| CUDA | Triton | Why |
|---|---|---|
| a thread owns a row | a PROGRAM owns BLOCK consecutive rows, all in one vector | Triton code is written per block, with vectors |
| `row = blockIdx.x * blockDim.x + threadIdx.x` | `row = pid * BLOCK + tl.arange(0, BLOCK)` | same formula, all lanes at once |
| `if (row < num_rows)` | `in_rows = row < num_rows` as a mask on the loads and the store | no per-lane `if` |
| `for (elem = start; elem < end; elem++)` | `for k in range(0, longest)`, `elem = row_start + k`, mask `elem < row_end` | a Triton loop bound is ONE scalar for the whole program |
| a finished thread just stops | a finished lane is masked off; a masked load returns 0 | so `dot` gains nothing from it |
| `printf` | `tl.device_print` (prints whole tensors, runs under `TRITON_INTERPRET=1`) | |
| counters with warp reductions | counters with `tl.sum` / `tl.max` and `tl.atomic_add` | one atomic per counter per program |

The lockstep loop that a GPU warp does implicitly in CUDA is written out explicitly in Triton. Same arithmetic
order per row as the CUDA kernel (left to right), no atomics for `y`, no shared memory.

### 10.2 The kernel (DEBUG and COUNT lines removed for readability)

```python
@triton.jit
def SpMV_CSR_kernel(num_rows, data, col_index, row_ptr, x, y, counters,
                    BLOCK: tl.constexpr, DEBUG: tl.constexpr, COUNT: tl.constexpr):
    pid = tl.program_id(0)                                 # blockIdx.x
    row = pid * BLOCK + tl.arange(0, BLOCK)                # blockIdx.x * blockDim.x + threadIdx.x, all lanes
    in_rows = row < num_rows                               # if (row < num_rows)

    row_start = tl.load(row_ptr + row, mask=in_rows, other=0)        # int row_start = row_ptr[row];
    row_end = tl.load(row_ptr + row + 1, mask=in_rows, other=0)      # int row_end   = row_ptr[row+1];
    longest = tl.max(row_end - row_start, axis=0)          # scalar loop bound: the longest row of this block

    dot = tl.zeros((BLOCK,), dtype=tl.float32)             # float dot = 0;
    for k in range(0, longest):                            # for (elem = row_start; elem < row_end; elem++)
        elem = row_start + k
        active = elem < row_end                            # this lane's row is not finished yet
        v = tl.load(data + elem, mask=active, other=0.0)               # data[elem]
        c = tl.load(col_index + elem, mask=active, other=0)            # col_index[elem]
        xv = tl.load(x + c, mask=active, other=0.0)                    # x[col_index[elem]]
        dot += v * xv                                      # dot += data[elem] * x[col_index[elem]];

    tl.store(y + row, dot, mask=in_rows)                   # y[row] = dot;
```

Launcher (three lines):

```python
def spmv_csr(num_rows, data, col_index, row_ptr, x, y, block=BLOCK_DEFAULT, debug=False, counters=None):
    return SpMV_CSR_kernel[(triton.cdiv(num_rows, block),)](
        num_rows, data, col_index, row_ptr, x, y, y if counters is None else counters,
        BLOCK=block, DEBUG=debug, COUNT=counters is not None, num_warps=max(1, min(8, block // 32)))
```

`DEBUG` and `COUNT` are `tl.constexpr`, so they are compile-time flags just like the CUDA template
parameters. When `counters` is None, `y` is passed as a dummy pointer that is never used.

### 10.3 Triton solve and the CSR conversion

```python
def dense_to_csr(A, M, N):
    A = A.reshape(M, N)
    nonzero = A != 0
    row_ptr = torch.zeros(M + 1, dtype=torch.int32, device=A.device)
    row_ptr[1:] = nonzero.sum(dim=1).cumsum(dim=0)
    col_index = nonzero.nonzero()[:, 1].to(torch.int32)
    return A[nonzero], col_index, row_ptr
```

`nonzero()` returns coordinates in row-major order, so `A[nonzero]` and `col_index` line up with `row_ptr`. The
Triton `solve` takes extra keyword arguments (`block`, `debug`, `counters`) that exist only for debug and
tests.

### 10.4 Triton modes

    python sparseMatrixVectorMultiplication_v0.py [debug|test|perf|all]
      debug : runs under TRITON_INTERPRET=1 (CPU interpreter) so device_print shows whole tensors
      test  : GPU, exact compare with a float64 reference, canary, counter model
      perf  : 5 big matrices next to torch's CSR mat-vec (cuSPARSE)
      all   : each mode in its own process (TRITON_INTERPRET is read at `import triton`)

Current state of the file: debug case 1 (the textbook 4 x 4) is active; cases 2 (ragged) and 3 (all zero) are
commented out in the file. The CUDA debug mode runs all three.

---

## 11. Perf counters

Software tallies, counted inside the kernel only when `COUNT` is on, so the timed kernel is never slowed down.

| # | Counter | Meaning |
|---|---|---|
| 0 | warps (CUDA) / programs (Triton) | how many warps (programs) ran |
| 1 | rows | real rows processed |
| 2 | row_ptr loads | 2 per real row |
| 3 | elems (FMAs) | total multiply-adds, equal to nnz |
| 4 | lockstep steps | sum over warps (programs) of the LONGEST row |
| 5 | lane-slots issued | steps * rows in the warp |
| 6 | idle lane-slots | issued minus elems |
| (7) | y stores (Triton only) | equal to rows |

    lane utilisation = elems / lane-slots issued       1.0 = every lane busy on every step

The key property: every counter has a closed-form MODEL computed on the CPU from `row_ptr` alone. For each
group of W = min(block, 32) consecutive rows (one warp): longest = max row length, total = sum of lengths,
n = rows in the group, then steps += longest, issued += longest * n, idle += longest * n - total. Tests and
perf mode assert measured == model for every counter. Any off-by-one in the kernel or the counters shows up
immediately.

Worked example, the CUDA ragged debug case: 6 rows, block 4, row lengths 1 2 0 1 | 1 5.

    group 0 (rows 0-3): lengths 1 2 0 1  longest 2  total 4  issued 2*4 = 8   idle 4
    group 1 (rows 4-5): lengths 1 5      longest 5  total 6  issued 5*2 = 10  idle 4
    totals: warps 2, rows 6, row_ptr loads 12, elems 10, steps 7, issued 18, idle 8     (matches the printout)

The textbook 4 x 4 case: warps 1, rows 4, row_ptr loads 8, elems 7, steps 3, issued 12, idle 5.

Caveat: Nsight Compute can hang on this machine, so no hardware cache counters are used. These are REQUEST
counters; they say nothing about cache hits.

---

## 12. Debug mode

Three tiny cases: (1) the textbook 4 x 4 with an empty row, (2) a ragged 6-row case where the last block is
half empty, (3) an all-zero matrix where the loop never runs. First the CSR arrays are printed, then the
kernel's own trace, then y against the reference and the counters against the model.

CUDA output for case 1 (abridged; `x = [1 2 3 4]`):

    data      = [ 3 1 2 4 1 1 1 ]
    col_index = [ 0 2 1 2 3 0 3 ]
    row_ptr   = [ 0 2 2 5 7 ]
      block 0 thread 0: row 0  row_ptr[0]=0 row_ptr[1]=2  -> 2 elems
      block 0 thread 1: row 1  row_ptr[1]=2 row_ptr[2]=2  -> 0 elems
      block 0 thread 2: row 2  row_ptr[2]=2 row_ptr[3]=5  -> 3 elems
      block 0 thread 3: row 3  row_ptr[3]=5 row_ptr[4]=7  -> 2 elems
        row 0 elem 0: data=3 * x[col_index=0]=1  -> dot=3
        row 2 elem 2: data=2 * x[col_index=1]=2  -> dot=4
        ...
      row 2 done: y[2] = 20
        y         = [ 6 0 20 5 ]
        reference = [ 6 0 20 5 ]
        elems (FMAs)    7   expected    7   ok

Triton output for the same case, one line per tensor per loop step (whole vectors):

    step k            :  [0]
      elem            :  [0 2 2 5]
      active (1/0)    :  [1 0 1 1]
      data[elem]      :  [3. 0. 2. 1.]
      col_index[elem] :  [0 0 1 0]
      x[col_index]    :  [1. 0. 2. 1.]
      dot so far      :  [3. 0. 4. 1.]
    step k            :  [1]
      ...
      dot so far      :  [ 6.  0. 16.  5.]
    step k            :  [2]
      active (1/0)    :  [0 0 1 0]
      dot so far      :  [ 6.  0. 20.  5.]

Both show the lockstep picture from section 7: at k = 2 only the lane of row 2 is active. In Triton the masked
lanes show `data = 0` and `x = 0` (the masked-load default), which is why they add nothing.

Output order note: in CUDA, blocks run in arbitrary order, so lines from different blocks can interleave (case
2 prints block 1 before block 0). Every line carries block, thread and row, so it stays readable.

---

## 13. Correctness tests

All values are small integers (A in [-3, 3], x in [-4, 4]), so every float32 sum is EXACT and results are
compared with `==` against a float64 CPU reference. No tolerances to argue about.

| Aspect | CUDA | Triton |
|---|---|---|
| Block sizes | 32, 64, 128, 256 | 32, 128, 256 |
| Shapes (rows x cols) | 1x1, 1x50, 2x7, 31x31, 32x32, 33x40, 127x90, 129x5, 300x300, 1000x64, 50x1000 | same 11 |
| Row patterns (7) | empty, 2%, 30%, 100% dense, one long row, single nonzero, diagonal | same 7 |
| Total cases | 4 * 11 * 7 = 308 | 3 * 11 * 7 = 231 |
| Extra | `solve()` on dense input at the default block size | counters checked on every case |

What each check protects against:

| Check | Catches |
|---|---|
| exact y compare | wrong math, wrong index, missed or duplicated element |
| NaN init of y | a row that was never written (NaN differs from everything) |
| NaN canary after y | a thread that writes past the end (the ragged-last-block bug) |
| counters vs model | miscounted loops, wrong lane masks, off-by-one row guards |
| empty / single-nonzero / one-long-row patterns | zero-iteration loops, worst-case lockstep |
| shapes 1x1, 31, 33, 127, 129 rows | ragged last block and ragged last warp |
| solve() on dense input | the dense to CSR conversion and the scan |

Result of the last run: CUDA debug ALL PASS, test 308 cases ALL PASS, perf ALL CORRECT. Triton debug ALL PASS,
test 231 cases ALL PASS, perf ALL CORRECT.

---

## 14. Performance results

How it is measured:

* CUDA: events around 30 launches after 10 warm-ups, average ms per launch. Occupancy from
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, registers from `cudaFuncGetAttributes`.
* Triton: `triton.testing.do_bench(warmup=10, rep=100)`; reference = torch CSR mat-vec (cuSPARSE).
* Every timed result is first compared exactly with the CPU reference.
* GB/s = (12 * nnz + 8 * rows) / time (formula in section 7); GFLOP/s = 2 * nnz / time.

Test matrices (rows, cols, nonzeros per row):

| # | Matrix | Row lengths |
|---|---|---|
| 1 | 1,048,576 x 1,048,576 | uniform in [0, 8], average 4 |
| 2 | 1,048,576 x 1,048,576 | uniform in [0, 32], average 16 |
| 3 | 1,048,576 x 1,048,576 | uniform in [0, 128], average 64 |
| 4 | 1,048,576 x 1,048,576 | average 16, SKEWED: 0.1% of rows have 4096 |
| 5 | 10,000 x 10,000 | uniform in [0, 1000], average 500 (about 5% dense, LeetGPU-sized) |

### 14.1 CUDA (GB200), time in ms per launch

| Matrix | block 32 | block 64 | block 128 | block 256 | lane utilisation |
|---|---|---|---|---|---|
| 1 (4 per row) | 0.025 | 0.023 | 0.023 | 0.023 | 0.50 |
| 2 (16 per row) | 0.168 | 0.245 | 0.245 | 0.214 | 0.51 |
| 3 (64 per row) | 0.893 | 0.806 | 0.868 | 1.314 | 0.51 |
| 4 (skewed) | 1.338 | 1.499 | 1.288 | 1.228 | 0.13 |
| 5 (10000 x 10000) | 0.218 | 0.220 | 0.220 | 0.242 | 0.52 |

All variants use 32 registers; block 32 reaches 50% occupancy (the per-SM limit on resident blocks), 64 and up
reach 100%.

`solve()` end to end on a dense 10000 x 10000 matrix with 4,998,585 nonzeros: about 2.6 ms (it includes the dense
to CSR conversion, the scan and the SpMV kernel; the SpMV kernel alone is about 0.2 ms).

### 14.2 Triton (GB200), time in ms per launch, same matrices

| Matrix | cuSPARSE | BLOCK 16 | BLOCK 32 | BLOCK 128 | BLOCK 256 | lane utilisation |
|---|---|---|---|---|---|---|
| 1 (4 per row) | 0.117 | 0.108 | 0.081 | 0.056 | 0.052 | 0.50 |
| 2 (16 per row) | 0.218 | 0.294 | 0.299 | 0.303 | 0.198 | 0.51 |
| 3 (64 per row) | 1.005 | 1.275 | 1.200 | 0.922 | 0.933 | 0.51 |
| 4 (skewed) | 0.380 | 1.670 | 1.626 | 1.983 | 2.732 | 0.12 |
| 5 (10000 x 10000) | 0.106 | 0.423 | 0.426 | 0.658 | 0.623 | 0.51 |

(Triton utilisation is measured for BLOCK 32, one warp per program.)

### 14.3 How to read these numbers

* The GPU is shared and timings are noisy. Back-to-back runs of the same file differ by up to 2x on some rows
  (CUDA matrix 2 at block 32 measured 0.211, 0.114 and 0.168 ms in three runs; an earlier Triton run measured
  0.028 ms at BLOCK 32 on matrix 1 where this run measured 0.081 ms). Read the SHAPE of the tables, not the
  third digit. Block-size winners flip between runs, which is why `SPMV_BLOCK` is 128 (full occupancy, never a
  clear loser) and not a tuned value.
* Short uniform rows (matrices 1 to 3): this simple kernel is competitive with cuSPARSE. Matrix 1 in CUDA moves
  about 2.6 TB/s by the formula (cache-assisted, see section 7).
* Skewed rows (matrix 4): utilisation falls to 0.12 and cuSPARSE wins by several times. The textbook kernel
  cannot split a long row across lanes.
* The 10000 x 10000 case (matrix 5): rows are long (about 500 nonzeros), only 10000 rows exist, so there is
  little parallelism and the Triton kernel is about 4 to 6 times slower than cuSPARSE.
* Triton versus CUDA: the CUDA kernel is the same algorithm with real per-thread early exit, and is usually
  faster on the long-row matrices. Triton wins nothing here but is much shorter to write.

---

## 15. Lessons learned

1. **Allocation can cost more than the kernels.** The first `solve()` took 19 ms for a dense 10000 x 10000
   input, yet the kernels only needed about 1 ms. Measured pieces:

   | Step | Time |
   |---|---|
   | count kernel | 0.24 ms |
   | fill kernel | 0.63 ms |
   | `thrust::inclusive_scan` of 10,000 ints | about 2 ms (it mallocs temp storage on every call) |
   | `cudaMalloc` + `cudaFree` of 20 MB | about 5.5 ms (and `solve` did it three times) |

   Fix: one persistent workspace and an own one-block scan kernel. `solve()` went from 19 ms to about 2.6 to
   3 ms. The first call still pays one `cudaMalloc`, and the workspace is never freed (acceptable for a
   one-shot program, worth a thought for a library).

2. **Make debug and counters compile-time flags.** In an earlier 1D-convolution kernel in this repo, a runtime
   debug flag inflated the timed kernel to more registers, local memory and a 2.3x slowdown. Here `DEBUG` and
   `COUNT` are template parameters (CUDA) and `tl.constexpr` (Triton), so the timed kernel is the clean one.

3. **A model for every counter turns counters into tests.** Because the expected values come from `row_ptr`
   alone, a wrong counter or a wrong mask fails a test immediately.

4. **Small integers make float comparison exact.** All sums stay below 2^24, so there is no tolerance to
   tune and a mismatch is always a real bug.

5. **Triton needs a scalar loop bound.** The per-row loop length differs per lane, so the program loops to the
   longest row and masks finished lanes. Masked loads return 0 (`other=0`), so no special-casing is needed.

6. **The textbook kernel is a baseline, not a destination.** It is great for short uniform rows and poor for
   skewed ones; the counters (lane utilisation 0.12 to 0.13) point at exactly why.

7. **Warp ballot and popcount keep order without atomics.** Counting how many lanes below me hold a nonzero
   gives each lane its slot, so `dense_to_csr` keeps each row in column order for free.

---

## 16. How to build and run

CUDA (nvcc comes from the jeff_triton environment; GB200 is sm_100):

```bash
export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
cd /home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/sparseMatrixVectorMultiplication
nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 -o sparseMatrixVectorMultiplication_v0 sparseMatrixVectorMultiplication_v0.cu
./sparseMatrixVectorMultiplication_v0 [debug|test|perf|all]      # default: all
```

Triton:

```bash
cd /home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/sparseMatrixVectorMultiplication
/home/jupyter/envs/jeff_triton/bin/python sparseMatrixVectorMultiplication_v0.py [debug|test|perf|all]
```

Modes:

| Mode | What it does | Typical time |
|---|---|---|
| `debug` | 3 tiny cases with full traces and checks (Triton runs them in the CPU interpreter) | seconds |
| `test` | 308 (CUDA) or 231 (Triton) correctness cases | seconds |
| `perf` | 5 big matrices, block-size sweep, counters, plus `solve()` end to end in CUDA | about 10 to 20 s |
| `all` | debug, then test, then perf | sum of the above |

The exit code is 0 when everything passes and non-zero otherwise, so it is usable in scripts.

---

## 17. What is not done yet

Deliberately left out of v0, because the request was the simplest version that follows the pseudo-code:

| Idea | What it fixes |
|---|---|
| CSR vector kernel (one warp per row, lanes stride the row, warp-shuffle reduction) | skewed and long rows, coalesced `data` / `col_index` reads |
| ELL or JDS formats (padding, row sorting) | coalescing when row lengths are similar |
| Merge-path or nonzero-splitting kernels | perfect load balance on any row-length distribution |
| `ldg` / `__restrict__` hints, vectorised loads | a few percent more bandwidth |
| Fusing the count and fill passes of `dense_to_csr` | less time reading the dense matrix twice |
| Freeing the workspace at exit | tidiness in long-lived programs |
| A cuSPARSE baseline in the CUDA perf mode | a CUDA-side comparison like the Triton one (needs `-lcusparse` and descriptor boilerplate) |

---

## 18. Glossary

| Term | Meaning |
|---|---|
| nnz | number of nonzero entries in A |
| CSR | compressed sparse row: `data`, `col_index`, `row_ptr` |
| row_ptr | M + 1 offsets; row r owns `data[row_ptr[r] .. row_ptr[r+1])` |
| COO / ELL | coordinate format / padded-row format (section 3) |
| warp | 32 threads that execute in lockstep |
| lockstep step | one trip of the per-row loop, done by the whole warp together |
| lane | one thread's position (0 to 31) inside a warp |
| lane-slot | one lane in one lockstep step; issued slots = steps * lanes |
| idle lane-slot | a slot where the lane's row was already finished |
| lane utilisation | elems / issued lane-slots |
| coalesced | neighbouring lanes read neighbouring addresses, so one memory transaction serves the warp |
| gather | reading `x[col_index[e]]`: addresses chosen by data, not by thread id |
| ballot | `__ballot_sync`: one bit per lane, set where the predicate is true |
| popcount | `__popc`: number of set bits in a mask |
| occupancy | resident threads per SM divided by the maximum an SM can hold |
| canary | known values placed after y; if they change, something wrote out of bounds |
| program (Triton) | one Triton program instance, the analogue of a CUDA thread block |
| constexpr (Triton) | a value fixed at compile time; branches on it vanish from the compiled kernel |

---

## 19. Triton CSR kernel loop and what each k iteration does

Source: `kernel/triton/leetgpu/sparseMatrixVectorMultiplication/sparseMatrixVectorMultiplication_csr_v0.py`,
function `SpMV_CSR_kernel`, the loop `for k in range(0, longest):`.

The question: in each `k` iteration, does the entire warp (32 threads) work?

Short answer: yes, all 32 lanes go through every `k` iteration, but only some of them do useful work. The rest
are switched off by a mask.

### 19.1 Who the 32 lanes are

With the default `BLOCK = 32` the launcher passes `num_warps = max(1, min(8, 32 // 32)) = 1`:

    1 Triton program = 1 thread block = 1 warp = 32 lanes = 32 consecutive rows

    pid = 3  ->  row = 3*32 + tl.arange(0, 32)  = [96, 97, 98, ... , 127]
                                                   lane0 lane1 lane2      lane31

Every line in the kernel is a vector operation, so it runs on all 32 lanes at the same time. Lane `i` owns row
`pid*32 + i`.

(If you pass a bigger BLOCK, a program holds several warps, and `longest` below becomes the longest row of the
WHOLE block, so every warp of the block waits for it. That is why BLOCK = 32 measured best for CSR.)

### 19.2 The loop

```python
longest = tl.max(row_end - row_start, axis=0)   # ONE scalar, same value in all 32 lanes
for k in range(0, longest):                     # so ALL lanes loop the same number of times
    elem   = row_start + k                      # vector: each lane points at its OWN row's k-th nonzero
    active = elem < row_end                     # vector of True/False: "is my row still going?"
    v  = tl.load(data      + elem, mask=active, other=0.0)
    c  = tl.load(col_index + elem, mask=active, other=0)
    xv = tl.load(x         + c,    mask=active, other=0.0)
    dot += v * xv
```

A GPU warp cannot have half of its threads leave a loop early: it runs one instruction stream for all 32 lanes.
So the loop runs `longest` times, where `longest` is the longest row in the block. A lane whose row is already
finished sits through the remaining iterations with `active = False`.

The CUDA original has a per-thread loop bound, `for (elem = row_start; elem < row_end; elem++)`, and the hardware
handles the different exit times with branch divergence. A Triton loop bound must be ONE scalar, so the port does
two things: it picks `longest` as the shared bound, and it turns "my loop has ended" into the `active` mask. The
effect is the same lockstep waiting as in CUDA.

### 19.3 The 4x4 example, from the real debug run

Row lengths are `2 0 3 2`, so `longest = 3`. BLOCK is 4 here instead of 32 (debug mode uses BLOCK 4), but the
logic is identical.

                 lane0  lane1  lane2  lane3
    row_start = [ 0      2      2      5 ]
    row_end   = [ 2      2      5      7 ]      longest = 3

    k=0  elem = [ 0  2  2  5 ]   active = [1 0 1 1]   data = [3 0 2 1]   dot = [3  0  4  1]
    k=1  elem = [ 1  3  3  6 ]   active = [1 0 1 1]   data = [1 0 4 1]   dot = [6  0 16  5]
    k=2  elem = [ 2  4  4  7 ]   active = [0 0 1 0]   data = [0 0 1 0]   dot = [6  0 20  5]
                                            ^ only lane 2 still has work

Look at the lane 1 column. Its row is empty, so `active` is 0 in every iteration. At `k=0` lane 1's `elem` is 2,
which is actually lane 2's first element. The mask stops it from loading that value, `other=0.0` supplies a 0.0
instead, and so `dot` does not change.

The real debug output for the same case (`x = [1, 2, 3, 4]`):

    step k = 0   active [1 0 1 1]   data [3. 0. 2. 1.]   col [0 0 1 0]   x[col] [1. 0. 2. 1.]   dot [3. 0. 4. 1.]
    step k = 1   active [1 0 1 1]   data [1. 0. 4. 1.]   col [2 0 2 3]   x[col] [3. 0. 3. 4.]   dot [6. 0. 16. 5.]
    step k = 2   active [0 0 1 0]   data [0. 0. 1. 0.]   col [0 0 3 0]   x[col] [0. 0. 4. 0.]   dot [6. 0. 20. 5.]
    y = [6, 0, 20, 5]

### 19.4 A realistic full warp: 32 rows, one long row

Made-up row lengths: mostly 0 to 3 nonzeros, and lane 31 has 7. `#` means the lane is working, `.` means it is idle.

    row lengths = 2 0 3 2 1 2 2 3 2 2 1 0 2 3 2 2 2 1 2 3 2 2 0 2 3 2 2 1 2 2 2 7
    longest = 7, nnz = 64, lane-slots issued = 32 x 7 = 224

                lane: 0         1         2         3
                      01234567890123456789012345678901
    k=0  (29 active)  #.#########.##########.#########
    k=1  (25 active)  #.##.#####..#####.####.####.####
    k=2  ( 6 active)  ..#....#.....#.....#....#......#
    k=3  ( 1 active)  ...............................#
    k=4  ( 1 active)  ...............................#
    k=5  ( 1 active)  ...............................#
    k=6  ( 1 active)  ...............................#

    utilisation = elems / issued = 64 / 224 = 0.29   (the "lane utilisation" of section 11)

The whole warp pays for 7 iterations, and one lane uses 4 of them alone.

### 19.5 What an idle lane costs

| What happens in a k iteration | Active lane | Idle lane (`active = False`) |
|---|---|---|
| Executes the instruction | yes | yes, the warp issues it for all 32 lanes |
| `data` / `col_index` / `x` loads | real memory read | no memory request, it gets `other` |
| `dot += v * xv` | real FMA | runs, but adds `0.0 * 0.0`, so no change |
| Counted in "lane-slots issued" | yes | yes, as "idle" |

So idle lanes waste time, because the warp cannot run ahead without them, but they never read wrong memory.
`k < longest` also guarantees that at least one lane is active in every iteration (the lane that owns the
longest row).

### 19.6 Flow chart

                     +------------------------------------------+
                     | each of the 32 lanes loads its row_start |
                     | and row_end                              |
                     +--------------------+---------------------+
                                          |
                                          v
                     +------------------------------------------+
                     | longest = max(row_end - row_start)       |
                     | ONE number all lanes agree on            |
                     +--------------------+---------------------+
                                          |
                                          v
                                       k = 0
                                          |
                 +------------------------v-------------------------+
          +----->| k < longest ?                                    |-- no --> store y[row] = dot
          |      +------------------------+-------------------------+          (masked: row < num_rows)
          |                               | yes
          |                               v
          |      +------------------------------------------------------+
          |      | ALL 32 lanes: elem   = row_start + k                 |
          |      |               active = elem < row_end                |
          |      +---------------+-----------------------+--------------+
          |                      |                       |
          |            active = True              active = False
          |                      v                       v
          |         +---------------------+   +----------------------+
          |         | load data, col, x   |   | no loads, other = 0  |
          |         | dot += data * x     |   | dot += 0 (no change) |
          |         +----------+----------+   +-----------+----------+
          |                    +------------+--------------+
          |                                 v
          +---------------------------- k = k + 1
                   (the warp waits here until its slowest lane is done)

### 19.7 Why this kernel is slow on uneven rows

- One long row makes the whole warp wait. Perf mode reproduces this with "skewed" matrices where 0.1% of the
  rows are 4096 long.
- The reads are uncoalesced. At the same `k`, lane 0 reads `data[row_start_0 + k]` and lane 1 reads
  `data[row_start_1 + k]`: the addresses are a whole row apart, not next to each other. That is why cuSPARSE beats
  this kernel on skewed rows (it splits a long row over several lanes), which is the fix the later chapters of the
  textbook introduce and this version deliberately does not do.

---

## 20. Triton ELL kernel loop and what num_elem means

Source: `kernel/triton/leetgpu/sparseMatrixVectorMultiplication/sparseMatrixVectorMultiplication_ell_v0.py`,
function `SpMV_ELL_kernel`, the loop `for i in range(0, num_elem):`.

Two questions: (1) what is `num_elem`, is it the number of rows of the original matrix? (2) in each `i`
iteration, does the entire warp (32 threads) work?

The textbook CUDA kernel that this file ports (the file contains it as a comment; there is no separate CUDA ELL
file yet):

```c
__global__ void SpMV_ELL(int num_rows, float *data, int *col_index, int num_elem, float *x, float *y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        for (int i = 0; i < num_elem; i++)
            dot += data[row + i*num_rows] * x[col_index[row + i*num_rows]];
        y[row] = dot;
    }
}
```

### 20.1 Question 1: what is num_elem?

No, it is not the number of rows. The kernel gets two separate numbers:

| Name | Meaning | In the 4x4 example |
|---|---|---|
| `num_rows` | how many rows the matrix has | 4 |
| `num_elem` | how many nonzeros the longest row has, taken over the whole matrix | 3 |

`dense_to_ell` computes it with `num_elem = int(nonzero.sum(dim=1).max())`: count the nonzeros in each row, then
take the biggest count.

Think of `num_elem` as the number of SLOTS per row. ELL gives every row exactly that many slots. A row with fewer
nonzeros fills its leftover slots with padding (`data = 0`, `col = 0`).

The 4x4 example:

             col: 0 1 2 3          nonzeros in row
     row 0  [ 3 0 1 0 ]                 2
     row 1  [ 0 0 0 0 ]                 0
     row 2  [ 0 2 4 1 ]                 3   <- longest, so num_elem = 3
     row 3  [ 1 0 0 1 ]                 2

ELL stores two tables. Each has `num_elem` lines (slots) and each line has `num_rows` entries, one per row
(`p0` marks padding):

                  row0  row1  row2  row3
     slot i=0 :   data   3     p0    2     1        col    0    p0    1     0
     slot i=1 :   data   1     p0    4     1        col    2    p0    2     3
     slot i=2 :   data  p0     p0    1    p0        col   p0    p0    3    p0

Row 1 is all padding. Rows 0 and 3 have padding in slot 2. Only row 2 uses all 3 slots.

### 20.2 The flat memory layout, and why the index is row + i*num_rows

The table is stored slot after slot: the first `num_rows` numbers are slot 0 of every row, then slot 1 of every
row, and so on.

     flat index:   0  1  2  3 | 4  5  6  7 | 8  9 10 11
     data      = [ 3  0  2  1 | 1  0  4  1 | 0  0  1  0 ]
                     slot 0   |    slot 1   |   slot 2
     col_index = [ 0  0  1  0 | 2  0  2  3 | 0  0  3  0 ]

     entry of (row r, slot i) lives at   r + i*num_rows
     e.g. row 2, slot 1  ->  2 + 1*4 = 6   ->  data[6] = 4   (the "4" in row 2)

`dense_to_ell` builds both tables with shape `(num_elem, M)`, so the flat index of `(row, slot i)` is
`row + i*M`, exactly the kernel's `row + i*num_rows`.

### 20.3 The kernel

```python
@triton.jit
def SpMV_ELL_kernel(num_rows, data, col_index, num_elem, x, y, counters,
                    BLOCK: tl.constexpr, DEBUG: tl.constexpr, COUNT: tl.constexpr):
    pid = tl.program_id(0)                                 # blockIdx.x
    row = pid * BLOCK + tl.arange(0, BLOCK)                # all lanes at once
    in_rows = row < num_rows                               # if (row < num_rows)

    dot = tl.zeros((BLOCK,), dtype=tl.float32)             # float dot = 0;
    for i in range(0, num_elem):                           # for (i = 0; i < num_elem; i++)
        offs = row + i * num_rows                          # consecutive lanes -> consecutive addresses
        v  = tl.load(data + offs, mask=in_rows, other=0.0)         # data[row + i*num_rows]
        c  = tl.load(col_index + offs, mask=in_rows, other=0)      # col_index[row + i*num_rows]
        xv = tl.load(x + c, mask=in_rows, other=0.0)               # x[col_index[...]]
        dot += v * xv
    tl.store(y + row, dot, mask=in_rows)                   # y[row] = dot;
```

(The counters, the debug prints and the `if COUNT` / `if DEBUG` blocks are left out here for readability.)

Defaults in this file: `BLOCK_DEFAULT = 128` and `NUM_WARPS = 4`, so a program is 4 warps = 128 threads = 128
consecutive rows, one row per thread. Each warp of 32 consecutive rows behaves exactly as described in 20.4. (The
CSR file defaults to BLOCK 32 = one warp, see section 19.)

### 20.4 Question 2: does the whole warp work in each i iteration?

Yes, all 32 lanes do real work. This is the main difference from the CSR kernel.

The mask is `in_rows`, NOT "is my row still going". It only switches off lanes past the end of the matrix, which
can only happen in the last, partly empty block.

- CSR: `active = elem < row_end` needs a different mask in every iteration, because rows have different lengths.
- ELL: every row has exactly `num_elem` slots, so every lane stays "active" in every iteration. The loop bound is
  a plain scalar and needs no per-lane mask.

Real debug output for the 4x4 example (BLOCK 4, `x = [1, 2, 3, 4]`):

    step i=0   offset [0 1 2 3]      data [3 0 2 1]   col [0 0 1 0]   x[col] [1 1 2 1]   dot [3  0  4  1]
    step i=1   offset [4 5 6 7]      data [1 0 4 1]   col [2 0 2 3]   x[col] [3 1 3 4]   dot [6  0 16  5]
    step i=2   offset [8 9 10 11]    data [0 0 1 0]   col [0 0 3 0]   x[col] [1 1 4 1]   dot [6  0 20  5]
    y = [6, 0, 20, 5]

Every lane loads something at every step. Lane 1 (the empty row) loads padding: `data = 0`, `col = 0`, so it
reads `x[0] = 1` and multiplies `0 x 1 = 0`. The lane is working, but doing a pointless multiply by zero.
(Compare with CSR, where an idle lane loads nothing and shows `x[col] = 0`; here it shows `x[col] = 1`, because
a padding entry really reads `x[0]`.)

Note that `x[0]` must be finite: `0 * inf = nan` would poison the dot product of a padded row.

### 20.5 A full warp, same row lengths as the CSR example in 19.4

`#` is a real nonzero, `p` is padding. One row has 7 nonzeros, so `num_elem = 7`.

    row lengths = 2 0 3 2 1 2 2 3 2 2 1 0 2 3 2 2 2 1 2 3 2 2 0 2 3 2 2 1 2 2 2 7
    num_elem = 7, slots = 32 x 7 = 224, real = 64, padding = 160

                lane: 0         1         2         3
                      01234567890123456789012345678901
    i=0  (29 real)    #p#########p##########p#########
    i=1  (25 real)    #p##p#####pp#####p####p####p####
    i=2  ( 6 real)    pp#pppp#ppppp#ppppp#pppp#pppppp#
    i=3  ( 1 real)    ppppppppppppppppppppppppppppppp#
    i=4  ( 1 real)    ppppppppppppppppppppppppppppppp#
    i=5  ( 1 real)    ppppppppppppppppppppppppppppppp#
    i=6  ( 1 real)    ppppppppppppppppppppppppppppppp#

    ELL efficiency = real / slots = 64 / 224 = 0.29   (the "ELL efficiency" of this file's counters)

All 32 lanes are busy at every `i`, but most of the work is padding. It still costs a memory read and an FMA.
The efficiency is the same 0.29 as the CSR picture in 19.4, but the waste is a different kind: in CSR it is idle
lanes with no memory traffic, in ELL it is real loads and multiplies by zero.

### 20.6 Why ELL is still fast: coalescing

At step `i`, lane `l` reads address `row0 + l + i*num_rows`. The 32 lanes read 32 neighbouring floats:

     data (flat):  ... | 96 97 98 99 ... 127 | ...        step i, block with row0 = 96
                          ^  ^  ^        ^
                        lane0 1  2  ...  31       one contiguous 128-byte chunk -> ONE memory transaction

In CSR the same step has the lanes reading addresses a whole row apart, which can take up to 32 transactions.
That is the speed advantage ELL buys with its padding.

### 20.7 Flow chart

            +--------------------------------------------+
            | row = pid*BLOCK + lane   (lane l = row r)  |
            | dot = 0                                    |
            +---------------------+----------------------+
                                  |
                                  v
                               i = 0
                                  |
           +----------------------v-------------------+
      +--->| i < num_elem ?   (same for all lanes)    |-- no --> y[row] = dot
      |    +----------------------+-------------------+
      |                           | yes
      |                           v
      |    +-----------------------------------------------------+
      |    | ALL lanes (mask only hides rows past num_rows):     |
      |    |   offs = row + i*num_rows   (neighbouring addrs)    |
      |    |   v  = data[offs]           <- coalesced            |
      |    |   c  = col_index[offs]      <- coalesced            |
      |    |   xv = x[c]                 <- gather               |
      |    |   dot += v * xv   (real slot: useful, padding: +0)  |
      |    +---------------------------+-------------------------+
      |                                v
      +------------------------- i = i + 1

### 20.8 Edge case: num_elem = 0

If `A` has no nonzeros at all, `num_elem = 0`, the loop never runs, and `y` is all zeros. Debug case 3 of the ELL
file (an all-zero 3x3) checks exactly this.

---

## 21. CSR versus ELL side by side

| | CSR (`..._csr_v0.py`, section 19) | ELL (`..._ell_v0.py`, section 20) |
|---|---|---|
| Loop bound | `longest` row of THIS block | `num_elem` = longest row of the WHOLE matrix |
| Loop variable meaning | `k`: the k-th nonzero of my own row | `i`: slot i of my row |
| Address of lane `l` | `row_start_l + k`, a whole row apart | `row + i*num_rows`, neighbours |
| Mask inside the loop | `elem < row_end`, differs per lane | only `row < num_rows` |
| Lanes doing loads each step | only the lanes whose rows are still going | all lanes |
| Kind of wasted work | idle lanes, no memory traffic | padding: real loads and multiplies by 0 |
| Memory access | uncoalesced | coalesced |
| One huge row hurts | its own block | EVERY row of the matrix |
| Extra storage | `row_ptr` (M + 1 ints) | padding up to `num_rows * num_elem` entries |
| Default BLOCK / warps | 32 / 1 | 128 / 4 |

In ELL one monster row makes the whole matrix `num_elem` slots deep, which is exactly the perf case where the ELL
kernel loses. In CSR the monster row only stalls its own block, but every step of that block is uncoalesced.

Both kernels compute the same `y`. For the 4x4 example:

    y = [3*x0 + 1*x2,  0,  2*x1 + 4*x2 + 1*x3,  1*x0 + 1*x3]   with x = [1, 2, 3, 4]  ->  y = [6, 0, 20, 5]

Run commands (the `jeff_triton` env has triton and torch):

    /home/jupyter/envs/jeff_triton/bin/python sparseMatrixVectorMultiplication_csr_v0.py [debug|test|perf|all]
    /home/jupyter/envs/jeff_triton/bin/python sparseMatrixVectorMultiplication_ell_v0.py [debug|test|perf|all]

### 21.1 Extra glossary for sections 19 to 21

| Term | Meaning |
|---|---|
| `longest` (CSR kernel) | the largest row length inside one program; the scalar bound of the `k` loop |
| `num_elem` (ELL kernel) | the largest row length in the whole matrix; the number of slots per row |
| slot | position `i` inside a row's padded list of entries (ELL) |
| padding | an ELL slot with no real nonzero: `data = 0`, `col = 0` |
| active (CSR kernel) | mask `elem < row_end`: this lane's row still has a nonzero at step `k` |
| ELL efficiency | real nonzeros / slots; 1.0 means no padding |
| predication / mask | a lane that is masked off still takes part in the instruction but issues no memory request |

---

## 22. The 32-row debug case: watching a full warp print

Both Triton files (`..._csr_v0.py` and `..._ell_v0.py`) have a debug case 4 that fills exactly one warp:
32 rows, `BLOCK = 32`, one program, so lane `l` is row `l`. The 4x4 cases of sections 19 and 20 are too small to
show the effect of a long row; this one is the picture of sections 19.4 and 20.5 as real printed output.

### 22.1 The matrix

Row lengths (lane 31 has the long row of 7, the others have 0 to 3):

    lane:     0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
    length:   2 0 3 2 1 2 2 3 2 2  1  0  2  3  2  2  2  1  2  3  2  2  0  2  3  2  2  1  2  2  2  7

It is built in the debug block of each file, so you can edit it:

```python
WARP_LENS = [2, 0, 3, 2, 1, 2, 2, 3, 2, 2, 1, 0, 2, 3, 2, 2, 2, 1, 2, 3, 2, 2, 0, 2, 3, 2, 2, 1, 2, 2, 2, 7]
warp_matrix = [[(r + c) % 3 + 1 if c < n else 0 for c in range(8)] for r, n in enumerate(WARP_LENS)]
# row r has WARP_LENS[r] nonzeros, in columns 0 .. len-1, with small integer values 1..3
# x = [1, 2, 3, 4, 5, 6, 7, 8]
```

Run it (it is the last case of the debug mode; the ELL file also runs its cases 2 and 3 first):

    cd kernel/triton/leetgpu/sparseMatrixVectorMultiplication
    /home/jupyter/envs/jeff_triton/bin/python sparseMatrixVectorMultiplication_csr_v0.py debug
    /home/jupyter/envs/jeff_triton/bin/python sparseMatrixVectorMultiplication_ell_v0.py debug

Both finish with `debug: ALL PASS`: `y` equals `A @ x` exactly, and every counter equals the model computed from
the matrix. `tl.device_print` prints a 32-wide vector in lines of about 24 numbers, so each vector wraps over two
lines.

Expected `y` for both formats:

    y = [5, 0, 11, 5, 2, 5, 5, 11, 5, 5, 2, 0, 5, 11, 5, 5, 8, 3, 5, 11, 5, 5, 0, 5, 14, 8, 5, 1, 8, 5, 5, 54]

### 22.2 CSR output: which lanes are active in each step

    longest row (steps): 7

    step k   active (1/0), lanes 0..31                          active lanes
    k=0      1 0 1 1 1 1 1 1 1 1 1 0 1 1 1 1 1 1 1 1 1 1 0 1 1 1 1 1 1 1 1 1       29
    k=1      1 0 1 1 0 1 1 1 1 1 0 0 1 1 1 1 1 0 1 1 1 1 0 1 1 1 1 0 1 1 1 1       25
    k=2      0 0 1 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 1 0 0 0 0 0 0 1        6
    k=3      0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1        1
    k=4      (same: only lane 31)                                                    1
    k=5      (same: only lane 31)                                                    1
    k=6      (same: only lane 31)                                                    1

Reading it: at `k=0` the zeros are exactly the empty rows (lanes 1, 11 and 22). At `k=3..6` only lane 31 is
alive, the other 31 lanes idle. Counters printed at the end:

    programs 1, rows 32, row_ptr loads 64, elems (FMAs) 64, lockstep steps 7,
    lane-slots issued 224, idle lane-slots 160, y stores 32

    lane utilisation = 64 / 224 = 0.29

Look at the `elem` vector too (the address each lane reads in `data`). At `k=0` it starts

    elem = [ 0  2  2  5  7  8 10 12 15 17 19 20 20 22 25 27 ... ]

The lanes read addresses that jump by the row lengths: this is the uncoalesced access of section 7. (Lane 1
shows `2`, the same as lane 2, because its row is empty: its mask is 0 so it loads nothing.)

### 22.3 ELL output: every lane works in every step

    num_elem = 7

    step i   offset row + i*rows, lanes 0..31
    i=0      0  1  2  3  4  5  6  ... 31
    i=1      32 33 34 35 36 37 38 ... 63
    i=2      64 65 66 67 68 69 70 ... 95
    i=3      96 97 98 99 ... 127            (and so on, 128, 160, 192 ... for i = 4, 5, 6)

The offsets of one step are 32 consecutive numbers: perfectly coalesced, one contiguous 128-byte chunk per
step. Compare with the jumping `elem` of CSR above.

The `data[offset]` vector shows the padding. At `i=0` it is the first nonzero of each row, with a `0` for each
empty row (lanes 1, 11, 22). At `i=3` (and 4, 5, 6) it is all zeros except the last lane:

    i=3  data[offset]     = [0. 0. 0. 0. 0. 0. ... 0. 0.  <lane 31: nonzero>]
         col_index[offset] = [0 0 0 0 0 0 ... 0 0  3]        (lane 31 reads x[3]; the others read x[0] with data 0)

All 32 lanes still load and multiply, but 31 of them multiply by zero. Counters printed at the end:

    programs 1, rows 32, loop steps 7, slots 224, real nonzeros 64, padding slots 160, y stores 32

    ELL efficiency = 64 / 224 = 0.29

### 22.4 What the two outputs prove

| | CSR (case 4) | ELL (case 4) |
|---|---|---|
| Steps | 7 (`longest` of the block) | 7 (`num_elem` of the matrix) |
| Slots issued | 224 | 224 |
| Useful | 64 (the `active` lanes) | 64 (the real nonzeros) |
| Wasted | 160 idle lane-slots, no memory traffic | 160 padding slots, real loads and FMAs on zeros |
| Address vector of one step | jumps (`0 2 2 5 7 8 ...`) | consecutive (`32 33 34 ...`) |

Here both formats waste the same 160 slots because one block holds the whole matrix, so `longest` equals
`num_elem`. They differ as soon as the matrix has more than one block: CSR pays only the longest row of each
block, ELL pays the longest row of the whole matrix for every block (section 21).

---

## 23. CUDA ELL kernel and the dense to ELL conversion

File: `kernel/cuda/leetgpu/sparseMatrixVectorMultiplication/sparseMatrixVectorMultiplication_ell_v0.cu`
(551 lines, ONE file, plain arrays only: no structs, no `run()`, no buffers object, no timing helper).

This is the CUDA twin of the Triton ELL file of section 20. The ELL layout (slots, padding, `row + i*num_rows`)
is explained there; this section is about the CUDA code.

### 23.1 The problem and the entry point

LeetGPU entry point (the same signature as the CSR version of section 8):

```c
extern "C" void solve(const float* A, const float* x, float* y, int M, int N, int nnz);
```

`A` is assumed to arrive DENSE (row-major, M x N, mostly zeros), `x` has N floats, `y` has M floats, all on the
device. As in section 1, this is an assumption: I could not open the LeetGPU page from this machine, so check it
against the real challenge. The whole `solve()` design (convert, then multiply) depends on it. `nnz` is not
needed, because `num_elem` (the longest row) is found from `A` itself.

### 23.2 The kernel: the textbook SpMV_ELL, line for line

The pseudo-code from the textbook ("A SpMV/ELL Kernel (CUDA)"):

```c
__global__ void SpMV_ELL(int num_rows, float *data, int *col_index, int num_elem, float *x, float *y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        for (int i = 0; i < num_elem; i++)
            dot += data[row + i*num_rows] * x[col_index[row + i*num_rows]];
        y[row] = dot;
    }
}
```

The file's kernel is the same arithmetic. Added: `const` qualifiers, two compile-time flags, one extra pointer for
the counters, and the debug and counter code (all compiled out when the flag is false):

```c
__device__ int g_debug_block;    // DEBUG prints only this block (blocks run concurrently, printing all would interleave)

template <bool DEBUG, bool COUNT>
__global__ void SpMV_ELL(int num_rows, const float *data, const int *col_index, int num_elem,
                         const float *x, float *y, unsigned long long *counters) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;       // one thread per row
    if (row < num_rows) {
        float dot = 0;
        int real = 0;                                      // tally of real nonzeros (dead code unless COUNT)
        const bool show = DEBUG && blockIdx.x == g_debug_block;
        if constexpr (DEBUG)
            if (show) printf("  block %d thread %d: row %d  (%d slots to walk)\n", blockIdx.x, threadIdx.x, row, num_elem);

        for (int i = 0; i < num_elem; i++) {
            dot += data[row + i * num_rows] * x[col_index[row + i * num_rows]];
            if constexpr (COUNT) real += data[row + i * num_rows] != 0.0f;   // padding has data 0
            if constexpr (DEBUG)
                if (show) printf("    row %d slot %d: offset %d  data=%g * x[col_index=%d]=%g  -> dot=%g\n", row, i,
                                 row + i * num_rows, data[row + i * num_rows], col_index[row + i * num_rows],
                                 x[col_index[row + i * num_rows]], dot);
        }
        y[row] = dot;
        if constexpr (DEBUG) if (show) printf("  row %d done: y[%d] = %g\n", row, row, dot);

        if constexpr (COUNT) {                             // warp-wide tallies; the first active lane adds them
            unsigned mask = __activemask();                // the lanes with row < num_rows
            int total_real = __reduce_add_sync(mask, real);
            if ((threadIdx.x & 31) == __ffs(mask) - 1) {
                unsigned long long rows = __popc(mask);
                unsigned long long slots = rows * num_elem;
                atomicAdd(&counters[0], 1ull);                          // warps
                atomicAdd(&counters[1], rows);                          // rows
                atomicAdd(&counters[2], (unsigned long long)num_elem);  // loop steps (one warp = num_elem steps)
                atomicAdd(&counters[3], slots);                         // slots
                atomicAdd(&counters[4], (unsigned long long)total_real);// real nonzeros
                atomicAdd(&counters[5], slots - total_real);            // padding slots
                atomicAdd(&counters[6], rows);                          // y stores
            }
        }
    }
}
```

Why the flags are template parameters and not runtime arguments: a runtime `debug` flag keeps the printf code in
the timed kernel, which costs registers and local memory and made a similar kernel about 2x slower (section 15).
With `template <bool DEBUG, bool COUNT>` the timed kernel `SpMV_ELL<false, false>` has none of it: 34 registers, no
spills. The DEBUG variant uses 40 registers and a 48 byte stack (printf), and nobody times it.

Why the debug printf tests `show` (a block-uniform condition) and not a lane condition: all 32 lanes of a warp
reach the same printf statement together, so they print in lane order, one group of lines per step `i`. If the
printf sat inside a divergent branch, the lines would come out in branch order instead.

### 23.3 What every thread does, step by step (the 4x4 example)

Row lengths `2 0 3 2`, so `num_elem = 3`, `num_rows = 4`. `x = [1, 2, 3, 4]`.

    thread (row)   i=0                       i=1                       i=2                       y
    0              data[0]=3  x[0]=1 -> 3    data[4]=1  x[2]=3 -> 6    data[8]=0  x[0]=1 -> 6    6
    1              data[1]=0  x[0]=1 -> 0    data[5]=0  x[0]=1 -> 0    data[9]=0  x[0]=1 -> 0    0
    2              data[2]=2  x[1]=2 -> 4    data[6]=4  x[2]=3 -> 16   data[10]=1 x[3]=4 -> 20   20
    3              data[3]=1  x[0]=1 -> 1    data[7]=1  x[3]=4 -> 5    data[11]=0 x[0]=1 -> 5    5

The offsets of one column of this table are 0 1 2 3, then 4 5 6 7, then 8 9 10 11: at each step the 4 threads read
4 neighbouring floats (the coalescing of section 20.6). The zeros are padding: thread 1 multiplies zero by `x[0]`
three times, thread 0 and thread 3 once.

### 23.4 solve(): converting the dense A into ELL on the GPU

`solve()` runs four launches in this order:

    1. cudaMemcpyToSymbol(g_num_elem, 0)            reset the "longest row" cell
    2. dense_to_ell<false>   one warp per row       count nonzeros of each row, atomicMax -> g_num_elem
    3. cudaMemcpyFromSymbol(num_elem)               THE ONE HOST SYNC: the tables must be sized num_elem x M
       workspace regrow (only if bigger) + cudaMemset(0)      the zero fill IS the padding
    4. dense_to_ell<true>    one warp per row       write the nonzeros: data[slot*M + row], col_index[slot*M + row]
    5. SpMV_ELL<false,false> one thread per row     the textbook kernel
    (a cudaDeviceSynchronize at the end)

Flow chart:

        dense A (M x N, device)
              |
              v
     +-------------------------------+
     | dense_to_ell<false>           |   warp w owns row w; lanes walk the row 32 columns at a time
     |   count nonzeros per row      |
     |   atomicMax(g_num_elem, count)|
     +---------------+---------------+
                     |
                     v
     +-------------------------------+
     | host: read g_num_elem         |   the only sync; num_elem = the longest row
     | size tables: M * num_elem     |   col_index (ints) then data (floats), one workspace
     | cudaMemset(workspace, 0)      |   padding = data 0, column 0
     +---------------+---------------+
                     |
                     v
     +-------------------------------+
     | dense_to_ell<true>            |   same walk, now writes at slot*M + row
     +---------------+---------------+
                     |
                     v
     +-------------------------------+
     | SpMV_ELL<false,false>         |   y[row] = sum over i of data[row+i*M] * x[col_index[row+i*M]]
     +-------------------------------+

The conversion kernel:

```c
__device__ int g_num_elem;                                  // longest row, written by dense_to_ell<false>

template <bool FILL>
__global__ void dense_to_ell(const float *A, int M, int N, float *data, int *col_index) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;     // one warp per row
    int lane = threadIdx.x & 31;
    if (row >= M) return;                                       // the whole warp leaves together
    int count = 0;                                              // nonzeros of this row seen so far = next free slot
    for (int base = 0; base < N; base += 32) {
        int col = base + lane;
        float v = col < N ? A[(size_t)row * N + col] : 0.0f;
        unsigned nonzero = __ballot_sync(0xffffffffu, v != 0.0f);   // bit i = lane i holds a nonzero
        if (FILL && v != 0.0f) {
            int slot = count + __popc(nonzero & ((1u << lane) - 1));    // nonzeros of the lanes below me
            data[(size_t)slot * M + row] = v;                   // scattered writes, but only the conversion pays
            col_index[(size_t)slot * M + row] = col;
        }
        count += __popc(nonzero);
    }
    if (!FILL && lane == 0) atomicMax(&g_num_elem, count);
}
```

### 23.5 The ballot and popcount trick, with a worked example

A warp reads 32 consecutive columns of one row at a time (a coalesced read of `A`). `__ballot_sync` returns one
32-bit word with bit `i` set when lane `i` holds a nonzero. Two popcounts then give everything needed without any
atomics:

    popc(ballot)                          = nonzeros in this 32-column chunk   (added to `count`)
    popc(ballot & ((1 << lane) - 1))      = nonzeros held by the lanes BELOW me = my slot among them

Shown with 8 lanes instead of 32. The chunk of the row is `[0 3 0 0 5 0 7 0]`, and `count = 0` before it:

    lane:            0  1  2  3  4  5  6  7
    v:               0  3  0  0  5  0  7  0
    nonzero bit:     0  1  0  0  1  0  1  0      ballot = 0b01010010   popc = 3

    lane 1: below = ballot & 0b00000001 = 0b00000000   popc 0  ->  slot count + 0 = 0
    lane 4: below = ballot & 0b00001111 = 0b00000010   popc 1  ->  slot count + 1 = 1
    lane 6: below = ballot & 0b00111111 = 0b00010010   popc 2  ->  slot count + 2 = 2
    count = count + 3     (the next chunk of this row starts at slot 3)

So the nonzeros keep their left-to-right order inside the row, which is what the ELL slot order requires.

On the 4x4 example, row 2 is `[0 2 4 1]`: the nonzeros are in columns 1, 2, 3, so slots 0, 1, 2, written to
`data[0*4 + 2] = 2`, `data[1*4 + 2] = 4`, `data[2*4 + 2] = 1` (flat positions 2, 6, 10), exactly the table of
section 20.2.

Why the first pass is needed at all: the table has `num_elem` lines of `M` entries, so nobody can allocate it before
the longest row is known. That is also why `solve()` has one host sync (reading `g_num_elem`); it costs a few
microseconds. Without the sync the table would have to be sized for the worst case, `M * N` entries, which is the
dense matrix again.

### 23.6 Workspace, padding and the edge cases

- **Workspace.** `cudaMalloc` and `cudaFree` cost about 5 ms each on this GPU (measured while writing the CSR
  version), more than all the kernels together. So `solve()` keeps ONE static workspace (col_index, then data)
  alive between calls and only regrows it for a bigger problem.
- **Padding.** The `cudaMemset(workspace, 0, ...)` makes every padded entry `data = 0`, `col_index = 0`. It must run
  on every call, because the workspace still holds the previous problem. (Planted-bug check: removing it made the
  test run abort with a CUDA error, because fresh or stale `col_index` garbage was used to index `x`.)
- **num_elem = 0 (an all-zero A).** The tables would have zero entries, so the code keeps one dummy entry. The kernel
  loop never runs and `y` is all zeros (debug case 3).
- **x[0] must be finite.** A padded entry reads `x[0]` and multiplies it by 0; `0 * inf` is `nan`.
- **Limit.** The kernel indexes with `int`, as the pseudo-code does, so `num_rows * num_elem` must stay below 2^31.
  That is fine for LeetGPU-sized inputs. It is also why the skewed perf matrix (section 25) has 65536 rows: 1M rows
  with 4096 slots would be 4.3 billion entries.

---

## 24. CUDA ELL debug output, counters, tests and planted bugs

Same tooling as the CSR files, same modes: `debug | test | perf | all`.

### 24.1 The perf counters and their closed-form model

Seven software tallies in a plain `unsigned long long[7]`, counted inside `SpMV_ELL<false, true>`; the first active
lane of each warp adds the warp's totals, so there is one atomic per counter per warp.

| # | Counter | Meaning | Expected value (no kernel involved) |
|---|---|---|---|
| 0 | warps | warps that had at least one real row | `ceil(M / W)` |
| 1 | rows | rows processed | `M` |
| 2 | loop steps | `num_elem` steps for each warp | `warps * num_elem` |
| 3 | slots | one data load, one col_index load, one x gather and one FMA each | `M * num_elem` |
| 4 | real nonzeros | slots whose `data != 0` | `nnz` |
| 5 | padding slots | wasted slots | `slots - nnz` |
| 6 | y stores | writes of `y` | `M` |

`W = min(block, 32)`: a "warp" is the 32 consecutive rows of a block, or all rows of a block smaller than 32 (debug
mode uses blocks of 4).

    ELL efficiency = real nonzeros / slots      (1.0 means no padding at all)

The model is a few lines (`expected_counters(M, nnz, num_elem, block, want)`); every debug, test and perf run checks
the kernel's tallies against it.

Worked values:

| Case | warps | rows | steps | slots | real | padding | stores | efficiency |
|---|---|---|---|---|---|---|---|---|
| 4x4 textbook (block 4) | 1 | 4 | 3 | 12 | 7 | 5 | 4 | 0.58 |
| ragged 6x5 (block 4, lengths 1 2 0 1 and 1 5) | 2 | 6 | 10 | 30 | 10 | 20 | 6 | 0.33 |
| all zero 3x3 | 1 | 3 | 0 | 0 | 0 | 0 | 3 | n/a |
| full warp 32x8 (block 32) | 1 | 32 | 7 | 224 | 64 | 160 | 32 | 0.29 |

### 24.2 Debug mode: four cases

    1. textbook 4x4        one block, an empty row, row lengths 2 0 3 2, num_elem 3
    2. ragged 6x5          block 4: block 1 has only 2 real rows, and a long row 5 (lengths 1 2 0 1 | 1 5)
    3. all-zero 3x3        nnz = 0, num_elem = 0: the loop never runs, y must be all zeros
    4. full warp 32x8      block 32, lane 31 has 7 nonzeros, the rest 0 to 3: 64 real + 160 padding

For each case the program prints the ELL tables (one line per slot, one column per matrix row), then every
thread's work, then compares `y` with the CPU and the counters with the model. Real output of case 1:

    num_elem = 3   (table rows = slots i, table columns = matrix rows)
    slot 0: data = 3 0 2 1   col_index = 0 0 1 0
    slot 1: data = 1 0 4 1   col_index = 2 0 2 3
    slot 2: data = 0 0 1 0   col_index = 0 0 3 0
    x = [ 1 2 3 4 ]
      block 0 thread 0: row 0  (3 slots to walk)
      ... (threads 1, 2, 3)
        row 0 slot 0: offset 0  data=3 * x[col_index=0]=1  -> dot=3
        row 1 slot 0: offset 1  data=0 * x[col_index=0]=1  -> dot=0
        row 2 slot 0: offset 2  data=2 * x[col_index=1]=2  -> dot=4
        row 3 slot 0: offset 3  data=1 * x[col_index=0]=1  -> dot=1
        row 0 slot 1: offset 4  data=1 * x[col_index=2]=3  -> dot=6
        ...
        row 2 slot 2: offset 10  data=1 * x[col_index=3]=4  -> dot=20
        row 3 slot 2: offset 11  data=0 * x[col_index=0]=1  -> dot=5
      row 2 done: y[2] = 20
        y         = [ 6 0 20 5 ]
        reference = [ 6 0 20 5 ]

Read it the same way as section 20.4: the four lines of one slot are one step `i` of the warp, the `offset` column is
`0 1 2 3` then `4 5 6 7` (neighbours, coalesced), and row 1 prints `data=0` at every step because it is pure padding.

Case 4 (the full warp) prints the 7 slot lines of the table, where the last 4 lines are all zeros except the final
lane (the padding picture of section 20.5):

    slot 0: data = 1 0 3 1 2 3 1 2 3 1 2 0 1 2 3 1 2 3 1 2 3 1 0 3 1 2 3 1 2 3 1 2   col_index = 0 0 0 0 ...
    slot 3: data = 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2   col_index = ... 0 3
    slot 6: data = 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2   col_index = ... 0 6

    y = [5 0 11 5 2 5 5 11 5 5 2 0 5 11 5 5 8 3 5 11 5 5 0 5 14 8 5 1 8 5 5 54]     (the same y as the Triton case 4)

One block at a time: blocks run concurrently, so printing them together interleaved the lines (block 1 printed before
block 0 in a first version). The debug launch therefore runs once per block, setting `g_debug_block` with
`cudaMemcpyToSymbol` before each launch, with a `cudaDeviceSynchronize` in between (which also flushes the device
printf buffer). `g_debug_block` is only read in the DEBUG path, so no kernel signature or timed launch changed.
`y` and the counters are then produced by a separate `SpMV_ELL<false, true>` launch.

### 24.3 Test mode: 308 cases

    4 block sizes (32, 64, 128, 256)
    x 11 shapes   1x1, 1x50, 2x7, 31x31, 32x32, 33x40, 127x90, 129x5, 300x300, 1000x64, 50x1000
                  (ragged last blocks, thin and wide)
    x 7 row patterns   empty, 2% dense, 30% dense, 100% dense, one long row, single nonzero, diagonal
    = 308 cases

For each case:

1. the kernel `SpMV_ELL<false, false>` (the exact kernel perf mode times) must give `y` equal to a double precision CPU
   reference with exact equality (all values are small integers, so float sums are exact);
2. a canary of 64 floats after `y`, filled with NaN, must still be NaN (no thread wrote past the end);
3. `SpMV_ELL<false, true>` must give the same `y` and counters equal to the model;
4. on block 128, the full `solve()` path with the dense `A` must also give the exact `y`.

### 24.4 Planted bugs: do the tests actually catch mistakes?

Five one-line bugs were planted in throwaway copies of the file; each was caught.

| Planted bug | What the test did |
|---|---|
| `data[row + i]` instead of `row + i*num_rows` (wrong stride) | `y` wrong, SOME CHECKS FAILED |
| loop `i < num_elem - 1` (one slot short) | `y` wrong, SOME CHECKS FAILED |
| guard `row <= num_rows` (one thread too many) | caught: first reported failure is the counters (`rows` and the others are off) |
| slot mask `(1u << lane)` instead of `(1u << lane) - 1` in `dense_to_ell` | `solve()` result wrong, SOME CHECKS FAILED |
| `cudaMemset` of the padding removed | the run aborted with a CUDA error (garbage `col_index` used to index `x`) |

---

## 25. CUDA ELL results, comparison with CSR and Triton, and how to run

All numbers: NVIDIA GB200 (152 SMs), `nvcc -O3 -std=c++17 -lineinfo -arch=sm_100`, from `run_log_all_ell_v0.txt`
(same folder as the `.cu`). Timings on this GPU are noisy (up to about 2x between runs); read the shape of the
tables, not the exact digits. Every perf case first checks `y` against an exact CPU reference ("correct"), and the
counters match the model in every case.

### 25.1 ELL kernel, time in ms per launch (average of 30 runs after 10 warm-up runs)

| Matrix | rows | num_elem | ELL efficiency | block 32 | block 64 | block 128 | block 256 |
|---|---|---|---|---|---|---|---|
| uniform, avg row 4 | 1M | 8 | 0.50 | 0.023 | 0.021 | 0.021 | 0.021 |
| uniform, avg row 16 | 1M | 32 | 0.50 | 0.072 | 0.070 | 0.070 | 0.071 |
| uniform, avg row 64 | 1M | 128 | 0.50 | 0.278 | 0.265 | 0.265 | 0.264 |
| skewed: 0.1% of rows have 1024 | 65536 | 1024 | 0.02 | 0.214 | 0.217 | 0.214 | 0.214 |
| LeetGPU-sized 10000 x 10000, 5% dense | 10000 | 1000 | 0.50 | 0.107 | 0.100 | 0.098 | 0.098 |

Other columns of the same log (block 128): about 5.1, 5.8, 6.1, 3.8 and 1.2 TB/s nominal bandwidth; real GFLOP/s
409, 479, 506, 10 and 103; 34 registers; occupancy 50% at block 32 and 75% at the other block sizes. The block size
barely matters (every thread does the same amount of work), so 128 is the default (`ELL_BLOCK`).

Reading the table:

- Uniform rows in [0, 2*avg] have a longest row of about 2*avg, so `num_elem` is about twice the average and the ELL
  efficiency is 0.50: half of all slots are padding.
- The skewed matrix is the weakness in one line: 0.1% long rows make EVERY row 1024 slots deep, and the efficiency is
  0.02 (98% of the work is padding). Only 65536 rows are used because 1M rows would need 4.3 billion entries (more
  than an `int` index, and a 34 GB table).
- The bandwidth figures count 12 bytes per slot (data, col_index and the x gather) plus 4 per row, padding included.
  `x` is cached in L2, so values above the real DRAM rate are nominal, not DRAM traffic.

### 25.2 ELL against the CUDA CSR file, block 128, 1M-row uniform matrices

| Matrix | ELL (ms) | CSR (ms, `..._csr_v0.cu` log) |
|---|---|---|
| avg row 4 | 0.021 | 0.023 |
| avg row 16 | 0.070 | 0.245 |
| avg row 64 | 0.265 | 0.868 |
| 10000 x 10000, 5% dense | 0.098 | 0.220 |
| `solve()` end to end, dense 10000 x 10000 | 0.538 | 2.621 |

ELL wins by about 2x to 3.5x at the larger row lengths even though half its slots are padding: its loads are
coalesced and every lane is busy, while the CSR kernel's lanes read a row apart and wait for the longest row of
the warp (sections 19 and 20). At average row 4 there is almost no work, and the two are even. The two logs use
similar but not identical random matrices, and CSR timings vary up to 2x between runs, so treat the ratios as
rough. The skewed matrices are not comparable (CSR: 1M rows with 4096-long rows; ELL: 65536 rows with 1024).

The ELL `solve()` is also about 5x faster end to end in this measurement. The CSR `solve()` needs a prefix scan between
its two conversion passes; the ELL one needs only a one-word `atomicMax` and a host read.

### 25.3 CUDA ELL versus Triton ELL

| | CUDA (`sparseMatrixVectorMultiplication_ell_v0.cu`) | Triton (`..._ell_v0.py`, section 20) |
|---|---|---|
| Row to hardware | thread `row = blockIdx.x*blockDim.x + threadIdx.x` | lane of `row = pid*BLOCK + tl.arange(0, BLOCK)` |
| `if (row < num_rows)` | one `if` around the whole body | a mask on every load and on the store |
| Loop | `for (int i = 0; i < num_elem; i++)` | `for i in range(0, num_elem)` (a scalar bound, nothing to change) |
| Default block | 128 threads (`ELL_BLOCK`) | `BLOCK_DEFAULT = 128`, `NUM_WARPS = 4` |
| Dense to ELL | GPU kernel, one warp per row, `__ballot_sync` + `__popc` | torch ops (`nonzero`, `cumsum`) |
| Debug output | `printf`, one block at a time, in lane order | `tl.device_print` of whole vectors (CPU interpreter) |
| Compile-time flags | `template <bool DEBUG, bool COUNT>` | `DEBUG: tl.constexpr, COUNT: tl.constexpr` |
| Counter 0 | warps | programs |
| Counter 2 | loop steps = warps * num_elem | loop steps = programs * num_elem |
| Other counters | slots, real, padding, y stores, rows: identical definitions | identical |

### 25.4 Lessons from this file

1. **Keep the kernel the textbook kernel.** Everything else (flags, counters, conversion) is outside it or compiled out.
2. **Compile-time flags for debug and counters.** A runtime flag would put the printf code in the timed kernel.
3. **One block at a time for debug printf**, otherwise concurrent blocks interleave their lines.
4. **One host sync is the price of ELL.** The table size depends on the longest row, which is known only after a first
   pass over `A`.
5. **The padding must be rewritten on every call** when the workspace is reused.
6. **ELL is a bet on regular rows.** It was 2x to 3.5x faster than CSR on uniform rows and loses badly when one row is
   much longer than the rest (efficiency 0.02).
7. **Test exactly.** Small integer values make float sums exact, so equality (not a tolerance) is the check, and a
   NaN canary after `y` catches out-of-bounds writes.

### 25.5 Build and run

```
export PATH=/home/jupyter/envs/jeff_triton/bin:$PATH
cd kernel/cuda/leetgpu/sparseMatrixVectorMultiplication
nvcc -O3 -std=c++17 -lineinfo -arch=sm_100 -o sparseMatrixVectorMultiplication_ell_v0 sparseMatrixVectorMultiplication_ell_v0.cu
./sparseMatrixVectorMultiplication_ell_v0 [debug|test|perf|all]        # default: all
```

Expected last lines: `debug: ALL PASS`, `test: 308 cases, ALL PASS`, `perf: ALL CORRECT`.

### 25.6 Extra glossary for sections 23 to 25

| Term | Meaning |
|---|---|
| `g_num_elem` | `__device__ int` holding the longest row; written by `dense_to_ell<false>` with `atomicMax`, read once by the host |
| `g_debug_block` | `__device__ int`: the only block whose DEBUG printf is active in the current launch |
| `dense_to_ell<FILL>` | one warp per row; `FILL = false` counts (finds `num_elem`), `FILL = true` writes the tables |
| workspace | one static device buffer (col_index, then data) reused between `solve()` calls |
| warp (counter 0) | the 32 consecutive rows of a block (or all rows of a block smaller than 32) |
| ELL efficiency | real nonzeros / slots; 0.50 for uniform rows in [0, 2*avg], 0.02 for the skewed matrix |
| planted bug | a deliberate one-line mistake in a copy of the file, used to check that the tests fail |

#endif