//method0
/*
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>

#define DIV_UP(n, x) (((n) + (x) - 1) / (x))

const int BLOCK_SIZE_M = 64;
const int BLOCK_SIZE_N = 64;
const int BLOCK_SIZE_K = 64;
const int THREAD_SIZE_M = 8;
const int THREAD_SIZE_N = 8;

typedef struct __align__(8) {
    half x, y, z, w;
} half4_t;

__device__ __inline__ half4_t load_half4(const half* ptr) {
    return *reinterpret_cast<const half4_t*>(ptr);
}

__device__ __inline__ void store_half4(half* ptr, const half4_t &v) {
    *reinterpret_cast<half4_t*>(ptr) = v;
}


template <const int BLOCK_SIZE_M, const int BLOCK_SIZE_N, const int BLOCK_SIZE_K, const int THREAD_SIZE_M, const int THREAD_SIZE_N>
__global__ void halfKernelMM(const half* matrix_a, const half* matrix_b, half* matrix_c, int M, int N, int K, float alpha, float beta) {
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int thread_blocks_m = BLOCK_SIZE_M / THREAD_SIZE_M;
    const int thread_blocks_n = BLOCK_SIZE_N / THREAD_SIZE_N;

    const int thread_nums = thread_blocks_m * thread_blocks_n;

    const int ldg_a_num = (BLOCK_SIZE_M * BLOCK_SIZE_K / thread_nums / 4);
    const int ldg_b_num = (BLOCK_SIZE_N * BLOCK_SIZE_K / thread_nums / 4);

    int A_TILE_COL = (tid % (BLOCK_SIZE_K / 4)) * 4;
    int A_TILE_ROW = tid / (BLOCK_SIZE_K / 4);
    int A_TILE_ROW_STRIDE = BLOCK_SIZE_M;
    if (ldg_a_num > 0) {
        A_TILE_ROW_STRIDE /= ldg_a_num;
    }

    int B_TILE_COL = (tid % (BLOCK_SIZE_N / 4)) * 4;
    int B_TILE_ROW = tid / (BLOCK_SIZE_N / 4);
    int B_TILE_ROW_STRIDE = BLOCK_SIZE_K;
    //this is the bug
    if (ldg_a_num > 0) {
        A_TILE_ROW_STRIDE /= ldg_a_num;
    }

    extern __shared__ half sm_mem[];
    half* sm_A_matrix = sm_mem;
    half* sm_B_matrix = sm_mem + (size_t)BLOCK_SIZE_K * BLOCK_SIZE_M;

    auto SM_A = [&](int row_k, int col_m)->half& {
        return sm_A_matrix[(size_t)row_k * BLOCK_SIZE_M + col_m];
    };

    auto SM_B = [&](int row_k, int col_n)->half& {
        return sm_B_matrix[(size_t)row_k * BLOCK_SIZE_N + col_n];
    };

    const int LRG = 16;
    half ldg_a_reg[LRG];

    float reg_a[THREAD_SIZE_M];
    float reg_b[THREAD_SIZE_N];

    const half* base_A = matrix_a + (size_t)by * BLOCK_SIZE_M * (size_t)K;
    const half* base_B = matrix_b + (size_t)bx * BLOCK_SIZE_N;
    half* base_C = matrix_c + (size_t)by * BLOCK_SIZE_M * (size_t)N + (size_t)bx * BLOCK_SIZE_N;

    float sum[THREAD_SIZE_M][THREAD_SIZE_N];
    #pragma unroll
    for (int i=0; i<THREAD_SIZE_M; ++i) {
        //for (int j=0; j<THREAD_SIZE_M; ++j) {
        for (int j=0; j<THREAD_SIZE_N; ++j) {
            sum[i][j] = 0.0f;
        }
    }

    for (int bk=0; bk<K; bk += BLOCK_SIZE_K) {
        #pragma unroll
        for (int i=0; i<BLOCK_SIZE_M; i+= A_TILE_ROW_STRIDE) {
                int ldg_index = i / A_TILE_ROW_STRIDE;
                int a_row = i + A_TILE_ROW;
                //int a_col = A_TILE_ROW;
                int a_col = A_TILE_COL;
                int global_row = by * BLOCK_SIZE_M + a_row;
                int global_col = bk + a_col;

            if (global_row < M) {
                if (a_col+3<BLOCK_SIZE_K && (global_col+3) < K) {
                    const half* gptr = base_A + (size_t)a_row * (size_t)K + (size_t)a_col;
                    half4_t v = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f), __float2half(0.0f) };

                    if ((global_col + 3) < K) {
                                v = load_half4(gptr);
                    }

                    SM_A(a_col+0, a_row) = v.x;
                    SM_A(a_col+1, a_row) = v.y;
                    SM_A(a_col+2, a_row) = v.z;
                    SM_A(a_col+3, a_row) = v.w;
                } else {
                    for (int vv=0; vv<4; ++vv) {
                        int gc = bk + a_col + vv;
                        half val = __float2half(0.0f);
                        if (gc<K) {
                            val = base_A[(size_t)a_row * (size_t)K + (size_t)(a_col + vv)];
                        }
                        SM_A(a_col+vv, a_row) = val;
                    }
                }
            } else {
                for (int vv=0; vv<4; ++vv) {
                    SM_A(a_col+vv, a_row) = __float2half(0.0f);
                }
            }
        }
        

        #pragma unroll
        for (int i=0; i<BLOCK_SIZE_K; i+= B_TILE_ROW_STRIDE) {
            int b_row = i + B_TILE_ROW;
            int b_col = B_TILE_COL;
            int global_row = bk +b_row;
            int global_col_base = bx * BLOCK_SIZE_N + b_col;

            if (global_row < K) {
                if (global_col_base + 3 < N) {
                    const half* gptr = base_B + (size_t)b_row * (size_t)N + (size_t)b_col;
                    half4_t v = load_half4(gptr);

                    SM_B(b_row, b_col+0) = v.x;
                    SM_B(b_row, b_col+1) = v.y;
                    SM_B(b_row, b_col+2) = v.z;
                    SM_B(b_row, b_col+3) = v.w;
                } else {
                    for (int vv=0; vv<4; ++vv) {
                        int gc = bx * BLOCK_SIZE_N + b_col + vv;
                        half val = __float2half(0.0f);
                        if (gc<N) {
                            val = base_B[(size_t)b_row * (size_t)N + (size_t)(b_col+vv)];
                        }
                        SM_B(b_row, b_col+vv) = val;
                    }
                }
            } else {
                for (int vv=0; vv<4; ++vv) SM_B(b_row, b_col+vv) = __float2half(0.0f);
                
            }
        }

        __syncthreads();

        #pragma unroll
        for (int k_inner=0; k_inner<BLOCK_SIZE_K; ++k_inner) {
            #pragma unroll
            for (int rm=0; rm<THREAD_SIZE_M; ++rm) {
                    int row_in_block = ty * THREAD_SIZE_M + rm;
                    half aval = SM_A(k_inner, row_in_block);
                    reg_a[rm] = __half2float(aval);
            }
            #pragma unroll
            for (int rn=0; rn<THREAD_SIZE_N; ++rn) {
                    int col_in_block = tx * THREAD_SIZE_N + rn;
                    half bval = SM_B(k_inner, col_in_block);
                    reg_b[rn] = __half2float(bval);
            }
            #pragma unroll
            for (int rm=0; rm<THREAD_SIZE_M; ++rm) {
                #pragma unroll
                for (int rn=0; rn<THREAD_SIZE_N; ++rn) {
                    sum[rm][rn] += reg_a[rm] * reg_b[rn];
                }
            }
        }

        __syncthreads();
        base_A += BLOCK_SIZE_K;
        base_B += (size_t)BLOCK_SIZE_K * (size_t)N;
    }

    #pragma unroll
    for (int rm=0; rm<THREAD_SIZE_M; ++rm) {
        int global_row = by * BLOCK_SIZE_M + ty * THREAD_SIZE_M + rm;
        if (global_row >= M) continue;

        #pragma unroll
        for (int rn=0; rn<THREAD_SIZE_N; ++rn) {
            int global_col = bx * BLOCK_SIZE_N + tx * THREAD_SIZE_N + rn;
            if (global_col >= N) continue;

            half oldh = base_C[(size_t)rm * (size_t)N + (size_t)rn];
            half existing = matrix_c[(size_t)global_row * (size_t)N + (size_t)global_col];
            float existing_f = __half2float(existing);
            float newval = alpha * sum[rm][rn] + beta * existing_f;
            matrix_c[(size_t)global_row * (size_t)N + (size_t)global_col] = __float2half(newval);
        }
    }
}



// A, B, and C are device pointers
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    const int BS_M = BLOCK_SIZE_M;
    const int BS_N = BLOCK_SIZE_N;
    const int BS_K = BLOCK_SIZE_K;
    const int TS_M = THREAD_SIZE_M;
    const int TS_N = THREAD_SIZE_N;

    dim3 threadsPerBlock(BS_N / TS_N, BS_M / TS_M);
    dim3 blockPerGrid(DIV_UP(N, BS_N), DIV_UP(M, BS_M));

    size_t shared_bytes = (size_t)BS_K * ((size_t)BS_M + (size_t)BS_N) * sizeof(half);

    halfKernelMM<BS_M, BS_N, BS_K, TS_M, TS_N><<<blockPerGrid, threadsPerBlock, shared_bytes>>>(A, B, C, M, N, K, alpha, beta);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "kernel function launch failuer: %s\n", cudaGetErrorString(err));
    }
}
*/

//----------------------------------------------------------------------------------
//method1
/*
  sgemm_half_alpha_beta.cu

  实现内容：
  - 将提供的float4_Kernel_MM转换为基于half的核函数，在float中进行累加
  - 核函数计算分块GEMM并写入结果：
        C = alpha * (A * B) + beta * C
    其中A、B、C都是半精度（设备指针）
  - 保持原始代码中的分块/线程布局逻辑，同时选择一组安全的
    模板分块/线程大小，以及匹配原始tid映射的blockDim
  - 尽可能实现向量化的half4加载/存储（使用half4_t结构体），
    并在边界情况下使用标量回退
  - 提供solve(...)函数（extern "C"），使用请求的确切签名来
    启动核函数。未更改签名

  注意事项：
  - 核函数使用模板BLOCK大小确定共享内存大小。确保选择的模板
    参数适合GPU的共享内存；我选择了通常可用的保守默认值，但可以调整
  - 当索引完全在边界内时，假设地址对齐以进行简单的向量化加载/存储
  - 累加器使用float以保证数值稳定性，并在float中实现alpha/beta
  - 这是将原始算法直接转换为half操作数和alpha/beta语义
    进一步的性能调优（协作加载、填充、cp.async、张量核心）超出此转换范围
*/

/*
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>

#define DIV_UP(n,x) (((n)+(x)-1)/(x))

// 选择模板参数（可调优）
constexpr int BLOCK_SIZE_M_DEF = 64;  // 每个线程块处理的M维度大小
constexpr int BLOCK_SIZE_N_DEF = 64;  // 每个线程块处理的N维度大小
constexpr int BLOCK_SIZE_K_DEF = 16;  // 每个线程块处理的K维度大小
//constexpr int BLOCK_SIZE_K_DEF = 64;  // 每个线程块处理的K维度大小
constexpr int THREAD_SIZE_M_DEF = 8;  // 每个线程处理的M维度大小
constexpr int THREAD_SIZE_N_DEF = 8;  // 每个线程处理的N维度大小

// 定义half4类型，8字节对齐
typedef struct __align__(8) {
    half x, y, z, w;  // 四个half元素组成的向量
} half4_t;

// 辅助函数：从设备指针安全加载half4（如果完全在边界内，不检查对齐）
__device__ __inline__ half4_t load_half4(const half* ptr) {
    return *reinterpret_cast<const half4_t*>(ptr);  // 类型转换并加载
}
__device__ __inline__ void store_half4(half* ptr, const half4_t &v) {
    *reinterpret_cast<half4_t*>(ptr) = v;  // 类型转换并存储
}


//  转换后的核函数：操作半精度矩阵A(M×K)、B(K×N)、C(M×N)
//  在float中进行累加，最终写入时遵循 C = alpha * sum + beta * C
//  模板参数应适当划分矩阵大小以获得良好的分块效果

template <const int BLOCK_SIZE_M, const int BLOCK_SIZE_N, const int BLOCK_SIZE_K, const int THREAD_SIZE_M, const int THREAD_SIZE_N>
__global__ void half_Kernel_MM(const half *matrix_a, const half *matrix_b, half *matrix_c, int M, int N, int K, float alpha, float beta)
{
    // 块索引（blockIdx.x遍历N块，blockIdx.y遍历M块）
    int bx = blockIdx.x;  // 列块索引
    int by = blockIdx.y;  // 行块索引

    int tx = threadIdx.x;  // 线程在x维度（0-7）
    int ty = threadIdx.y;  // 线程在y维度（0-7）
    const int tid = ty * blockDim.x + tx;  // 线程ID（0-63）

    // 块内沿M和N的"线程分块"数量
    const int thread_blocks_m = BLOCK_SIZE_M / THREAD_SIZE_M;  // M方向线程分块数 = 8
    const int thread_blocks_n = BLOCK_SIZE_N / THREAD_SIZE_N;  // N方向线程分块数 = 8

    const int thread_nums = thread_blocks_m * thread_blocks_n;  // 总线程数 = 64

    // 每个块每个矩阵需要多少向量加载（4个一组）- 保持与原始逻辑一致
    const int ldg_a_num = (BLOCK_SIZE_M * BLOCK_SIZE_K / thread_nums / 4);  // A的向量加载数
    const int ldg_b_num = (BLOCK_SIZE_N * BLOCK_SIZE_K / thread_nums / 4);  // B的向量加载数

    // 每个线程的分块读取索引（4个一组向量化）
    int A_TILE_COL = (tid % (BLOCK_SIZE_K / 4)) * 4;  // K分块内的列偏移（0..BLOCK_SIZE_K-4）
    int A_TILE_ROW = tid / (BLOCK_SIZE_K / 4);        // BLOCK_SIZE_M分块内的行偏移索引
    int A_TILE_ROW_STRIDE = BLOCK_SIZE_M / ( (ldg_a_num>0)? ldg_a_num : 1 );  // A的行加载步长

    int B_TILE_COL = (tid % (BLOCK_SIZE_N / 4)) * 4;  // BLOCK_SIZE_N内的列偏移
    int B_TILE_ROW = tid / (BLOCK_SIZE_N / 4);        // BLOCK_SIZE_K内的行偏移
    int B_TILE_ROW_STRIDE = BLOCK_SIZE_K / ( (ldg_b_num>0)? ldg_b_num : 1 );  // B的行加载步长

    // 分块的共享内存：注意排序与原始算法一致
    extern __shared__ half sm_mem[];  // 动态分配，以便我们可以在这里放置两个数组
    // 计算偏移量
    // 需要的大小：BLOCK_SIZE_K * BLOCK_SIZE_M + BLOCK_SIZE_K * BLOCK_SIZE_N
    half *sm_A_matrix = sm_mem;  // 大小 BLOCK_SIZE_K * BLOCK_SIZE_M
    half *sm_B_matrix = sm_mem + (size_t)BLOCK_SIZE_K * BLOCK_SIZE_M;  // 大小 BLOCK_SIZE_K * BLOCK_SIZE_N

    // 访问2D共享内存的宏（行主序）
    auto SM_A = [&](int row_k, int col_m)->half& {
        // sm_A_matrix存储为BLOCK_SIZE_K行，每行BLOCK_SIZE_M列
        return sm_A_matrix[(size_t)row_k * BLOCK_SIZE_M + col_m];
    };
    auto SM_B = [&](int row_k, int col_n)->half& {
        // sm_B_matrix存储为BLOCK_SIZE_K行，每行BLOCK_SIZE_N列
        return sm_B_matrix[(size_t)row_k * BLOCK_SIZE_N + col_n];
    };

    // 临时寄存器缓冲区（向量加载存储为half）
    // ldg_a_reg保存此线程读取的组（每组4个half）
    // 限制大小：4 * ldg_a_num
    // 为安全起见分配一些最大值
    const int LRG = 16;  // 大寄存器组大小
    half ldg_a_reg[LRG];  // 确保LRG >= 4 * ldg_a_num；在我们的默认设置下足够

    // 每个线程的小寄存器
    float reg_a[THREAD_SIZE_M];  // 存储A值的寄存器数组
    float reg_b[THREAD_SIZE_N];  // 存储B值的寄存器数组

    // 调整指针到块起始位置
    // matrix_a是M×K行主序：行步长为K
    // 将matrix_a移动到此块M区域的第一个行
    const half *base_A = matrix_a + (size_t)by * BLOCK_SIZE_M * (size_t)K;
    // matrix_b是K×N行主序：我们想要指向列块bx * BLOCK_SIZE_N的指针（在第二个维度偏移）
    const half *base_B = matrix_b + (size_t)bx * BLOCK_SIZE_N;
    // matrix_c是M×N行主序：块起始行和列
    half *base_C = matrix_c + (size_t)by * BLOCK_SIZE_M * (size_t)N + (size_t)bx * BLOCK_SIZE_N;

    // 每个线程的累加缓冲区
    float sum[THREAD_SIZE_M][THREAD_SIZE_N];  // 2D累加器数组
    #pragma unroll  // 循环展开优化
    for (int i=0;i<THREAD_SIZE_M;i++)
        for (int j=0;j<THREAD_SIZE_N;j++)
            sum[i][j] = 0.0f;  // 初始化累加器为0

    // 循环遍历K分块
    for (int bk = 0; bk < K; bk += BLOCK_SIZE_K) {
        // 加载A分块到共享内存（以类似于原始方式转置）
        #pragma unroll  // 循环展开优化
        for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {
            int ldg_index = i / A_TILE_ROW_STRIDE;  // 加载索引
            int a_row = i + A_TILE_ROW;  // 在BLOCK_SIZE_M内
            int a_col = A_TILE_COL;      // 在BLOCK_SIZE_K内
            int global_row = by * BLOCK_SIZE_M + a_row;  // 全局行索引
            int global_col = bk + a_col;                 // 全局列索引
            
            if (global_row < M) {  // 检查行边界
                // 如果完全在K和N边界内，则向量化加载
                if (a_col + 3 < BLOCK_SIZE_K && (global_col + 3) < K) {
                    // 从全局A加载half4
                    const half *gptr = base_A + (size_t)a_row * (size_t)K + (size_t)a_col;
                    half4_t v = { __float2half(0.f), __float2half(0.f), __float2half(0.f), __float2half(0.f) };
                    // 如果地址在整体边界内，则安全向量加载
                    if ((global_col + 3) < K) v = load_half4(gptr);
                    // 将组件存储到共享内存（注意sm布局）
                    SM_A(a_col + 0, a_row) = v.x;
                    SM_A(a_col + 1, a_row) = v.y;
                    SM_A(a_col + 2, a_row) = v.z;
                    SM_A(a_col + 3, a_row) = v.w;
                } else {
                    // 标量回退：逐个元素处理
                    for (int vv = 0; vv < 4; ++vv) {
                        int gc = bk + a_col + vv;  // 全局列索引
                        half val = __float2half(0.0f);  // 默认值为0
                        if (gc < K) val = base_A[(size_t)a_row * (size_t)K + (size_t)(a_col + vv)];  // 在边界内则加载实际值
                        SM_A(a_col + vv, a_row) = val;  // 存储到共享内存
                    }
                }
            } else {
                // 超出边界行：设置为零
                for (int vv = 0; vv < 4; ++vv) SM_A(a_col + vv, a_row) = __float2half(0.0f);
            }
        }

        // 加载B分块到共享内存
        #pragma unroll  // 循环展开优化
        for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
            int b_row = i + B_TILE_ROW;  // 在BLOCK_SIZE_K内
            int b_col = B_TILE_COL;      // 在BLOCK_SIZE_N内
            int global_row = bk + b_row;  // K轴全局行索引
            int global_col_base = bx * BLOCK_SIZE_N + b_col;  // 基础全局列索引
            
            if (global_row < K) {  // 检查行边界
                if (global_col_base + 3 < N) {  // 检查列边界（向量化条件）
                    const half *gptr = base_B + (size_t)b_row * (size_t)N + (size_t)b_col;
                    half4_t v = load_half4(gptr);  // 向量化加载
                    SM_B(b_row, b_col + 0) = v.x;
                    SM_B(b_row, b_col + 1) = v.y;
                    SM_B(b_row, b_col + 2) = v.z;
                    SM_B(b_row, b_col + 3) = v.w;
                } else {
                    // 标量回退：逐个元素处理
                    for (int vv = 0; vv < 4; ++vv) {
                        int gc = bx * BLOCK_SIZE_N + b_col + vv;  // 全局列索引
                        half val = __float2half(0.0f);  // 默认值为0
                        if (gc < N) val = base_B[(size_t)b_row * (size_t)N + (size_t)(b_col + vv)];  // 在边界内则加载实际值
                        SM_B(b_row, b_col + vv) = val;  // 存储到共享内存
                    }
                }
            } else {
                // 超出边界行：填充0
                for (int vv = 0; vv < 4; ++vv) SM_B(b_row, b_col + vv) = __float2half(0.0f);
            }
        }

        __syncthreads();  // 同步所有线程，确保共享内存数据就绪

        // 计算此K分块的部分乘积
        #pragma unroll  // 循环展开优化
        for (int k_inner = 0; k_inner < BLOCK_SIZE_K; ++k_inner) {
            // 为此k_inner加载THREAD_SIZE_M个a值的向量
            #pragma unroll
            for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
                int row_in_block = ty * THREAD_SIZE_M + rm;  // 0..BLOCK_SIZE_M-1
                half aval = SM_A(k_inner, row_in_block);     // 从共享内存加载A值
                reg_a[rm] = __half2float(aval);             // 转换为float存储在寄存器
            }
            // 为此k_inner加载THREAD_SIZE_N个b值的向量
            #pragma unroll
            for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {
                int col_in_block = tx * THREAD_SIZE_N + rn;  // 0..BLOCK_SIZE_N-1
                half bval = SM_B(k_inner, col_in_block);     // 从共享内存加载B值
                reg_b[rn] = __half2float(bval);             // 转换为float存储在寄存器
            }

            // rank-1更新：使用寄存器中的值更新累加器
            #pragma unroll
            for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
                #pragma unroll
                for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {
                    sum[rm][rn] += reg_a[rm] * reg_b[rn];  // 乘积累加
                }
            }
        }

        __syncthreads();  // 同步，确保共享内存可安全覆盖

        // 将基础指针前进到下一个K分块
        // base_A在K维度右移BLOCK_SIZE_K
        base_A += BLOCK_SIZE_K;
        // base_B向前移动BLOCK_SIZE_K行，但由于B存储为K×N，我们添加BLOCK_SIZE_K * N个元素
        base_B += (size_t)BLOCK_SIZE_K * (size_t)N;
    } // 结束每个K分块的循环

    // 将结果写回C，结合alpha/beta参数
    // 每个线程生成THREAD_SIZE_M × THREAD_SIZE_N子块
    #pragma unroll
    for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
        int global_row = by * BLOCK_SIZE_M + ty * THREAD_SIZE_M + rm;  // 计算全局行索引
        if (global_row >= M) continue;  // 跳过超出边界的行
        
        #pragma unroll
        for (int rn = 0; rn < THREAD_SIZE_N; rn++) {
            int global_col = bx * BLOCK_SIZE_N + tx * THREAD_SIZE_N + rn;  // 计算全局列索引
            if (global_col >= N) continue;  // 跳过超出边界的列
            
            // 读取现有的C值并组合
            half oldh = base_C[(size_t)rm * (size_t)N + (size_t)rn];  // 注意：如果base_C未重置则错误
            // 计算C中的正确指针：
            half existing = matrix_c[(size_t)global_row * (size_t)N + (size_t)global_col];  // 从全局内存读取现有值
            float existing_f = __half2float(existing);  // 转换为float
            float newval = alpha * sum[rm][rn] + beta * existing_f;  // 应用alpha和beta参数
            matrix_c[(size_t)global_row * (size_t)N + (size_t)global_col] = __float2half(newval);  // 转换回half并存储
        }
    }
}


//  solve: 主机启动器。我们使用选择的常量实例化模板化核函数
//  保持请求的确切签名

extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    // 选择实例化参数（可调优）
    constexpr int BS_M = BLOCK_SIZE_M_DEF;
    constexpr int BS_N = BLOCK_SIZE_N_DEF;
    constexpr int BS_K = BLOCK_SIZE_K_DEF;
    constexpr int TS_M = THREAD_SIZE_M_DEF;
    constexpr int TS_N = THREAD_SIZE_N_DEF;

    // 计算匹配tid映射逻辑的网格和块维度
    dim3 threadsPerBlock(BS_N / TS_N, BS_M / TS_M);  // tx: BLOCK_SIZE_N/THREAD_SIZE_N, ty: BLOCK_SIZE_M/THREAD_SIZE_M
    dim3 blocksPerGrid(DIV_UP(N, BS_N), DIV_UP(M, BS_M));  // 计算网格维度

    // 计算所需的共享内存大小：BLOCK_SIZE_K * BLOCK_SIZE_M + BLOCK_SIZE_K * BLOCK_SIZE_N个half
    size_t shared_bytes = (size_t)BS_K * ( (size_t)BS_M + (size_t)BS_N ) * sizeof(half);

    // 实例化并启动
    // 注意：核函数期望const half*，但我们的核函数签名对A、B使用const half*，对C使用half*
    // 在模板函数签名需要的地方，为核函数参数去掉const
    half_Kernel_MM<BS_M, BS_N, BS_K, TS_M, TS_N><<<blocksPerGrid, threadsPerBlock, shared_bytes>>>(A, B, C, M, N, K, alpha, beta);

    cudaError_t err = cudaGetLastError();  // 检查启动错误
    if (err != cudaSuccess) {
        fprintf(stderr, "核函数启动失败: %s\n", cudaGetErrorString(err));
    }
}

*/

//----------------------------------------------------------------------------------
//method2

/*
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>

#define DIV_UP(n,x) (((n)+(x)-1)/(x))

// 选择模板参数（可调优）
constexpr int BLOCK_SIZE_M_DEF = 64;
constexpr int BLOCK_SIZE_N_DEF = 64;
constexpr int BLOCK_SIZE_K_DEF = 16;
constexpr int THREAD_SIZE_M_DEF = 8;
constexpr int THREAD_SIZE_N_DEF = 8;

// 定义half4类型
typedef struct __align__(8) {
    half x, y, z, w;
} half4_t;

// 辅助函数
__device__ __inline__ half4_t load_half4(const half* ptr) {
    return *reinterpret_cast<const half4_t*>(ptr);
}
__device__ __inline__ void store_half4(half* ptr, const half4_t &v) {
    *reinterpret_cast<half4_t*>(ptr) = v;
}


template <const int BLOCK_SIZE_M, const int BLOCK_SIZE_N, const int BLOCK_SIZE_K, const int THREAD_SIZE_M, const int THREAD_SIZE_N>
__global__ void half_Kernel_MM(const half *matrix_a, const half *matrix_b, half *matrix_c, int M, int N, int K, float alpha, float beta)
{
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int thread_blocks_m = BLOCK_SIZE_M / THREAD_SIZE_M;
    const int thread_blocks_n = BLOCK_SIZE_N / THREAD_SIZE_N;
    const int thread_nums = thread_blocks_m * thread_blocks_n; // 64

    // Shared Memory 加载任务分配
    // 每个线程负责加载的总元素数量，用于计算线性加载步长
    const int A_TILE_ELEMENTS = BLOCK_SIZE_M * BLOCK_SIZE_K; // 64 * 16 = 1024
    const int B_TILE_ELEMENTS = BLOCK_SIZE_N * BLOCK_SIZE_K; // 64 * 16 = 1024
    const int A_LOAD_STEP = (A_TILE_ELEMENTS / thread_nums); // 1024 / 64 = 16 元素/线程
    const int B_LOAD_STEP = (B_TILE_ELEMENTS / thread_nums); // 16 元素/线程

    // 共享内存布局 (A: M x K, B: N x K)
    extern __shared__ half sm_mem[];
    half *sm_A_matrix = sm_mem;  // M * K
    half *sm_B_matrix = sm_mem + (size_t)BLOCK_SIZE_M * BLOCK_SIZE_K;  // N * K 

    // 访问 SM_A: M行，K列 (标准行主序)
    auto SM_A = [&](int row_m, int col_k)->half& {
        return sm_A_matrix[(size_t)row_m * BLOCK_SIZE_K + col_k];
    };
    // 访问 SM_B: N行，K列 (转置)
    auto SM_B = [&](int row_n, int col_k)->half& {
        return sm_B_matrix[(size_t)row_n * BLOCK_SIZE_K + col_k];
    };

    float reg_a[THREAD_SIZE_M];
    float reg_b[THREAD_SIZE_N];

    const half *base_A = matrix_a + (size_t)by * BLOCK_SIZE_M * (size_t)K;
    const half *base_B = matrix_b + (size_t)bx * BLOCK_SIZE_N;
    half *base_C = matrix_c + (size_t)by * BLOCK_SIZE_M * (size_t)N + (size_t)bx * BLOCK_SIZE_N;

    float sum[THREAD_SIZE_M][THREAD_SIZE_N];
    #pragma unroll
    for (int i=0;i<THREAD_SIZE_M;i++)
        for (int j=0;j<THREAD_SIZE_N;j++)
            sum[i][j] = 0.0f;

    // K分块主循环
    for (int bk = 0; bk < K; bk += BLOCK_SIZE_K) {
        
        // --- 1. 加载 A 矩阵 (M x K -> M x K, 无转置) ---
        // 采用线性索引循环，确保小矩阵的所有元素都被访问
        for (int ldg_start = tid * A_LOAD_STEP; ldg_start < (tid + 1) * A_LOAD_STEP; ldg_start += 4) {
            int a_row = ldg_start / BLOCK_SIZE_K; // M 维
            int a_col = ldg_start % BLOCK_SIZE_K; // K 维
            
            int global_row = by * BLOCK_SIZE_M + a_row;
            int global_col = bk + a_col;
            
            half4_t v = { __float2half(0.f), __float2half(0.f), __float2half(0.f), __float2half(0.f) };

            if (global_row < M) {  // M 边界检查
                // 向量化加载：从 A[M, K]
                if (a_col + 3 < BLOCK_SIZE_K && (global_col + 3) < K) { // K 边界检查
                    const half *gptr = base_A + (size_t)a_row * (size_t)K + (size_t)a_col;
                    v = load_half4(gptr);
                } else {
                    // 标量回退：逐个元素处理
                    for (int vv = 0; vv < 4; ++vv) {
                        int gc = bk + a_col + vv;
                        if (gc < K) {
                            // 使用正确的索引加载单个元素
                            *((half*)&v + vv) = base_A[(size_t)global_row * (size_t)K + (size_t)(global_col + vv)];
                        }
                    }
                }
            } 
            // 写入 SM_A (M行, K列)
            SM_A(a_row, a_col + 0) = v.x;
            SM_A(a_row, a_col + 1) = v.y;
            SM_A(a_row, a_col + 2) = v.z;
            SM_A(a_row, a_col + 3) = v.w;
        }
        
        // --- 2. 加载 B 矩阵 (K x N -> N x K, 转置) ---
        for (int ldg_start = tid * B_LOAD_STEP; ldg_start < (tid + 1) * B_LOAD_STEP; ldg_start += 4) {
            int b_row = ldg_start / BLOCK_SIZE_N; // K 维
            int b_col = ldg_start % BLOCK_SIZE_N; // N 维
            
            int global_row = bk + b_row;    // K 轴全局行索引
            int global_col = bx * BLOCK_SIZE_N + b_col;
            
            half4_t v = { __float2half(0.f), __float2half(0.f), __float2half(0.f), __float2half(0.f) };

            if (global_row < K) {
                if (b_col + 3 < BLOCK_SIZE_N && (global_col + 3) < N) {
                    const half *gptr = matrix_b + (size_t)global_row * (size_t)N + (size_t)global_col;
                    v = load_half4(gptr);
                    
                    // 写入 SM_B (N行, K列) - 转置
                    SM_B(b_col + 0, b_row) = v.x;
                    SM_B(b_col + 1, b_row) = v.y;
                    SM_B(b_col + 2, b_row) = v.z;
                    SM_B(b_col + 3, b_row) = v.w;
                } else {
                    // 标量回退：逐个元素处理
                    for (int vv = 0; vv < 4; ++vv) {
                        int gc = bx * BLOCK_SIZE_N + b_col + vv;
                        if (global_row < K && gc < N) {
                            // 使用正确的索引加载单个元素
                            *((half*)&v + vv) = matrix_b[(size_t)global_row * (size_t)N + (size_t)gc]; 
                        }
                        SM_B(b_col + vv, b_row) = *((half*)&v + vv); 
                    }
                }
            }
        }

        __syncthreads();  

        // --- K 维度限制 (K=3) ---
        int K_limit_in_block = K - bk;
        int k_inner_max = (K_limit_in_block < BLOCK_SIZE_K) ? K_limit_in_block : BLOCK_SIZE_K;

        // --- 3. 计算阶段 (Compute) ---
        #pragma unroll
        for (int k_inner = 0; k_inner < k_inner_max; ++k_inner) { 
            
            #pragma unroll
            for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
                int row_in_block = ty * THREAD_SIZE_M + rm;  
                half aval = SM_A(row_in_block, k_inner);     
                reg_a[rm] = __half2float(aval);
            }
            #pragma unroll
            for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {
                int col_in_block = tx * THREAD_SIZE_N + rn;
                half bval = SM_B(col_in_block, k_inner);     
                reg_b[rn] = __half2float(bval);
            }

            // Rank-1 Update
            #pragma unroll
            for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
                #pragma unroll
                for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {
                    sum[rm][rn] += reg_a[rm] * reg_b[rn];
                }
            }
        }

        __syncthreads();  

        base_A += BLOCK_SIZE_K;
        base_B += (size_t)BLOCK_SIZE_K * (size_t)N;
    } // 结束K分块循环

    // --- 4. 写回 C 矩阵 ---
    #pragma unroll
    for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
        int global_row = by * BLOCK_SIZE_M + ty * THREAD_SIZE_M + rm;
        if (global_row >= M) continue;

        #pragma unroll
        for (int rn = 0; rn < THREAD_SIZE_N; rn++) {
            int global_col = bx * BLOCK_SIZE_N + tx * THREAD_SIZE_N + rn;
            if (global_col >= N) continue;

            half existing = matrix_c[(size_t)global_row * (size_t)N + (size_t)global_col];
            float existing_f = __half2float(existing);
            float newval = alpha * sum[rm][rn] + beta * existing_f;
            matrix_c[(size_t)global_row * (size_t)N + (size_t)global_col] = __float2half(newval);
        }
    }
}


//  solve: 主机启动器

extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    constexpr int BS_M = BLOCK_SIZE_M_DEF;
    constexpr int BS_N = BLOCK_SIZE_N_DEF;
    constexpr int BS_K = BLOCK_SIZE_K_DEF;
    constexpr int TS_M = THREAD_SIZE_M_DEF;
    constexpr int TS_N = THREAD_SIZE_N_DEF;

    dim3 threadsPerBlock(BS_N / TS_N, BS_M / TS_M);  
    dim3 blocksPerGrid(DIV_UP(N, BS_N), DIV_UP(M, BS_M));  

    size_t shared_bytes = (size_t)BS_K * ( (size_t)BS_M + (size_t)BS_N ) * sizeof(half);

    half_Kernel_MM<BS_M, BS_N, BS_K, TS_M, TS_N><<<blocksPerGrid, threadsPerBlock, shared_bytes>>>(A, B, C, M, N, K, alpha, beta);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "核函数启动失败: %s\n", cudaGetErrorString(err));
    }
}
*/

//----------------------------------------------------------------------------------
//method3
//把 method1 改写成 method2 的风格

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>

#define DIV_UP(n,x) (((n)+(x)-1)/(x))

// 选择模板参数（可调优）
constexpr int BLOCK_SIZE_M_DEF = 64;
constexpr int BLOCK_SIZE_N_DEF = 64;
constexpr int BLOCK_SIZE_K_DEF = 16;
constexpr int THREAD_SIZE_M_DEF = 8;
constexpr int THREAD_SIZE_N_DEF = 8;

// 定义half4类型
typedef struct __align__(8) {
    half x, y, z, w;
} half4_t;

// 辅助函数
__device__ __inline__ half4_t load_half4(const half* ptr) {
    return *reinterpret_cast<const half4_t*>(ptr);
}
__device__ __inline__ void store_half4(half* ptr, const half4_t &v) {
    *reinterpret_cast<half4_t*>(ptr) = v;
}


template <const int BLOCK_SIZE_M, const int BLOCK_SIZE_N, const int BLOCK_SIZE_K, const int THREAD_SIZE_M, const int THREAD_SIZE_N>
__global__ void half_Kernel_MM(const half *matrix_a, const half *matrix_b, half *matrix_c, int M, int N, int K, float alpha, float beta)
{
    // 块索引和线程索引
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    const int thread_blocks_m = BLOCK_SIZE_M / THREAD_SIZE_M;
    const int thread_blocks_n = BLOCK_SIZE_N / THREAD_SIZE_N;
    const int thread_nums = thread_blocks_m * thread_blocks_n; // 64

    // Shared Memory 加载任务分配 (使用线性分摊逻辑)
    const int A_TILE_ELEMENTS = BLOCK_SIZE_M * BLOCK_SIZE_K; // M * K
    const int B_TILE_ELEMENTS = BLOCK_SIZE_N * BLOCK_SIZE_K; // N * K
    // 确保加载步长至少为 1
    const int A_LOAD_STEP = (A_TILE_ELEMENTS / thread_nums); 
    const int B_LOAD_STEP = (B_TILE_ELEMENTS / thread_nums);

    // --- 共享内存布局 (Code 1 风格：A是 K x M (转置), B是 K x N (标准)) ---
    extern __shared__ half sm_mem[];
    half *sm_A_matrix = sm_mem;  // K * M (BLOCK_SIZE_K * BLOCK_SIZE_M)
    half *sm_B_matrix = sm_mem + (size_t)BLOCK_SIZE_K * BLOCK_SIZE_M;  // K * N (BLOCK_SIZE_K * BLOCK_SIZE_N)

    // 访问 SM_A: K行，M列 (转置)
    auto SM_A = [&](int row_k, int col_m)->half& {
        return sm_A_matrix[(size_t)row_k * BLOCK_SIZE_M + col_m];
    };
    // 访问 SM_B: K行，N列 (标准)
    auto SM_B = [&](int row_k, int col_n)->half& {
        return sm_B_matrix[(size_t)row_k * BLOCK_SIZE_N + col_n];
    };

    // 寄存器初始化
    float reg_a[THREAD_SIZE_M];
    float reg_b[THREAD_SIZE_N];

    // 调整指针到块起始位置
    const half *base_A = matrix_a + (size_t)by * BLOCK_SIZE_M * (size_t)K;
    const half *base_B = matrix_b + (size_t)bx * BLOCK_SIZE_N;
    half *base_C = matrix_c + (size_t)by * BLOCK_SIZE_M * (size_t)N + (size_t)bx * BLOCK_SIZE_N;

    float sum[THREAD_SIZE_M][THREAD_SIZE_N];
    #pragma unroll
    for (int i=0;i<THREAD_SIZE_M;i++)
        for (int j=0;j<THREAD_SIZE_N;j++) // Code 1 Bug fix: 使用 THREAD_SIZE_N
            sum[i][j] = 0.0f;

    // K分块主循环
    for (int bk = 0; bk < K; bk += BLOCK_SIZE_K) {
        
        // --- 1. 加载 A 矩阵 (M x K -> K x M, 转置) ---
        // 采用 Code 2 的线性加载分摊逻辑
        for (int ldg_start = tid * A_LOAD_STEP; ldg_start < (tid + 1) * A_LOAD_STEP; ldg_start += 4) {
            int a_row = ldg_start / BLOCK_SIZE_K; // GM 的 M 维 (行)
            int a_col = ldg_start % BLOCK_SIZE_K; // GM 的 K 维 (列)
            
            int global_row = by * BLOCK_SIZE_M + a_row;
            int global_col = bk + a_col;
            
            half4_t v = { __float2half(0.f), __float2half(0.f), __float2half(0.f), __float2half(0.f) };

            if (global_row < M) {
                if (a_col + 3 < BLOCK_SIZE_K && (global_col + 3) < K) { 
                    const half *gptr = base_A + (size_t)a_row * (size_t)K + (size_t)a_col;
                    v = load_half4(gptr);
                } else { // 标量回退
                    for (int vv = 0; vv < 4; ++vv) {
                        int gc = bk + a_col + vv;
                        if (global_row < M && gc < K) {
                            *((half*)&v + vv) = matrix_a[(size_t)global_row * (size_t)K + (size_t)gc]; 
                        }
                    }
                }
            } 
            // 写入 SM_A (K行, M列) - 转置
            SM_A(a_col + 0, a_row) = v.x;
            SM_A(a_col + 1, a_row) = v.y;
            SM_A(a_col + 2, a_row) = v.z;
            SM_A(a_col + 3, a_row) = v.w;
        }
        
        // --- 2. 加载 B 矩阵 (K x N -> K x N, 无转置) ---
        for (int ldg_start = tid * B_LOAD_STEP; ldg_start < (tid + 1) * B_LOAD_STEP; ldg_start += 4) {
            int b_row = ldg_start / BLOCK_SIZE_N; // K 维
            int b_col = ldg_start % BLOCK_SIZE_N; // N 维
            
            int global_row = bk + b_row;    
            int global_col = bx * BLOCK_SIZE_N + b_col;
            
            half4_t v = { __float2half(0.f), __float2half(0.f), __float2half(0.f), __float2half(0.f) };

            if (global_row < K) {
                if (b_col + 3 < BLOCK_SIZE_N && (global_col + 3) < N) {
                    const half *gptr = matrix_b + (size_t)global_row * (size_t)N + (size_t)global_col;
                    v = load_half4(gptr);
                    
                    // 写入 SM_B (K行, N列) - 无转置
                    SM_B(b_row, b_col + 0) = v.x;
                    SM_B(b_row, b_col + 1) = v.y;
                    SM_B(b_row, b_col + 2) = v.z;
                    SM_B(b_row, b_col + 3) = v.w;
                } else {
                    // 标量回退：逐个元素处理
                    for (int vv = 0; vv < 4; ++vv) {
                        int gc = bx * BLOCK_SIZE_N + b_col + vv;
                        if (global_row < K && gc < N) {
                            *((half*)&v + vv) = matrix_b[(size_t)global_row * (size_t)N + (size_t)gc]; 
                        }
                        SM_B(b_row, b_col + vv) = *((half*)&v + vv); 
                    }
                }
            }
        }

        __syncthreads();  

        // --- K 维度限制 (K=3) ---
        int K_limit_in_block = K - bk;
        int k_inner_max = (K_limit_in_block < BLOCK_SIZE_K) ? K_limit_in_block : BLOCK_SIZE_K;

        // --- 3. 计算阶段 (Compute) ---
        #pragma unroll
        for (int k_inner = 0; k_inner < k_inner_max; ++k_inner) { 
            
            // Load A (K x M -> M x K)
            #pragma unroll
            for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
                int row_in_block = ty * THREAD_SIZE_M + rm;  
                half aval = SM_A(k_inner, row_in_block);     // K行, M列
                reg_a[rm] = __half2float(aval);
            }
            // Load B (K x N -> K x N)
            #pragma unroll
            for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {
                int col_in_block = tx * THREAD_SIZE_N + rn;
                half bval = SM_B(k_inner, col_in_block);     // K行, N列
                reg_b[rn] = __half2float(bval);
            }

            // Rank-1 Update
            #pragma unroll
            for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
                #pragma unroll
                for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {
                    sum[rm][rn] += reg_a[rm] * reg_b[rn];  
                }
            }
        }

        __syncthreads();  

        base_A += BLOCK_SIZE_K;
        base_B += (size_t)BLOCK_SIZE_K * (size_t)N;
    } // 结束K分块循环

    // --- 4. 写回 C 矩阵 ---
    #pragma unroll
    for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
        int global_row = by * BLOCK_SIZE_M + ty * THREAD_SIZE_M + rm;
        if (global_row >= M) continue;

        #pragma unroll
        for (int rn = 0; rn < THREAD_SIZE_N; rn++) {
            int global_col = bx * BLOCK_SIZE_N + tx * THREAD_SIZE_N + rn;
            if (global_col >= N) continue;

            half existing = matrix_c[(size_t)global_row * (size_t)N + (size_t)global_col];
            float existing_f = __half2float(existing);
            float newval = alpha * sum[rm][rn] + beta * existing_f;
            matrix_c[(size_t)global_row * (size_t)N + (size_t)global_col] = __float2half(newval);
        }
    }
}


/*
  solve: 主机启动器
*/
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta) {
    constexpr int BS_M = BLOCK_SIZE_M_DEF;
    constexpr int BS_N = BLOCK_SIZE_N_DEF;
    constexpr int BS_K = BLOCK_SIZE_K_DEF;
    constexpr int TS_M = THREAD_SIZE_M_DEF;
    constexpr int TS_N = THREAD_SIZE_N_DEF;

    dim3 threadsPerBlock(BS_N / TS_N, BS_M / TS_M);  
    dim3 blocksPerGrid(DIV_UP(N, BS_N), DIV_UP(M, BS_M));  

    size_t shared_bytes = (size_t)BS_K * ( (size_t)BS_M + (size_t)BS_N ) * sizeof(half);

    half_Kernel_MM<BS_M, BS_N, BS_K, TS_M, TS_N><<<blocksPerGrid, threadsPerBlock, shared_bytes>>>(A, B, C, M, N, K, alpha, beta);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "核函数启动失败: %s\n", cudaGetErrorString(err));
    }
}

#if 0
# General Matrix Multiplication (GEMM) - from the first question to the GPU kernels

A complete walk-through of the LeetGPU "GEMM" challenge as it happened in our sessions: recovering the last
session, the problem, the tiling idea, a line-by-line reading of the tiled fp16 CUDA kernel
(`gemm_method_0.cu`), the bug that makes it hang, the measured results, and a Triton port that avoids the
CUDA version's limits.

Files this document describes:

| File | What it is |
|---|---|
| `kernel/cuda/leetgpu/gemm/gemm_method_0.cu` | YOUR tiled fp16 CUDA GEMM (233 lines). Not edited by me. It still has the bug. |
| `kernel/cuda/leetgpu/gemm/gemm_method_0_fixed.cu` | my copy with the one-block fix (everything else identical) |
| `kernel/triton/leetgpu/gemm/gemm_v0.py` | Triton GEMM (105 lines): kernel + `solve()` + `test` + `perf` modes |
| `kernel/triton/leetgpu/gemm/gemm_load_mapping_demo.py` | pure CPU script: prints the thread-to-element load mapping and shows the bug |
| `kernel/triton/leetgpu/gemm/cuda_check_harness.cu` | scratch harness: includes a CUDA gemm file unchanged, checks it, times it |
| `kernel/triton/leetgpu/gemm/gemm_v0.md` | this document |

Honesty notes:

- I did not open the LeetGPU page. The problem statement in section 2 is the standard BLAS GEMM, inferred from
  the `solve(A, B, C, M, N, K, alpha, beta)` signature in your file. Check it against the real page.
- Everything marked "measured" was run on a GB200 (CUDA 13.0, Triton 3.8.0, PyTorch 2.14) while writing this.
  Timings vary from run to run, so treat them as approximate.
- Line numbers refer to `gemm_method_0.cu` as it was when this was written (233 lines).

---

## Questions and topics in this file

Questions this document answers (in the order you asked them):

1. [Can you bring back the last session?](#1-bringing-back-the-last-session)
2. [What problem is GEMM, in plain words, with an example?](#2-what-problem-is-gemm)
3. [Why tile? Why not one thread per output element?](#3-why-tiling)
4. [What is the core trick (a matrix product is a sum of outer products)?](#4-the-core-trick-a-sum-of-outer-products)
5. [How is the work split into blocks, threads and patches?](#5-three-levels-of-splitting-the-work)
6. [What does the whole kernel do, step by step (flow chart)?](#6-flow-chart-of-the-whole-kernel)
7. [Please explain `gemm_method_0.cu` clearly, section by section, with code](#7-the-cuda-kernel-section-by-section)
8. [What do `thread_blocks_m`, `thread_blocks_n` and `thread_nums` mean?](#8-deep-dive-thread_blocks_m-thread_blocks_n-and-thread_nums)
9. [What do `ldg_a_num` and `ldg_b_num` mean?](#9-deep-dive-ldg_a_num-and-ldg_b_num)
10. [Can you trace a whole run on a small example?](#10-a-full-worked-trace-m--n--k--128)
11. [Why does the file hang? (the bug)](#11-the-bug-why-the-file-hangs)
12. [What else is wrong or fragile in the file?](#12-other-warts-measured-and-not-measured)
13. [Does the fixed version give the right answers?](#13-does-the-fixed-cuda-version-work-measured)
14. [How fast is the CUDA version?](#14-how-fast-is-the-cuda-version-measured)
15. [What does the same GEMM look like in Triton?](#15-the-triton-version)
16. [How do CUDA and Triton compare, and why is Triton so much faster here?](#16-cuda-versus-triton-side-by-side)
17. [How do I build and run everything?](#17-how-to-build-and-run)
18. [What did we learn?](#18-lessons-learned)
19. [What is not done yet (next versions)?](#19-what-is-not-done-yet)
20. [Glossary](#20-glossary)
21. [Does `THREAD_SIZE_M` mean "how many elements of A one thread handles"?](#21-deep-dive-thread_size_m-and-thread_size_n)
22. [What do `ldg_index`, `a_row`, `a_col`, `global_row` and `global_col` mean in the A-tile load loop?](#22-deep-dive-the-a-tile-index-lines)
23. [Why is it `by * BLOCK_SIZE_M` but just `bk` (not `bk * 64`)?](#23-tile-numbers-versus-element-offsets-by-versus-bk)
24. Shared-memory layout and bank conflicts ([section 24](#24-shared-memory-layout-of-a-and-b-and-bank-conflicts)):
    - 24a. [Why is A stored as `SM_A(a_col+0, a_row)` but B as `SM_B(b_row, b_col+0)`? Did A switch row and column?](#241-a-versus-b-the-shared-memory-layout)
    - 24b. [Why do the 4 reads collide in `[m][k]` but not in `[k][m]`? (what is a bank, and what is a word?)](#242-why-the-four-reads-collide-banks-explained-from-scratch)
    - 24c. [Why is the gap 10 to 1034 so big, and which thread reads the bytes in between (for example byte 500)?](#243-why-is-the-gap-1024-bytes-and-who-reads-the-bytes-in-between)
25. Who reads what in the compute loop, and what the compiler really emits ([section 25](#25-same-address-across-tx-and-what-the-compiler-really-emits)):
    - 25a. [Why do the threads `tx = 0..7` of one `ty` read the same address of A? Why not `x`, `x+1`, `x+2`?](#251-why-threads-with-the-same-ty-read-the-same-address-of-a)
    - 25b. [The compute loop works in registers, so why care about bank conflicts?](#252-registers-versus-shared-memory-which-operations-can-have-bank-conflicts)
    - 25c. [What does the compiled code (SASS) look like, and what does it change in section 24?](#253-correction-to-section-24-the-compiler-emits-lds128)
26. [Are the A, B and C blocks each 64x64, and does each thread process 8x8 elements? (what do `BLOCK_SIZE_*` and `THREAD_SIZE_*` mean)](#26-block-and-thread-constants-what-is-64x64-and-what-is-8x8)
27. [Where do the per-thread numbers 64 (outputs), 2048 (A reads), 2048 (B reads) and 16384 (multiply-adds) come from?](#27-the-per-thread-counts-64-2048-2048-and-16384)
28. [Do the 8 threads with the same `ty` really read the same A values, and the 8 with the same `tx` the same B values? How many threads read each value, and how does the warp split change the broadcast?](#28-who-reads-each-shared-memory-value-counting-the-readers)
29. Same address, step by step on small examples ([section 29](#29-same-address-step-by-step-on-small-examples)):
    - 29a. [At the first iteration do `tx = 0..7` all read address 320, at the second 321, at the third 322? (16-thread example)](#291-the-16-thread-mini-example-8x8-tile-2x2-patches)
    - 29b. [The same question on a 4x4 matrix with only 4 threads](#292-the-tiniest-example-4x4-tile-4-threads)
    - 29c. [What does the real kernel print on the GPU for the 4x4 case?](#293-the-same-trace-on-the-real-kernel-gpu-printf)
    - 29d. [Totally lost: explain it again in plain words (boxes on a shelf, with a flow chart)](#294-the-same-thing-in-plain-words-boxes-on-a-shelf)
    - 29e. [Which matrix do the box numbers refer to, the original A or the transposed one? Is 30 read by T1 or by T2 and T3?](#295-which-matrix-is-it-original-or-transposed)

30. [Please generate the Triton GEMM in one file (LeetGPU `solve` signature, detailed comments, debug code and debug cases, correctness tests, a performance check, printed perf counters, plain Triton, no `run()` / `time_runs` / buffers). What did you build?](#30-the-one-file-triton-gemm-with-tldot)
    - 30a. [How was each of my requests met?](#301-what-you-asked-for-and-how-each-request-was-met)
    - 30b. [Which file is which? (the files were renamed)](#302-which-file-is-which)
    - 30c. [What does the kernel do, line by line (program ids, masks, loads, epilogue)?](#304-the-kernel-line-by-line)
    - 30d. [What do `solve()` and `pick_cfg()` do, and how is the tile size chosen?](#305-solve-and-pick_cfg)
    - 30e. [What are the 8 perf counters, and how do I read them?](#306-the-8-perf-counters)
    - 30f. [What do the debug, test and perf modes do?](#307-the-three-modes)
31. [Is it fast? How did 667 TFLOP/s become about 1200?](#31-making-the-tldot-version-fast)
    - 31a. [Why was a size like K = 1000 five times slower?](#312-finding-the-slow-shape-the-alignment-problem)
    - 31b. [What did not fix it (`tl.multiple_of`, `tl.assume`), and what did (`K // 8 * 8`)?](#313-what-did-not-work-and-what-did)
    - 31c. [Which tile size is best for which matrix size?](#314-choosing-the-tile-size)
    - 31d. [Why is the epilogue done in two column halves?](#315-the-epilogue-in-halves)
    - 31e. [What are the final measured numbers, and where is it still weak?](#317-final-measured-results)
32. [Can you write the matmul without `tl.dot`, in plain Triton and Python?](#32-the-plain-version-gemm-without-tldot)
    - 32a. [Why is the literal outer-product loop too slow?](#322-the-math-written-out-and-the-literal-version-that-is-too-slow)
    - 32b. [What is the broadcast-and-sum version that is used, with an example?](#323-the-version-that-is-used-block_k-outer-products-at-once)
    - 32c. [How fast is it compared with cuBLAS fp32 and with the `tl.dot` version?](#325-final-measured-results)
33. [Totally lost: what is the usage of `acc`?](#33-what-is-acc-and-how-is-it-used)
    - 33a. [What is `acc`, in one sentence?](#331-the-one-sentence-answer)
    - 33b. [What are its three phases (born, grows, consumed)?](#333-the-three-phases-of-acc)
    - 33c. [Can I follow `acc` through a real example, chunk by chunk?](#335-a-real-example-step-by-step-from-the-debug-trace)
    - 33d. [How does `acc` become C (alpha, beta, the fp16 store)?](#336-phase-3-how-acc-becomes-c)
    - 33e. [Why fp32, why `+=`, why alpha and beta after the loop?](#337-why-it-is-designed-this-way)
34. [What are the new terms, and what changed compared with sections 15 to 19?](#34-new-terms-and-what-changed-compared-with-sections-15-to-19)

35. [Can you bring back the last session again? (what git showed, which file is which, what was open)](#35-bringing-the-last-session-back-again)
    - 35a. [Which commits were there, and what did each do?](#351-what-git-showed)
    - 35b. [Where did the GEMM files stand, and how do I get the `tl.dot` version back?](#352-where-the-files-stood-checked-with-cmp-ls-and-git-show)
36. [For `gemm_method_0_fixed.cu`: what does global memory hold, who reads what, what does shared memory hold, who writes what? (with code, examples, diagrams, a flow chart)](#36-global-and-shared-memory-layout-who-reads-and-who-writes)
    - 36a. [What do the constants mean, and what does one block do (flow chart)?](#361-big-picture-and-constants)
    - 36b. [How much does each thread load, and which element of A does each thread read from global memory?](#363-global-memory-who-reads-a)
    - 36c. [Which element of B does each thread read, and is the read coalesced?](#364-global-memory-who-reads-b)
    - 36d. [How do the base pointers slide along K, and what happens at the ragged edges?](#365-pointer-arithmetic-the-window-slides)
    - 36e. [What does each thread write into shared memory, and why is A stored transposed but B as is?](#367-shared-memory-who-writes-what)
    - 36f. [Which shared-memory accesses have bank conflicts, and how bad (16-way, 2-way, none)?](#368-shared-memory-is-not-equally-good-for-all-accesses-bank-conflicts)
    - 36g. [In the compute loop who reads what, and which thread owns which patch of C?](#369-the-compute-loop-who-reads-what-and-who-owns-which-part-of-c)
    - 36h. [What did I flag in the file (dead load, `beta = 0`, alignment, redundant checks)?](#3611-things-i-flagged-while-reading-the-file)
37. [Can you give a small example (A 4x8, B 8x8, C 4x8), calculate how many threads are needed, and trace it with code, diagrams and a flow chart?](#37-a-small-example-a-4x8-b-8x8-c-4x8-and-how-many-threads)
    - 37a. [What are the matrices, and which constants were shrunk?](#371-the-matrices)
    - 37b. [How many threads, and what is the formula? (and for the real 64x64 kernel)](#373-how-many-threads)
    - 37c. [Which thread reads which numbers of A and B, and what ends up in shared memory?](#376-phase-1-the-index-math-with-these-constants)
    - 37d. [How does one thread compute its 2x2 patch, chunk by chunk?](#377-phase-2-compute-thread-tx--0-ty--0-of-block-1)
    - 37e. [How is one element of C computed by hand (and what did I get wrong before)?](#379-one-element-by-hand-and-a-correction)
    - 37f. [Why did the pasted matrices look wrong, and how do I run it myself?](#3711-why-the-pasted-matrices-looked-wrong)
38. [What are the new terms, corrections and open items of sections 35 to 37?](#38-new-terms-corrections-and-what-is-still-open)
39. [Can you bring back the last session, a third time? (what git showed, which file is which, what moved, what was open)](#39-bringing-the-last-session-back-a-third-time)
    - 39a. [Which commits were there, and what did each do?](#391-what-git-showed)
    - 39b. [Where did the files stand, how do I get the `tl.dot` version back, and what did the move into `tiny1/` break?](#392-where-the-files-stood)
    - 39c. [What was still open?](#393-what-was-open)
40. [Totally lost: in the small B matrix, why do the 4 rows k0 to k3 (and the 8 columns n0 to n7) belong to "chunk 0"?](#40-why-do-k0-to-k3-belong-to-chunk-0-and-why-the-columns-are-not-part-of-a-chunk)
    - 40a. [What is the short answer (a chunk cuts K only, the columns are cut by `bx`)?](#401-the-short-answer)
    - 40b. [How do the chunk axis and the block axis cut B into four tiles (diagram and table)?](#403-two-separate-axes)
    - 40c. [Which line of the code picks the column band, the chunk and the piece inside the tile?](#404-where-each-piece-of-the-code-comes-from)
    - 40d. [What did the real kernel print (printf proof from the GPU)?](#405-proof-from-the-gpu)
    - 40e. [How is one address worked out by hand?](#406-one-address-worked-out-by-hand)
    - 40f. [Why do chunks exist? (C[0][0] and C[0][4] chunk by chunk)](#407-why-chunks-exist-the-loop-in-action)
    - 40g. [What changes in the real file with `BLOCK_SIZE_K = 64`?](#409-what-changes-in-the-real-file)
41. [Totally lost: for the small example, tables of what every thread reads, writes and calculates at each of the six steps (with code, loop logic, diagrams, a flow chart, one column per variable)](#41-every-thread-every-step-the-six-tables)
    - 41a. [What are the constants, and what does each thread compute at the top (table 0a)?](#412-table-0a-the-constants-every-thread-computes-at-the-top-of-the-kernel)
    - 41b. [What does the `bk` loop move in each pass (table 0b, flow chart)?](#413-table-0b-and-the-loop-logic)
    - 41c. [Table 1: which A elements does each thread read from global memory into shared memory?](#414-table-1-global-a-into-shared-sm_a-per-thread)
    - 41d. [Table 2: which B elements does each thread read from global memory into shared memory?](#415-table-2-global-b-into-shared-sm_b-per-thread)
    - 41e. [Table 3: which A elements does each thread read from shared memory into registers?](#416-table-3-shared-sm_a-into-the-register-reg_a-per-thread)
    - 41f. [Table 4: which B elements does each thread read from shared memory into registers?](#417-table-4-shared-sm_b-into-the-register-reg_b-per-thread)
    - 41g. [Table 5: which C elements does each thread calculate from the registers (and one accumulator over the whole loop)?](#418-table-5-registers-into-sum-which-c-elements-each-thread-calculates)
    - 41h. [Table 6: which C elements does each thread read from registers and write to global memory?](#419-table-6-registers-into-global-c-per-thread)
    - 41i. [What is the whole trip of one number (C[2][6])?](#4110-the-whole-trip-of-one-number-c26)
    - 41j. [How do I regenerate the tables?](#4111-how-to-regenerate-the-tables)
42. [What are the new terms, corrections and open items of sections 39 to 41?](#42-new-terms-corrections-and-what-is-still-open)
43. [Totally lost: can you list the formulas for the address in global memory, shared memory and registers, grid x and y, block x and y, thread id / tx / ty, the chunk, and m / n / k, and explain them on the small matrix with tables (one column per variable)?](#43-the-formula-sheet-addresses-grid-block-thread-chunk-m-n-k)
    - 43a. [What do the symbols mean, and how do the launch, the grid, the block and the thread turn into addresses?](#431-the-symbols)
    - 43b. [What is the address of an element of A, B and C in global memory (flat index, base pointers, load pointers, alignment)?](#432-addresses-in-global-memory-item-1)
    - 43c. [What is the address of an element in shared memory (SM_A transposed, SM_B, where each starts in `sm_mem`)?](#433-addresses-in-shared-memory-item-2)
    - 43d. [What is the "address" in a register (and why does `#pragma unroll` matter)?](#434-addresses-in-registers-item-3)
    - 43e. [What are `gridDim.x` and `gridDim.y`?](#435-grid-x-and-y-item-4)
    - 43f. [What are `blockDim.x`, `blockDim.y`, `bx` and `by`, and which tile of C does a block own?](#436-block-x-and-y-item-5)
    - 43g. [How do `tid`, `tx` and `ty` relate, and what do they select (load role versus compute role)?](#437-thread-tx-ty-tid-item-6)
    - 43g2. [How many `half4` loads does each thread do (`ldg_a_num`, `ldg_b_num`, `A_TILE_ROW_STRIDE`, `B_TILE_ROW_STRIDE`), and how does one thread walk through the load loops?](#437-thread-tx-ty-tid-item-6)
    - 43h. [What is a chunk in formulas (`bk`, `c`, number of chunks, `k = bk + k_inner`)?](#438-chunk-item-7)
    - 43i. [How do global `m`, `n`, `k` come from block, thread, patch and chunk, and how is `C[2][6]` a sum over `k`?](#439-m-n-k-item-8)
    - 43j. [What does every formula give for one sample thread (cheat sheet)?](#4310-the-cheat-sheet-every-formula-on-one-sample)
    - 43k. [How were the formulas checked against the GPU, and how do I re-run it?](#4311-how-the-formulas-were-checked-and-how-to-re-run-it)
44. [What are the new terms, corrections and open items of section 43?](#44-new-terms-corrections-and-what-is-still-open)
45. [Can you add the formulas of `ldg_a_num` and `ldg_b_num` to the tables? (how many `half4` loads does each thread do, with code, diagrams, a flow chart and tables)](#45-how-many-loads-does-each-thread-do-ldg_a_num-and-ldg_b_num)
    - 45a. [What do `ldg_a_num` and `ldg_b_num` mean, and what are the formulas t6 to t11?](#451-the-short-answer)
    - 45b. [Where does `ldg_a_num = BM*BK / thread_nums / 4` come from (step by step, tiny and real numbers)?](#454-where-the-formulas-come-from)
    - 45c. [Which thread loads which piece of the A tile, and in which pass (diagram)?](#455-who-loads-which-piece-diagram)
    - 45d. [What are the counts for the tiny example and the real kernel (table)?](#456-table-the-counts)
    - 45e. [How does one thread walk through the A and B load loops (tables, flow chart)?](#457-tables-one-threads-passes-through-the-load-loops)
    - 45f. [How was it checked, and what are the caveats (divisibility, the old file's bug, the unused `ldg_a_reg`)?](#4510-what-was-checked-and-how-to-re-run-it)
46. [What are the new terms, corrections and open items of section 45?](#46-new-terms-corrections-and-what-is-still-open)
47. [Can you bring back the last session? (fourth time)](#47-bringing-the-last-session-back-a-fourth-time)
    - 47a. [What did the last session do (commits, the load-count formulas)?](#471-what-the-last-session-did)
    - 47b. [What was still open?](#472-what-was-open)
48. [Totally lost: in `gemm_method_0_fixed.cu`, on the small matrices, why is A cut into chunks by columns (columns 0 to 3 are chunk 0, columns 4 to 7 are chunk 1) but B by rows (rows 0 to 3 are chunk 0, rows 4 to 7 are chunk 1)? (code, examples, diagrams, flow chart)](#48-why-is-a-cut-into-chunks-by-columns-but-b-by-rows)
    - 48a. [What is the short answer (both are cut along K; K is the columns of A and the rows of B)?](#481-the-short-answer)
    - 48b. [What is the formula, and what do A and B look like side by side (table)?](#482-the-formula)
    - 48c. [What do the two matrices look like cut into chunks (diagram with the real numbers)?](#483-the-picture-the-4x8-example-values-from-the-gpu)
    - 48d. [What did the real kernel load in each chunk (printf proof from the GPU)?](#484-proof-from-the-gpu)
    - 48e. [Which lines of code move the chunk (`base_A += BK`, `base_B += BK * N`), and how is one address worked out by hand?](#485-the-code)
    - 48f. [What is the flow chart of the chunk loop?](#486-flow-chart)
    - 48g. [How do C[0][0] = 26 and C[0][4] = 25 come out chunk by chunk?](#487-check-with-real-numbers-c00-and-c04)
    - 48h. [Why does the asymmetry disappear in shared memory?](#488-in-shared-memory-the-asymmetry-disappears)
    - 48i. [What changes in the real file with `BLOCK_SIZE_K = 64`?](#489-what-changes-in-the-real-file)
    - 48j. [How do I re-run the probe?](#4810-how-to-re-run-it)
49. [Totally lost: why do you say that writing A^T into shared memory is a 16-way bank conflict and writing B a 2-way one? (code, examples, diagrams, flow chart, GPU measurement)](#49-why-does-writing-a-transposed-cost-a-16-way-bank-conflict-and-writing-b-a-2-way-one)
    - 49a. [What is the short answer (and what did the GPU say)?](#491-the-short-answer)
    - 49b. [What are the bank rules (32 banks, 4-byte words, merge versus conflict)?](#492-the-rules)
    - 49c. [Which lane writes where (the setup of the real kernel, `SM_A`, `SM_B`)?](#493-what-the-real-kernel-does-the-setup)
    - 49d. [Why is the A^T write 16-way (lane table, diagram, why not 32-way)?](#494-write-at-the-16-way-conflict-step-by-step)
    - 49e. [Why is the B write 2-way (lane table, diagram)?](#495-write-b-the-2-way-conflict-step-by-step)
    - 49f. [Why are the reads conflict-free?](#496-the-reads-why-they-are-conflict-free-from-the-model)
    - 49g. [How do I classify any shared store (flow chart)?](#497-flow-chart-how-to-classify-one-shared-store)
    - 49h. [What did the GPU measure (calibration table: 16-way is 31.97 cycles, the B store is free)?](#498-what-the-gpu-says)
    - 49i. [Does the conflict matter for the whole kernel (padding to 65: about 1 percent, SASS counts)?](#499-does-it-matter-for-the-whole-kernel)
    - 49j. [How do I re-run it?](#4910-how-to-re-run-it)
    - 49k. [What are the caveats?](#4911-caveats)
50. [What are the new terms, corrections and open items of sections 47 to 49?](#50-new-terms-corrections-and-what-is-still-open)
    - 50a. [What are the new terms?](#501-new-terms-from-sections-47-to-49)
    - 50b. [What did I get wrong or measure wrongly, and what changed in the older sections?](#502-corrections)
    - 50c. [What is still not done?](#503-what-is-still-not-done)
51. [Totally lost: all 32 lanes of warp 0 are in bank 0 (the lane table of section 49.4), so is the A^T store a 32-way conflict, not a 16-way one? (code, examples, diagram, flow chart, GPU measurement)](#51-totally-lost-all-32-lanes-are-in-bank-0-so-why-is-the-at-store-16-way-and-not-32-way)
    - 51a. [What is the short answer (the conflict degree counts distinct words, not lanes: 32 lanes are 16 words)?](#511-the-short-answer)
    - 51b. [What is a bank (32 lockers, 4-byte words, merge versus conflict)?](#512-step-0-what-is-a-bank)
    - 51c. [What is the setup in the code (`A_TILE_COL`, `A_TILE_ROW`, line 108, where `c` and `r` come from)?](#513-the-setup-in-the-code)
    - 51d. [Which cell, half, word and bank does each lane write (lane table)?](#514-step-1-which-cell-does-each-lane-write)
    - 51e. [Why does `k` not change the bank (one row of `sm_A` is one lap of the 32 banks)?](#515-step-2-the-key-fact-one-row-of-sm_a-is-one-lap-around-the-banks)
    - 51f. [What does the bank grid look like (picture)?](#516-step-3-the-picture)
    - 51g. [How are the lanes grouped by bank and word (16 words in bank 0)?](#517-step-4-the-lanes-grouped-by-bank-then-by-word)
    - 51h. [Why do lane 0 and lane 16 share a slot (two halves of one word)?](#518-why-lane-0-and-lane-16-share-a-slot)
    - 51i. [What would a true 32-way conflict look like (diagram)?](#519-what-a-true-32-way-conflict-would-look-like)
    - 51j. [What is the flow chart and the timeline of one store?](#5110-flow-chart)
    - 51k. [What did the GPU measure (31.97 cycles is the 16-way point, a 32-way store would be 63.93)?](#5111-the-gpu-proof)
    - 51l. [Which test of mine was misleading (the same-address trap)?](#5112-a-test-of-mine-that-gave-misleading-numbers)
    - 51m. [How do I re-run it?](#5113-how-to-re-run-it)
52. [Totally lost: in `gemm_method_0_fixed.cu`, on the small matrix example, print per-thread tables for A and for B (global to shared, shared to register, following the code and the loop logic, one variable per column) and explain the bank conflict the same way (tables, code, diagrams, flow chart, SASS, GPU measurement)](#52-totally-lost-the-same-bank-analysis-per-thread-as-tables-for-a-and-b-and-what-the-compiler-really-emits)
    - 52a. [What is the short answer, and what did I correct (the B store is one `STS.64`, not a 2-way conflict)?](#521-the-short-answer-and-a-correction)
    - 52b. [Which example is used, and why not the 4x8x8 one?](#522-which-example-and-why-not-the-4x8x8-one)
    - 52c. [What does the compiler really emit (SASS: `STS.U16`, `STS.64`, `LDS.128`)?](#523-what-the-compiler-really-emits-sass)
    - 52d. [What is the one rule (words, passes, minimum)?](#524-the-rule-one-rule-for-every-instruction)
    - 52e. [Matrix A: what does each thread read from global, write to shared and read into registers (tables A1 to A4, the `i` loop, the bank grouping)?](#525-matrix-a)
    - 52f. [Matrix B: the same tables (B1 to B4, compiled `STS.64` versus the scalar view)?](#526-matrix-b)
    - 52g. [What is the flow chart that classifies one shared access?](#527-flow-chart-classify-one-shared-access)
    - 52h. [What did the GPU measure (the `STS.64` calibration; why the `LDS.128` evidence is weak)?](#528-what-the-gpu-measured)
    - 52i. [How do I re-run it?](#529-how-to-re-run-it)
    - 52j. [What are the caveats?](#5210-caveats)
53. [What are the new terms, corrections and open items of sections 51 and 52?](#53-new-terms-corrections-and-what-is-still-open)
    - 53a. [What are the new terms?](#531-new-terms-from-sections-51-and-52)
    - 53b. [What did I get wrong, and which older statements are superseded?](#532-corrections)
    - 53c. [What is still not done?](#533-what-is-still-not-done)
54. [Totally lost: in `gemm_method_0_fixed.cu`, what does each `++vv` mean in shared memory (one byte, one half = 2 bytes, or one word = 4 bytes of address)? And the same for `k_inner`, `rm` and `rn` in the compute loop (code, measured addresses, SASS, diagram, flow chart)](#54-totally-lost-what-does-each-vv-k_inner-rm-and-rn-move-in-shared-memory-one-byte-one-half-or-one-word)
    - 54a. [What is the short answer (the step depends on which index the variable sits in; a row step is 128 bytes, a column step 2 bytes)?](#541-the-short-answer)
    - 54b. [Why is one index step 2 bytes (the shared arrays are `half*`; `SM_A` and `SM_B` are `row*64 + col`)?](#542-the-rule-the-pointer-is-a-half)
    - 54c. [What does `++vv` move in the A store (+128 bytes, table from the GPU, SASS offsets)?](#543-what-vv-means-in-the-a-store-128-bytes)
    - 54d. [What does `++vv` move in the B store (+2 bytes, why it becomes one `STS.64`)?](#544-what-vv-means-in-the-b-store-2-bytes)
    - 54e. [How is `vv` different from the lane (one thread's four stores versus the lanes of one instruction)?](#545-vv-is-not-the-lane)
    - 54f. [What does `++k_inner` move (+128 bytes, and why the loop is gone in the SASS)?](#546-k_inner-128-bytes-it-is-the-row-in-a-and-in-b)
    - 54g. [What do `++rm` and `++rn` move (+2 bytes, one `LDS.128`)?](#547-rm-and-rn-2-bytes-they-are-the-column)
    - 54h. [Where are `rm` and `rn` not shared-memory steps (registers `reg_a`, `reg_b`, `sum`; the C write in global memory)?](#548-rm-and-rn-are-not-always-shared-memory-steps)
    - 54i. [What is the flow chart from a loop variable to a byte?](#549-flow-chart-from-a-loop-variable-to-a-byte)
    - 54j. [How do I re-run it?](#5410-how-to-re-run-it)
    - 54k. [What are the new terms and caveats?](#5411-new-terms-and-caveats)
55. [Totally lost: in `gemm_method_0_fixed.cu`, is it correct that each lane (thread) processes one word (4 bytes), which is 2 halves? (instructions, measured bytes per lane, who owns each word, code, diagram, flow chart)](#55-totally-lost-is-it-correct-that-each-lane-thread-processes-one-word-4-bytes-which-is-2-halves)
    - 55a. [What is the short answer (no: a word is the bank's width, a lane handles 2, 8 or 16 bytes depending on the instruction)?](#551-the-short-answer)
    - 55b. [What are the two different questions (data per lane versus the width of a bank slot)?](#552-two-different-questions)
    - 55c. [What does the compiler emit (SASS: `LDG.E.64`, `STS.U16`, `STS.64`, `LDS.128`, `STG.E.U16`)?](#553-what-the-compiler-emits-sass)
    - 55d. [How many bytes, halves and words does one lane handle, and how many lanes share a word (measured table)?](#554-what-one-lane-handles-the-measured-table)
    - 55e. [Who owns each word in the A store, B store, A and B reads and the global load (lane lists, diagrams)?](#555-who-owns-each-word)
    - 55f. [Where in the code is the width decided (`half4`, adjacent versus a row apart)?](#556-where-the-code-decides-the-width)
    - 55g. [What is the flow chart from the data layout to the instruction width?](#557-flow-chart)
    - 55h. [What does this change in the bank-conflict story?](#558-what-this-changes-in-the-bank-conflict-story)
    - 55i. [How do I re-run it?](#559-how-to-re-run-it)
    - 55j. [What are the new terms and caveats?](#5510-new-terms-and-caveats)
56. [Totally lost: what is the unit of `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K`, `THREAD_SIZE_M` and `THREAD_SIZE_N` (64 bytes, 64 halves or 64 words)? (code, measured conversions, examples, diagram, flow chart)](#56-totally-lost-what-is-the-unit-of-block_size_m-block_size_n-block_size_k-thread_size_m-and-thread_size_n-64-bytes-64-halves-or-64-words)
    - 56a. [What is the short answer (matrix elements; in memory one element is one half, so 64 halves)?](#561-the-short-answer)
    - 56b. [What does each of the five constants count (and 8 elements per thread versus 8 threads)?](#562-the-five-constants-and-what-they-count)
    - 56c. [What is one element, and where does the storage type change (half in memory, float in registers)?](#563-what-one-element-is-and-where-the-storage-type-changes)
    - 56d. [What are all the conversions to bytes, words, threads, blocks and chunks (measured)?](#564-all-the-conversions-measured)
    - 56e. [Which rows, columns and patch does a block, a thread and a chunk own (examples, diagram)?](#565-examples-reading-the-constants-as-elements)
    - 56f. [Why is 64 halves also 128 bytes and 32 words (one lap of the banks)?](#566-why-64-halves-is-also-128-bytes-and-32-words-and-why-that-matters)
    - 56g. [What is the flow chart from a constant to a quantity?](#567-flow-chart-from-a-constant-to-a-quantity)
    - 56h. [Where else does the 64 show up (`ldg_a_num`, strides, registers)?](#568-other-places-where-the-64-shows-up)
    - 56i. [How do I re-run it?](#569-how-to-re-run-it)
    - 56j. [What are the new terms and caveats?](#5610-new-terms-and-caveats)
57. [Totally lost: from which piece of code does it follow that two lanes access the same word (Table A3: lanes 0 and 16, 1 and 17, ...)? (line-by-line trace, brute force, what-if cases, diagram, flow chart)](#57-totally-lost-from-which-piece-of-code-does-it-follow-that-two-lanes-access-the-same-word-table-a3)
    - 57a. [What is the short answer (no single line; six lines and `word = byte / 4`)?](#571-the-short-answer)
    - 57b. [Which six lines of code are involved (lines 44, 45, 91, 93, 95, 108, 62-64)?](#572-the-six-lines)
    - 57c. [What are the values, line by line, for lanes 0 and 16, 1 and 17, 5 and 21 (checked against the GPU)?](#573-step-by-step-three-pairs-of-lanes)
    - 57d. [What is the rule (same `k` and same `m/2`) and what does each condition mean?](#574-the-rule-and-what-each-condition-does)
    - 57e. [Which pairs of lanes ever share a word (brute force: exactly `(c, c+16)`)?](#575-brute-force-every-pair-of-lanes)
    - 57f. [Which code decisions are needed (transposed layout, adjacent tile rows, even `i`) and what if they differ?](#576-which-code-decisions-make-it-happen)
    - 57g. [What does it look like (diagram of one row of `sm_A`)?](#577-diagram)
    - 57h. [What is the flow chart from the source to "same word"?](#578-flow-chart-from-the-source-to-same-word)
    - 57i. [How does this connect to the 16-way bank conflict?](#579-how-this-connects-to-the-bank-conflict)
    - 57j. [How do I re-run it?](#5710-how-to-re-run-it)
    - 57k. [What are the new terms and caveats?](#5711-new-terms-and-caveats)
58. [Totally lost: in Table A2 (the shared stores of warp 0), which unit do the values use (byte, half, word, or something else)? E.g. `a_col = k0` = 0, 4, 8, 12 and `half idx` = 0, 256, 512, 768 (code, measured conversions, diagram, flow chart)](#58-totally-lost-which-unit-do-the-values-of-table-a2-use-byte-half-word-or-something-else)
    - 58a. [What is the short answer (several units, one per column: elements, halves, words, a bank label)?](#581-the-short-answer)
    - 58b. [What is the unit of every column of Table A2?](#582-the-unit-of-every-column)
    - 58c. [Why do elements and halves look like different units (coordinates versus a flat index)?](#583-why-elements-and-halves-look-like-different-units-they-are-not)
    - 58d. [What are all the units side by side for the same lanes (elements, halves, bytes, words, bank)?](#584-all-the-units-side-by-side)
    - 58e. [What are the four `vv` columns of one lane in all four units?](#585-the-four-vv-columns-of-one-lane)
    - 58f. [Why does a step of 4 columns become 256 halves along the lanes?](#586-how-to-read-the-lane-steps-of-the-table)
    - 58g. [What is the flow chart from a column to a bank?](#587-flow-chart-from-a-column-to-a-bank)
    - 58h. [How do I re-run it?](#588-how-to-re-run-it)
    - 58i. [What are the new terms and caveats?](#589-new-terms-and-caveats)
59. [Totally lost: is it correct that a bank conflict needs (1) threads of the same warp, (2) the same bank, (3) the same instruction cycle, (4) different addresses in the same bank? (truth table, GPU timing, corrected list, flow chart)](#59-totally-lost-is-it-correct-that-a-bank-conflict-needs-1-threads-of-the-same-warp-2-the-same-bank-3-the-same-instruction-cycle-4-different-addresses-in-the-same-bank)
    - 59a. [What is the short answer (necessary but not exactly right, and not sufficient)?](#591-the-short-answer)
    - 59b. [Why must it be different words and not different addresses (two lanes in one word)?](#592-why-different-address-is-wrong-it-must-be-different-words)
    - 59c. [Why does the same instruction matter (the four `vv` stores of the A^T store are four separate 16-way conflicts)?](#593-why-same-instruction-matters-in-this-kernel)
    - 59d. [Why do active lanes matter (masked-off lanes do not count; measured 31.97, 15.99, 8.00 cycles)?](#594-active-matters-masked-off-lanes-do-not-count)
    - 59e. [Why are the four conditions not sufficient (S7 versus S8)?](#595-why-the-four-conditions-are-not-sufficient)
    - 59f. [What does the table of scenarios S1 to S8 say (model)?](#596-the-table-of-scenarios-model)
    - 59g. [What is the corrected list of conditions?](#597-the-corrected-list)
    - 59h. [What is the flow chart?](#598-flow-chart)
    - 59i. [How do I re-run it?](#599-how-to-re-run-it)
    - 59j. [What are the new terms and caveats?](#5910-new-terms-and-caveats)
60. [Totally lost: why is there NO conflict in S7 (B store `STS.64`, all 32 lanes: lane 0 on words 0 and 1, lane 16 on words 32 and 33), and how are "passes" and "minimum" calculated? (four steps, worked example, diagram, flow chart)](#60-totally-lost-why-is-there-no-conflict-in-s7-b-store-sts64-all-32-lanes-and-how-are-passes-and-minimum-calculated)
    - 60a. [What is the short answer (64 words, at most 32 per pass, so 2 passes is the best possible)?](#601-the-short-answer)
    - 60b. [What are the two hardware facts (32 banks of 4 bytes, one word per bank per pass)?](#602-two-facts-about-the-hardware)
    - 60c. [How are passes and minimum calculated (the four steps)?](#603-how-passes-and-minimum-are-calculated-four-steps)
    - 60d. [How does S7 work out, step by step, on the real B store (GPU-verified lane addresses)?](#604-s7-worked-out-the-real-b-store-sts64-32-lanes)
    - 60e. [Why is S8 (the same two lanes alone) a conflict?](#605-s8-the-same-two-lanes-alone-which-is-a-conflict)
    - 60f. [What do other lane strides and other widths give (passes, minimum, measured cycles)?](#606-other-lane-strides-and-other-widths)
    - 60g. [What is the diagram of S7 versus a real conflict?](#607-diagram-s7-versus-a-real-conflict)
    - 60h. [What is the flow chart?](#608-flow-chart)
    - 60i. [How do I re-run it?](#609-how-to-re-run-it)
    - 60j. [What are the new terms and caveats?](#6010-new-terms-and-caveats)
61. [Totally lost: explain it again from the kernel code: why is there NO conflict in the B store (`STS.64`, all 32 lanes), and how are "passes" and "minimum" calculated? (lane addresses from the kernel's index lines, standalone script, diagram, flow chart)](#61-totally-lost-explain-it-again-from-the-kernel-code-why-is-there-no-conflict-in-the-b-store-sts64-all-32-lanes-and-how-are-passes-and-minimum-calculated)
    - 61a. [What is the short answer (the four conditions are necessary but not sufficient; the test is passes > minimum)?](#611-the-short-answer)
    - 61b. [What are the two hardware facts (32 banks of 4 bytes, one word per bank per pass)?](#612-two-facts-about-the-hardware)
    - 61c. [How are passes and minimum calculated (the four steps, as code)?](#613-how-passes-and-minimum-are-calculated-four-steps)
    - 61d. [Which lines of `gemm_method_0_fixed.cu` give the lane addresses of the B store (lane stride 8 bytes)?](#614-where-the-lane-addresses-come-from-in-gemm_method_0_fixedcu)
    - 61e. [What is the demo script (`explain_no_conflict.py`)?](#615-the-demo-script)
    - 61f. [What does it print, and how do I read it?](#616-what-the-script-prints-and-how-to-read-it)
    - 61g. [What is the diagram?](#617-diagram)
    - 61h. [What is the flow chart?](#618-flow-chart)
    - 61i. [What do S8 and the A^T store give for contrast?](#619-the-same-lanes-other-cases-s8-and-the-at-store)
    - 61j. [How do I re-run it, and what are the new terms and caveats?](#6110-how-to-re-run-it-new-terms-and-caveats)
62. [Totally lost: why does lane stride 16 B use 16 banks, and lane stride 32 B use 8 banks (the table of section 60.6)? (bank list lane by lane, formula, script, flow chart)](#62-totally-lost-why-does-lane-stride-16-b-use-16-banks-and-lane-stride-32-b-use-8-banks-the-table-of-section-606)
    - 62a. [What is the short answer (banks used = 64 / S, passes = S)?](#621-the-short-answer)
    - 62b. [What is the table (a thought experiment, not your kernel)?](#622-what-the-table-is-a-thought-experiment)
    - 62c. [What is the one idea (bank = word % 32, two banks per lane)?](#623-the-one-idea-bank--word--32-two-banks-per-lane)
    - 62d. [How do strides 8 B, 16 B, 32 B and 64 B work out, lane by lane?](#624-stride-8-b-all-32-banks)
    - 62e. [What is the diagram of the banks touched?](#628-diagram-which-banks-get-touched---used---idle)
    - 62f. [What is the formula, and the table with measured cycles?](#629-the-pattern-in-one-formula)
    - 62g. [What is the demo script (`stride_banks.py`) and what does it print?](#6210-the-demo-script)
    - 62h. [What is the flow chart?](#6211-flow-chart)
    - 62i. [How does it tie back to the B store and the A^T store?](#6212-how-this-ties-back-to-the-kernel)
    - 62j. [How do I re-run it, and what are the new terms and caveats?](#6213-how-to-re-run-it-new-terms-and-caveats)
63. [Totally lost: which piece of code makes warp 0 read rows 0,1, then warp 1 rows 2,3, then warp 0 rows 4,5 for matrix A (and not warp 0 rows 0 to 31, warp 1 rows 32 to 63)? (the lines, trace, alternative as code, comparison script)](#63-totally-lost-which-piece-of-code-makes-warp-0-read-rows-01-then-warp-1-rows-23-then-warp-0-rows-45-for-matrix-a-and-not-warp-0-rows-0-to-31-warp-1-rows-32-to-63)
    - 63a. [What is the short answer (`a_row = i + tid / 16`; both mappings are equally valid)?](#631-the-short-answer)
    - 63b. [Which lines of code decide it?](#632-the-code-that-does-it)
    - 63c. [How does the first trip work out, and what do all 16 trips look like?](#633-working-it-out-for-the-first-trip-i--0)
    - 63d. [What is the diagram?](#635-diagram)
    - 63e. [What would the alternative (warp 0 = rows 0 to 31) look like as code?](#636-your-alternative-blocked-as-code)
    - 63f. [What is the demo script (`a_rows.py`) and what does it print?](#637-the-demo-script)
    - 63g. [Why is the interleaved mapping in the kernel?](#639-so-why-is-the-interleaved-one-in-the-kernel)
    - 63h. [What is the flow chart?](#6310-flow-chart)
    - 63i. [How do I re-run it, and what are the new terms and caveats?](#6311-how-to-re-run-it-new-terms-and-caveats)

Sections 61 to 63 were added last. Section 61 explains again, from the kernel's own index lines and one self-contained script, why the
B store (`STS.64`) is not a bank conflict even though all four conditions hold for lanes 0 and 16 (the conditions are necessary
but not sufficient; the test is passes > minimum), with the four-step calculation, a diagram and a flow chart. Section 62 shows
why lane stride 16 B uses 16 banks and lane stride 32 B uses 8 banks in the table of section 60.6 (banks used = 64 / S, passes =
S, where S is the lane stride in words). Section 63 finds the code that makes warp 0 load rows 0 and 1, warp 1 rows 2 and 3, and so
on for matrix A (`a_row = i + tid / 16`, stride 4), writes your alternative (warp 0 = rows 0 to 31) as code, and shows that both
load every element once, touch the same global sectors and have the same 16-way A^T conflict. New helper files:
`explain_no_conflict.py`, `stride_banks.py` and `a_rows.py` in `cuda/leetgpu/gemm/bank_conflict/`.

Sections 59 and 60 were added before those. Section 59 tests the four conditions for a bank conflict (same warp, same bank, same
instruction, different address): the first two are right, the third is "the same warp instruction with active lanes", the
fourth is "different words" (two lanes in one word do not conflict), and they are not sufficient; it has a truth table of
eight scenarios and a GPU timing with masked-off lanes. Section 60 shows how passes and minimum are calculated in four steps
(passes = the most distinct words in one bank, minimum = ceil(distinct words / 32)) and why the B store (`STS.64`, 64 words,
2 passes, minimum 2) is not a conflict while the same two lanes alone are. New helper files: `conflict_conditions.py` and
`passes_minimum.py` in `cuda/leetgpu/gemm/tiny1/`, and `bench_conditions.cu` in `cuda/leetgpu/gemm/bank_conflict/bank/`.

Section 58 was added before those. It gives the unit of every column of Table A2 (the shared stores of warp 0): `a_row` and `a_col`
are element coordinates, the `half idx` columns are positions in the `half` array (256 halves = 512 bytes, not 256 bytes),
the `word` column is `half idx / 2`, and the bank is a label from 0 to 31. All units are shown side by side for the same
lanes, checked against the GPU. New helper file: `units_in_table.py` in `cuda/leetgpu/gemm/tiny1/`.

Sections 56 and 57 were added before that. Section 56 answers what the unit of the five tile constants (`BLOCK_SIZE_M`, `_N`, `_K`,
`THREAD_SIZE_M`, `_N`) is: matrix elements, one `half` (2 bytes) each in memory, so 64 means 64 halves, 128 bytes, 32 words;
the thread, block, chunk and register counts that follow from them are printed by a small host program. Section 57 shows
which lines of code make two lanes (`c` and `c + 16`) write the same 4-byte word in the A^T store (Table A3): lines 44, 45,
91, 93, 95, 108 and 62-64 together, traced line by line, checked on the GPU and with a brute-force scan of every lane pair,
plus the three code decisions the pairing depends on. New helper files: `units_check.cu` and `same_word_trace.py` in
`cuda/leetgpu/gemm/tiny1/`.

Section 55 was added before those. It answers whether each lane handles one word (4 bytes = 2 halves): no, a word is the width of
one bank slot, not the data of one lane. One lane handles 2 bytes in the A store (`STS.U16`, so two lanes share a word),
8 bytes in the global loads and the B store (`LDG.E.64`, `STS.64`: 2 words) and 16 bytes in the shared reads (`LDS.128`: 4
words, several lanes reading the same ones). It gives the measured table, who owns each word, and the SASS counts. New
helper file: `lane_widths.py` in `cuda/leetgpu/gemm/tiny1/`.

Section 54 was added before that. It answers what each `++vv`, `++k_inner`, `++rm` and `++rn` moves in shared memory: the arrays
are `half*`, so one index step is 2 bytes; a column step (`rm`, `rn`, and `vv` in B) is 2 bytes and a row step (`k_inner`,
and `vv` in the transposed A store) is 128 bytes = 32 words. Every step is measured on the GPU (byte offsets printed
from the real kernel) and checked in the SASS (`+0x80` per `k_inner`, 0 local-memory instructions, 4160 `FFMA`), and it
separates `vv` (one thread's four stores) from the lane (the threads of one instruction). New helper file:
`index_steps.py` in `cuda/leetgpu/gemm/tiny1/`.

Sections 51 to 53 were added before that. They answer why the transposed store of A is a 16-way bank conflict and not a
32-way one (the conflict degree counts the distinct 4-byte words in the busiest bank, not the lanes: lane `c` and
lane `c + 16` write the two halves of one word), step by step with lane tables, the bank grid, a flow chart and a
calibrated GPU timing (31.97 cycles is the 16-way point, a 32-way store would take 63.93). Then they give per-thread
tables for A and for B (global to shared, shared to register, with the loop logic, one column per variable, every
value checked against a GPU run) and show from the SASS that the compiler stores B with one 8-byte `STS.64` and loads
with `LDS.128`, so the "B store is 2-way" of sections 36.8 and 49 holds only for the scalar reading of the source and
is corrected (section 53.2). New helper files: `bank_walk.py`, `bank_tables.py`, `bank_tables.md` and
`bank_same_address_trap.cu` in `cuda/leetgpu/gemm/tiny1/`, and `bench128.cu` in `cuda/leetgpu/gemm/bank_conflict/bank/`.

Sections 47 to 50 were added before those. They bring the session back a fourth time, explain why A is cut into chunks
by columns but B by rows (both are cut along K, with the code, the pointer steps, a diagram and `printf` output
from the real kernel), and derive why the transposed store of A into shared memory is a 16-way bank conflict while
the store of B is only 2-way, with lane tables, diagrams, a flow chart, a calibrated timing on the GPU (the 16-way
store costs 31.97 cycles, the B store is free) and a whole-kernel test with a padded layout (about 1 percent
faster). New helper files in `cuda/leetgpu/gemm/tiny1/`: `ab_chunk_probe.sh`, `bank_sim.py`, `bank_bench.cu` and
`bank_padded_timing.sh`.

Sections 45 and 46 were added before those. They explain `ldg_a_num` and `ldg_b_num` on their own: how many `half4`
loads each thread does per chunk, where `BM*BK / thread_nums / 4` comes from, the tile row strides, who loads
which piece of the tile in which pass (diagram), and one thread's walk through the A and B load loops, in tables
for the tiny example and the real kernel (new helper file: `load_owner_map.py` in `cuda/leetgpu/gemm/tiny1/`).
The same rows and tables were also put into the formula sheet of section 43 earlier (section 46.2).

Sections 43 and 44 were added before that. They give the formula sheet for `gemm_method_0_fixed.cu`: the address of an
element in global memory, in shared memory and in registers, `gridDim`, `blockDim`, `bx` / `by`, `tid` / `tx` /
`ty`, how many `half4` loads each thread does (`ldg_a_num`, `ldg_b_num`, the tile row strides), the chunk and
`m` / `n` / `k`, each one worked out on the small 4x8 times 8x8 example in tables (one column
per variable) and cross-checked against the GPU (new helper files: `formula_tables.py` and `formula_tables.md`
in `cuda/leetgpu/gemm/tiny1/`).

Sections 39 to 42 were added before those. They bring the session back a third time, explain why a "chunk" is a slice
of K only (and why the columns of B are cut by the block index `bx`, not by the chunk), and give one table per
step of `gemm_method_0_fixed.cu` for every thread of the small 4x8 times 8x8 example (global to shared, shared
to registers, registers to `sum`, `sum` to global C). The tables come from `printf` probes in the real kernel
and every value is checked by a script (new helper files: `b_chunk_why.sh`, `thread_tables.py` and
`thread_tables.md` in `cuda/leetgpu/gemm/tiny1/`).

Sections 35 to 38 were added before that. They bring back the last session, explain what global and shared memory hold
in `gemm_method_0_fixed.cu` and who reads and writes what, and trace a small 4x8 times 8x8 example through the
kernel (new helper files: `example_4x8_run.sh`, `example_4x8_main.cu`, `example_4x8_trace.py` and
`gmem_smem_mapping_check.py` in `cuda/leetgpu/gemm/`).

Sections 21 to 29 were added later, after the first version of this document. They quote line numbers from
`gemm_method_0_fixed.cu` (not from `gemm_method_0.cu`), because that is the file that actually runs. Sections 26
to 29 use two more helper files in this folder: `reader_counts_check.py` (CPU, brute-force counts) and
`tiny_a_read_trace.sh` (runs the real kernel on the GPU at 4x4).

Topics covered: GEMM and its alpha / beta form, fp16 storage with fp32 accumulation, FLOP counting
(2 x M x N x K), row-major addressing, global versus shared memory, data reuse, tiling, outer products,
register blocking (a patch per thread), grids and blocks and threads, `blockIdx` / `threadIdx` / `tid`,
`half4` vector loads and alignment, coalescing, loading a transposed A tile into shared memory,
`__syncthreads()` (and why there are two), zero padding for ragged edges, the `alpha*sum + beta*C` epilogue,
dynamic shared memory, template constants and `constexpr`, integer-division pitfalls, a copy-paste bug that
turns a loop stride into zero, dead code, misaligned-address crashes, the BLAS rule that `beta = 0` must not
read C, tensor cores versus CUDA cores, Triton masks, `tl.dot`, `tl.program_id`, and benchmarking with CUDA
events and `triton.testing.do_bench`.

Added later (sections 21 to 25): what `THREAD_SIZE_M` / `THREAD_SIZE_N` really size (a patch of C, not elements
of A), the register-blocking trade-off (FMAs per shared-memory read), the tile-local versus whole-matrix
coordinate systems (`a_row` / `a_col` versus `global_row` / `global_col`), why the A-tile copy covers every
element exactly once, dead code in the load loop, and the unit rule "a tile counter is multiplied by the tile
size, an element offset is not" (`by` versus `bk`), why A is transposed into `[k][m]` in shared memory while B
is copied as is, shared-memory banks (32 banks of 4-byte words), broadcast versus bank conflicts, conflict
degree, why a 64-half row stride is an unlucky stride, the trade-off of a conflicted store for a conflict-free
read, padding a row to 65 halves, and how to find which thread reads which byte of shared memory, why the
threads of one `ty` read the same A address (they own the same rows of C), which statements of the compute loop
touch shared memory (`LDS`) and which are register-only (`HADD2.F32`, `FFMA`), reading SASS with `cuobjdump`
and `-Xptxas -v`, vectorised `LDS.128` loads, register spills, and why a profiler run is needed to confirm
conflict counts.

Added later (sections 26 to 29): what the block constants (64x64x64) and thread constants (8x8) size, why a block
needs K-steps because it cannot hold all of A, the count of outputs / shared-memory reads / FMAs for one thread
(64 / 2048 / 2048 / 16384) and how it comes from the dot-product length K, FMAs per loaded value (4) and why the
8x8 patch gives that reuse, counting by brute force that every shared-memory value has exactly 8 readers, the
warp split (a `ty` row of readers sits in one warp, a `tx` column is split 4 and 4 over two warps, so B needs two
broadcasts), what one warp instruction asks for (4 A addresses, 8 B addresses), why `tx` is a thread identity and
not a loop, the 320, 321, 322 walk of one `ty` group as a step-by-step trace on a 16-thread, a 4-thread and the
real GPU run, the plain-words picture of numbered boxes on a shelf, original A versus the transposed `sm_A`, box
number `k*4 + m`, and why laying the thread grid over A as quadrants is the wrong picture (A is cut into strips
by `ty` only).

Sections 30 to 34 were added after that. They describe the one-file Triton GEMM and its plain version without
`tl.dot`. The two files are committed as `gemm_v0.py` (the `tl.dot` version, commit `f6c5ac1`) and `gemm_v1.py`
(the plain version, commit `2ccfb06`); section 30.2 explains which file is which. These sections replace the
Triton figures of sections 15, 16, 18 and 19 (the differences are listed in section 34.2).

Added later (sections 30 to 34): the 10 requirements for the Triton file and how each was met, one kernel with
`DEBUG` / `COUNT` / `ALIGN8` / `BETA_IS_ZERO` constexpr switches, running debug mode on the Triton CPU interpreter
(`TRITON_INTERPRET=1`, `tl.device_print` of whole tensors, one process per mode), grid axes and program ids,
index vectors and boolean masks, the 2-D address trick (`rm[:, None] * K + k[None, :]`), `pick_cfg` (the biggest
tile that fits shared memory and fills half the SMs), the 8 software perf counters and their model (programs,
k steps, A and B loaded, MACs executed, useful MACs, C read, C stored), tile efficiency, reuse in FLOP per byte,
A and B re-read factors, 590 exact tests (float64 reference, values in {-1, 0, 1}, a NaN canary after C, NaN in C
for `beta = 0`), mutation testing, a sweep of tile sizes, why K or N not divisible by 16 gave scalar 2-byte loads
(PTX: `ld.global.b16` versus `ld.global.v4.b32`, no `cp.async`, hundreds of spilled registers), the failed attempts
`tl.multiple_of` and `tl.assume`, the `K // 8 * 8` trick, TMA descriptors (+10 percent, not used), grouped program
order and warp specialization (no gain), splitting the epilogue into two column halves with `tl.reshape`,
`tl.permute` and `tl.split`, two hardware limits (shared memory 262144 versus 232448 bytes, tensor memory 576
versus 512 columns), `do_not_specialize`, wave quantization on odd shapes, the plain version with no `tl.dot`
(the literal outer-product loop at 3 to 9 TFLOP/s, then a broadcast multiply and `tl.sum` over a chunk of
`BLOCK_K` at 25 to 45 TFLOP/s), a flat configuration sweep, comparison against cuBLAS fp32 and fp16, the
summation-order difference from CUDA, and a full explanation of `acc`, the accumulator tile: its three phases,
a chunk-by-chunk example, why it is fp32 (an fp16 sum of 4096 ones sticks at 2048), why alpha and beta are
applied once after the loop, and how it maps to CUDA's `float sum[8][8]`.

---

## 1. Bringing back the last session

You asked me to "bring back the last session". Memory and git told me this:

| Where I looked | What it said |
|---|---|
| Puppy Kennel (repo wing) | the newest GEMM notes were two entries from Nov 25 01:16 and 01:23 (UTC) |
| `git log` | the last commit was the CUDA ELL SpMV (`1e8a535`), nothing about GEMM |
| `git status` | the whole `cuda/leetgpu/gemm/` folder was untracked |

The GEMM session went like this:

```
 01:11  gemm_method_0.cu is 0 bytes (the editor had not saved it)
          -> I refused to invent an explanation, and offered 3 options
 01:21  you saved the real file (8.3 KB)
 01:22  I wrote probes in /tmp/gemm_probe/, compiled your file as is and a 1-line-fixed copy
          -> your file HANGS, the fixed copy is exact
 01:23  I wrote the first explanation (the same material as sections 4 to 12 below)
```

State of `cuda/leetgpu/gemm/` at that point:

| File | Meaning |
|---|---|
| `gemm_method_0.cu` | your original (bug still in) |
| `gemm_method_0_fixed.cu` | copy with the fix |
| `gemm_method_0_probe.cu`, `gemm_method_0_odd.cu` | harnesses that `#include` the fixed file |
| `probe_asis`, `probe_fixed`, `odd` | compiled binaries (about 1 MB each, not source) |
| `tmp0.txt` | a diff dump, junk |

---

## 2. What problem is GEMM?

GEMM stands for **GE**neral **M**atrix **M**ultiplication. It is the most important routine in numerical
computing: neural-network layers, attention, and most of scientific computing reduce to it.

```
 C = alpha * (A x B) + beta * C_old

 A : M x K        B : K x N        C : M x N         (all stored row-major, element type fp16)
 solve(A, B, C, M, N, K, alpha, beta)                 (the LeetGPU signature)

 In words, for every output cell:

 C[m][n] = alpha * ( A[m][0]*B[0][n] + A[m][1]*B[1][n] + ... + A[m][K-1]*B[K-1][n] ) + beta * C_old[m][n]
                     \_______________ dot product of row m of A and column n of B ______________/
```

The shape rule: the **inner** dimension K must match. `(M x K) x (K x N)` gives `(M x N)`.

### 2.1 A tiny example (M=2, K=3, N=2, alpha=1, beta=0)

```
      A (2x3)          B (3x2)               C (2x2)
    [ 1  2  3 ]      [ 1  0 ]          [ 1*1+2*0+3*2   1*0+2*1+3*1 ]     [  7   5 ]
    [ 4  5  6 ]  x   [ 0  1 ]    =     [ 4*1+5*0+6*2   4*0+5*1+6*1 ]  =  [ 16  11 ]
                     [ 2  1 ]
```

### 2.2 The alpha and beta part

The two scalars make this one routine cover several jobs:

| alpha | beta | What you get |
|---|---|---|
| 1 | 0 | plain `C = A x B` (the old contents of C are ignored) |
| 1 | 1 | accumulate: `C = A x B + C` |
| 2 | 0.5 | scaled: `C = 2*(A x B) + 0.5*C` |
| 0 | 1 | leave C unchanged (a useful test: the product contributes nothing) |

With the example above and alpha = 2, beta = 0.5, and an old C value of 4 at position [0][0]:
`2 * 7 + 0.5 * 4 = 16`.

### 2.3 Row-major addressing

All three matrices are flat arrays. Element `[row][col]` of a matrix with `W` columns lives at `row * W + col`:

```
 A[m][k]  is  A[m*K + k]        B[k][n]  is  B[k*N + n]        C[m][n]  is  C[m*N + n]
```

This is why K and N show up as "strides" in the pointer arithmetic of every kernel below.

### 2.4 fp16 storage, fp32 accumulation

- Inputs and the output are `half` (fp16, 2 bytes). That halves memory traffic compared to fp32.
- The running sum is kept in `float` (fp32). Adding thousands of fp16 products in fp16 would lose precision.
- The result is rounded to fp16 **once**, at the very end.

### 2.5 How much work is it?

Each output cell needs K multiplies and K adds (K fused multiply-adds, FMAs). There are M * N cells:

```
 FLOPs = 2 * M * N * K            (one FMA = 2 floating-point operations)

 1024 x 1024 x 1024  ->  2.1 billion FLOPs
 4096 x 4096 x 4096  ->  137 billion FLOPs
```

The data is only `M*K + K*N + M*N` numbers. For big matrices there is far more arithmetic than data, so a good
kernel can be limited by arithmetic rather than memory, if it reuses data well. Section 3 is about that reuse.

---

## 3. Why tiling?

### 3.1 The naive kernel

One thread per output cell. Thread (m, n) loops over k and reads `A[m][k]` and `B[k][n]` from global memory:

```
 for k in 0..K-1:   sum += A[m*K + k] * B[k*N + n]       -> 2 global loads for 1 FMA
```

Total global loads: `2 * M * N * K` halves. Global memory is slow (hundreds of cycles of latency), so this
kernel spends most of its time waiting. And the same numbers are read again and again: row m of A is read by
all N threads of that row, column n of B by all M threads of that column.

### 3.2 The tiled idea

Let a block of threads cooperate. They load a **chunk** of A and a chunk of B into **shared memory** (fast,
on-chip, shared by the block), and every thread then reads its operands from there many times.

```
                  slow                     fast                      fastest
 +-----------------------+   load   +-----------------+   read  +--------------------+
 | global memory (HBM)   | -------> | shared memory   | ------> | registers          |
 | A, B, C               |  once    | tile of A, B    |  many   | reg_a, reg_b, sum  |
 +-----------------------+  per     | (16 KB / block) |  times  | (per thread)       |
                            chunk   +-----------------+         +--------------------+
```

### 3.3 The numbers for this file's tile sizes

One block computes a 64 x 64 tile of C and walks along K in chunks of 64:

| Quantity | Value |
|---|---|
| halves loaded from global memory per chunk | 64*64 (A) + 64*64 (B) = 8,192 |
| FMAs done with that chunk | 64 * 64 * 64 = 262,144 |
| FMAs per loaded half | 262,144 / 8,192 = **32** |
| total global loads, whole GEMM | M*N*K / 32 halves |
| naive total global loads | 2*M*N*K halves |
| reduction | **64 times fewer** global loads |

Inside a thread there is a second level of reuse (section 4.3): 16 shared-memory reads feed 64 FMAs.

---

## 4. The core trick: a sum of outer products

The whole kernel rests on this identity.

```
 A x B  =  (column 0 of A) (x) (row 0 of B)
         + (column 1 of A) (x) (row 1 of B)
         + ...
         + (column K-1 of A) (x) (row K-1 of B)             one term per k

 (x) = outer product: every element of the column times every element of the row.
```

### 4.1 The 2x3 times 3x2 example, term by term

```
 k=0:  [1]            [1 0]        [1  0]
       [4] (x) [1 0] =        =    [4  0]

 k=1:  [2]            [0 1]        [0  2]
       [5] (x) [0 1] =        =    [0  5]

 k=2:  [3]            [2 1]        [ 6  3]
       [6] (x) [2 1] =        =    [12  6]
                                   -------
                           sum =   [ 7   5]
                                   [16  11]        = the C from section 2.1
```

### 4.2 Why it is good for a GPU

Each thread owns a small patch of C in registers. For each k it takes ONE small column of A and ONE small row
of B and adds their outer product to the patch. Nothing else is needed. All the patches are independent, so
thousands of threads can run at once.

### 4.3 The register-level reuse

With an 8 x 8 patch per thread:

```
 per k step:   read 8 values of A (a column piece)   +   read 8 values of B (a row piece)    = 16 reads
               do 8 * 8 = 64 FMAs
               -> 4 FMAs per read

 shown with a 2x2 patch:

   reg_b =        [ b0    b1 ]
                     |     |
   reg_a = [ a0 ]-- a0*b0 a0*b1       sum[0][0] += a0*b0     sum[0][1] += a0*b1
           [ a1 ]-- a1*b0 a1*b1       sum[1][0] += a1*b0     sum[1][1] += a1*b1
```

---

## 5. Three levels of splitting the work

```
 LEVEL 1  grid of BLOCKS      each block owns a 64 x 64 tile of C
 LEVEL 2  block of THREADS    each block has 8 x 8 = 64 threads
 LEVEL 3  per-thread patch    each thread owns an 8 x 8 patch of its block's tile
                              (8*8 threads * 8*8 outputs = 64*64 tile)
```

```
                    C  (M x N)                  N columns
        <---------------------------------->
    ^   +--------+--------+--------+--------+
    |   | blk    | blk    | blk    | blk    |      blockIdx.x = bx -> which column tile
    M   | (0,0)  | (1,0)  | (2,0)  | (3,0)  |      blockIdx.y = by -> which row tile
  rows  +--------+--------+--------+--------+
    |   | blk    | blk    | ...             |      grid = ( ceil(N/64) , ceil(M/64) )
    v   | (0,1)  | (1,1)  |                 |      set in solve():  blockPerGrid
        +--------+--------+-----------------+

    ONE 64x64 tile, owned by one block (8 x 8 threads):

              tx = 0    1    2   ...   7          thread (tx,ty) owns
            +----+----+----+----+----+----+      C rows  ty*8 .. ty*8+7   (inside the tile)
     ty = 0 | 8x8|    |    |    |    |    |      C cols  tx*8 .. tx*8+7
     ty = 1 |patch    |    |    |    |    |
       ...  +----+----+----+----+----+----+      its 64 results live in float sum[8][8]
     ty = 7 |    |    |    |    |    |    |
            +----+----+----+----+----+----+
```

The constants at the top of the file (lines 8 to 12) and what they imply:

| Constant | Value | Meaning |
|---|---|---|
| `BLOCK_SIZE_M` / `BLOCK_SIZE_N` | 64 / 64 | the tile of C that one block computes |
| `BLOCK_SIZE_K` | 64 | the block walks K in steps of 64 |
| `THREAD_SIZE_M` / `THREAD_SIZE_N` | 8 / 8 | the patch of C that one thread computes |
| threads per block | (64/8) x (64/8) = **64** | `dim3(8, 8)` in `solve()`, two warps |
| shared memory per block | 64 * (64+64) * 2 bytes = **16 KB** | one A tile plus one B tile |
| registers per thread (main ones) | `sum[8][8]` = 64 floats, `reg_a[8]`, `reg_b[8]` | 80 floats |

---

## 6. Flow chart of the whole kernel

```
 start: block (bx,by), thread (tx,ty), tid = ty*8 + tx
   |
   v
 sum[8][8] = 0                              (fp32 registers, line 81)
   |
   v
 for bk = 0, 64, 128, ... while bk < K   <------------------------------------+     (line 90)
   |                                                                          |
   |  STEP 1  load A chunk (64 rows x 64 k)  global -> shared, TRANSPOSED     |     (line 92)
   |          (ragged edges handled by zero padding)                          |
   |  STEP 2  load B chunk (64 k x 64 cols)  global -> shared, as is          |     (line 132)
   |                                                                          |
   |  __syncthreads()      "everyone finished loading"                        |     (line 163)
   |                                                                          |
   |  STEP 3  for k_inner = 0..63:                                            |     (line 166)
   |            reg_a[8] <- my 8 values of A for this k   (shared -> regs)    |
   |            reg_b[8] <- my 8 values of B for this k   (shared -> regs)    |
   |            sum[8][8] += reg_a (x) reg_b             (64 FMAs)            |
   |                                                                          |
   |  __syncthreads()      "everyone finished computing"                      |     (line 188)
   |  base_A += 64 ;  base_B += 64*N      (slide the chunks)                  |
   |                                                                          |
   +--- more K left? ---- yes ------------------------------------------------+
   |
   no
   v
 STEP 4  epilogue: for my 64 outputs  C = alpha*sum + beta*C_old   (guarded by M and N)
```

Why two `__syncthreads()`:

- The **first** stops anybody computing until every thread has finished writing the shared tiles.
- The **second** stops anybody loading the next chunk (overwriting the tiles) until every thread has finished
  reading them.

---

## 7. The CUDA kernel, section by section

### 7.1 The vector type (lines 14 to 25)

```cpp
typedef struct __align__(8) { half x, y, z, w; } half4_t;           // 4 halves = 8 bytes

__device__ __inline__ half4_t load_half4(const half* ptr) {
    return *reinterpret_cast<const half4_t*>(ptr);                  // ONE memory instruction, 4 values
}
```

A half is 2 bytes. Loading 4 at once means 4 times fewer load instructions, and neighbouring threads reading
neighbouring vectors makes the memory system happy (coalescing). The price: the pointer must be a multiple
of 8 bytes, or the GPU throws `misaligned address` (section 12.1).

### 7.2 Who am I? (lines 28 to 34)

```cpp
int bx = blockIdx.x;  int by = blockIdx.y;          // which C tile
int tx = threadIdx.x; int ty = threadIdx.y;         // which patch inside the tile
const int tid = ty * blockDim.x + tx;               // flat id 0..63, numbered row by row
```

Example: thread (tx=3, ty=2) has `tid = 2*8 + 3 = 19`.

### 7.3 Compile-time bookkeeping (lines 36 to 42)

```cpp
const int thread_blocks_m = BLOCK_SIZE_M / THREAD_SIZE_M;                 // 8   (section 8)
const int thread_blocks_n = BLOCK_SIZE_N / THREAD_SIZE_N;                 // 8
const int thread_nums     = thread_blocks_m * thread_blocks_n;            // 64

const int ldg_a_num = (BLOCK_SIZE_M * BLOCK_SIZE_K / thread_nums / 4);   // 16  (section 9)
const int ldg_b_num = (BLOCK_SIZE_N * BLOCK_SIZE_K / thread_nums / 4);   // 16
```

Both are explained in depth in sections 8 and 9.

### 7.4 The load mapping: which thread loads which vector (lines 44 to 57)

```cpp
int A_TILE_COL = (tid % (BLOCK_SIZE_K / 4)) * 4;     // (tid % 16) * 4 : which 4 k-columns
int A_TILE_ROW =  tid / (BLOCK_SIZE_K / 4);          // tid / 16       : 0..3
int A_TILE_ROW_STRIDE = BLOCK_SIZE_M;                // 64
if (ldg_a_num > 0) A_TILE_ROW_STRIDE /= ldg_a_num;   // 64 / 16 = 4     <- A is correct

int B_TILE_COL = (tid % (BLOCK_SIZE_N / 4)) * 4;
int B_TILE_ROW = tid / (BLOCK_SIZE_N / 4);
int B_TILE_ROW_STRIDE = BLOCK_SIZE_K;                // 64
//this is the bug
if (ldg_a_num > 0) A_TILE_ROW_STRIDE /= ldg_a_num;   // <- should be B and ldg_b_num (section 11)
```

Measured mapping for A (from `gemm_load_mapping_demo.py`):

| tid | A_TILE_ROW | A_TILE_COL | first vector it loads |
|---|---|---|---|
| 0 | 0 | 0 | row 0, k-columns 0 to 3 |
| 1 | 0 | 4 | row 0, k-columns 4 to 7 |
| 15 | 0 | 60 | row 0, k-columns 60 to 63 |
| 16 | 1 | 0 | row 1, k-columns 0 to 3 |
| 37 | 2 | 20 | row 2, k-columns 20 to 23 |
| 63 | 3 | 60 | row 3, k-columns 60 to 63 |

```
  chunk of A in global memory (64 rows x 64 k), loop iteration i:

            k-cols:  0-3   4-7   8-11  ...  60-63
  row i+0     :      t0    t1    t2    ...  t15      <- 16 neighbouring threads read ONE
  row i+1     :      t16   t17   t18   ...  t31         contiguous 128-byte row: coalesced
  row i+2     :      t32   t33   t34   ...  t47
  row i+3     :      t48   t49   t50   ...  t63

  i = 0, 4, 8, ..., 60  -> 16 iterations -> all 64 rows covered exactly once (measured: 4096/4096 cells,
  none written twice)
```

B uses the same idea, but its rows are k and its columns are n.

### 7.5 Shared memory layout (lines 59 to 69)

```cpp
extern __shared__ half sm_mem[];                      // size given at launch: 16 KB
half* sm_A_matrix = sm_mem;                           // first 64*64 halves
half* sm_B_matrix = sm_mem + 64 * 64;                 // next  64*64 halves

SM_A(row_k, col_m) = sm_A_matrix[row_k * 64 + col_m]  // stored as [k][m]  (TRANSPOSED)
SM_B(row_k, col_n) = sm_B_matrix[row_k * 64 + col_n]  // stored as [k][n]
```

```
 A in global memory: [m][k]                A in shared memory: [k][m]
 (4 consecutive k per half4 load)          (stored transposed)

   k ->  0 1 2 3 ...                          m ->  0  1  2 ...
 m=0     a a a a                           k=0      a  a  a
 m=1     a a a a              =====>       k=1      a  a  a
 m=2     a a a a                           k=2      a  a  a
                                           k=3      a  a  a
```

Why transpose A: in the compute loop a thread needs, for one fixed k, its 8 A-values from 8 different rows m.
With the `[k][m]` layout those 8 are neighbours in memory, exactly like B's 8 values in `[k][n]`.

### 7.6 Pointers, and the accumulator (lines 71 to 88)

```cpp
const half* base_A = matrix_a + by * 64 * K;          // first row of this block's A strip
const half* base_B = matrix_b + bx * 64;              // first column of this block's B strip
half*       base_C = matrix_c + by * 64 * N + bx * 64;

float sum[8][8] = {0};                                // this thread's 64 results, fp32 registers
```

`base_A` moves 64 to the right and `base_B` moves 64 rows down at the end of each K step:

```
        A (M x K)                    B (K x N)                 C (M x N)
     +------------+              +----+----------+          +----------+
     |   by strip |--> slides -->|    |  bx strip|          |   tile   |
     | [ 64 x 64 ]|  along K     | 64 |          |          |  (by,bx) |
     +------------+              +----+          +          +----------+
                                   ^ slides down
```

### 7.7 Loading the A chunk (lines 92 to 131)

```cpp
for (int i = 0; i < 64; i += A_TILE_ROW_STRIDE) {          // 16 iterations
    int a_row = i + A_TILE_ROW;                            // row inside the chunk (0..63)
    int a_col = A_TILE_COL;                                // k offset inside the chunk
    int global_row = by*64 + a_row;                        // row in the real A
    int global_col = bk + a_col;                           // k in the real A

    if (global_row < M) {                                  // does the row exist?
        if (a_col+3 < 64 && global_col+3 < K) {            //   all 4 k values exist -> fast path
            v = load_half4(base_A + a_row*K + a_col);      //   ONE 8-byte load
            SM_A(a_col+0, a_row) = v.x;                    //   stored transposed
            SM_A(a_col+1, a_row) = v.y;
            SM_A(a_col+2, a_row) = v.z;
            SM_A(a_col+3, a_row) = v.w;
        } else {                                           //   ragged end of K -> slow path
            for vv in 0..3:  val = (bk+a_col+vv < K) ? base_A[a_row*K + a_col+vv] : 0;
                             SM_A(a_col+vv, a_row) = val;
        }
    } else {                                               // row past M -> all zeros
        SM_A(a_col+vv, a_row) = 0   for vv in 0..3
    }
}
```

**Zero padding is how odd sizes work.** Fake elements are 0, so they add nothing to any dot product. The tile
always stays a full 64 x 64 and the maths loop needs no edge checks.

Example, K = 68 (a shape we tested): the second chunk starts at bk = 64 and only 4 real k-columns remain.

```
 chunk bk = 64:   a_col = 0..3   -> global_col+3 = 67 < 68   -> fast path, real data
                  a_col = 4..7   -> global_col+3 = 71 >= 68  -> slow path, every gc >= 68, so 4 zeros
                  a_col = 8..63  -> slow path, all zeros
```

### 7.8 Loading the B chunk (lines 132 to 161)

The same shape, with no transpose:

```cpp
for (int i = 0; i < 64; i += B_TILE_ROW_STRIDE) {
    int b_row = i + B_TILE_ROW;                  // k inside the chunk
    int b_col = B_TILE_COL;                      // n inside the tile
    int global_row      = bk + b_row;            // k in the real B
    int global_col_base = bx*64 + b_col;         // n in the real B

    if (global_row < K) {
        if (global_col_base + 3 < N)  -> one half4 load, SM_B(b_row, b_col+0..3) = v.x..v.w
        else                          -> scalar loop, zero past N
    } else  -> zeros                              // k past K
}
```

### 7.9 The compute loop: the heart (lines 163 to 188)

```cpp
__syncthreads();                                                      // tiles fully loaded

for (int k_inner = 0; k_inner < 64; ++k_inner) {
    for (rm = 0..7) reg_a[rm] = float( SM_A(k_inner, ty*8 + rm) );   // my 8 rows of A
    for (rn = 0..7) reg_b[rn] = float( SM_B(k_inner, tx*8 + rn) );   // my 8 cols of B
    for (rm = 0..7) for (rn = 0..7)  sum[rm][rn] += reg_a[rm] * reg_b[rn];   // 64 FMAs
}

__syncthreads();                                                      // everyone done reading
base_A += 64;   base_B += 64 * N;
```

Which values a particular thread reads and which C cells it updates:

```
 thread (tx=3, ty=5) in block (bx=1, by=0):
   reads SM_A(k, 40..47)   -> A rows 40..47 of the tile
   reads SM_B(k, 24..31)   -> B cols 24..31 of the tile
   updates sum[8][8]       -> C[40..47][88..95]            (88 = 1*64 + 3*8)
```

### 7.10 The epilogue (lines 193 to 211)

```cpp
for rm, rn in 8x8:
    global_row = by*64 + ty*8 + rm;   if (global_row >= M) continue;   // ragged-edge guards
    global_col = bx*64 + tx*8 + rn;   if (global_col >= N) continue;

    existing_f = float( C_old[global_row][global_col] );
    newval     = alpha * sum[rm][rn] + beta * existing_f;
    C[global_row][global_col] = half( newval );        // rounded to fp16 once, here
```

Using the example from section 2.2: `sum = 7`, `existing_f = 4`, alpha = 2, beta = 0.5 gives
`2*7 + 0.5*4 = 16`.

### 7.11 `solve()`: the launch (lines 215 to 232)

```cpp
dim3 threadsPerBlock(BS_N / TS_N, BS_M / TS_M);        // (8, 8): x = tx for N, y = ty for M
dim3 blockPerGrid(DIV_UP(N, BS_N), DIV_UP(M, BS_M));   // one block per C tile
size_t shared_bytes = BS_K * (BS_M + BS_N) * sizeof(half);   // 64 * 128 * 2 = 16384
halfKernelMM<BS_M, BS_N, BS_K, TS_M, TS_N><<<blockPerGrid, threadsPerBlock, shared_bytes>>>(...);
```

`DIV_UP(n, x)` is `(n + x - 1) / x`, an integer ceiling. For M = 100: `DIV_UP(100, 64) = 2` row tiles; the
second tile is only partly inside the matrix, which is what the guards and zero padding are for.

---

## 8. Deep dive: thread_blocks_m, thread_blocks_n and thread_nums

```cpp
const int thread_blocks_m = BLOCK_SIZE_M / THREAD_SIZE_M;        // line 36
const int thread_blocks_n = BLOCK_SIZE_N / THREAD_SIZE_N;        // line 37
const int thread_nums     = thread_blocks_m * thread_blocks_n;   // line 39
```

These three lines answer one question: how many threads does one block have, and how are they laid out?

### 8.1 The vocabulary

| Name | Value | Plain English |
|---|---|---|
| `BLOCK_SIZE_M` | 64 | the block's tile of C has 64 rows |
| `BLOCK_SIZE_N` | 64 | the block's tile of C has 64 columns |
| `THREAD_SIZE_M` | 8 | each thread owns 8 rows of that tile |
| `THREAD_SIZE_N` | 8 | each thread owns 8 columns of that tile |

The naming is misleading: `thread_blocks_m` does not count blocks. It counts **threads stacked along M**.
A clearer name would be `threads_along_m`.

### 8.2 The analogy

A 64 x 64 tile of C is a sheet of 4096 cells. You hire workers and each worker fills in an 8 x 8 square:

```
 How many workers fit down the side?       64 rows    / 8 rows per worker     = 8   (thread_blocks_m)
 How many workers fit across the top?      64 columns / 8 columns per worker  = 8   (thread_blocks_n)
 How many workers in total?                8 x 8                              = 64  (thread_nums)
```

### 8.3 Diagram

```
                    BLOCK_SIZE_N = 64 columns of C
          <--------------------------------------------->
          |<-8->|
          +-----+-----+-----+-----+-----+-----+-----+-----+  ^
 ty = 0   | t0  | t1  | t2  | t3  | t4  | t5  | t6  | t7  |  |  ^
          +-----+-----+-----+-----+-----+-----+-----+-----+  |  | THREAD_SIZE_M
 ty = 1   | t8  | t9  | ... |     |     |     |     | t15 |  |  v  = 8 rows
          +-----+-----+-----+-----+-----+-----+-----+-----+  |
 ty = 2   | t16 | ... |     |     |     |     |     | t23 |  |  BLOCK_SIZE_M
          +-----+-----+-----+-----+-----+-----+-----+-----+  |  = 64 rows
   ...    |     |     |     |     |     |     |     |     |  |
          +-----+-----+-----+-----+-----+-----+-----+-----+  |
 ty = 7   | t56 | t57 | ... |     |     |     |     | t63 |  v
          +-----+-----+-----+-----+-----+-----+-----+-----+
            tx=0   tx=1  ...                          tx=7

   one little box = ONE thread's 8 x 8 patch of C (64 cells)
   thread_blocks_n = 8  -> boxes across   (tx = 0..7)
   thread_blocks_m = 8  -> boxes down     (ty = 0..7)
   thread_nums     = 64 -> boxes in total (tid = 0..63)
```

### 8.4 Where the numbers come from and where they are used

```
 BLOCK_SIZE_M/N = 64, THREAD_SIZE_M/N = 8        (constants, lines 8 to 12)
              |
              v
 thread_blocks_m = 64/8 = 8,  thread_blocks_n = 64/8 = 8      (lines 36, 37)
              |
              v
 thread_nums = 8*8 = 64                                        (line 39)
              |
      +-------+------------------------------------------+
      v                                                  v
 ldg_a_num = 64*64 / thread_nums / 4 = 16        launch config in solve():
 (loads per thread, section 9)                       dim3 threadsPerBlock(BS_N/TS_N, BS_M/TS_M) = (8, 8)
```

The same 8 x 8 is computed in two places (device and host) with no link between them. If someone changed
`THREAD_SIZE_M` in only one place, the two would silently disagree. That is a DRY violation.

### 8.5 Another set of numbers

```
 BLOCK_SIZE_M = 128, THREAD_SIZE_M = 8  ->  thread_blocks_m = 16
 BLOCK_SIZE_N = 64,  THREAD_SIZE_N = 4  ->  thread_blocks_n = 16
 thread_nums = 16 * 16 = 256 threads        launch: dim3(16, 16)
```

Bigger patches mean fewer threads and more registers per thread; smaller patches mean more threads and less
reuse. That tradeoff is why the constants exist.

### 8.6 Gotchas

1. **Integer division truncates silently.** `BLOCK_SIZE_M = 60` with `THREAD_SIZE_M = 8` gives `60/8 = 7`; only 56
   rows would be covered. A `static_assert(BLOCK_SIZE_M % THREAD_SIZE_M == 0)` would catch it.
2. **All inputs are compile-time constants**, so these lines cost nothing at run time.
3. **`thread_nums` must equal `blockDim.x * blockDim.y`.** Nothing checks it; it holds only because `solve()`
   launches an 8 x 8 block.
4. **The names are wrong** (section 8.1).

---

## 9. Deep dive: ldg_a_num and ldg_b_num

```cpp
const int ldg_a_num = (BLOCK_SIZE_M * BLOCK_SIZE_K / thread_nums / 4);   // line 41
const int ldg_b_num = (BLOCK_SIZE_N * BLOCK_SIZE_K / thread_nums / 4);   // line 42
```

`ldg` stands for LoaD Global. These lines count how many 8-byte loads each thread issues per K step to fill one
shared-memory tile.

### 9.1 The result up front

```
 ldg_a_num = 64 * 64 / 64 / 4 = 16
 ldg_b_num = 64 * 64 / 64 / 4 = 16
 -> every thread issues 16 loads for A and 16 loads for B, per K step (each load grabs 4 halves)
```

### 9.2 What each division means

```
 BLOCK_SIZE_M * BLOCK_SIZE_K   how many halves must be copied in total?   64*64 = 4096
        / thread_nums          split among the threads: halves per thread  4096/64 = 64
        / 4                    each load grabs 4 halves (half4), so how
                               many loads?                                 64/4 = 16
```

Which chunk is counted:

```
        A chunk (64 x 64)                       B chunk (64 x 64)
     k ->  0 ......... 63                     n ->  0 ......... 63
   m=0   +-------------+                    k=0   +-------------+
    .    |  4096 halves|                     .    |  4096 halves|
   m=63  +-------------+                    k=63  +-------------+
   BLOCK_SIZE_M x BLOCK_SIZE_K              BLOCK_SIZE_K x BLOCK_SIZE_N
```

Both formulas contain `BLOCK_SIZE_K` because K is the dimension the two matrices share.

### 9.3 Why divide by 4

`load_half4` moves 4 halves (8 bytes) with one instruction:

```
 plain halves:                          half4:
   thread issues 64 loads                 thread issues 16 loads
   [h][h][h][h][h]...                     [h h h h][h h h h]...
   each load: 2 bytes                     each load: 8 bytes
   -> more instructions                   -> 4x fewer instructions, better memory efficiency
```

### 9.4 How the count covers the whole chunk

```
 one loop iteration = every thread loads ONE half4   (64 threads * 4 halves = 256 halves)
 a row of the chunk is 64 halves wide                (256 / 64 = 4 rows per iteration)

 iteration 0 : rows 0-3        iteration 1 : rows 4-7        ...        iteration 15 : rows 60-63

 16 iterations x 4 rows = 64 rows -> whole chunk covered, exactly once
```

So `ldg_a_num` is the **number of iterations of the load loop**.

### 9.5 How `ldg_a_num` becomes the loop stride

```cpp
int A_TILE_ROW_STRIDE = BLOCK_SIZE_M;                       // 64
if (ldg_a_num > 0) A_TILE_ROW_STRIDE /= ldg_a_num;          // 64 / 16 = 4
for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE)   // i = 0, 4, 8, ..., 60 : 16 iterations
```

"64 rows to cover with 16 loads per thread" means each load covers `64 / 16 = 4` rows, so the loop steps 4 rows.
This is exactly where the bug lives: B's stride was meant to use `ldg_b_num`, and `ldg_b_num` is never used
(nvcc warns `variable "ldg_b_num" was declared but never referenced`).

### 9.6 Flow chart

```
  BLOCK_SIZE_M = 64        BLOCK_SIZE_K = 64        thread_nums = 64
        |                        |                        |
        +-----------+------------+                        |
                    v                                     |
        halves in A chunk = 64 * 64 = 4096                |
                    +------------------+------------------+
                                       v
                       halves per thread = 4096 / 64 = 64
                                       v           (half4 = 4 halves)
                       loads per thread = 64 / 4 = 16          <-- ldg_a_num
                                       v
                       rows per load-iteration = 64 / 16 = 4   <-- A_TILE_ROW_STRIDE
                                       v
        for (i = 0; i < 64; i += 4)  ->  16 iterations
```

### 9.7 Why two lines when both are 16?

They are equal only because the tile is square. With a 128 x 64 tile and 256 threads:

```
 ldg_a_num = 128 * 64 / 256 / 4 = 8       (A chunk is 128 x 64 = 8192 halves)
 ldg_b_num =  64 * 64 / 256 / 4 = 4       (B chunk is  64 x 64 = 4096 halves)

 A stride = 128 / 8 = 16 rows per iteration       B stride = 64 / 4 = 16 rows per iteration
```

(measured by the CPU demo: threads 256, ldg_a 8, ldg_b 4). A's chunk is twice as big, so each thread loads
twice as many vectors for A. Using the wrong one is a real bug, not a harmless typo.

### 9.8 Gotchas

1. **Truncating division**: if `BLOCK_SIZE_M * BLOCK_SIZE_K` is not a multiple of `thread_nums * 4`, some
   elements are never loaded. Nothing complains.
2. **A result of 0** (more threads than vectors) makes the `if (ldg_a_num > 0)` guard skip the division. With
   the current constants the guard is always true, so it is dead code.
3. **Everything is a compile-time constant**, so these lines cost nothing at run time.
4. **Alignment is assumed**: a `half4` load needs an address divisible by 8 bytes, which holds only if K and N
   are multiples of 4.

---

## 10. A full worked trace: M = N = K = 128

```
 grid = (2, 2) = 4 blocks        each block: 64 threads, 16 KB shared memory
 K loop: bk = 0, 64  -> 2 steps

 block (bx=1, by=0) computes C[0..63][64..127]

   step bk=0 :   load A[0..63][0..63]     -> SM_A (transposed)
                 load B[0..63][64..127]   -> SM_B
                 sync, 64 outer-product updates per thread, sync
   step bk=64:   load A[0..63][64..127]
                 load B[64..127][64..127]
                 sync, 64 outer-product updates, sync
   epilogue:     every thread writes its 8x8 patch
```

Total FMAs: 128^3 = 2,097,152, spread over 4 blocks x 64 threads x 2 steps x 64 k x 64 FMAs
(4 * 64 * 2 * 64 * 64 = 2,097,152, which matches).

---

## 11. The bug: why the file hangs

Lines 44 to 57 contain two copies of the same stride logic:

```cpp
int A_TILE_ROW_STRIDE = BLOCK_SIZE_M;                    // 64
if (ldg_a_num > 0) { A_TILE_ROW_STRIDE /= ldg_a_num; }   // 64/16 = 4        correct

int B_TILE_ROW_STRIDE = BLOCK_SIZE_K;                    // 64
//this is the bug
if (ldg_a_num > 0) { A_TILE_ROW_STRIDE /= ldg_a_num; }   // 4/16 = 0 (integer division!)
```

The B block was copy-pasted from the A block and the names were not all updated. Two things follow:

| Variable | In your file | Should be | Effect |
|---|---|---|---|
| `A_TILE_ROW_STRIDE` | 4, then 4/16 = **0** | 4 | `for (i = 0; i < 64; i += 0)` never ends: the **kernel hangs** |
| `B_TILE_ROW_STRIDE` | 64 | 64/16 = 4 | even without the hang, B would load 1 iteration (rows 0 to 3 only) |

### 11.1 Measured with the CPU demo (`gemm_load_mapping_demo.py`)

```
 coverage of the 64x64 chunk:
   A, correct: stride=4:   16 iterations, cells covered 4096/4096, written twice 0
   B, correct: stride=4:   16 iterations, cells covered 4096/4096, written twice 0
   B, buggy (stride never divided): stride=64: 1 iterations, cells covered 256/4096, written twice 0
   A, buggy (divided twice): stride=0 -> still looping after 100000 iterations (HANG)
```

So the bug does two kinds of damage: the A loop never ends, and B (if it did end) leaves 3840 of 4096 cells of
the shared tile uninitialised garbage.

### 11.2 Measured on the GPU

```
 your file as is, 64x64x64, 20 s timeout   ->  exit code 124 (killed by the timeout): HANGS
 gemm_method_0_fixed.cu                    ->  exact, see section 13
```

nvcc points at it too. Compiling your file prints, among others:

```
 gemm_method_0.cu(42): warning #177-D: variable "ldg_b_num" was declared but never referenced
```

### 11.3 The fix

```cpp
     int B_TILE_ROW_STRIDE = BLOCK_SIZE_K;
-    //this is the bug
-    if (ldg_a_num > 0) {
-        A_TILE_ROW_STRIDE /= ldg_a_num;
+    if (ldg_b_num > 0) {
+        B_TILE_ROW_STRIDE /= ldg_b_num;      // 64 / 16 = 4, same as A
     }
```

### 11.4 How to avoid this class of bug

The two strides are the same formula with different inputs, so write the formula once (DRY):

```cpp
// one helper instead of two copy-pasted blocks
constexpr int tile_row_stride(int rows, int ldg_num) { return ldg_num > 0 ? rows / ldg_num : rows; }
const int A_TILE_ROW_STRIDE = tile_row_stride(BLOCK_SIZE_M, ldg_a_num);
const int B_TILE_ROW_STRIDE = tile_row_stride(BLOCK_SIZE_K, ldg_b_num);
```

(This snippet is a suggestion; I did not compile it.)

---

## 12. Other warts, measured and not measured

### 12.1 K and N must be multiples of 4 (measured)

`load_half4` needs an 8-byte aligned pointer. A row of A starts at `row*K` halves and a row of B at `row*N`
halves, so K and N must be multiples of 4. The scalar fallback only covers the ragged **tail** of a row, not
unaligned row **starts**.

| M | N | K | Result on the fixed CUDA copy |
|---|---|---|---|
| 63 | 64 | 64 | exact (M may be anything) |
| 64 | 64 | 63 | `CUDA error: misaligned address` |
| 64 | 65 | 64 | `CUDA error: misaligned address` |
| 70 | 70 | 70 | `CUDA error: misaligned address` |
| 64 | 64 | 62 | `CUDA error: misaligned address` |

### 12.2 `beta = 0` still reads C (by reading the code; the Triton version measured the fix)

The epilogue always computes `beta * existing_f`. `0 * NaN = NaN`, so garbage (NaN or Inf) in an uninitialised
C would poison the result even with `beta = 0`. BLAS says that with beta = 0, C must not be read.

### 12.3 Dead code

| Item | Why it is dead |
|---|---|
| `ldg_a_reg` and `LRG` (line 71) | leftovers of a register-staging idea, never used |
| `ldg_index` (line 93) | computed, never used |
| `oldh` (line 203) | an unused read of `base_C[rm*N + rn]`; also the wrong address (it ignores `ty` and `tx`) |
| `a_col+3 < BLOCK_SIZE_K` | always true (a_col is at most 60) |
| `if (ldg_a_num > 0)` | always true with these constants |
| the inner `if ((global_col+3) < K)` | repeats the check one line above |
| the commented-out lines | noise |

nvcc reports `ldg_index`, `oldh`, `ldg_a_reg` and `ldg_b_num` as unreferenced.

### 12.4 Style

- The A and B load loops are near-duplicates (DRY).
- `solve()` copies the constants into `BS_M` and friends for no reason (YAGNI).
- The template parameters shadow the global constants of the same name.
- Message typo: `kernel function launch failuer`.

### 12.5 Not measured

Shared-memory bank conflicts and register counts. I did not look at either.

---

## 13. Does the fixed CUDA version work? (measured)

Harness: `cuda_check_harness.cu` includes the gemm file unchanged. Inputs are small integers (-1, 0, 1) so
every result is exactly representable, and the check is against a float64 CPU reference.

```
 M=  64 N=  64 K=  64 alpha=1.0 beta=0.0 : ran  wrong=0 maxerr=0
 M=  64 N=  64 K=  64 alpha=2.0 beta=0.5 : ran  wrong=0 maxerr=0
 M= 128 N= 128 K= 128 alpha=1.0 beta=0.0 : ran  wrong=0 maxerr=0
 M= 100 N=  72 K=  68 alpha=2.0 beta=0.5 : ran  wrong=0 maxerr=0
 M= 130 N= 132 K= 196 alpha=2.0 beta=0.5 : ran  wrong=0 maxerr=0
 M=   1 N=   4 K=   4 alpha=1.0 beta=0.0 : ran  wrong=0 maxerr=0
 M=  63 N=  64 K=  64 alpha=2.0 beta=0.5 : ran  wrong=0 maxerr=0
 M= 512 N= 512 K= 512 alpha=2.0 beta=0.5 : ran  wrong=0 maxerr=0
 ...  (16 runs: 8 shapes x 2 alpha/beta pairs)
 TOTAL wrong = 0
```

All 16 runs are exact. Together with section 12.1 that fully describes the fixed file's behaviour: correct when
K and N are multiples of 4, a crash otherwise.

---

## 14. How fast is the CUDA version? (measured)

Fixed copy, fp16 inputs, square sizes, GB200, average of 10 launches after 3 warm-ups, FLOPs = 2*S^3:

| S | ms | TFLOP/s |
|---|---|---|
| 256 | 0.072 | 0.5 |
| 512 | 0.135 | 2.0 |
| 1024 | 0.288 | 7.4 |
| 2048 | 1.134 | 15.2 |
| 4096 | 8.851 | 15.5 |

It tops out around 15 TFLOP/s. This kernel does its arithmetic with ordinary CUDA-core FMAs, one at a time,
which is what the `sum[rm][rn] += reg_a[rm] * reg_b[rn]` line compiles to. Section 16 shows what the tensor
cores do on the same problem.

---

## 15. The Triton version

File: `triton/leetgpu/gemm/gemm_v0.py`. Same plan as the CUDA kernel, but Triton handles the "threads inside a
block" part for us.

### 15.1 How CUDA concepts map to Triton

| CUDA (`gemm_method_0.cu`) | Triton (`gemm_v0.py`) |
|---|---|
| one block = one 64 x 64 tile of C | one program = one `BLOCK_M x BLOCK_N` tile |
| `blockIdx.x`, `blockIdx.y` | `tl.program_id(0)`, `tl.program_id(1)` |
| `for (bk = 0; bk < K; bk += 64)` | `for k0 in range(0, K, BLOCK_K)` |
| hand-written loads into shared memory | `tl.load` of a whole 2-D tile (Triton decides how to stage it) |
| `half4` loads, `A_TILE_ROW`, strides | not written at all |
| zero padding by if / else per element | `mask=...`, `other=0.0` |
| 8 x 8 outer-product loop per thread | `acc = tl.dot(a, b, acc)` |
| `float sum[8][8]` per thread | `acc`, a `(BLOCK_M, BLOCK_N)` fp32 tile for the whole program |
| `alpha*sum + beta*C_old` epilogue | the same, but `beta == 0` never reads C |
| 64 threads (8 x 8) | `num_warps=4` = 128 threads, chosen by us, mapped by Triton |

### 15.2 The kernel

```python
@triton.jit
def gemm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, alpha, beta,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                BETA_IS_ZERO: tl.constexpr):
    pid_n = tl.program_id(0)                       # CUDA: blockIdx.x  (which column tile)
    pid_m = tl.program_id(1)                       # CUDA: blockIdx.y  (which row tile)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # the C rows this program owns   (vector)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # the C cols this program owns   (vector)
    rk = tl.arange(0, BLOCK_K)                     # k offsets inside one chunk     (vector)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):                # CUDA: for (bk = 0; bk < K; bk += 64)
        k = k0 + rk
        a = tl.load(a_ptr + rm[:, None] * K + k[None, :],      # tile of A: BLOCK_M x BLOCK_K
                    mask=(rm[:, None] < M) & (k[None, :] < K), other=0.0)
        b = tl.load(b_ptr + k[:, None] * N + rn[None, :],      # tile of B: BLOCK_K x BLOCK_N
                    mask=(k[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)                    # sum of BLOCK_K outer products, fp32 accumulate

    c_ptrs = c_ptr + rm[:, None] * N + rn[None, :]
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    out = alpha * acc
    if not BETA_IS_ZERO:                           # BLAS rule: beta == 0 must not read C
        out += beta * tl.load(c_ptrs, mask=c_mask, other=0.0).to(tl.float32)
    tl.store(c_ptrs, out.to(tl.float16), mask=c_mask)
```

### 15.3 `solve()`

```python
def solve(A, B, C, M, N, K, alpha, beta, block_m=64, block_n=64, block_k=64, num_warps=4):
    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m))     # same grid as the CUDA file
    gemm_kernel[grid](A, B, C, M, N, K, alpha, beta,
                      BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
                      BETA_IS_ZERO=(beta == 0.0), num_warps=num_warps)
```

### 15.4 The 2-D address trick

`rm[:, None]` is a column of row numbers and `k[None, :]` is a row of k numbers. Adding them broadcasts to a
whole 2-D grid of addresses in one expression:

```
 rm[:, None] * K   ->  [[ m0*K ],        k[None, :]  ->  [ k0  k1  k2  k3 ]
                        [ m1*K ],
                        [ m2*K ]]

 a_ptr + rm[:, None]*K + k[None, :]  ->  [[ m0*K+k0  m0*K+k1  m0*K+k2  m0*K+k3 ],
                                           [ m1*K+k0  m1*K+k1  m1*K+k2  m1*K+k3 ],
                                           [ m2*K+k0  ...                         ]]
```

One `tl.load` of that grid is the whole "load an A chunk" step of the CUDA file (sections 7.4 to 7.7), with no
stride bookkeeping, and so no stride bug is even possible.

### 15.5 Masks replace the zero-padding code

```
 mask = (rm[:, None] < M) & (k[None, :] < K)     True where the element really exists
 other = 0.0                                     what a masked-off element reads as
```

This is the CUDA `if (global_row < M) ... else zeros` and `(gc < K) ? value : 0` logic in one line. A masked
load never touches memory, so no `misaligned address` crash for odd K or N either: Triton makes its own
alignment decisions, and our test includes K = 63, 62, 5 and N = 65.

### 15.6 `beta == 0` does not read C

`BETA_IS_ZERO` is a `tl.constexpr`, so Triton compiles two versions of the kernel. In the `beta == 0` version
the `tl.load(c_ptrs)` is not even in the generated code. That fixes the section 12.2 wart.

### 15.7 Tests (measured)

`python gemm_v0.py test`: 13 shapes x 3 (alpha, beta) pairs, inputs in {-1, 0, 1}, exact compare against float64.

```
 shapes: (64,64,64) (128,128,128) (100,72,68) (130,132,196) (1,4,4) (63,64,64) (64,64,63) (64,65,64)
         (70,70,70) (64,64,62) (1,1,1) (17,33,5) (257,255,129)
 pairs : (1.0, 0.0)  (2.0, 0.5)  (0.0, 1.0)

 cases: 39, wrong entries: 0, beta=0 ignores NaN in C: True
 ALL PASS
```

The last check fills C with NaN and calls `solve` with beta = 0. The answer must come out clean, which proves
C is never read. The shapes that crash the CUDA version (K = 63, N = 65, 70^3, K = 62) all pass here.

### 15.8 Performance (measured)

`python gemm_v0.py perf`, fp16, square sizes, `triton.testing.do_bench`, versus `torch.matmul` (cuBLAS):

| S | Triton ms | Triton TFLOP/s | cuBLAS ms | cuBLAS TFLOP/s |
|---|---|---|---|---|
| 256 | 0.008 | 4.1 | 0.010 | 3.3 |
| 512 | 0.010 | 25.7 | 0.011 | 23.6 |
| 1024 | 0.021 | 101.0 | 0.010 | 216.1 |
| 2048 | 0.037 | 459.7 | 0.019 | 914.5 |
| 4096 | 0.206 | 667.6 | 0.079 | 1744.5 |

With a fixed 64 x 64 x 64 tile and no tuning, Triton reaches about 38 percent of cuBLAS at 4096 and is on par
for small sizes (where launch overhead dominates). Larger tiles, more warps and pipelining stages (`num_stages`)
are the usual next steps; I did not try them.

---

## 16. CUDA versus Triton, side by side

| | CUDA `gemm_method_0.cu` (fixed) | Triton `gemm_v0.py` |
|---|---|---|
| Lines of kernel code | about 190 | about 30 |
| Who maps threads to data | you (`tid`, strides, `half4`) | Triton |
| Shared memory | you declare it, load it, transpose it, sync it | Triton does it |
| Ragged edges | if / else + zero padding | masks |
| K, N not multiples of 4 | crashes (`misaligned address`) | works (tested) |
| `beta = 0` reads C | yes (NaN would leak) | no (tested) |
| Bugs of the stride kind | possible (and present) | no strides to get wrong |
| Arithmetic unit | CUDA-core FMAs | `tl.dot`, which uses tensor cores for fp16 |
| 4096^3 speed (measured) | 15.5 TFLOP/s | 667.6 TFLOP/s (about 43 times faster) |

Why the big speed gap: the CUDA kernel multiplies one pair of numbers per instruction. `tl.dot` on fp16 tiles
lowers to tensor-core matrix instructions, each of which multiplies a whole small matrix block in one go.
Numbers like 667 TFLOP/s are not reachable with scalar FMAs, so it can only be the tensor cores. The CUDA file
could use them too (through the `wmma` or `mma` instructions), but then it would be a different kernel.

What the CUDA version is good for: it shows exactly what a tiled GEMM does, in the open. That is why sections
4 to 12 take it apart in such detail. Triton hides the same steps behind `tl.load` and `tl.dot`.

---

## 17. How to build and run

```sh
cd /home/jupyter/jeff_workspace/kernel1/kernel/triton/leetgpu/gemm
```

Triton (uses the `jeff_triton` environment; the pynvml FutureWarning is harmless noise):

```sh
python gemm_v0.py test            # 39 exact cases
python gemm_v0.py perf            # Triton vs cuBLAS table
python gemm_load_mapping_demo.py  # CPU only: the load mapping and the stride bug
```

CUDA (the gemm files have no `main`, so the harness includes them):

```sh
G=/home/jupyter/jeff_workspace/kernel1/kernel/cuda/leetgpu/gemm

nvcc -O3 -std=c++17 -arch=sm_100 -DGEMM_FILE="\"$G/gemm_method_0_fixed.cu\"" cuda_check_harness.cu -o h_fixed
./h_fixed                       # 8 shapes x 2 alpha/beta pairs, expect TOTAL wrong = 0
./h_fixed one 64 64 63          # one shape, shows the misaligned-address crash
./h_fixed bench 1024 2048 4096  # timings

nvcc -O3 -std=c++17 -arch=sm_100 -DGEMM_FILE="\"$G/gemm_method_0.cu\"" cuda_check_harness.cu -o h_asis
timeout 20 ./h_asis one 64 64 64   # your original: killed by the timeout, exit 124 (the hang)
```

`sm_100` is the GB200 architecture; change `-arch` for another GPU. Always use `timeout` when running the
unfixed file, because it never returns.

---

## 18. Lessons learned

1. **Do not explain an empty file.** `gemm_method_0.cu` was 0 bytes the first time; saying so (and offering
   options) was better than inventing code.
2. **Test before you explain.** The hang was found by compiling and running, not by reading. The explanation
   in section 11 is backed by a GPU run (exit 124) and a CPU simulation.
3. **A copy-paste of a near-identical block is a bug waiting to happen.** The compiler hinted at it with an
   unused-variable warning (`ldg_b_num`). Read warnings.
4. **Integer division can silently produce zero.** `4 / 16 = 0` turned a loop stride into an infinite loop.
5. **`i += 0` in a for loop never ends**, and a GPU kernel that never ends needs an external `timeout`.
6. **Vector loads trade safety for speed.** `half4` loads need alignment the caller must guarantee; the
   kernel never checks it.
7. **Misleading names cost time.** `thread_blocks_m` counts threads, not blocks.
8. **Compile-time constants are free**, but without `static_assert` they can also be silently wrong.
9. **Masks beat hand-written edge code.** The Triton version is about a sixth of the lines, handles every
   shape, and has no stride to get wrong.
10. **Tensor cores matter.** Same algorithm, same tile size, about 43 times faster, simply because the inner
    product is done by a different unit.
11. **Save sessions to memory.** The SpMV session was never saved last time and had to be rebuilt from the
    repo; this one did get notes, which is why I could bring it back.

---

## 19. What is not done yet

- Apply the fix to `gemm_method_0.cu` itself (it is untouched; only `_fixed.cu` has it).
- A cleaned-up CUDA version: remove the dead code, compute both strides with one helper, add
  `static_assert`s for divisibility, handle K or N not divisible by 4 (scalar fallback for unaligned rows), and
  make `beta = 0` skip the read of C.
- The usual one-file harness for CUDA: debug mode that prints the tile mapping, exact tests, software perf
  counters, timing against cuBLAS.
- Triton tuning: bigger tiles (128 x 128 x 32), `num_warps`, `num_stages`, `tl.constexpr` grouping of program
  ids for better L2 reuse, and `triton.autotune`.
- A tensor-core CUDA kernel (`wmma` / `mma`) to close the 43 times gap.
- Measure bank conflicts and registers per thread of the CUDA kernel.
- Tidy `cuda/leetgpu/gemm/`: delete the three binaries and `tmp0.txt`, add a `.gitignore`.
- I did not read the real LeetGPU problem statement; check the data types and constraints against it.

---

## 20. Glossary

| Term | Meaning |
|---|---|
| GEMM | GEneral Matrix Multiplication, `C = alpha*A*B + beta*C` |
| fp16 / half | 16-bit floating point, 2 bytes per number |
| fp32 / float | 32-bit floating point, used here for the running sums |
| FMA | fused multiply-add, `a*b + c` in one instruction (2 FLOPs) |
| FLOP | one floating-point operation; GEMM does 2*M*N*K |
| row-major | element `[r][c]` of a W-column matrix is at index `r*W + c` |
| global memory | the GPU's large, slow memory (HBM) |
| shared memory | small fast on-chip memory shared by one block |
| register | fastest storage, private to one thread |
| block / program | a group of threads that cooperate (CUDA block, Triton program) |
| grid | the set of all blocks launched |
| thread | one lane of execution; here it owns an 8 x 8 patch of C |
| warp | 32 threads that run in lockstep; a 64-thread block is 2 warps |
| tile | a rectangular piece of a matrix (64 x 64 here) |
| chunk | the piece of A or B loaded for one K step (64 x 64 here) |
| patch | the small piece of the tile one thread owns (8 x 8 here) |
| outer product | every element of a column times every element of a row, giving a matrix |
| half4 | a struct of 4 halves (8 bytes) loaded with one instruction |
| coalesced | neighbouring threads reading neighbouring addresses, served as one wide access |
| `__syncthreads()` | barrier: every thread of the block must arrive before any continues |
| `ldg` | LoaD Global: a load from global memory |
| stride | how far a loop index jumps each iteration |
| zero padding | filling out-of-range tile elements with 0 so they add nothing |
| alignment | an address being a multiple of the access size; `half4` needs 8 bytes |
| misaligned address | the CUDA error when a vector load uses an unaligned address |
| mask | Triton boolean tile saying which elements of a load / store are real |
| `tl.dot` | Triton matrix multiply of two tiles, uses tensor cores for fp16 |
| tensor core | GPU unit that multiplies small matrix blocks per instruction |
| cuBLAS | NVIDIA's tuned GEMM library (what `torch.matmul` calls) |
| `constexpr` | a value fixed at compile time (Triton `tl.constexpr`, C++ `constexpr`) |

---

## 21. Deep dive: THREAD_SIZE_M and THREAD_SIZE_N

Question: "Does `THREAD_SIZE_M` mean how many elements of A one thread handles?"

Short answer: **no**. `THREAD_SIZE_M` is the **height of the patch of C that one thread computes**.
`THREAD_SIZE_N` is the width of that patch. A and B only come into it indirectly. Every claim below was checked
against `gemm_method_0_fixed.cu`.

### 21.1 The one-sentence definition

```
THREAD_SIZE_M = how many ROWS    of the output matrix C one thread computes   (patch height)
THREAD_SIZE_N = how many COLUMNS of the output matrix C one thread computes   (patch width)

one thread's job = a  THREAD_SIZE_M x THREAD_SIZE_N  patch of C  =  8 x 8 = 64 outputs
```

The evidence is the accumulator declaration, which is shaped like the patch:

```cpp
float sum[THREAD_SIZE_M][THREAD_SIZE_N];     // 8 x 8 floats in this thread's registers
                                             // sum[rm][rn] = ONE element of C
```

And the epilogue, where each `sum` entry is written to its own C element:

```cpp
for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
    int global_row = by * BLOCK_SIZE_M + ty * THREAD_SIZE_M + rm;     // a row of C
    for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {
        int global_col = bx * BLOCK_SIZE_N + tx * THREAD_SIZE_N + rn; // a column of C
        ... matrix_c[global_row * N + global_col] = alpha * sum[rm][rn] + beta * old;
```

So `rm` and `rn` index **C's** rows and columns, not A's elements.

### 21.2 Why "elements of A" is the wrong mental model

Three different things are easy to mix up:

| Question | Answer | Depends on `THREAD_SIZE_*`? |
|---|---|---|
| How many **C outputs** does a thread own? | `THREAD_SIZE_M x THREAD_SIZE_N` = 64 | **Yes, that is the definition** |
| How many **A values** does a thread read per k step from shared memory? | `THREAD_SIZE_M` = 8 | Yes, as a consequence |
| How many **A values** does a thread copy from **global** to shared memory? | `ldg_a_num x 4` = 64 per K step | Only indirectly (through `thread_nums`) |

The loading of A and B into shared memory uses a **completely different mapping** (`A_TILE_ROW`,
`A_TILE_COL`, section 22). It spreads the tile copy evenly across the threads and has nothing to do with which C
elements a thread owns.

There is a partial truth hiding in the idea. C row `m` needs A row `m`, so a thread that owns `THREAD_SIZE_M`
rows of C does consume `THREAD_SIZE_M` rows of A. But the cause is the C patch. A is just what the patch needs.

### 21.3 The picture: one block, many threads, one patch each

The block owns a 64 x 64 tile of C. It is cut into patches, one per thread.

```
                      BLOCK_SIZE_N = 64 columns of C
            <----------------------------------------------->
            |<--8-->|     THREAD_SIZE_N = 8
            +-------+-------+-------+-------+-------+-------+-------+-------+   ^
   ty = 0   |  t0   |  t1   |  t2   |  t3   |  t4   |  t5   |  t6   |  t7   |   |  ^
            +-------+-------+-------+-------+-------+-------+-------+-------+   |  | THREAD_SIZE_M = 8
   ty = 1   |  t8   |  t9   |  ...  |       |       |       |       |  t15  |   |  v
            +-------+-------+-------+-------+-------+-------+-------+-------+   |
   ty = 2   |  t16  |  ...  |       |       |       |       |       |  t23  |   |  BLOCK_SIZE_M = 64
            +-------+-------+-------+-------+-------+-------+-------+-------+   |
   ty = 3   |       |       |       |       |       |       |       |       |   |
            +-------+-------+-------+-------+-------+-------+-------+-------+   |
   ty = 4   |       |       |       |       |       | (5,4) |       |       |   |   <- thread tx=5, ty=4 = tid 37
            +-------+-------+-------+-------+-------+-------+-------+-------+   |
   ty = 5   |       |       |       | (3,5) |       |       |       |       |   |   <- thread tx=3, ty=5 = tid 43
            +-------+-------+-------+-------+-------+-------+-------+-------+   |
   ty = 6   |       |       |       |       |       |       |       |       |   |
            +-------+-------+-------+-------+-------+-------+-------+-------+   |
   ty = 7   |  t56  |  t57  |  ...  |       |       |       |       |  t63  |   v
            +-------+-------+-------+-------+-------+-------+-------+-------+
              tx=0    tx=1                                              tx=7

   Each little box = one thread's 8 x 8 patch of C = 64 outputs = float sum[8][8]
   tid = ty * 8 + tx
```

The pieces fit together by arithmetic:

```
   threads along M  =  BLOCK_SIZE_M / THREAD_SIZE_M  =  64 / 8  =  8      (ty = 0..7)
   threads along N  =  BLOCK_SIZE_N / THREAD_SIZE_N  =  64 / 8  =  8      (tx = 0..7)
   threads in block =  8 * 8 = 64

   patch height * threads along M  =  8 * 8 = 64 = BLOCK_SIZE_M     (patches tile the block exactly)
   patch width  * threads along N  =  8 * 8 = 64 = BLOCK_SIZE_N
```

That is also exactly what `solve()` launches. Note the x/y order: **x runs along N, y runs along M**.

```cpp
dim3 threadsPerBlock(BS_N / TS_N, BS_M / TS_M);   // (8, 8):  x = tx over columns, y = ty over rows
```

### 21.4 Which patch does a given thread own?

The ownership formula comes straight from the code:

```
   C row    =  by * BLOCK_SIZE_M  +  ty * THREAD_SIZE_M  +  rm        rm = 0 .. THREAD_SIZE_M-1
   C column =  bx * BLOCK_SIZE_N  +  tx * THREAD_SIZE_N  +  rn        rn = 0 .. THREAD_SIZE_N-1
```

**Worked example 1: block (bx=1, by=0), thread (tx=3, ty=5), which is tid 43.**

```
   rows    : 0*64 + 5*8 + (0..7)  =  40 .. 47        (8 rows)
   columns : 1*64 + 3*8 + (0..7)  =  88 .. 95        (8 columns)

   this thread computes  C[40..47][88..95]   =  8 x 8 = 64 elements
   it needs              A[40..47][all k]    =  8 rows of A
                         B[all k][88..95]    =  8 columns of B
```

**Worked example 2: tid 37 in block (bx=0, by=0).** First turn the flat id back into x and y:

```
   tid = ty * 8 + tx   ->   37 = 4 * 8 + 5   ->   ty = 4, tx = 5

   rows    (inside the tile) : 4*8 + (0..7) = 32 .. 39
   columns (inside the tile) : 5*8 + (0..7) = 40 .. 47
```

Compare this with what the same thread does when copying A (section 22): it always loads A tile row
`A_TILE_ROW = 37 / 16 = 2` (plus multiples of 4) and columns 20..23. So thread 37 **copies** tile rows
2, 6, 10, ... but **computes** C rows 32..39. The copy mapping and the compute mapping are unrelated.
(The CPU check of this arithmetic is `a_tile_mapping_check.py` in this folder; a first draft of this section had wrongly said
rows 40..47 for tid 37, which is the patch of tid 40..47 - that was an arithmetic slip, now fixed.)

Look at what example 1 implies for A. The 8 threads with `ty = 5` and `tx = 0..7` all need the same A rows
40 to 47. Many threads read the same A data. That sharing is the point of the whole design. It is also why A is
not "split among threads" by `THREAD_SIZE_M`.

### 21.5 What the thread does with its patch: the inner loop

```cpp
for (int k_inner = 0; k_inner < BLOCK_SIZE_K; ++k_inner) {

    for (int rm = 0; rm < THREAD_SIZE_M; ++rm)                  // my 8 rows of A, at this k
        reg_a[rm] = SM_A(k_inner, ty * THREAD_SIZE_M + rm);

    for (int rn = 0; rn < THREAD_SIZE_N; ++rn)                  // my 8 columns of B, at this k
        reg_b[rn] = SM_B(k_inner, tx * THREAD_SIZE_N + rn);

    for (int rm = 0; rm < THREAD_SIZE_M; ++rm)
        for (int rn = 0; rn < THREAD_SIZE_N; ++rn)
            sum[rm][rn] += reg_a[rm] * reg_b[rn];               // 64 FMAs
}
```

So `THREAD_SIZE_M` and `THREAD_SIZE_N` also set the size of:

- `reg_a[THREAD_SIZE_M]`: a sliver of one A column.
- `reg_b[THREAD_SIZE_N]`: a sliver of one B row.

Per k step this is an **outer product**:

```
                    reg_b  (THREAD_SIZE_N = 8 values, one B row sliver)
                   +----+----+----+----+----+----+----+----+
                   | b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7 |
                   +----+----+----+----+----+----+----+----+
   reg_a        +---+
   (THREAD_     |a0 |  a0*b0  a0*b1  ...                 a0*b7
   SIZE_M = 8   |a1 |  a1*b0  a1*b1  ...                 a1*b7      each cell is one FMA into
   values,      |a2 |   ...                                          sum[rm][rn]
   one A col    |...|
   sliver)      |a7 |  a7*b0  a7*b1  ...                 a7*b7
                +---+
                            8 x 8 = 64 FMAs per k step
```

Over all K the thread adds up K such outer products. Their sum is the patch of C.

### 21.6 A tiny example you can check by hand

Shrink everything. Tile is 4 x 4, `THREAD_SIZE_M = THREAD_SIZE_N = 2`, K = 2. That makes 2 x 2 = 4 threads. Take
thread (tx=1, ty=0), which owns C rows 0 to 1 and columns 2 to 3.

```
        A (4 x 2)            B (2 x 4)
     [ 1  2 ]  row 0       [ 1  0  2  1 ]   k=0
     [ 3  4 ]  row 1       [ 0  1  1  3 ]   k=1
     [ 5  6 ]  row 2          col: 0  1  2  3
     [ 7  8 ]  row 3
```

```
k_inner = 0:  reg_a = [A[0][0], A[1][0]] = [1, 3]        reg_b = [B[0][2], B[0][3]] = [2, 1]

              outer product:    reg_b:   2    1
                          reg_a: 1   |   1*2  1*1   =   [ 2  1 ]
                                 3   |   3*2  3*1       [ 6  3 ]

k_inner = 1:  reg_a = [A[0][1], A[1][1]] = [2, 4]        reg_b = [B[1][2], B[1][3]] = [1, 3]

              outer product:    reg_b:   1    3
                          reg_a: 2   |   2*1  2*3   =   [ 2   6 ]
                                 4   |   4*1  4*3       [ 4  12 ]

sum = [ 2  1 ] + [ 2   6 ] = [  4   7 ]
      [ 6  3 ]   [ 4  12 ]   [ 10  15 ]
```

Check against the definition of matrix multiply (this result was also reproduced by a small Python script):

```
C[0][2] = 1*2 + 2*1 = 4  ok      C[0][3] = 1*1 + 2*3 = 7   ok
C[1][2] = 3*2 + 4*1 = 10 ok      C[1][3] = 3*1 + 4*3 = 15  ok
```

The thread only touched A rows 0 to 1 and B columns 2 to 3, and nothing else. Those 2 rows and 2 columns are its
`THREAD_SIZE_M` and `THREAD_SIZE_N`.

### 21.7 Flow chart: where THREAD_SIZE_* shows up

```
   THREAD_SIZE_M = 8, THREAD_SIZE_N = 8     (how big is one thread's patch of C?)
        |
        +--> float sum[8][8]                       registers holding the patch
        +--> float reg_a[8], reg_b[8]              per-k slivers of A and B
        |
        +--> threads along M = BLOCK_SIZE_M / 8 = 8
        +--> threads along N = BLOCK_SIZE_N / 8 = 8
        |         |
        |         +--> thread_nums = 64  --> launch dim3(8, 8)
        |                    |
        |                    +--> ldg_a_num = 4096 / 64 / 4 = 16   (global -> shared loads per thread)
        |                    +--> A_TILE_ROW_STRIDE = 64 / 16 = 4
        |
        +--> which C elements: row = by*64 + ty*8 + rm,  col = bx*64 + tx*8 + rn
        |
        +--> inner loop: 8 + 8 shared reads  -->  64 FMAs   (per k step)
```

This shows the indirect effect on loading. `THREAD_SIZE_*` changes `thread_nums`, which changes how many global
loads each thread does. But the global-to-shared load mapping itself never mentions which C elements a thread owns.

### 21.8 Why not just THREAD_SIZE = 1? Why 8?

The trade-off is reuse against registers:

```
   per k step, a thread:   reads  TS_M + TS_N  values from shared memory
                           does   TS_M * TS_N  FMAs

   FMAs per shared read  =  (TS_M * TS_N) / (TS_M + TS_N)
```

| `THREAD_SIZE_M x N` | shared reads | FMAs | FMAs per read | accumulator registers (`sum`) |
|---|---|---|---|---|
| 1 x 1 | 2 | 1 | 0.5 | 1 |
| 2 x 2 | 4 | 4 | 1.0 | 4 |
| 4 x 4 | 8 | 16 | 2.0 | 16 |
| **8 x 8 (this file)** | 16 | 64 | **4.0** | 64 |
| 16 x 16 | 32 | 256 | 8.0 | 256 |

- **Bigger patch**: more math per memory read, so it is less memory-bound. But more registers per thread, and
  fewer threads per block.
- **Smaller patch**: more threads and fewer registers, but each shared-memory read feeds fewer FMAs.
- 16 x 16 would need about 256 accumulators per thread, which gets close to the 255-register-per-thread limit.
  I did not compile it to confirm that it spills. That row is arithmetic, not a measurement.

### 21.9 Gotchas

1. **The names invite the A-elements misreading.** Clearer names would be `PATCH_ROWS` and `PATCH_COLS`, or
   `C_ROWS_PER_THREAD` and `C_COLS_PER_THREAD`.
2. **Divisibility is assumed and never checked.** If `BLOCK_SIZE_M` is not a multiple of `THREAD_SIZE_M`, the
   integer division truncates and some rows of C are never computed. A `static_assert` would catch it.
3. **The launch recomputes the same ratio.** `solve()` does `BS_M / TS_M` again, separately from the kernel's
   `thread_blocks_m`. That duplicates the logic, which is a DRY violation.
4. **`oldh` in the epilogue is dead code.** It reads `base_C[rm*N + rn]`, which ignores `ty` and `tx`, and the
   result is never used. Harmless but misleading (see also section 12.3).

### 21.10 Summary

> `THREAD_SIZE_M x THREAD_SIZE_N` is the **patch of C** (8 rows by 8 columns) that one thread computes, which is
> 64 outputs held in `sum[8][8]`. In each k step the thread reads 8 A values and 8 B values, then does their 8 x 8
> outer product (64 FMAs). It is *not* a count of A elements. The A and B rows it needs follow from which C patch
> it owns.

---

## 22. Deep dive: the A-tile index lines

Question: "Please explain these lines" (`gemm_method_0_fixed.cu`, lines 92 to 97, inside the loop that copies A's
tile from global memory into shared memory):

```cpp
int ldg_index = i / A_TILE_ROW_STRIDE;
int a_row = i + A_TILE_ROW;
//int a_col = A_TILE_ROW;
int a_col = A_TILE_COL;
int global_row = by * BLOCK_SIZE_M + a_row;
int global_col = bk + a_col;
```

**In one sentence:** for this loop iteration, these lines work out which 4 consecutive elements of A this thread
copies, in tile coordinates (`a_row`, `a_col`) and in whole-matrix coordinates (`global_row`, `global_col`).

They sit in this loop:

```cpp
for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {   // i = 0, 4, 8, ... 60
    <the 6 lines above>
    ... load 4 halves, store them into shared memory ...
}
```

### 22.1 Setup values (computed before the loop)

The launch is `threadsPerBlock(64/8, 64/8)`, so each block has 8 x 8 = 64 threads.

```cpp
thread_nums = (64/8) * (64/8)           = 64
ldg_a_num   = 64*64 / 64 / 4            = 16   // each thread does 16 loads of 4 halves
A_TILE_COL  = (tid % (64/4)) * 4        = (tid % 16) * 4     // 0,4,8,...,60
A_TILE_ROW  =  tid / (64/4)             =  tid / 16          // 0,1,2,3
A_TILE_ROW_STRIDE = 64 / ldg_a_num      = 64 / 16 = 4
```

| Name | Value | Changes? | Meaning |
|---|---|---|---|
| `tid` | 0..63 | no | flat thread id |
| `A_TILE_COL` | `(tid%16)*4` | **never** | the 4 columns (k values) this thread always loads |
| `A_TILE_ROW` | `tid/16` | **never** | this thread's row offset within a group of 4 rows |
| `A_TILE_ROW_STRIDE` | 4 | never | how far each loop iteration jumps down |
| `by` | `blockIdx.y` | per block | which 64-row slab of A and C this block owns |
| `bk` | 0, 64, 128, ... | per outer K iteration | where the K loop currently is |
| `i` | 0, 4, 8, ... 60 | per inner iteration | the start of the current group of 4 rows |

`A_TILE_COL` and `A_TILE_ROW` never change for a thread. Only `i` and `bk` change as the loops run.

### 22.2 Who covers which part of the tile

16 threads x 4 halves = 64 columns, so **one row of the tile is covered by 16 consecutive threads**. 64 threads
therefore cover **4 rows at once**. The loop then repeats 16 times to cover all 64 rows.

```
 64x64 A-tile (a_row down, a_col across). Each cell = 4 halves, one thread's vector load.

 a_col ->   0-3  4-7  8-11 12-15 ...  56-59 60-63
           +----+----+----+-----+-----+-----+-----+
 a_row=0   | t0 | t1 | t2 | t3  | ... | t14 | t15 |   <- tid/16 = 0   (warp 0)
 a_row=1   |t16 |t17 |t18 | t19 | ... | t30 | t31 |   <- tid/16 = 1   (warp 0)
 a_row=2   |t32 |t33 |t34 | t35 | ... | t46 | t47 |   <- tid/16 = 2   (warp 1)
 a_row=3   |t48 |t49 |t50 | t51 | ... | t62 | t63 |   <- tid/16 = 3   (warp 1)
           +----+----+----+-----+-----+-----+-----+   <- i = 0  (first iteration)
 a_row=4   | t0 | t1 | ...                         |   <- same threads, i = 4
 a_row=5   |t16 | ...                               |
 a_row=6   |t32 | ...                               |
 a_row=7   |t48 | ...                               |   <- i = 4
   ...
 a_row=60..63                                          <- i = 60 (16th iteration)
```

16 neighbouring threads read **one contiguous 128-byte row segment** (16 threads x 8 bytes), so the loads are
coalesced.

The loop slides this window down 4 rows each iteration:

```
   i =  0  : a_row  0.. 3        <- ldg_index  0
   i =  4  : a_row  4.. 7        <- ldg_index  1
   i =  8  : a_row  8..11        <- ldg_index  2
    ...
   i = 60  : a_row 60..63        <- ldg_index 15

   16 iterations x 4 rows = 64 rows: the whole tile, each element copied exactly once
```

Coverage check: 16 iterations x 64 threads x 4 halves = 4096 = 64 x 64. Every element is loaded exactly once, with
no overlap and no gaps, because `i` is a multiple of 4, `A_TILE_ROW` is in 0..3 (so `i + A_TILE_ROW` hits each of
0..63 once), and `A_TILE_COL` (0, 4, ... 60) plus the 4 halves of the load covers each column 0..63 once. This was
also confirmed by brute force on the CPU: all 4096 (row, column) pairs were hit exactly once.

### 22.3 The lines, one by one

**(1) `int ldg_index = i / A_TILE_ROW_STRIDE;`** gives 0..15, meaning "which of my 16 loads is this".

```
   i      :  0  4  8 12 16 ... 60
   i / 4  :  0  1  2  3  4 ... 15     = ldg_index
```

**It is never used.** It is declared and never read, so the compiler throws it away. It is dead code, a leftover
from an older version that kept the loaded values in `ldg_a_reg[]` (that array is also declared and unused).
It is also the same thing as an ordinary loop counter. Delete it.

**(2) `int a_row = i + A_TILE_ROW;`** is the tile-local row (0..63) this thread loads in this iteration.

```
   i          = the start of the current group of 4 rows   (0, 4, 8, ... 60)
   A_TILE_ROW = my position within that group of 4          (0..3, = tid / 16)
   a_row      = i + A_TILE_ROW                              (0..63)
```

**(3) `//int a_col = A_TILE_ROW;`** is commented out. It was an older version with a typo: it would have set the
**column** equal to a **row** number, so every thread would have loaded the wrong column. The next line is the
right one. Nothing to do here except delete the comment (git remembers it).

**(4) `int a_col = A_TILE_COL;`** is the tile-local column (0, 4, ..., 60). In the k direction, this is where this
thread's 4 values start. It is the same every iteration, since a thread keeps its column and only moves down. It
is always a multiple of 4. This line is just an alias, which is harmless but redundant.

**(5) `int global_row = by * BLOCK_SIZE_M + a_row;`** is the row in the real M x K matrix. `by * 64` skips the
row tiles above this block. (Why `by` is multiplied but `bk` is not: section 23.)

**(6) `int global_col = bk + a_col;`** is the column in the real matrix (which k value). `bk` is how far the K loop
has advanced.

### 22.4 Two coordinate systems

Every element has **two addresses**:

```
   LOCAL  (tile) coordinates                     GLOBAL (whole matrix) coordinates
   a_row, a_col   in 0..63                       global_row, global_col
   "where in my 64x64 chunk?"                    "where in the real M x K matrix A?"
```

```
            A  (M x K), the whole matrix
 k ->   0 ......... bk ........ bk+63 ......... K-1
 m=0   +-----------+------------+-------------+
  .    |           |            |             |
 by*64 |-----------+============+-------------|  <- global_row = by*64 + a_row
  .    |           #  A TILE    #             |
  .    |           #  64 x 64   #             |
 by*64+63----------+============+-------------|
  .    |           |            |             |
 M-1   +-----------+------------+-------------+
                   ^
                   global_col = bk + a_col

 tile origin in A = (by*BLOCK_SIZE_M , bk)
 global = tile origin + local
```

### 22.5 Worked example

**Block `by = 2`, K step `bk = 64`, thread `tid = 37`, loop value `i = 8`.**

```
   A_TILE_ROW = 37 / 16        = 2
   A_TILE_COL = (37 % 16) * 4  = 5 * 4 = 20

   ldg_index  = 8 / 4          = 2          (unused)
   a_row      = 8 + 2          = 10         (row 10 of the tile)
   a_col      = 20                          (columns 20..23 of the tile)

   global_row = 2 * 64 + 10    = 138        (row 138 of A)
   global_col = 64 + 20        = 84         (k values 84..87)
```

So thread 37 loads `A[138][84..87]` in this iteration. In the next iteration (`i = 12`) it loads
`A[142][84..87]`, the same columns 4 rows further down. Over the whole loop:

```
   thread 37, block by=2, bk=64:

     iteration i=0  -> A[130][84..87]      (a_row 2)
     iteration i=4  -> A[134][84..87]      (a_row 6)
     iteration i=8  -> A[138][84..87]      (a_row 10)     <- the example above
     ...
     iteration i=60 -> A[190][84..87]      (a_row 62)
```

It keeps columns 84..87 and walks down every 4th row: 16 loads of 4 halves each. In the next K step (`bk = 128`)
the same thread's columns become 148..151.

### 22.6 What the local and global values are used for

They have **different jobs**, which is why both exist:

```
   a_row, a_col        ->  WHERE TO PUT IT in shared memory, and the address offset in global memory
   global_row/_col     ->  BOUNDS CHECKS: does this element exist in the real matrix?
```

From the code just below those lines:

```cpp
if (global_row < M) {                                   // global_row: is this row inside A?
    if (a_col+3 < BLOCK_SIZE_K && (global_col+3) < K) { // global_col: are all 4 k values inside A?
        const half* gptr = base_A + a_row * K + a_col;  // a_row/a_col: address offset (relative, see below)
        half4_t v = load_half4(gptr);
        SM_A(a_col+0, a_row) = v.x;                     // a_row/a_col: slot in shared memory,
        SM_A(a_col+1, a_row) = v.y;                     //   written TRANSPOSED: [k][m]
        ...
```

**Why the address uses local coordinates.** `base_A` is a pointer that has already been moved to the tile's
corner:

```
   base_A  =  matrix_a + by * 64 * K                (at the start: skips the row tiles above)
   base_A += 64                                     (line 188, end of every K step: slides right)

   at K step bk:   base_A = matrix_a + by*64*K + bk
   so   base_A + a_row*K + a_col
      = matrix_a + (by*64 + a_row)*K + (bk + a_col)
      = matrix_a + global_row * K + global_col       <- same address, as it must be
```

I checked this identity numerically for every K step (`bk = 0, 64, 128, 192`). So `global_row` and `global_col`
are **not** used to compute the address. They are used only for the checks. That is a mild DRY smell: there are
two trackers (the moving `base_A` pointer and the integers `bk`, `by`) for the same position. One could write the
address directly as `matrix_a + global_row*K + global_col` and drop the pointer walking.

| Purpose | Mechanism |
|---|---|
| address of the data | `base_A` pointer, advanced each K step (already includes `by*64*K`) |
| bounds checks | integers `global_row` and `global_col` |

### 22.7 Edge cases with real numbers

Take **M = 100**, **K = 68**, block `by = 1`, `bk = 64`.

**Rows past M.** Block `by = 1` owns rows 64..127, but A only has rows 0..99.

```
   a_row = 40  ->  global_row = 64 + 40 = 104  >=  M = 100   ->  row does not exist -> store zeros
   a_row = 20  ->  global_row = 64 + 20 =  84  <   M = 100   ->  row exists         -> load it
```

**Columns past K.** The last K step starts at `bk = 64`, but K = 68, so only 4 columns (64..67) are real.

```
   a_col = 0  ->  global_col = 64      global_col+3 = 67  <  68  -> fast path: one half4 load
   a_col = 4  ->  global_col = 68      global_col+3 = 71  >= 68  -> slow path:
                      gc = 68,69,70,71 are all >= 68, so all four values become 0
   a_col = 8 ... 60 -> same: all zeros
```

The shared tile is still a full 64 x 64. The fake parts hold zeros, and zeros add nothing to the dot products.
That is what lets the compute loop skip all edge checks.

A related case: if K were 66, then `a_col = 0` would give `global_col + 3 = 67 >= 66`, so the slow path runs. It
loads `gc = 64, 65` and zeros the other two.

### 22.8 Flow chart

```
                thread tid, block (bx, by), K step bk, loop value i
                                      |
        +-----------------------------+------------------------------+
        |                                                            |
 (fixed per thread)                                          (changes as loops run)
 A_TILE_ROW = tid / 16                                         i  = 0,4,...,60
 A_TILE_COL = (tid % 16) * 4                                   bk = 0,64,128,...
        |                                                            |
        +-----------------------------+------------------------------+
                                      |
                  a_row      = i + A_TILE_ROW
                  a_col      = A_TILE_COL
                  global_row = by*64 + a_row
                  global_col = bk + a_col
                                      |
                             global_row < M ?
                             /               \
                           NO                YES
                           |                  |
              write 4 zeros into       global_col+3 < K ?   (a_col+3 < 64 is always true)
              shared memory            /                \
              (row is off the        YES                 NO
               bottom of A)            |                  |
                             vector load 4 halves     scalar loop, 4 times:
                             (one 8-byte load)          gc = bk + a_col + vv
                                       |                 gc < K ? load : 0
                                       |                  |
                                       +--------+---------+
                                                |
                             store into shared memory TRANSPOSED:
                             SM_A(a_col+0..3, a_row)  ->  sm_A[k*64 + m]
                                                |
                                         i += 4, repeat
```

### 22.9 Gotchas and cleanup suggestions

1. **`ldg_index` is dead.** It is computed and thrown away. Delete it. `ldg_a_reg` and `LRG` are dead too.
2. **Delete the commented `//int a_col = A_TILE_ROW;`.** Git remembers it.
3. **Redundant checks.** `a_col+3 < BLOCK_SIZE_K` is always true, since `a_col <= 60`. The inner
   `if ((global_col+3) < K)` (line 104) repeats the condition of the `if` directly above it, so its else branch
   can never run and `v` is always loaded.
4. **Misleading names.** `a_col` is not a column of C and not a thread column. It is the **k** position inside
   the tile. `A_TILE_COL` means the same.
5. **The fast path needs K to be a multiple of 4.** `half4` needs 8-byte alignment, and row `a_row` starts at
   element `a_row * K`. For K = 70, row 1 starts at byte 140, which is not divisible by 8, so you get
   `misaligned address` (see section 12.1). The bounds checks guard the *end* of a row, not the *start*. Either
   guard the fast path with `K % 4 == 0` or fall back to the scalar path when K is not a multiple of 4.
6. **None of these lines uses `THREAD_SIZE_*` directly.** The 64 threads split the tile copy by `tid`, not by
   which C patch they compute (section 21.4: thread 37 copies tile rows 2, 6, 10, ... and computes C rows 32..39).

### 22.10 Summary

> For each loop step `i`, a thread works out **where in the A tile** it is (`a_row = i + A_TILE_ROW`,
> `a_col = A_TILE_COL`) and **where that is in the real matrix** (`global_row = by*64 + a_row`,
> `global_col = bk + a_col`). The tile coordinates decide the shared-memory slot and the address offset. The global
> coordinates only decide whether the element exists or should be zero. `ldg_index` is dead code.

None of the cleanups above has been applied to the `.cu` files yet.

---

## 23. Tile numbers versus element offsets: by versus bk

Question: "Why `by * BLOCK_SIZE_M`, but just `bk`, not `bk * 64`?"

```cpp
int global_row = by * BLOCK_SIZE_M + a_row;
int global_col = bk + a_col;
```

Short answer: **`by` is a tile number, and `bk` is already an element number.** You multiply by 64 only when the
value counts tiles.

### 23.1 Where each variable comes from

| Variable | Defined at | Values | What the number counts | Unit |
|---|---|---|---|---|
| `by` | `int by = blockIdx.y;` (line 27) | 0, 1, 2, 3, ... | which 64-row tile (block number) | **tiles** |
| `bk` | `for (int bk=0; bk<K; bk += BLOCK_SIZE_K)` (line 89) | 0, **64, 128, 192**, ... | the column where the current K tile starts | **elements** |

The key is the loop header. Look at its step:

```cpp
for (int bk = 0; bk < K; bk += BLOCK_SIZE_K)    // bk += 64
//                         ^^^^^^^^^^^^^^^^^^
//   the "* 64" is already inside the increment
```

`bk` does not go 0, 1, 2, 3. It goes 0, 64, 128, 192. The multiplication by 64 happens **once per loop step**,
in `bk += BLOCK_SIZE_K`. Multiplying again would double-count it.

### 23.2 The picture

```
                           A  (M x K)

   k (columns) ->   0          64         128        192
                    |<- 64 ->|<- 64 ->|<- 64 ->|<- 64 ->|
   bk values:       0          64        128       192        (ELEMENT offsets)
                    +----------+----------+----------+----------+
   by = 0   rows    |  tile    |  tile    |  tile    |  tile    |
   0..63            | (0,bk=0) |(0,bk=64) |(0,bk=128)|(0,bk=192)|
   (row 0 = 0*64)   +----------+----------+----------+----------+
   by = 1   rows    |          |          |          |          |
   64..127          |          |          |          |          |
   (row 0 = 1*64)   +----------+----------+----------+----------+
   by = 2   rows    |          |          |          |          |
   128..191         |          |          |          |          |
   (row 0 = 2*64)   +----------+----------+----------+----------+

   rows are addressed by the TILE NUMBER  by = 0,1,2     -> must multiply:  by * 64
   columns are addressed by the ELEMENT   bk = 0,64,128  -> already scaled: bk
```

The asymmetry is only in how the two quantities are stored. They are not treated differently:

```
by  = "I am the 3rd row tile"            3rd tile starts at 2 * 64 = row 128     (convert tile -> element)
bk  = "the K loop is at element 128"     already an element, nothing to convert
```

### 23.3 Numbers, step by step

Take **by = 2**, **K = 256**, and a thread with `a_row = 10`, `a_col = 20`.

**Row.** `by` is 2, which means the third tile. A tile has 64 rows.

```
global_row = by * BLOCK_SIZE_M + a_row
           = 2  * 64           + 10
           = 138
```

If you forgot the `* 64`, you would get `2 + 10 = 12`. That is inside tile 0, so every block would read the same
top rows.

**Column.** Four iterations of the K loop:

| Loop step | `bk` | `a_col` | `global_col = bk + a_col` |
|---|---|---|---|
| 1st | **0** | 20 | 20 |
| 2nd | **64** | 20 | 84 |
| 3rd | **128** | 20 | 148 |
| 4th | **192** | 20 | 212 |

`bk` is already 0, 64, 128, 192, so just adding it is right.

**What if you wrote `bk * 64`?**

| Loop step | `bk` | `bk * 64` | `+ a_col` | Matrix has K = 256 columns |
|---|---|---|---|---|
| 1st | 0 | 0 | 20 | ok |
| 2nd | 64 | **4096** | 4116 | way past K, wrong |
| 3rd | 128 | 8192 | 8212 | wrong |

The second step would already point 4096 columns in. The bounds check would then fail and zero-fill every tile
after the first, so the result would be silently wrong.

### 23.4 The rule: scale only values that count tiles

```
                     does the variable count TILES (0,1,2,..)?
                                    |
                    +---------------+----------------+
                   YES                               NO (already counts elements)
                    |                                 |
         multiply by the tile size             use it as is
                    |                                 |
        by  -> by * BLOCK_SIZE_M              bk -> bk
        bx  -> bx * BLOCK_SIZE_N              a_row, a_col -> (local element offsets)
```

The same pattern shows up elsewhere in the file:

```cpp
const half* base_A = matrix_a + (size_t)by * BLOCK_SIZE_M * K;   // by counts tiles -> * 64
const half* base_B = matrix_b + (size_t)bx * BLOCK_SIZE_N;       // bx counts tiles -> * 64
...
base_A += BLOCK_SIZE_K;                                          // line 188: "move one tile right" = +64 elements
```

A quick check for any new variable:

> If it goes 0, 1, 2, 3, multiply it by the tile size. If it goes 0, 64, 128, 192, it is already done.

### 23.5 Another way to write it

If you would rather have a loop that counts tiles, the multiplication moves inside the loop. Same behavior, with
the `* 64` just living somewhere else:

```cpp
// current: bk counts ELEMENTS
for (int bk = 0; bk < K; bk += BLOCK_SIZE_K) {
    int global_col = bk + a_col;
}

// equivalent: kt counts TILES
for (int kt = 0; kt < DIV_UP(K, BLOCK_SIZE_K); ++kt) {
    int global_col = kt * BLOCK_SIZE_K + a_col;      // now the * 64 is needed, exactly like by
}
```

```
 by * BLOCK_SIZE_M + a_row        <-->      kt * BLOCK_SIZE_K + a_col        (tile counter)
                                            bk                 + a_col       (element counter, what the file uses)
```

The code is consistent. `by` comes from CUDA as a tile counter, and `bk` comes from a hand-written loop that
steps by 64. The naming is what makes it confusing: `bk` reads like `by` (as if "block k"), but it is a different
kind of number. A clearer name would be `k_start` or `k_offset`.

### 23.6 Flow chart: where the units come from

```
 CUDA launch:  grid = (ceil(N/64), ceil(M/64))
        |
        v
  by = blockIdx.y  -----> 0,1,2,...   (tiles)  -----> * BLOCK_SIZE_M (64) ----+
                                                                              |--> global_row (elements)
                                          a_row = i + A_TILE_ROW  (elements) -+

  K loop header:   bk = 0;  bk += BLOCK_SIZE_K
        |
        v
  bk = 0, 64, 128, ... (already elements; the *64 happened in the +=) ----+
                                                                          |--> global_col (elements)
                                          a_col = A_TILE_COL  (elements) -+
```

### 23.7 Summary

> `by * BLOCK_SIZE_M` converts a tile number into an element row. `bk` needs no conversion, since the loop
> `bk += BLOCK_SIZE_K` already makes it an element offset (0, 64, 128, ...). Multiplying it by 64 again would count
> the tile size twice.

One related improvement, not applied: the address uses the moving `base_A` pointer while the bounds checks use
`bk`. A cleaner version would use `bk` for both and drop the pointer walking (section 22.6).

### 23.8 New terms from sections 21 to 23

| Term | Meaning |
|---|---|
| patch | the `THREAD_SIZE_M x THREAD_SIZE_N` piece of C that one thread computes (also in the glossary) |
| `rm`, `rn` | row and column index inside a thread's patch (0..7) |
| `reg_a`, `reg_b` | a thread's register slivers of one A column and one B row for the current k |
| `a_row`, `a_col` | tile-local coordinates (0..63) of the element a thread copies; `a_col` is the k position |
| `global_row`, `global_col` | whole-matrix coordinates of that same element, used for bounds checks |
| `ldg_index` | "which of my 16 loads is this" (0..15); declared but never used |
| tile counter | a variable that counts tiles (0, 1, 2, ...), such as `by` and `bx`; multiply by the tile size to get elements |
| element offset | a variable that already counts elements, such as `bk` (0, 64, 128, ...); use as is |

---

## 24. Shared memory layout of A and B and bank conflicts

Three connected questions about the lines that store the tiles into shared memory:

```cpp
// A (lines 108-111)                   // B (lines 142-145)
SM_A(a_col+0, a_row) = v.x;              SM_B(b_row, b_col+0) = v.x;
SM_A(a_col+1, a_row) = v.y;              SM_B(b_row, b_col+1) = v.y;
SM_A(a_col+2, a_row) = v.z;              SM_B(b_row, b_col+2) = v.z;
SM_A(a_col+3, a_row) = v.w;              SM_B(b_row, b_col+3) = v.w;
```

- 24.1: Why do they look different? Did A switch rows and columns?
- 24.2: Why is the transposed layout better? (bank conflicts, explained from scratch)
- 24.3: Why are the addresses so far apart, and which thread reads the bytes in between?

Everything in this section was reproduced with `smem_layout_check.py` (same folder). It is a **model** of
shared memory (32 banks x 4 bytes), not a profiler measurement: I did not run Nsight Compute on the GB200.

### 24.1 A versus B: the shared-memory layout

Short answer: relative to **global memory**, A is transposed on the way into shared memory. But once it is in
shared memory, **A and B have the same layout, `[k][something]`**. The calls look different only because the
variable names mean different things.

#### 24.1.1 Decode the names first

The two accessors are defined near the top of the kernel (lines 62 to 68). Look at their **parameter names**:

```cpp
auto SM_A = [&](int row_k, int col_m)->half& { return sm_A_matrix[row_k * BLOCK_SIZE_M + col_m]; };
auto SM_B = [&](int row_k, int col_n)->half& { return sm_B_matrix[row_k * BLOCK_SIZE_N + col_n]; };
//                   ^^^^^ first argument is k in BOTH
```

Both take **k first**. A's second argument is `m` and B's is `n`. Now what the caller's variables mean:

| Variable | Meaning | Why |
|---|---|---|
| `a_row` | **m** (row of A) | A is `[m][k]` in global memory, so its row is m |
| `a_col` | **k** (column of A) | its column is k |
| `b_row` | **k** (row of B) | B is `[k][n]` in global memory, so its row is k |
| `b_col` | **n** (column of B) | its column is n |

Substitute and the two blocks become the same shape:

```cpp
SM_A(a_col+0, a_row) = v.x;     ==     SM_A(k+0, m) = v.x;      //  [k][m]
SM_B(b_row, b_col+0) = v.x;     ==     SM_B(k,   n+0) = v.x;    //  [k][n]
```

So A is not "the odd one out". In global memory A has k in the **column** and B has k in the **row**. The kernel
puts k in the row of both, so only A has to be turned around.

#### 24.1.2 The picture: global layout versus shared layout

```
 GLOBAL memory                               SHARED memory (what the kernel builds)

 A tile  [m][k]   k ->                       sm_A  [k][m]   m ->
        m  +--------------+                        k  +--------------+
        |  | a00 a01 a02 ..|    TRANSPOSE            |  | a00 a10 a20 ..|    row 0 = every m at k=0
        v  | a10 a11 a12 ..|   ----------->          v  | a01 a11 a21 ..|    row 1 = every m at k=1
           | a20 a21 a22 ..|                            | a02 a12 a22 ..|
           +--------------+                            +--------------+

 B tile  [k][n]   n ->                       sm_B  [k][n]   n ->
        k  +--------------+                        k  +--------------+
        |  | b00 b01 b02 ..|    COPY AS IS           |  | b00 b01 b02 ..|    row 0 = every n at k=0
        v  | b10 b11 b12 ..|   ----------->          v  | b10 b11 b12 ..|
           | b20 b21 b22 ..|                            | b20 b21 b22 ..|
           +--------------+                            +--------------+

 In shared memory both are indexed  [k][m or n]:  one row per k value.
```

A concrete check: take A element `m=5, k=2` and B element `k=2, n=5`.

```
 sm_A index = k*64 + m = 2*64 + 5 = 133        (A[5][2] lands here)
 sm_B index = k*64 + n = 2*64 + 5 = 133        (B[2][5] lands at the same offset in its own array)
```

#### 24.1.3 Where the 4 halves of one vector go

Each thread loads `half4 v` = 4 consecutive halves from **global** memory. Take the thread with `tid = 1`
(`a_col = b_col = 4`, row 0):

```
 A:  v.x v.y v.z v.w  =  A[m=0][k=4], A[0][5], A[0][6], A[0][7]     (4 consecutive k, same m)
                                |      |      |      |
        SM_A(k, m) -> sm_A index  256    320    384    448          <- stride 64 halves = 128 bytes apart
                                (k=4)  (k=5)  (k=6)  (k=7)          4 separate rows of sm_A, same column m=0

 B:  v.x v.y v.z v.w  =  B[k=0][n=4], B[0][5], B[0][6], B[0][7]     (4 consecutive n, same k)
                                |      |      |      |
        SM_B(k, n) -> sm_B index    4      5      6      7         <- contiguous, 8 bytes in a row
                                                                    ONE row of sm_B
```

```
 sm_A  (each row = one k, columns = m)         the 4 values of one vector are a COLUMN SEGMENT

   k=4 :  [ v.x  .   .   .  ...]    <- m = 0
   k=5 :  [ v.y  .   .   .  ...]
   k=6 :  [ v.z  .   .   .  ...]
   k=7 :  [ v.w  .   .   .  ...]

 sm_B  (each row = one k, columns = n)         the 4 values of one vector are a ROW SEGMENT

   k=0 :  [ . . . . v.x v.y v.z v.w . . . ]
```

For A, 4 consecutive k values (a row segment in global memory) become 4 different rows in shared memory. For B,
4 consecutive n values stay together.

#### 24.1.4 Why transpose A? Because of how the compute loop reads it

After `__syncthreads()`, each thread runs (lines 165 to 182):

```cpp
for (int k_inner = 0; k_inner < 64; ++k_inner) {
    for (int rm = 0; rm < 8; ++rm)  reg_a[rm] = SM_A(k_inner, ty*8 + rm);   // 8 values of A at this k
    for (int rn = 0; rn < 8; ++rn)  reg_b[rn] = SM_B(k_inner, tx*8 + rn);   // 8 values of B at this k
    sum[rm][rn] += reg_a[rm] * reg_b[rn];                                    // outer product
}
```

The two read lines have **the same form**: fix k, walk 8 consecutive values along the other axis. That is only
cheap if "fix k, vary m" is contiguous in memory. That is the reason for `[k][m]`.

```
 Read pattern for A, one k_inner:  8 values m = ty*8 .. ty*8+7

   layout [k][m] (kernel):    sm_A[ k*64 + m ]   ->  8 neighbouring halves (16 bytes, contiguous)  GOOD
   layout [m][k] (as global): sm_A[ m*64 + k ]   ->  8 halves each 64 apart (128 bytes)           BAD
```

Bank-conflict degree for one warp (the model of section 24.2), 1 = none:

| Access | Layout | Conflict degree |
|---|---|---|
| A, compute-loop read | `[k][m]` (kernel) | **1** (none) |
| A, compute-loop read | `[m][k]` (as in global) | **4** (four-way) |
| B, compute-loop read | `[k][n]` (kernel) | **1** (none) |

B needs no transpose because it is already `[k][n]` in global memory, with k as the row. Its read
`SM_B(k_inner, tx*8+rn)` is contiguous as it arrives.

#### 24.1.5 The price: A's stores

The transpose is not free. The copy phase has to scatter the 4 values:

```
 A copy: 4 separate 2-byte stores, each into a different row of sm_A (128 bytes apart)
 B copy: 4 stores into 4 neighbouring halves (contiguous, far friendlier)
```

Same model, for the copy phase (first loop iteration, one store instruction of the warp):

| Access | Layout | Conflict degree |
|---|---|---|
| A copy store | `[k][m]` (kernel) | **16** (sixteen-way) |
| A copy store | `[m][k]` | 2 |
| B copy store | `[k][n]` (kernel) | 2 |

Why 16: consecutive threads in a warp have `a_col` 4 apart, so their stores are `4*64 = 256` halves = 128 words
apart. 128 mod 32 = 0, so all 16 threads in a row hit the same bank.

So the design trades a conflicted **store** for a conflict-free **read**. It works out because of the counts,
per thread per K step:

```
 A copy:    16 vectors x 4 halves  =  64 shared stores     (conflicted)
 A compute: 64 k_inner x 8 rm      = 512 shared reads      (conflict-free thanks to the transpose)
```

Reads outnumber stores 8 to 1, so paying on the store side is the better deal. It is the standard trade-off.

#### 24.1.6 Flow chart

```
   global A tile [m][k]                                global B tile [k][n]
          |                                                     |
   thread loads half4 = 4 consecutive k (same m)       thread loads half4 = 4 consecutive n (same k)
          |                                                     |
   needs to end as  [k][m]  ---> must SCATTER          already  [k][n]    ---> can store as is
          |                                                     |
   SM_A(k+0, m) = v.x                                  SM_B(k, n+0) = v.x
   SM_A(k+1, m) = v.y     (4 rows apart)               SM_B(k, n+1) = v.y     (4 neighbours)
   SM_A(k+2, m) = v.z                                  SM_B(k, n+2) = v.z
   SM_A(k+3, m) = v.w                                  SM_B(k, n+3) = v.w
          \                                                    /
           +-------------- __syncthreads() -----------------+
                                   |
                    compute loop, fixed k_inner:
              reg_a[rm] = SM_A(k_inner, ty*8+rm)    8 neighbours  (conflict-free)
              reg_b[rn] = SM_B(k_inner, tx*8+rn)    8 neighbours  (conflict-free)
                                   |
                       sum[rm][rn] += reg_a[rm] * reg_b[rn]
```

#### 24.1.7 A possible fix for the 16-way store conflict (untested on the GPU)

The conflict comes from the row length being exactly 64 halves (32 words, one full bank row). In the same model,
I padded `sm_A`'s row length:

| Row length of `sm_A` (halves) | A store conflict | A read conflict |
|---|---|---|
| 64 (current) | 16 | 1 |
| **65** | **1** | 1 |
| 66 | 2 | 1 |
| 68 | 4 | 1 |
| 72 | 8 | 1 |

A row length of 65 removes the store conflict in the model and keeps reads conflict-free. It would mean changing
the index to `row_k * 65 + col_m`, the shared-memory size, and where `sm_B` starts. **That is a model result
only.** It has not been compiled or measured on the GB200, and the model checks only one store instruction (the
first half of each vector). Treat it as a hypothesis to try.

#### 24.1.8 Summary

> `a_row` is **m** and `a_col` is **k**, while `b_row` is **k** and `b_col` is **n**. After substituting, both
> calls are `[k][m or n]`. A is transposed only relative to its global layout (`[m][k]` to `[k][m]`), because the
> compute loop wants, for each k, 8 neighbouring values along m. B already has k as its row, so it is copied as
> is. The cost is that A's 4 stores per vector are scattered (a 16-way bank conflict in the model), but they are
> outnumbered 8 to 1 by the conflict-free reads they enable.

### 24.2 Why the four reads collide: banks explained from scratch

Claim from 24.1.4: in layout `[m][k]` the 4 distinct `ty` values of a warp read rows m = 0, 8, 16, 24, those
addresses are 8 * 64 = 512 halves = 256 words apart, and 256 mod 32 = 0, so all four land in the same bank. In
layout `[k][m]` they are 8 halves = 4 words apart, so four different banks. This part builds up to that claim.
The one question is: **which of the 32 shared-memory "lanes" does each thread's address land in?**

#### 24.2.1 What a bank is

Shared memory is not one big pipe. It is **32 separate lanes, called banks**. Each lane can serve **one 4-byte
word per clock cycle**. An address is mapped to a lane like this:

```
   word = byte_address / 4          (a word is 4 bytes)
   bank = word mod 32               (32 lanes)
```

Consecutive words go to consecutive banks, and after 32 words (128 bytes) it wraps around:

```
   word number :   0   1   2   3  ...  30  31 | 32  33  34 ...  62  63 | 64 ...
   bank        :   0   1   2   3  ...  30  31 |  0   1   2 ...  30  31 |  0 ...
                  \_________ row 0 _________/  \_________ row 1 _________/
```

A `half` is **2 bytes**, so **2 halves share one word**:

```
   half index :  0  1 | 2  3 | 4  5 | ...
   word       :    0  |   1  |   2  | ...        word = half_index / 2
```

#### 24.2.2 The rules of a warp's shared-memory access

All 32 threads of a warp read in the **same cycle**. Look at which words they ask for:

| Situation | Result |
|---|---|
| Several threads ask for the **same word** | **Free.** One read, broadcast to all of them |
| Threads ask for **different words in different banks** | **Free.** All lanes work in parallel |
| Threads ask for **different words in the same bank** | **Conflict.** The lane serves them one after another |

An N-way conflict takes N cycles instead of 1.

Analogy: 32 checkout lanes. A customer's lane is picked by their item number mod 32. Two customers buying the
*same* item can be served by one scan. Two customers with *different* items that map to the *same* lane have to
queue.

#### 24.2.3 Which threads read what in the compute loop

```cpp
for (int rm = 0; rm < 8; ++rm)
    reg_a[rm] = SM_A(k_inner, ty*8 + rm);        // row m = ty*8 + rm
```

The block has 64 threads, `tid = ty*8 + tx`. **Warp 0 is tid 0 to 31**:

```
   tid  0.. 7  ->  ty = 0,  tx = 0..7
   tid  8..15  ->  ty = 1,  tx = 0..7
   tid 16..23  ->  ty = 2,  tx = 0..7
   tid 24..31  ->  ty = 3,  tx = 0..7
```

For one read instruction, `k_inner` and `rm` are the same for every thread. The address uses `m = ty*8 + rm`, so
it **depends only on `ty`**, not on `tx`:

```
   8 threads with the same ty  ->  exactly the same address  ->  broadcast, free
   4 different ty values       ->  4 different addresses     ->  question: do they collide?
```

So the whole warp boils down to **4 addresses**, one per `ty`. The question is whether those 4 land in 4
different banks. The example instruction is `k_inner = 5`, `rm = 0` (any values give the same conclusion).

#### 24.2.4 Layout `[m][k]`: all four collide

The index is `m*64 + k` (64 halves per row):

| ty | m = ty*8 + rm | half index = m*64 + 5 | byte addr = half*2 | word = byte/4 | bank = word mod 32 |
|---|---|---|---|---|---|
| 0 | 0 | 5 | 10 | 2 | **2** |
| 1 | 8 | 517 | 1034 | 258 | **2** |
| 2 | 16 | 1029 | 2058 | 514 | **2** |
| 3 | 24 | 1541 | 3082 | 770 | **2** |

All four are in bank 2, and they are four **different words** (2, 258, 514, 770): a **4-way conflict**.

The algebra:

```
   m jumps by 8 between neighbouring ty values
   8 rows * 64 halves = 512 halves = 256 words
   256 mod 32 = 0      <- 256 is exactly 8 whole "bank rows" of 32 words, so the bank number does not change
```

In general, a row is 64 halves = 32 words = **exactly one full bank row**. Moving down a row lands in the same
bank every time.

```
   banks:       0   1   2   3  ...  31
   row m=0   : [ .   .   X   .  ...  . ]     <- ty=0 reads here
   row m=8   : [ .   .   X   .  ...  . ]     <- ty=1: same bank 2
   row m=16  : [ .   .   X   .  ...  . ]     <- ty=2: same bank 2
   row m=24  : [ .   .   X   .  ...  . ]     <- ty=3: same bank 2
                         ^
              all 4 queue up in lane 2:  4 cycles instead of 1
```

#### 24.2.5 Layout `[k][m]` (the kernel): four different banks

The index is `k*64 + m`, so the four values of `m` are close together:

| ty | m = ty*8 + rm | half index = 5*64 + m | byte addr | word | bank |
|---|---|---|---|---|---|
| 0 | 0 | 320 | 640 | 160 | **0** |
| 1 | 8 | 328 | 656 | 164 | **4** |
| 2 | 16 | 336 | 672 | 168 | **8** |
| 3 | 24 | 344 | 688 | 172 | **12** |

Four different words in banks 0, 4, 8, 12: no conflict.

```
   m jumps by 8 between neighbouring ty values
   8 halves = 16 bytes = 4 words        <- not a multiple of 32, so the bank changes by 4 each time
   banks: 0, 4, 8, 12                   <- all different
```

```
   banks:       0   1   2   3   4  ...  8  ...  12 ... 31
   row k=5   : [ X   .   .   .   X  ...  X  ...   X ... . ]
                 ^               ^       ^        ^
               ty=0            ty=1    ty=2     ty=3      (all in the same memory row, different lanes)
```

The warp's 32 threads still only ask for 4 distinct words (the `tx` threads are broadcast):

```
   tid  0.. 7 -> word 160     tid  8..15 -> word 164
   tid 16..23 -> word 168     tid 24..31 -> word 172        (32 threads, 4 words, 4 banks: 1 cycle)
```

#### 24.2.6 Does it hold for all 8 reads (`rm = 0..7`)?

Yes. Banks used by the 4 `ty` values in the `[k][m]` layout:

| rm | banks |
|---|---|
| 0 | 0, 4, 8, 12 |
| 1 | 0, 4, 8, 12 (the same words as rm=0: two halves share a word) |
| 2 | 1, 5, 9, 13 |
| 3 | 1, 5, 9, 13 |
| 4 | 2, 6, 10, 14 |
| 5 | 2, 6, 10, 14 |
| 6 | 3, 7, 11, 15 |
| 7 | 3, 7, 11, 15 |

Every row of that table has 4 different banks, so there is never a conflict.

#### 24.2.7 Flow chart: how to test any layout

```
        pick the instruction: fixed k_inner, fixed rm, all 32 threads of the warp
                                      |
              compute each thread's half index in the layout
                    [m][k]: m*64 + k          [k][m]: k*64 + m
                                      |
                       word = half_index / 2          (2 halves per 4-byte word)
                                      |
                       bank = word mod 32
                                      |
                      group threads by word  ---> same word?  --- yes ---> broadcast (count once)
                                      |
                                     no
                                      |
                      count DIFFERENT words per bank
                                      |
                       largest count  =  conflict degree
                                      |
                  1 -> conflict-free      4 -> four-way conflict (4 cycles)
```

A shortcut: for neighbouring threads whose addresses differ by a stride, look at the stride **in words, mod 32**:

| Layout | Stride between neighbouring `ty` | In words | mod 32 | Verdict |
|---|---|---|---|---|
| `[m][k]` | 8 rows = 512 halves | 256 | **0** | all same bank: conflict |
| `[k][m]` | 8 halves | 4 | **4** | banks 0, 4, 8, 12: fine |

If the stride in words mod 32 is 0, every access lands in the same bank. Powers of two (like a 64-halves row) are
exactly the unlucky strides. That is why padding `sm_A`'s row length to 65 (section 24.1.7) helps the *store*
side: it shifts each row by one half, which breaks the "exactly 32 words per row" pattern.

#### 24.2.8 Caveats

1. **This is a model.** It uses the standard "32 banks x 4 bytes" rules of NVIDIA shared memory. The kernel has
   not been profiled with Nsight Compute on the GB200, so the numbers are a derivation, not a measurement.
2. Only **warp 0** was analysed. Warp 1 (tid 32 to 63) has `ty = 4..7`, so `m = 32..56`: 8 halves apart again,
   same answer.
3. Only the **conflict degree** is modelled, not the actual speed-up. How much it matters depends on how much of
   the kernel's time is shared-memory reads, which was not measured.
4. **Correction (section 25.3):** the model above treats every read as a scalar 2-byte load. The compiler
   actually merges the 8 consecutive halves into one 16-byte `LDS.128`, so the exact conflict counts for the real
   instruction differ from the numbers in this section.

#### 24.2.9 Summary

> A warp's 32 threads boil down to 4 distinct addresses (one per `ty`; the 8 `tx` threads share one address and
> get a free broadcast). In `[m][k]` those 4 addresses are 8 rows apart, which is `8 * 64 / 2 = 256` words, and
> `256 mod 32 = 0`, so all 4 hit the same bank and queue up (4-way conflict). In `[k][m]` they are 8 halves
> apart, which is 4 words, so they land in banks 0, 4, 8, 12 and are served in one cycle.

### 24.3 Why is the gap 1024 bytes, and who reads the bytes in between

Question: in the `[m][k]` table of 24.2.4, ty=0 reads byte 10 and ty=1 reads byte 1034. Why such a big gap? Which
thread reads the data in between, for example byte 500?

Short answer: **no thread reads byte 500 at the same moment as bytes 10 and 1034.** Those two addresses belong to
the same instruction, and the bytes in between are read by other instructions at other times. Byte 500 is read by
**tids 0 to 7 (ty = 0), when `k_inner = 58` and `rm = 3`**. This was checked by brute force over every
(thread, k_inner, rm) (`smem_layout_check.py`, part 5).

#### 24.3.1 One instruction is a snapshot, not the whole story

The table in 24.2.4 shows **one read instruction** of the warp: "all threads, `k_inner = 5`, `rm = 0`". That
instruction touches only 4 different addresses. But each thread runs this loop **512 times** (64 values of
`k_inner` x 8 values of `rm`), and every iteration reads a different byte:

```cpp
for (int k_inner = 0; k_inner < 64; ++k_inner)        // outer
    for (int rm = 0; rm < 8; ++rm)                    // inner
        reg_a[rm] = SM_A(k_inner, ty*8 + rm);         // <- one read, at "time step" t = k_inner*8 + rm
```

```
   time step t :   0    1    2   ...   7  |  8    9   ...   40    41  ...  467  ...  511
   (k_inner,rm):  (0,0)(0,1)(0,2)    (0,7)|(1,0)(1,1)     (5,0) (5,1)     (58,3)    (63,7)
                                                            ^                ^
                                                    the table's row     byte 500
```

Bytes 10 and 1034 are two of the four accesses at **t = 40**. Everything between them is read at **other**
values of t.

#### 24.3.2 Why the gap is 1024 bytes

In layout `[m][k]` each row `m` is 64 halves = **128 bytes** long, and the byte address is:

```
   byte = m * 128 + k * 2
```

| What | m | k | byte |
|---|---|---|---|
| table row ty=0 | 0 | 5 | 0*128 + 10 = **10** |
| table row ty=1 | 8 | 5 | 8*128 + 10 = **1034** |

`ty` moves `m` by **8 rows**, and 8 rows x 128 bytes = **1024 bytes**. That is all the gap is: eight whole rows of
the tile.

#### 24.3.3 Each ty owns a 1024-byte territory

`ty` owns the rows `m = ty*8 .. ty*8+7`, which in `[m][k]` is **one contiguous 1024-byte block**:

```
 sm_A in layout [m][k]  = 64 rows x 128 bytes = 8192 bytes

 byte:  0                1024              2048              3072              4096   ...  8191
        +-----------------+-----------------+-----------------+-----------------+-----+
        | ty=0            | ty=1            | ty=2            | ty=3            | ty=4..7 ...
        | rows m=0..7     | rows m=8..15    | rows m=16..23   | rows m=24..31   |
        +-----------------+-----------------+-----------------+-----------------+-----+
        |<------------------------ warp 0 (tid 0..31) -------------------------->|<-- warp 1 -->|
```

Verified by brute force: every one of the 4096 halves is read by exactly the 8 threads of one `ty` (the 8 `tx`
values share the address, so they get a broadcast).

An instruction is a snapshot taken at the **same relative position inside each territory**:

```
   ty=0 territory (bytes 0..1023)          ty=1 territory (bytes 1024..2047)
   +------------------------------+        +------------------------------+
   | row m=0   [ . . . . X . . .] |        | row m=8   [ . . . . X . . .] |   <- t=40: k_inner=5, rm=0
   | row m=1   [ . . . . . . . .] |        | row m=9   [ . . . . . . . .] |
   | row m=2   [ . . . . . . . .] |        | row m=10  [ . . . . . . . .] |
   |   ...                        |        |   ...                        |
   | row m=7   [ . . . . . . . .] |        | row m=15  [ . . . . . . . .] |
   +------------------------------+        +------------------------------+
        byte 10  (offset 10 in territory)       byte 1034 (offset 10 in territory)
```

The 4 reads sit at the same offset in 4 different territories, so they are 1024 bytes apart.

#### 24.3.4 Who reads the bytes between 10 and 1034?

First, the bytes read at the **same `k_inner = 5`** in that stretch:

```
   bytes at k_inner = 5, m = 0..8:     10   138   266   394   522   650   778   906   1034
                                       |                                               |
   which thread?                       ty=0 (tid 0..7), rm = 0..7, at t = 40..47     ty=1, rm=0, t=40
```

| byte | m | who reads it | when |
|---|---|---|---|
| 10 | 0 | tids 0..7 (ty=0) | k_inner=5, rm=0 (t=40) |
| 138 | 1 | tids 0..7 | k_inner=5, rm=1 (t=41) |
| 266 | 2 | tids 0..7 | k_inner=5, rm=2 (t=42) |
| ... | ... | tids 0..7 | ... |
| 906 | 7 | tids 0..7 | k_inner=5, rm=7 (t=47) |
| 1034 | 8 | tids 8..15 (ty=1) | k_inner=5, rm=0 (t=40) |

So the "missing" bytes 138 to 906 are **the same threads as byte 10**, just on their next 7 reads (`rm = 1..7`).
The next byte after `ty=0`'s territory is `ty=1`'s, and that is byte 1034.

The remaining bytes (those not of the form `10 + 128*j`) are other `k` values. For example byte 12 is `m=0, k=6`,
read by tids 0..7 at `k_inner = 6`. Bytes 0 to 127 are the whole row `m = 0`, read one half per `k_inner` step.

#### 24.3.5 Worked example: byte 500

Work backwards from the address:

```
   m = 500 / 128           = 3      (3*128 = 384 is where row 3 starts)
   offset in row = 500-384 = 116 bytes
   k = 116 / 2             = 58     (2 bytes per half)

   ty = m / 8 = 3 / 8      = 0      (rows 0..7 belong to ty=0)
   rm = m % 8 = 3 % 8      = 3
```

```
   byte 500  =  A_tile[m=3][k=58]
             =  read by ty = 0, i.e. tid 0..7 (all 8 tx, as a broadcast)
             =  at k_inner = 58, rm = 3, which is time step t = 58*8 + 3 = 467
```

The brute-force search confirmed it: `byte 500: tids [0..7] (ty=0), k_inner=58, rm=3, t=467`.

Same step, other threads of the warp: at t = 467, the other three `ty` read `m = 11, 19, 27` at `k = 58`: bytes
1524, 2548, 3572. Their words are 381, 637, 893 (and byte 500's word is 125). Every one of these is
**word mod 32 = 29**, which is **bank 29**. That is the same 4-way conflict as in 24.2.4, just at a different
time step. It does not depend on which `k_inner` or `rm` you pick.

#### 24.3.6 The same picture for layout `[k][m]` (the kernel's layout)

Now the byte address is `byte = k*128 + m*2`. Rows are indexed by **k**, so fixing `k_inner` fixes the row, and a
`ty` owns a **slice** inside it:

```
 sm_A in layout [k][m]:  row k=5 is bytes 640..767  (128 bytes = 32 words = 32 banks)

   offset in row:  0       16      32      48      64      80      96      112    127
                   +-------+-------+-------+-------+-------+-------+-------+-------+
                   | ty=0  | ty=1  | ty=2  | ty=3  | ty=4  | ty=5  | ty=6  | ty=7  |
                   | m 0-7 | m 8-15|m 16-23|m 24-31|m 32-39|m 40-47|m 48-55|m 56-63|
                   +-------+-------+-------+-------+-------+-------+-------+-------+
   banks:          0..3     4..7    8..11   12..15  16..19  20..23  24..27  28..31
```

At `k_inner = 5`, `rm = 0`, the four reads of warp 0 are at offsets 0, 16, 32, 48 of row 5: bytes
**640, 656, 672, 688**, matching the table in 24.2.5. They are only 16 bytes apart and in banks 0, 4, 8, 12.

How a territory is shaped in the two layouts:

| Layout | One ty's territory | What the 4 reads of an instruction look like |
|---|---|---|
| `[m][k]` | **one contiguous 1024-byte block** | same offset in 4 stacked blocks, so same bank |
| `[k][m]` | **a 16-byte slice of every row** | 4 slices side by side in one row, so different banks |

#### 24.3.7 Why that decides the banks

The bank is determined by the **offset inside a 128-byte row**: `bank = (byte mod 128) / 4`.

```
   [m][k]:  territories start at multiples of 1024 = 8 * 128.
            Same offset in every territory  ->  same (byte mod 128)  ->  same bank.      CONFLICT

   [k][m]:  territories are slices at offsets 0, 16, 32, 48, ...
            Different (byte mod 128)  ->  different banks.                               NO CONFLICT
```

#### 24.3.8 Flow chart: given a byte, who reads it?

```
                    byte address X in sm_A, layout [m][k]
                                   |
                     m = X / 128          (which row)
                     k = (X % 128) / 2    (which column, 2 bytes per half)
                                   |
              +--------------------+---------------------+
              |                                          |
     ty = m / 8                                 k_inner = k
     rm = m % 8                                 (the loop that reads it)
              |                                          |
              +--------------------+---------------------+
                                   |
        read by the 8 threads  tid = ty*8 + tx,  tx = 0..7   (same address, so broadcast)
        at time step  t = k_inner * 8 + rm

   Example:  X = 500 -> m=3, k=58 -> ty=0, rm=3, k_inner=58 -> tids 0..7, t=467
```

#### 24.3.9 Summary

> The 10 to 1034 gap is 8 rows x 128 bytes = 1024 bytes, which is exactly the size of one `ty`'s territory (8
> rows of A). The warp reads the **same spot in four different territories** in one instruction. The bytes in
> between are read **later** by the same threads (`rm = 1..7` for the next rows, other `k_inner` for the other
> columns). Byte 500 is `A[m=3][k=58]`, read by tids 0 to 7 at `k_inner = 58`, `rm = 3`.

One caveat: "time step" here is the order in the source code. The compiler unrolls those loops
(`#pragma unroll`) and can reorder the reads. That does not change the conflict analysis, which only depends on
which threads read what *in the same warp instruction*.

### 24.4 New terms from section 24

| Term | Meaning |
|---|---|
| bank | one of the 32 parallel lanes of shared memory; each serves one 4-byte word per cycle |
| word | 4 bytes; two halves share one word |
| `bank = (byte / 4) mod 32` | which lane an address uses |
| broadcast | several threads reading the same word: served by one read, no penalty |
| bank conflict | different words in the same bank in one warp access; served one after another |
| conflict degree | the largest number of different words in one bank; N-way costs N cycles instead of 1 |
| territory | the part of `sm_A` that one `ty` reads: 1024 contiguous bytes in `[m][k]`, a 16-byte slice of every row in `[k][m]` |
| time step `t` | `k_inner * 8 + rm`, the order of the compute loop's reads in the source code |
| padding | making a row longer than the tile width (65 halves instead of 64) to break an unlucky stride |

---

## 25. Same address across tx and what the compiler really emits

Two follow-up questions about the compute loop (`gemm_method_0_fixed.cu`, lines 165 to 182), plus a correction
to section 24 that came out of answering them:

- 25.1: In section 24.2.3 I said the threads `tx = 0..7` of one `ty` read the **same** address of A. Why not
  `tx=0` reads address `x`, `tx=1` reads `x+1`, `tx=2` reads `x+2`?
- 25.2: These are operations on registers, not on shared memory. Why do we need to care about bank conflicts?
- 25.3: A correction to section 24, found by reading the compiled code.

The numbers in 25.1 come from `smem_layout_check.py` (part 7). The compiler output in 25.2 and 25.3 comes from
`sass_check.sh` (both in this folder).

### 25.1 Why threads with the same ty read the same address of A

Short answer: **the address in the code has no `tx` in it for A**, so `tx` cannot change it. The "x, x+1, x+2"
pattern is real, but it is what **one thread** reads over time, not what **neighbouring threads** read at the same
moment.

#### 25.1.1 Read the code: where does tx appear?

```cpp
for (int rm = 0; rm < 8; ++rm) {
    int row_in_block = ty * THREAD_SIZE_M + rm;          // <- only ty and rm. No tx.
    reg_a[rm] = SM_A(k_inner, row_in_block);
}
for (int rn = 0; rn < 8; ++rn) {
    int col_in_block = tx * THREAD_SIZE_N + rn;          // <- only tx and rn. No ty.
    reg_b[rn] = SM_B(k_inner, col_in_block);
}
```

| Data | Address depends on | Does NOT depend on |
|---|---|---|
| A: `SM_A(k_inner, ty*8 + rm)` | `ty`, `rm`, `k_inner` | **`tx`** |
| B: `SM_B(k_inner, tx*8 + rn)` | `tx`, `rn`, `k_inner` | **`ty`** |

If `tx` is not a term in A's address, then two threads that differ only in `tx` compute the same address. That is
all "same address" means.

#### 25.1.2 The numbers (one instruction, warp 0, k_inner = 5, rm = 0, rn = 0)

Half indices into shared memory (`sm_A` and `sm_B` are both `[k][...]`, so the index is `k_inner*64 + m or n`):

```
 tid  ty tx | A address (half idx) | B address (half idx)
   0   0  0 |        320           |        320
   1   0  1 |        320           |        328
   2   0  2 |        320           |        336
   3   0  3 |        320           |        344
   4   0  4 |        320           |        352
   5   0  5 |        320           |        360
   6   0  6 |        320           |        368
   7   0  7 |        320           |        376
   8   1  0 |        328           |        320
   9   1  1 |        328           |        328
  ...
  15   1  7 |        328           |        376
  16   2  0 |        336           |        320
  ...
  24   3  0 |        344           |        320
  ...
  31   3  7 |        344           |        376
```

Read down the A column: tids 0 to 7 all read **320**, tids 8 to 15 all read **328**, and so on. Only 4 different A
addresses for the whole warp (320, 328, 336, 344).

Read down the B column: the 8 threads of a row read 320, 328, ..., 376 (8 different addresses), and the pattern
repeats for every `ty`.

#### 25.1.3 Where is "x, x+1, x+2"? Inside one thread

The `+1` steps come from the `rm` loop, which runs **inside each thread, one iteration after another**:

```
 thread (ty=0, tx=3), k_inner = 5:

   A reads over the rm loop:   rm=0 -> 320
                               rm=1 -> 321
                               rm=2 -> 322         <- x, x+1, x+2 ...
                               ...
                               rm=7 -> 327

   B reads over the rn loop:   rn=0 -> 344   (= 5*64 + 3*8)
                               rn=1 -> 345
                               ...
                               rn=7 -> 351
```

```
 same instruction, different threads                one thread, different instructions
 (the SPACE direction: tx = 0..7)                    (the TIME direction: rm = 0..7)

   tx=0 -> 320                                        rm=0 -> 320
   tx=1 -> 320     all the same for A                 rm=1 -> 321
   tx=2 -> 320                                        rm=2 -> 322     <- the x, x+1, x+2
   ...                                                ...
```

So the +1 spacing exists, but it runs along **time** (`rm`), not across **threads** (`tx`).

#### 25.1.4 Why it is designed this way: who computes which part of C

Each thread computes an **8 x 8 patch of C** (section 21). `ty` picks the 8 **rows** of the patch and `tx` picks
the 8 **columns**:

```
                         tx = 0       tx = 1       tx = 2     ...   tx = 7
                       C cols 0-7   C cols 8-15  C cols 16-23     C cols 56-63
                     +------------+------------+------------+--- ---+------------+
  ty = 0  C rows 0-7 | thread 0   | thread 1   | thread 2   |       | thread 7   |
                     +------------+------------+------------+--- ---+------------+
  ty = 1  C rows 8-15| thread 8   | thread 9   | thread 10  |       | thread 15  |
                     +------------+------------+------------+--- ---+------------+
  ty = 2  rows 16-23 | thread 16  | ...        |            |       |            |
                     +------------+------------+------------+--- ---+------------+
```

A matrix product says `C[m][n] = sum over k of A[m][k] * B[k][n]`. So:

- An A value depends on the **row** `m` (and k). It does not care about the column n.
- A B value depends on the **column** `n` (and k). It does not care about the row m.

For the first threads of the grid:

```
 (ty=0,tx=0): C rows 0..7,  cols 0..7     needs A rows 0..7   and  B cols 0..7
 (ty=0,tx=1): C rows 0..7,  cols 8..15    needs A rows 0..7   and  B cols 8..15
 (ty=0,tx=2): C rows 0..7,  cols 16..23   needs A rows 0..7   and  B cols 16..23
 (ty=1,tx=0): C rows 8..15, cols 0..7     needs A rows 8..15  and  B cols 0..7
```

Threads in the same `ty` row (different `tx`) compute the **same rows** of C. Their patches are side by side, so
they need **exactly the same 8 values of A** and different B values. Threads in the same `tx` column are the
mirror image.

```
        what a thread needs                  decided by
        -------------------                  ----------
        A values (8 rows, at this k)   --->  ty only    (same for all tx in the row)
        B values (8 cols, at this k)   --->  tx only    (same for all ty in the column)

   thread (ty, tx) = the intersection of "A rows of ty" and "B columns of tx":

                  B columns of tx=0   tx=1    tx=2  ...
   A rows of ty=0       X             X       X          <- all three need the same A rows 0..7
   A rows of ty=1       X             X       X          <- all three need the same A rows 8..15
                        ^             ^       ^
              different B columns for each of these
```

#### 25.1.5 What would break with "tx=0 reads x, tx=1 reads x+1, tx=2 reads x+2"?

That would mean thread tx=1 gets A **row 1** and thread tx=2 gets A **row 2**. But each thread's inner loop needs
**all 8 A rows** of its patch:

```cpp
sum[rm][rn] += reg_a[rm] * reg_b[rn];     // every rm = 0..7 needs its own reg_a[rm]
```

A tiny version (2 x 2 patch, one k step) shows the problem. Thread (ty=0, tx=1) owns C rows 0 and 1, columns 2
and 3:

```
   C[0][2] = A[0][k] * B[k][2]       C[0][3] = A[0][k] * B[k][3]
   C[1][2] = A[1][k] * B[k][2]       C[1][3] = A[1][k] * B[k][3]

   needs A[0][k] AND A[1][k]  (both rows), plus B[k][2] and B[k][3]
```

If tx=1 only had `A[1][k]`, it could not compute row 0 of its patch. Giving each thread a different row would also
mean no thread holds a whole patch's worth of A, so the 8 x 8 design would not work.

So every thread in a `ty` row loads the same 8 A values into its **own** registers (`reg_a[0..7]`). Registers are
private, so the data has to be delivered to each thread. The shared-memory hardware makes that cheap, because
identical word requests are **one read, broadcast to all**: 8 threads asking for the same word cost one lane for
one cycle.

#### 25.1.6 The same picture for B: it is not x, x+1, x+2 across threads either

Across `tx` for B, the stride is **8 halves**, not 1:

```
   tx=0 -> 320    tx=1 -> 328    tx=2 -> 336   ...   tx=7 -> 376        (8 apart = 16 bytes = 4 words)
```

Each `tx` is responsible for its own 8 columns, so the address jumps by 8 (`THREAD_SIZE_N`). The "+1" steps are,
as for A, inside one thread (`rn = 0..7`). Bank check from the script: B's 8 addresses are in banks
0, 4, 8, 12, 16, 20, 24, 28, which are all different, so there is no conflict (4 threads of different `ty` share
each word, and that is a free broadcast).

#### 25.1.7 Flow chart

```
                 warp 0, one read instruction (fixed k_inner, rm, rn)
                                       |
                 each thread has  tid = ty*8 + tx
                                       |
          +----------------------------+----------------------------+
          |                                                         |
   A read:  m = ty*8 + rm                                    B read:  n = tx*8 + rn
   address = k_inner*64 + m                                  address = k_inner*64 + n
   (no tx)                                                   (no ty)
          |                                                         |
   same ty  -> same address -> BROADCAST                     same tx -> same address -> BROADCAST
   4 different ty -> 4 words                                 8 different tx -> 8 words
   (banks 0,4,8,12)                                          (banks 0,4,...,28)
          |                                                         |
          +----------------------------+----------------------------+
                                       |
          each thread keeps the values in its OWN registers reg_a[rm], reg_b[rn]
                                       |
          over the next rm / rn iterations it walks x, x+1, x+2, ... (the "+1" pattern)
```

#### 25.1.8 Summary

> The A address is `k_inner*64 + ty*8 + rm`. It has no `tx`, so all 8 threads with the same `ty` read the same
> word. That is by design: they compute the same 8 rows of C (side by side, different columns), so they need the
> same 8 A values. The "x, x+1, x+2" pattern is one thread's `rm` loop, which runs over time, not across `tx`.
> Across `tx`, the B address jumps by 8 halves, because each `tx` owns 8 different columns.

One caveat: this "everyone loads the same values" design is why shared memory needs the broadcast rule to be
cheap. It is a design property of this kernel, and I did not measure how much the redundancy costs. Libraries that
care about it often share the values between threads with warp shuffles instead; that was not tried here.

### 25.2 Registers versus shared memory: which operations can have bank conflicts

Question: "These are operations in registers, not in shared memory. Why do we need to take care of bank
conflicts?" (the three loops of the compute loop: `reg_a` loop, `reg_b` loop, and the `sum += reg_a * reg_b`
loop).

Short answer: **the question is half right.** The third loop (the 64 `sum += reg_a * reg_b` lines) is
register-only and has no bank conflicts. But loops 1 and 2 are **reads from shared memory**, and that is where
banks matter. Registers are only the *destination* there.

#### 25.2.1 Line by line: where does the data come from, and where does it go?

```cpp
half aval = SM_A(k_inner, row_in_block);   // READ from shared memory   (SM_A = sm_A_matrix[...])
reg_a[rm] = __half2float(aval);            // register -> register (convert half to float)
```

| Statement | Reads from | Writes to | Memory banks involved? |
|---|---|---|---|
| `SM_A(k_inner, row_in_block)` | **shared memory** | register | **yes** |
| `__half2float(aval)` | register | register | no |
| `SM_B(k_inner, col_in_block)` | **shared memory** | register | **yes** |
| `sum[rm][rn] += reg_a[rm] * reg_b[rn]` | registers | registers | no |

`SM_A` is a lambda that returns `sm_A_matrix[row_k * 64 + col_m]`, and `sm_A_matrix` points into
`extern __shared__ half sm_mem[]`. So the right-hand side of the first line is a shared-memory load. The name
`reg_a` only tells you where the result ends up.

Registers have no banks. They are private to each thread, so thread 0's `reg_a[0]` and thread 1's `reg_a[0]` never
compete. Only the load from `sm_A_matrix` goes through the 32 banks.

#### 25.2.2 The real compiler output

`gemm_method_0_fixed.cu` was compiled for `sm_100` and the machine code (SASS) dumped with `cuobjdump -sass`
(script: `sass_check.sh`). The first `k_inner` iteration looks like this (trimmed):

```
LDS.128   R56, [R4+0x2000]      <- shared memory load, 16 bytes = 8 halves -> R56..R59   (this is sm_B)
LDS.128   R60, [R5]             <- shared memory load, 16 bytes = 8 halves -> R60..R63   (this is sm_A)
HADD2.F32 R160, -RZ, R56.H0_H0  <- half -> float, register to register   (the __half2float calls)
HADD2.F32 R161, -RZ, R56.H1_H1
 ... 16 conversions in total ...
FFMA ... x 64                   <- sum[rm][rn] += reg_a[rm] * reg_b[rn]   (registers only)
```

And the next `k_inner`:

```
LDS.128   R56, [R4+0x2080]      <- +0x80 = 128 bytes = one row of 64 halves
LDS.128   R60, [R5+0x80]
```

What the numbers confirm:

| Fact | Evidence |
|---|---|
| `reg_a`, `reg_b` and `sum` are really in registers | `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`, 172 registers, and no `LDL`/`STL` (local memory) instructions |
| The shared loads are 16-byte vector loads | 128 `LDS.128` per K tile and **zero** `LDS.U16` (2-byte loads) |
| That is 2 per `k_inner` (one for A, one for B) | 64 `k_inner` x 2 = 128 |
| `sm_B` starts at `+0x2000` | 0x2000 = 8192 bytes = 64 x 64 halves x 2 bytes, which is where `sm_B_matrix = sm_mem + 64*64` points |
| The register-only math | 4160 `FFMA` = 64 x 64 = 4096 in the loop (64 FMAs per `k_inner`, 64 `k_inner`) + 64 in the epilogue |

So `#pragma unroll` let the compiler keep `reg_a[rm]` and `reg_b[rn]` as fixed registers. Without unrolling,
indexing an array with a loop variable could push it to slow local memory. Here the compiler reports no spills.

Every shared-memory, global-memory and FMA instruction mapped back to the source line that produced it
(`nvdisasm -g -c` on the cubin, which carries line info because of `-lineinfo`; the per-line mapping is part of
`sass_check.sh`). These are **static** instruction counts in the compiled kernel, with the 16-iteration load loops
unrolled; the slow-path and zero-fill rows only execute at the edges of the matrix, so they are not executed counts:

| Source line | What it is | Instruction | Count |
|---|---|---|---|
| 108, 109, 110, 111 | A fast path: `SM_A(a_col+j, a_row) = v.x/y/z/w` | `STS.U16` (2 bytes) | 16 each = 64 |
| 117 | A slow path: scalar global load | `LDG.E.U16` | 48 |
| 119 | A slow path: store into `sm_A` | `STS.U16` | 64 |
| 124 | A zero fill (row past M) | `STS.U16` | 64 |
| 145 | B fast path: the four `SM_B(b_row, b_col+j)` stores | **one** `STS.64` (8 bytes) | 16 |
| 151, 153 | B slow path: scalar global load / store | `LDG.E.U16`, `STS.U16`, `STS` | 48, 32, 16 |
| 157 | B zero fill (row past K) | `STS.64` | 16 |
| 19 (inside `load_half4`) | the `half4` fast-path loads of A and B | `LDG.E.64` (8 bytes) | 32 = 16 + 16 |
| 169 | `SM_A(k_inner, row_in_block)` in the compute loop | `LDS.128` (16 bytes) | 64 |
| 175 | `SM_B(k_inner, col_in_block)` in the compute loop | `LDS.128` | 64 |
| 203 | epilogue: read of old C | `LDG.E.U16` | 64 |
| (compute loop and epilogue) | `sum += reg_a * reg_b`, and `alpha * sum` | `FFMA` | 4160 = 4096 + 64 |
| (two barriers) | the two `__syncthreads()` | `BAR.SYNC` | 2 |

Two things stand out. First, **A's fast-path stores really are four separate 2-byte stores** (lines 108 to 111,
`STS.U16`), while **B's four stores are merged into one 8-byte `STS.64`** (line 145): this is the cost of the
transpose from section 24.1.5, visible in the machine code. Second, the compute loop's reads (lines 169 and 175)
are 64 `LDS.128` each, and there is no scalar shared load anywhere.

#### 25.2.3 Why bank conflicts still matter: the pipeline

The `FFMA`s can only start once the `LDS` data has arrived:

```
 per k_inner, one warp:

   LDS.128 (B) ----+                                        shared memory: goes through the 32 banks
   LDS.128 (A) ----+--> wait for the data --> HADD2.F32 x16 --> FFMA x64      registers only
        ^                       ^                                  ^
   bank conflicts here     latency here                    no banks, no conflicts
   make this slower
```

```
  no conflict:   |LDS|----data----|convert|FFMA FFMA FFMA ...|LDS|----data----|...
  with conflict: |LDS|LDS|LDS|LDS|----data----|convert|FFMA ...        <- the same math starts later
                  \_____/
                  extra passes through the banks
```

Each `k_inner` does 64 FFMAs on only 2 loaded vectors. That is a good ratio, but a slow `LDS` still delays the
FFMAs that depend on it. The GPU hides that delay by running other warps meanwhile, so conflicts cost speed only
when there is not enough other work to hide them. How much of that applies to this kernel was not measured.

#### 25.2.4 Why A is stored transposed: it makes the LDS.128 possible

Look at what the first loop wants for A: for a fixed `k_inner`, the 8 values `m = ty*8 .. ty*8+7`.

```
 layout [k][m] (the kernel):  those 8 halves are CONTIGUOUS, 16 bytes
                              -> the compiler merges them into ONE  LDS.128

 layout [m][k] (not used):    those 8 halves are 128 bytes apart
                              -> could not be one vector load; it would be 8 separate 2-byte loads
```

That is the real payoff of the transpose: **8 shared-memory loads become 1**. The same applies to B
(`SM_B(k_inner, tx*8 + rn)`, 8 contiguous halves). It also explains why the offsets in the SASS step by exactly
128 bytes per `k_inner`: the kernel is moving down one row of the `[k][...]` layout.

#### 25.2.5 Flow chart

```
   one k_inner iteration, one thread
        |
        v
   SM_A(k_inner, ty*8+rm)  x8 ---> merged by the compiler ---> LDS.128   [SHARED MEMORY, banks matter]
   SM_B(k_inner, tx*8+rn)  x8 ---> merged by the compiler ---> LDS.128   [SHARED MEMORY, banks matter]
        |
        v   data arrives in registers R56..R63
   __half2float x16 ---------------------------------------> HADD2.F32  [registers only]
        |
        v
   sum[rm][rn] += reg_a[rm]*reg_b[rn]  x64 ---------------> FFMA        [registers only]
        |
        v
   next k_inner  (address +128 bytes)
```

#### 25.2.6 Summary

> The multiply-add loop and the half-to-float conversions are register-only, so there are no bank conflicts
> there. The two lines `SM_A(...)` and `SM_B(...)` are **shared-memory loads** (`LDS.128` in the machine code),
> and only those go through the banks. Registers are just where the loaded values land. The transposed `[k][m]`
> layout matters because it turns 8 strided reads into one contiguous 16-byte load.

### 25.3 Correction to section 24: the compiler emits LDS.128

In section 24 the bank-conflict model treats the compute-loop reads as **scalar 2-byte loads** (that is what the
C++ source says: 512 reads of A per thread per K step). The compiler does something different:

| | What section 24 modelled | What the compiler emitted |
|---|---|---|
| A reads per thread per K step | 512 scalar 2-byte reads | **64 `LDS.128`** (and 64 for B) |
| Conflict analysis | one word per thread, whole warp together | 16-byte loads are processed in groups of threads, so the rules differ |

What still stands:

- The `[k][m]` layout is what allows the 16-byte load at all.
- In `[m][k]` the reads would be strided 128 bytes apart. The scalar model gives a 4-way conflict for that
  hypothetical layout.
- The **stores** into `sm_A` are still scattered: the binary has four separate `STS.U16` (2-byte) stores per
  vector for A (source lines 108 to 111), while B's fast path is a single `STS.64` (8 bytes, source line 145).

What is **not** known: the exact conflict count for the real `LDS.128`. Its behaviour differs from the 2-byte
model, and the profiler did not help. `ncu` was run on the harness (`cuda_check_harness.cu`, shape 256 x 256 x
256, metrics `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` and friends) and printed
`No kernels were profiled` after waiting out a 90 to 150 second timeout. The cause was not investigated (it may
be a permissions or environment issue). So the honest status is: layout benefit confirmed from the machine code,
exact conflict degrees **unmeasured**. A next step would be to get `ncu` working and read the shared-memory load
and store wavefront and bank-conflict counters for both the current layout and the padded 65-halves variant
(section 24.1.7).

### 25.4 New terms from section 25

| Term | Meaning |
|---|---|
| SASS | the real GPU machine code, dumped with `cuobjdump -sass` (PTX is the portable intermediate form) |
| `LDS.128` | load 16 bytes from shared memory in one instruction (a "vector" load) |
| `LDS` / `STS` | load from / store to shared memory (the instructions that go through the banks) |
| `LDG` | load from global memory |
| `LDL` / `STL` | load from / store to local memory (a register spill goes here) |
| `FFMA` | float fused multiply-add, register-only |
| `HADD2.F32` | the instruction used here to convert a half to a float, register-only |
| `-Xptxas -v` | nvcc option that prints registers per thread, stack frame and spill counts |
| register spill | the compiler runs out of registers and parks values in slow local memory |
| broadcast | several threads reading the same word: one read, no penalty |
| warp shuffle | an instruction that lets threads of a warp exchange register values directly (not used in this kernel) |

---

## 26. Block and thread constants: what is 64x64 and what is 8x8

Sections 26 to 29 were added after section 25. They quote line numbers from `gemm_method_0_fixed.cu` and use
two helper files in this folder:

| File | What it does |
|---|---|
| `reader_counts_check.py` | CPU only. Brute-force counts behind sections 26 to 29 (per-thread counts, readers per element, the mini and tiny examples). Run `python reader_counts_check.py`. |
| `tiny_a_read_trace.sh` | Runs the REAL kernel on the GPU with a 4x4 tile and prints which `sm_A` box every thread reads (section 29.3). Copies the `.cu` to a scratch folder and adds one `printf` there. Your `.cu` is not touched. |

The first question in this group: "Are the A, B and C blocks each 64x64, and does each thread process 8x8
elements?" I checked the numbers by simulating the kernel's loops on a 256 x 256 x 256 example.

Short answer: **90% right, with two catches.**

| Statement | Verdict |
|---|---|
| 1. A, B and C "blocks" are each 64x64 | **C is exactly 64x64.** A and B are 64x64 only **per K-step** (catch 1). |
| 2. Each thread processes 8x8 elements | **Yes for C: each thread owns an 8x8 patch of outputs.** It does not read only 64 inputs (catch 2). |

### 26.1 What each constant means

```cpp
const int BLOCK_SIZE_M = 64;   // a thread BLOCK computes 64 rows of C
const int BLOCK_SIZE_N = 64;   // ... and 64 columns of C
const int BLOCK_SIZE_K = 64;   // it walks along K in chunks of 64 (the "tile depth")
const int THREAD_SIZE_M = 8;   // one THREAD computes 8 rows of C
const int THREAD_SIZE_N = 8;   // ... and 8 columns of C
```

The first three tell one **block** what to do, and the last two tell one **thread** what to do. The arithmetic
that follows from them (taken from the `solve()` launch code):

```
threads per block = (BLOCK_SIZE_N / THREAD_SIZE_N) x (BLOCK_SIZE_M / THREAD_SIZE_M)
                  = (64 / 8) x (64 / 8) = 8 x 8 = 64 threads  (2 warps)

C per block  = 64 x 64 = 4096 outputs
C per thread = 8 x 8   =   64 outputs        64 threads x 64 = 4096  (ok)
```

### 26.2 Catch 1: "an A block is 64x64" is not the whole A

For C[M x N] = A[M x K] x B[K x N], one block needs **all K columns** of its 64 rows of A, not only 64 of them.
It cannot hold all of that in shared memory, so it works in **K-steps** of 64:

```
 M = N = K = 256 example

   A (256x256)                     B (256x256)                C (256x256)
   k ->                            n ->                       n ->
 m +--+--+--+--+                 k +--+--+--+--+            m +--+--+--+--+
 | |A0|A1|A2|A3|  <- block row 0 | |B0|  |  |  |            | |C |  |  |  |
 v +--+--+--+--+                 v +--+--+--+--+            v +--+--+--+--+
   |  |  |  |  |                   |B1|  |  |  |              |  |  |  |  |
   +--+--+--+--+                   +--+--+--+--+              +--+--+--+--+
   ...                              |B2|  |  |  |
                                    +--+--+--+--+
                                    |B3|  |  |  |
                                    +--+--+--+--+
```

To compute the block `C` at the top-left, the block does 4 K-steps (`K / BLOCK_SIZE_K = 4`):

```
 C(64x64) = A0 x B0  +  A1 x B1  +  A2 x B2  +  A3 x B3
            \_____/     \_____/     \_____/     \_____/
            K-step 0    K-step 1    K-step 2    K-step 3
            each A_i is 64x64, each B_i is 64x64
```

That is the `for (int bk = 0; bk < K; bk += BLOCK_SIZE_K)` loop in the kernel. So:

- **The 64x64 A and B pieces** are the tiles in **shared memory** at one moment. They are reloaded each K-step.
  This is why the kernel allocates `64*(64+64)*2 = 16384` bytes (A 8192 + B 8192).
- **The C block** is 64x64 for the **entire** run. It is held in registers across all K-steps.

### 26.3 Catch 2: each thread owns 8x8 outputs, but reads more than 64 inputs

```cpp
float sum[THREAD_SIZE_M][THREAD_SIZE_N];     // 8x8 = 64 accumulators in registers
```

That is the 8x8 you are thinking of: **64 accumulators, i.e. 64 elements of C.** To produce them the thread
reads this from shared memory per `k_inner` step:

```cpp
reg_a[rm] = SM_A(k_inner, ty*8 + rm);   // 8 values of A
reg_b[rn] = SM_B(k_inner, tx*8 + rn);   // 8 values of B
sum[rm][rn] += reg_a[rm] * reg_b[rn];   // 8 x 8 = 64 multiply-adds
```

```
   reg_b[0..7]  (8 values of B, a column strip)
                n0  n1  n2  n3  n4  n5  n6  n7
              +---+---+---+---+---+---+---+---+
   reg_a  m0  | * | * | * | * | * | * | * | * |
   [0..7] m1  | * | * | * | * | * | * | * | * |        each * is one FMA:
   (A     m2  | * | * | * | * | * | * | * | * |        sum[rm][rn] += reg_a[rm] * reg_b[rn]
   col    ...                                           (outer product)
   strip) m7  | * | * | * | * | * | * | * | * |
              +---+---+---+---+---+---+---+---+
              = the thread's 8x8 patch of C
```

**8 + 8 = 16 loaded values give 64 multiply-adds.** Each loaded value is used 8 times, which is 4 FMAs per
loaded value. A 1x1 patch would do 1 FMA for 2 loads. This is the reason for the 8x8 patch.

For the whole job in the 256-size example, one thread does:

| | Count |
|---|---|
| Outputs (C elements) | 64 |
| A values read (8 rows x K=256) | 2048 |
| B values read (K=256 x 8 columns) | 2048 |
| Multiply-adds (64 x 256) | 16384 |

(Where these four numbers come from is section 27.)

### 26.4 Which part of C does each thread own?

`ty` picks the 8 rows and `tx` picks the 8 columns inside the block. Take block `(by=1, bx=2)`, thread
`(ty=2, tx=3)`:

```
 global row start = by*64 + ty*8 = 64 + 16 = 80     -> rows 80..87
 global col start = bx*64 + tx*8 = 128 + 24 = 152   -> cols 152..159
```

Inside one 64x64 C block, the 64 threads tile it like this:

```
                   tx=0      tx=1      tx=2   ...   tx=7
                 cols 0-7  cols 8-15 cols 16-23    cols 56-63
              +---------+---------+---------+---+---------+
 ty=0 rows 0-7 | tid 0   | tid 1   | tid 2   |   | tid 7   |
              +---------+---------+---------+---+---------+
 ty=1 rows 8-15| tid 8   | tid 9   | tid 10  |   | tid 15  |
              +---------+---------+---------+---+---------+
 ...          |   ...                                     |
 ty=7 rows 56-63| tid 56 | ...                    | tid 63 |
              +---------+---------+---------+---+---------+
        8 x 8 grid of threads, each owning an 8 x 8 patch  ->  64 x 64 total
```

Across the whole 256x256 C, the grid has `DIV_UP(256,64) x DIV_UP(256,64) = 4 x 4 = 16` blocks, each covering
one 64x64 piece.

### 26.5 How the 4096 elements of a tile get into shared memory

The tile has 64 x 64 = 4096 halves and the block has 64 threads, so each thread loads 4096 / 64 = 64 halves. The
kernel loads in `half4` (4 halves at a time):

```
 ldg_a_num = BLOCK_SIZE_M * BLOCK_SIZE_K / thread_nums / 4 = 64*64/64/4 = 16 loads per thread
 A_TILE_ROW_STRIDE = 64 / 16 = 4        (each load pass moves 4 rows down)
 16 loads x 4 halves = 64 halves per thread; 64 threads x 64 = 4096 = the tile
```

The same applies to B. This is why the load index lines look odd: they divide a 64x64 tile among 64 threads
(section 22 has the details).

### 26.6 Flow chart of the whole kernel

```
   launch: grid = (N/64, M/64) blocks, each block = 8x8 = 64 threads
                              |
        each block: "I own C[by*64 .. +63][bx*64 .. +63]"
                              |
        each thread: zero 8x8 accumulators  sum[8][8]  (registers)
                              |
        +--------------> for bk = 0, 64, 128, ... K-1      (K/64 steps)
        |                     |
        |    all 64 threads cooperatively load
        |      A tile 64x64 -> shared  (stored transposed [k][m])
        |      B tile 64x64 -> shared  (stored as is  [k][n])
        |                     |
        |                __syncthreads()
        |                     |
        |    for k_inner = 0..63:
        |        load 8 A values + 8 B values into registers
        |        64 FMAs:  sum[rm][rn] += reg_a[rm] * reg_b[rn]
        |                     |
        |                __syncthreads()
        +---------------------+
                              |
        write the thread's 8x8 sum to C  (alpha*sum + beta*C_old)
```

### 26.7 Summary

> `BLOCK_SIZE_M/N = 64` means one thread block produces a **64x64 piece of C**. `BLOCK_SIZE_K = 64` means it
> works through K in chunks of 64, loading a **64x64 piece of A and a 64x64 piece of B into shared memory each
> chunk**. `THREAD_SIZE_M/N = 8` means each thread owns an **8x8 patch of C**, which gives 8x8 = 64 threads
> per block. Per chunk, each thread reads only 8 values of A and 8 values of B but does 64 multiply-adds with
> them.

Side note: the config requires `BLOCK_SIZE_K` to be a multiple of 4 because of the `half4` loads. Handling
`K % 4` is on the cleanup list (section 12.1) and is not applied in the `.cu` file.

---

## 27. The per-thread counts: 64, 2048, 2048 and 16384

The question: "Where do the four numbers of the per-thread table (outputs 64, A reads 2048, B reads 2048,
multiply-adds 16384) come from?" They all come from one idea: a single output element of C is a **dot product of
length K**. `reader_counts_check.py` (part 1) simulates the loops for thread `(ty=2, tx=3)` and gives exactly
64 / 2048 / 2048 / 16384.

### 27.1 One output element is 256 multiply-adds

```
C[m][n] = A[m][0]*B[0][n] + A[m][1]*B[1][n] + ... + A[m][K-1]*B[K-1][n]
          \________________________ K terms ________________________/
```

With K=256, **one C element costs 256 multiply-adds (FMAs)** and reads one row-strip of A and one column-strip
of B. A tiny version with K=4 shows the pattern:

```
C[2][5] = A[2][0]*B[0][5] + A[2][1]*B[1][5] + A[2][2]*B[2][5] + A[2][3]*B[3][5]
          \__ k=0 __/       \__ k=1 __/       \__ k=2 __/       \__ k=3 __/
          4 FMAs total
```

In the kernel this is the line:

```cpp
sum[rm][rn] += reg_a[rm] * reg_b[rn];     // one FMA, executed once per k
```

### 27.2 Row "outputs" = 64

```cpp
float sum[THREAD_SIZE_M][THREAD_SIZE_N];     // [8][8]
```

The thread has 8 x 8 = 64 accumulators, each one a finished C element at the end. In the simulation, thread
`(ty=2, tx=3)` produces 64 distinct elements: rows 16..23, columns 24..31.

### 27.3 Row "multiply-adds" = 64 x 256 = 16384

**64 outputs x 256 FMAs each = 16384.** The loop structure gives the same number:

```cpp
for (int bk = 0; bk < K; bk += 64)             // 4 K-steps    (256/64)
  for (int k_inner = 0; k_inner < 64; ++k_inner)   // 64 steps each
    for (int rm = 0; rm < 8; ++rm)
      for (int rn = 0; rn < 8; ++rn)
        sum[rm][rn] += reg_a[rm] * reg_b[rn];  // 1 FMA

4 * 64 * (8 * 8) = 256 * 64 = 16384
```

`4 * 64 = 256` is just K counted in two pieces: 4 K-steps of 64. Each (K-step, k_inner) pair is one `k` value
from 0 to 255.

### 27.4 Rows "A reads" = 2048 and "B reads" = 2048

The thread owns C rows 16..23, so it needs **A rows 16..23, over all 256 columns of k**: a strip of 8 x 256.

```
                      A  (256 x 256)
                  k = 0 ......................... 255
              m=0  +-------------------------------+
               ...  |                               |
              m=16 +===============================+  <- the thread's strip:
               ...  |   8 rows  x  256 columns      |     8 x 256 = 2048 values
              m=23 +===============================+
               ...  |                               |
              m=255+-------------------------------+
```

It owns C columns 24..31, so it needs **B columns 24..31, over all 256 rows of k**: a strip of 256 x 8.

```
                      B  (256 x 256)
                  n = 0 ...... 24..31 ...... 255
              k=0   +--------+=====+---------+
               ...   |        |     |         |
               ...   |        | 256 |         |    256 rows x 8 columns
               ...   |        |  x  |         |    = 2048 values
               ...   |        |  8  |         |
              k=255 +--------+=====+---------+
```

The code that reads them:

```cpp
for k_inner in 0..63:                         // 4 K-steps x 64 = 256 values of k
    for rm in 0..7:  reg_a[rm] = SM_A(...)    // 8 reads of A per k
    for rn in 0..7:  reg_b[rn] = SM_B(...)    // 8 reads of B per k

A reads = 256 k-values x 8 = 2048
B reads = 256 k-values x 8 = 2048
```

The simulation confirms these are 2048 reads and 2048 **different** elements, so nothing is read twice by this
thread.

### 27.5 Why not 64 x 256 reads of each? The reuse

You might expect 16384 FMAs to need 16384 values of A and 16384 values of B. It does not, because each loaded
value is used **8 times**. Look at one `k`:

```
   reg_b[0..7]  (8 loaded values of B)
                 n0   n1   n2   n3   n4   n5   n6   n7
              +----+----+----+----+----+----+----+----+
   reg_a  m0  | *  | *  | *  | *  | *  | *  | *  | *  |
   [0..7] m1  | *  | *  | *  | *  | *  | *  | *  | *  |    each * = one FMA
   (8     m2  | *  | *  | *  | *  | *  | *  | *  | *  |
   loaded ... |    |    |    |    |    |    |    |    |
   values m7  | *  | *  | *  | *  | *  | *  | *  | *  |
   of A)      +----+----+----+----+----+----+----+----+

   reg_a[m0] is used by the whole row (8 FMAs)      reg_b[n0] is used by the whole column (8 FMAs)
```

Per `k`: 8 + 8 = **16 reads give 64 FMAs**. That is 4 FMAs per read.

| | Without reuse | With the 8x8 patch |
|---|---|---|
| Reads per k | 64 + 64 = 128 | 8 + 8 = 16 |
| Reads for all 256 k | 32768 | **4096** (= 2048 + 2048) |
| FMAs | 16384 | 16384 |

This reuse is the whole reason each thread owns a patch instead of a single element.

### 27.6 Flow chart: where each number comes from

```
   one thread, M = N = K = 256
                 |
      owns 8 x 8 patch of C  ------------------------------->  OUTPUTS = 8*8 = 64
                 |
      needs A rows (8)   x  k = 0..255   ------------------->  A reads = 8 * 256 = 2048
      needs B cols (8)   x  k = 0..255   ------------------->  B reads = 8 * 256 = 2048
                 |
      for each k (256 of them):
          16 reads (8 A + 8 B)
          64 FMAs  (every A value x every B value)
                 |
                 +------------------------------------------>  FMAs = 64 * 256 = 16384
```

### 27.7 How this adds up to the whole matrix

```
 total FMAs for C = M*N*K = 256 * 256 * 256 = 16,777,216
 threads in the grid = 16 blocks * 64 threads = 1024
 per thread          = 16,777,216 / 1024 = 16,384       (matches the table)
```

### 27.8 Two things the table does not say

1. **These are reads from shared memory, not from global memory.** Global loads are separate. The thread also
   helps copy tiles from global to shared. In the simulation it loads 256 halves of A and 256 of B from global
   memory (16 `half4` loads x 4 values x 4 K-steps). Those are mostly *other* values than the ones it later
   computes with, because the 64 threads share the loading of the 64x64 tile.
2. **The 8 threads with the same `ty` read the same 2048 A values** (they own the same 8 rows). The 8 threads
   with the same `tx` read the same 2048 B values. So across the block each value gets read by 8 threads
   (section 28).

### 27.9 Summary

> One thread owns 64 outputs. Each output is a 256-term dot product, so that is 64 x 256 = **16384 FMAs**. For
> those it needs an 8x256 strip of A and a 256x8 strip of B, which is **2048 values of each**. The 8x8 patch
> lets every loaded value be used 8 times, which keeps the reads at 4096 instead of 32768.

Caveat: the counts assume `M`, `N`, `K` are exact multiples of the tile sizes. For other sizes the edge blocks do
fewer useful FMAs and the kernel pads the rest with zeros.

---

## 28. Who reads each shared-memory value: counting the readers

The question: "The 8 threads with the same `ty` read the same A values, the 8 threads with the same `tx` read the
same B values, and across the block each value is read by 8 threads. Is that true?" It is true. I counted the
readers instead of trusting the earlier text (`reader_counts_check.py`, part 2). The check also turned up one
detail that earlier sections left out: **B's 8 readers are split across 2 warps, while A's 8 readers sit in a
single warp.**

### 28.1 The grid of 64 threads

The block is 8x8 threads, and `tid = ty*8 + tx`:

```
             tx=0   tx=1   tx=2   tx=3   tx=4   tx=5   tx=6   tx=7
           +------+------+------+------+------+------+------+------+
   ty=0    |  0   |  1   |  2   |  3   |  4   |  5   |  6   |  7   |  \
           +------+------+------+------+------+------+------+------+   |
   ty=1    |  8   |  9   | 10   | 11   | 12   | 13   | 14   | 15   |   |  warp 0
           +------+------+------+------+------+------+------+------+   |  (tid 0..31)
   ty=2    | 16   | 17   | 18   | 19   | 20   | 21   | 22   | 23   |   |
           +------+------+------+------+------+------+------+------+   |
   ty=3    | 24   | 25   | 26   | 27   | 28   | 29   | 30   | 31   |  /
           +======+======+======+======+======+======+======+======+
   ty=4    | 32   | 33   | 34   | 35   | 36   | 37   | 38   | 39   |  \
           +------+------+------+------+------+------+------+------+   |
   ty=5    | 40   | ...                                          |   |  warp 1
   ty=6    | 48   | ...                                          |   |  (tid 32..63)
   ty=7    | 56   | ...                                          |  /
           +------+------+------+------+------+------+------+------+
```

### 28.2 What each thread reads

From the compute loop:

```cpp
for (int rm = 0; rm < 8; ++rm)
    reg_a[rm] = SM_A(k_inner, ty * 8 + rm);      // A: depends on ty, not tx
for (int rn = 0; rn < 8; ++rn)
    reg_b[rn] = SM_B(k_inner, tx * 8 + rn);      // B: depends on tx, not ty
```

| Data | Which elements the thread reads | Decided by |
|---|---|---|
| A | rows `m = ty*8 .. ty*8+7` (every k) | **`ty` only** |
| B | columns `n = tx*8 .. tx*8+7` (every k) | **`tx` only** |

So `tx` does not affect what A the thread reads, and `ty` does not affect what B it reads.

### 28.3 "The 8 threads with the same ty read the same A values"

The same `ty` means the same row of the thread grid, i.e. tids 0..7 for `ty=0`. They have different `tx`, but
`tx` is not in A's address. The script confirms it:

```
ty=0 threads [0, 1, 2, 3, 4, 5, 6, 7] have identical A sets: True
ty=0 vs ty=1 A sets overlap: 0
```

Identical inside a row, and no overlap between rows:

```
 A tile (rows = m, per k)           who reads these A values?

   m = 0..7   (ty=0 territory)  --->  tids 0..7    (all 8 of them, the same 512 values per tile)
   m = 8..15  (ty=1 territory)  --->  tids 8..15
   m = 16..23 (ty=2 territory)  --->  tids 16..23
   ...
```

```
   tid 0 (ty=0,tx=0) ---\
   tid 1 (ty=0,tx=1) ----\
   tid 2 (ty=0,tx=2) -----\
   ...                     >----  SAME 8 rows of A  (A[0..7][all k])
   tid 6 (ty=0,tx=6) -----/
   tid 7 (ty=0,tx=7) ----/
```

Why they need the same A: they own the same 8 C rows, in different column blocks:

```
   C[m][n] = sum_k A[m][k] * B[k][n]
   thread (ty=0, tx=0): C rows 0..7, cols  0..7   needs A rows 0..7
   thread (ty=0, tx=1): C rows 0..7, cols  8..15  needs A rows 0..7   <- the same A rows
   thread (ty=0, tx=2): C rows 0..7, cols 16..23  needs A rows 0..7   <- the same A rows
```

### 28.4 "The 8 threads with the same tx read the same B values"

The same `tx` means the same column of the thread grid. For `tx=3` that is tids 3, 11, 19, 27, 35, 43, 51, 59:

```
tx=3 threads [3, 11, 19, 27, 35, 43, 51, 59] have identical B sets: True
tx=0 vs tx=1 B sets overlap: 0
```

The picture is the mirror image of A's:

```
 tx=3 column of the thread grid:

   tid  3 (ty=0)  ---\
   tid 11 (ty=1)  ----\
   tid 19 (ty=2)  -----\
   tid 27 (ty=3)  ------>  SAME 8 columns of B  (B[all k][24..31])
   tid 35 (ty=4)  -----/
   tid 43 (ty=5)  ----/
   tid 51 (ty=6)  ---/
   tid 59 (ty=7)  --/
```

They own the same C columns, 24..31, in different row blocks, so they need the same B columns.

### 28.5 "Across the block, each value gets read by 8 threads"

The script counted the readers of every element of both tiles:

```
elements per tile: 4096 A, 4096 B
readers per A element: [8]
readers per B element: [8]
```

**Every one of the 4096 A elements and 4096 B elements is read by exactly 8 threads.** The set `[8]` means no
exception. You can also see it from the numbers: 64 threads x 512 reads per tile = 32768 reads, and
32768 / 4096 elements = 8.

```
   a concrete element: A element at k=5, m=0 (sm_A index 320)
       readers: tids 0, 1, 2, 3, 4, 5, 6, 7        (8 threads, the whole ty=0 row)

   a concrete element: B element at k=5, n=24 (sm_B index 344)
       readers: tids 3, 11, 19, 27, 35, 43, 51, 59 (8 threads, the whole tx=3 column)
```

### 28.6 The warp detail: broadcast works per warp

A broadcast happens **only among threads of the same warp, inside one instruction**. The script prints where the
8 readers live:

```
A element idx 320: readers [0..7]
   warp 0: [0, 1, 2, 3, 4, 5, 6, 7]        warp 1: []

B element idx 344: readers [3, 11, 19, 27, 35, 43, 51, 59]
   warp 0: [3, 11, 19, 27]                 warp 1: [35, 43, 51, 59]
```

| | The 8 readers | Broadcast effect |
|---|---|---|
| **A** | all in **one warp** (a `ty` row never crosses the warp boundary, because warp 0 holds `ty` 0..3) | one broadcast serves all 8 |
| **B** | **4 in warp 0 and 4 in warp 1** | warp 0 does one read for its 4, and warp 1 does a **separate** read for its 4 |

So for B, "8 threads read the same value" is true, but it takes **two shared-memory reads**, not one, because the
two warps do not share an instruction.

What a warp's instruction asks for (`k=5`, first element):

```
A, warp 0: 32 threads ask for  4 distinct addresses -> 320, 328, 336, 344
A, warp 1: 32 threads ask for  4 distinct addresses -> 352, 360, 368, 376
B, warp 0: 32 threads ask for  8 distinct addresses -> 320, 328, ... , 376
B, warp 1: 32 threads ask for  8 distinct addresses -> 320, 328, ... , 376   <- the same 8 as warp 0
```

```
              A reads                                   B reads

   warp 0:  tid 0..7  -> 320  \                  tid 0,8,16,24   -> 320  (tx=0)
            tid 8..15 -> 328   > 4 addresses     tid 1,9,17,25   -> 328  (tx=1)   8 addresses,
            tid 16..23-> 336   > (8 threads      ...                              each shared by
            tid 24..31-> 344  /   per address)   tid 7,15,23,31  -> 376  (tx=7)   4 threads
   warp 1:  4 other addresses                    warp 1: the SAME 8 addresses, 4 threads each
```

### 28.7 Flow chart

```
                    one compute-loop read, one thread (ty, tx)
                                     |
            +------------------------+------------------------+
            |                                                 |
    A: address uses ty, rm                          B: address uses tx, rn
    (no tx)                                         (no ty)
            |                                                 |
   all 8 threads with this ty                     all 8 threads with this tx
   ask for the same address                       ask for the same address
            |                                                 |
   they are tids ty*8 .. ty*8+7                   they are tx, tx+8, ..., tx+56
   => all inside ONE warp                         => 4 in warp 0, 4 in warp 1
            |                                                 |
   hardware broadcast:                            hardware broadcast per warp:
   1 read serves 8 threads                        1 read serves 4 threads, twice
```

### 28.8 Why it is designed this way

Each thread must end up with its own copy in registers (`reg_a`, `reg_b`), because registers are private. The
kernel does not read global memory 8 times for these values. It does that **once** per tile into shared memory,
then each thread reads the shared copy. Sharing through shared memory plus the hardware broadcast makes the
8-fold redundancy cheap.

```
   global memory --(once per tile, cooperative)--> shared memory --(8 readers each, broadcast)--> registers
```

### 28.9 Summary

> A's address has `ty` but not `tx`, so the 8 threads of one `ty` row read identical A values. B's address has
> `tx` but not `ty`, so the 8 threads of one `tx` column read identical B values. Counting every element of both
> tiles gives exactly 8 readers each. For A, all 8 readers are in one warp, so one broadcast serves them. For B,
> they are split 4 and 4 across the two warps, so it takes two separate reads.

Caveat: the compiler turns these reads into 16-byte `LDS.128` instructions (section 25.3). The broadcast and bank
rules for those wide loads work in groups of threads, so the "one broadcast per warp" picture above is the 2-byte
model. It is good enough for seeing who shares what. The exact cycle cost per wide load is still unmeasured,
because `ncu` printed nothing.

---

## 29. Same address, step by step on small examples

Section 25.1 explained why the address of A has no `tx` in it. This section answers the follow-ups, because the
idea did not click at first. The question that keeps coming back:

> "Are you saying that at the first iteration `tx = 0..7` all read address 320, at the second iteration all read
> 321, and at the third all read 322, or something else?"

The answer is **yes**, with two details that the question leaves out (29.1). It is then shown on a 16-thread
example (29.1), a 4-thread example (29.2), the real kernel on the GPU (29.3), a plain-words version with
numbered boxes (29.4), and the question of which matrix (original or transposed) the numbers refer to (29.5).

One thing to be clear about first, because it caused much of the confusion:

> **`tx` is not a loop.** It is *which thread you are*. The 8 threads `tx = 0..7` do not take turns. They all
> run the same loop at the same moment, each in its own body. "Iteration 1" happens once in time, and all 8
> threads are inside it together.

### 29.1 The 16-thread mini example (8x8 tile, 2x2 patches)

(`reader_counts_check.py`, part 3.)

```
A tile 8x8,  B tile 8x8,  each thread owns a 2x2 patch of C
threads: (8/2) x (8/2) = 4 x 4 = 16 threads,  ty = 0..3,  tx = 0..3
shared layout (same as the kernel):  sm_A[k*8 + m],   sm_B[k*8 + n]
```

The two lines of code that decide everything:

```cpp
// A: the address has ty and rm, and has NO tx
addrA = k_inner*8 + (ty*2 + rm)

// B: the address has tx and rn, and has NO ty
addrB = k_inner*8 + (tx*2 + rn)
```

The thread grid, with each thread's 2x2 patch of C:

```
                tx=0        tx=1        tx=2        tx=3
              C cols 0-1  C cols 2-3  C cols 4-5  C cols 6-7
            +-----------+-----------+-----------+-----------+
 ty=0 rows 0-1 | thread    | thread    | thread    | thread    |
            +-----------+-----------+-----------+-----------+
 ty=1 rows 2-3 | ...       |           |           |           |
            +-----------+-----------+-----------+-----------+
 ty=2 rows 4-5 | ...       |           |           |           |
            +-----------+-----------+-----------+-----------+
 ty=3 rows 6-7 | ...       |           |           |           |
            +-----------+-----------+-----------+-----------+
```

**Reading A at `k_inner = 5`.** Each row of the table is one step of the `rm` loop, and each column is a thread:

```
                 tx=0   tx=1   tx=2   tx=3
 ty=0  rm=0       40     40     40     40      <- iteration 1: all tx read 40
 ty=0  rm=1       41     41     41     41      <- iteration 2: all tx read 41

 ty=1  rm=0       42     42     42     42
 ty=1  rm=1       43     43     43     43

 ty=2  rm=0       44     44     44     44
 ty=2  rm=1       45     45     45     45

 ty=3  rm=0       46     46     46     46
 ty=3  rm=1       47     47     47     47
```

Reading it as in the question:

```
 ty=0, time step 1 (rm=0):  tx=0,1,2,3 all read  40
 ty=0, time step 2 (rm=1):  tx=0,1,2,3 all read  41
```

So the address goes 40, 41, 42, ... as the loop advances, and at every step all `tx` agree with each other. In
the real kernel (8x8 patch), thread `ty=0` at `k_inner=5` walks:

```
 A addresses over rm = 0..7 :  320, 321, 322, 323, 324, 325, 326, 327
 (all 8 threads tx=0..7 read 320 together, then 321 together, then 322 together, ...)
```

That is the "320, 321, 322" example, and it is correct.

**The two details the question leaves out:**

1. **The `+1` only happens inside one `k_inner`.** When `rm` finishes and `k_inner` goes up by 1, the address
   jumps by the row length: +8 in the mini example, +64 in the real kernel.
2. **Other `ty` rows read different addresses at the same step.** For `rm = 0` (the first iteration), the four
   rows read 40, 42, 44 and 46:

```
 time step 1 (rm=0):
     ty=0 group (tx=0..3) --> 40
     ty=1 group (tx=0..3) --> 42
     ty=2 group (tx=0..3) --> 44
     ty=3 group (tx=0..3) --> 46
```

So in one step the warp does not ask for 1 address. It asks for 4 addresses (one per `ty`), with 4 threads
agreeing on each. In the real kernel it is 4 addresses with 8 threads agreeing on each.

**B is the mirror image.** Reading B at `k_inner = 5`:

```
                 tx=0   tx=1   tx=2   tx=3
 ty=0  rn=0       40     42     44     46
 ty=0  rn=1       41     43     45     47

 ty=1  rn=0       40     42     44     46      <- same as the ty=0 rows
 ty=1  rn=1       41     43     45     47

 ty=2  rn=0       40     42     44     46
 ty=3  rn=0       40     42     44     46
```

For B, the **columns** of the table differ (each `tx` has its own address) and the **rows** (different `ty`)
agree. That is the reverse of A:

```
 A: threads in the same ty ROW agree           B: threads in the same tx COLUMN agree
    (they have the same A rows)                   (they have the same B columns)
```

**Why does one thread's address go 40 to 41? Look at one thread alone.** Thread `ty=0, tx=2` through time, with
`k_inner` as the outer loop:

```
 t=0: k_inner=0 rm=0 -> sm_A[0]    = A[m=0][k=0]
 t=1: k_inner=0 rm=1 -> sm_A[1]    = A[m=1][k=0]
 t=2: k_inner=1 rm=0 -> sm_A[8]    = A[m=0][k=1]
 t=3: k_inner=1 rm=1 -> sm_A[9]    = A[m=1][k=1]
 t=4: k_inner=2 rm=0 -> sm_A[16]   = A[m=0][k=2]
 t=5: k_inner=2 rm=1 -> sm_A[17]   = A[m=1][k=2]
```

- The **inner** loop `rm` moves the address by **+1** (next row `m`, same `k`).
- The **outer** loop `k_inner` moves it by **+8** (the length of a row in `sm_A`, which is 64 in the real kernel).

For `tx=0`, `tx=1`, `tx=2` and `tx=3` this trace is identical, because `tx` appears nowhere in `addrA`.

**Why it must be this way (the data flow).** Each thread needs `reg_a[0..1]` and `reg_b[0..1]` to compute its 2x2
patch. Take `ty=0`, `k=5`:

```
   thread (ty=0,tx=0):   C[0..1][0..1]   needs A[0..1][5]  and  B[5][0..1]
   thread (ty=0,tx=1):   C[0..1][2..3]   needs A[0..1][5]  and  B[5][2..3]
   thread (ty=0,tx=2):   C[0..1][4..5]   needs A[0..1][5]  and  B[5][4..5]
   thread (ty=0,tx=3):   C[0..1][6..7]   needs A[0..1][5]  and  B[5][6..7]
                                          ^^^^^^^^^^^^^^^^
                                          same A for all four, different B
```

If `tx=1` read a different A row than `tx=0`, it could not compute rows 0 and 1 of its patch.

**Flow chart:**

```
              compute loop (per thread)
                       |
            for k_inner = 0..7           (outer: slow, address jumps +8)
                       |
            for rm = 0..1                (inner: fast, address +1)
                       |
          addrA = k_inner*8 + ty*2 + rm
                       |
     +-----------------+------------------+
     |                                    |
  tx not in the formula              ty is in the formula
     |                                    |
  all 4 threads of one ty row        the 4 ty rows differ:
  read the SAME address              40 / 42 / 44 / 46  (at k=5, rm=0)
  at the SAME time step
     |
  hardware: one read, broadcast to 4 threads
```

**Summary of 29.1:**

> At every time step, all threads with the same `ty` read the same A address: 40 at the first step, 41 at the
> second, and so on. In the real kernel that is 320, 321, 322, ... with 8 threads agreeing at each step. Threads
> with a different `ty` read other addresses at the same moment. The address has `ty` and `rm` in it but no `tx`,
> because every thread in a row computes the same C rows and so needs the same A values.

Caveat: this is the source-code order. With `#pragma unroll` the compiler can reorder the reads and even merge
them into wide 16-byte loads (section 25.3). Which threads agree on which address in a single warp instruction
stays the same.

### 29.2 The tiniest example: 4x4 tile, 4 threads

(`reader_counts_check.py`, part 4.) Each thread owns a 2x2 patch of C, so there are 2 x 2 = 4 threads.

```
 A tile (global, [m][k])             sm_A in shared memory = transposed copy, index = k*4 + m
         k=0  k=1  k=2  k=3
   m=0   a00  a01  a02  a03          index:  0    1    2    3  |  4    5    6    7  | 8 ...
   m=1   a10  a11  a12  a13          holds: a00  a10  a20  a30 | a01  a11  a21  a31 | a02 ...
   m=2   a20  a21  a22  a23                 \___ k=0 row ___/    \___ k=1 row ___/
   m=3   a30  a31  a32  a33
```

The thread grid, with each thread's patch of C:

```
                  tx=0               tx=1
               (C cols 0-1)       (C cols 2-3)
            +----------------+----------------+
 ty=0       |   thread 0     |   thread 1     |   <- both own C rows 0-1
 (C rows 0-1)|                |                |
            +----------------+----------------+
 ty=1       |   thread 2     |   thread 3     |   <- both own C rows 2-3
 (C rows 2-3)|                |                |
            +----------------+----------------+
```

The code for A (same as the kernel, with `THREAD_SIZE = 2`):

```cpp
for (int k_inner = 0; k_inner < 4; ++k_inner)        // slow loop
    for (int rm = 0; rm < 2; ++rm)                   // fast loop
        reg_a[rm] = SM_A(k_inner, ty*2 + rm);        // address = k_inner*4 + ty*2 + rm
```

**All threads run the loop at the same time.** The GPU runs the threads of a warp in lockstep. When thread 0 is at
`k_inner=0, rm=0`, threads 1, 2 and 3 are at the same line of code with the same loop values. So "iteration 1" is
one moment in time for all of them. Read the table below one row at a time as "what everyone does at that moment".

**The trace.** Each row is one moment in time, and each column is one thread:

```
 time   k_inner rm |  thr0 (ty=0,tx=0)  thr1 (ty=0,tx=1)  thr2 (ty=1,tx=0)  thr3 (ty=1,tx=1)
 ------------------+--------------------------------------------------------------------------
 t=0    k=0     rm=0 |  sm_A[0] = a00      sm_A[0] = a00      sm_A[2] = a20      sm_A[2] = a20
 t=1    k=0     rm=1 |  sm_A[1] = a10      sm_A[1] = a10      sm_A[3] = a30      sm_A[3] = a30
 t=2    k=1     rm=0 |  sm_A[4] = a01      sm_A[4] = a01      sm_A[6] = a21      sm_A[6] = a21
 t=3    k=1     rm=1 |  sm_A[5] = a11      sm_A[5] = a11      sm_A[7] = a31      sm_A[7] = a31
```

Look only at **thr0 and thr1** (same `ty=0`, different `tx`):

```
 t=0:  thr0 reads sm_A[0]    thr1 reads sm_A[0]     <- SAME address
 t=1:  thr0 reads sm_A[1]    thr1 reads sm_A[1]     <- SAME address (one step later, +1)
 t=2:  thr0 reads sm_A[4]    thr1 reads sm_A[4]     <- SAME address
```

In this mini case it is two threads per row (`tx = 0, 1`). In the real kernel it is 8 (`tx = 0..7`):

```
 real kernel, ty=0, k_inner=5, rm = 0, 1, 2, 3, ...
   t=0:  tx=0..7 ALL read sm_A[320]
   t=1:  tx=0..7 ALL read sm_A[321]
   t=2:  tx=0..7 ALL read sm_A[322]
   ...
   t=7:  tx=0..7 ALL read sm_A[327]
```

**The part that is easy to miss.** Compare the left pair (thr0, thr1) with the right pair (thr2, thr3) in one row:

```
 t=0:   thr0, thr1  ->  sm_A[0]  (a00)      thr2, thr3  ->  sm_A[2]  (a20)
        \_______ ty=0 _______/              \_______ ty=1 _______/
```

At the same moment `ty=0` reads `a00` and `ty=1` reads `a20`. So one moment has **2 different addresses** here
(4 different ones in the real kernel, one per `ty`), and the threads inside each `ty` group agree.

```
          what one moment (t=0) looks like

   thr0 ---\
            >---> sm_A[0]  = a00        (a group of threads sharing one address)
   thr1 ---/

   thr2 ---\
            >---> sm_A[2]  = a20        (another group, another address)
   thr3 ---/
```

**Why the two threads read the same thing.** Look at what each has to compute:

```
 thread 0 (ty=0, tx=0) computes C[0..1][0..1]
 thread 1 (ty=0, tx=1) computes C[0..1][2..3]
```

Thread 1 needs, for example:

```
 C[0][2] = a00*b02 + a01*b12 + a02*b22 + a03*b32
 C[1][2] = a10*b02 + a11*b12 + a12*b22 + a13*b32
```

Thread 0 needs, for `C[0][0]`:

```
 C[0][0] = a00*b00 + a01*b10 + a02*b20 + a03*b30
```

Both use **a00, a01, a02, a03**, the A values of row 0. They differ only in B (`b0x` versus `b2x`):

```
          the A values are shared                       the B values are different
   C[0][0] = a00*b00 + a01*b10 + ...           b00, b10, ...   (B column 0)
   C[0][2] = a00*b02 + a01*b12 + ...           b02, b12, ...   (B column 2)
             ^^^   ^^^
             the same a00, a01
```

So both threads need `a00` at the same moment, and both ask for `sm_A[0]`. They do not have a choice: it is a
different B column but the same A row. For B at `k=0`:

```
 rn=0:  thr0 -> sm_B[0] = b00    thr1 -> sm_B[2] = b02    thr2 -> sm_B[0] = b00    thr3 -> sm_B[2] = b02
 rn=1:  thr0 -> sm_B[1] = b01    thr1 -> sm_B[3] = b03    thr2 -> sm_B[1] = b01    thr3 -> sm_B[3] = b03
```

For B it is thr0 and thr2 (same `tx`) that agree, and thr0 and thr1 (different `tx`) that do not. B is the mirror
image of A.

**Why can't `tx=1` read the "next" A address, like `a10`, instead?** Because `a10` is **row 1**, and thread 1
needs `a00` to compute row 0 of its patch. Thread 1 needs **both** rows 0 and 1, which it gets one after another
in the `rm` loop. Row 0 is `rm=0` (address 0) and row 1 is `rm=1` (address 1). That is where the `+1` steps come
from: they are **one thread's own two reads over time**, not different threads reading neighbouring addresses.

```
 across threads at one moment :  thr0 = 0,  thr1 = 0        (same address, nothing to add)
 over time for one thread     :  rm=0 -> 0,  rm=1 -> 1      (this is where +1 lives)
```

As a sanity check, all 4 threads run this way give the same answer as a plain matrix multiply
(`reader_counts_check.py` prints `4 threads together == plain matmul: True`).

**Flow chart:**

```
                     everyone runs the same loop in lockstep
                                      |
                      moment t = (k_inner, rm)
                                      |
                  address = k_inner*4 + ty*2 + rm
                                      |
              +-----------------------+-----------------------+
              |                                               |
        has ty, rm, k_inner                               has NO tx
              |                                               |
     threads with different ty                     threads with the same ty,
     read different addresses                      different tx, read the SAME one
              |                                               |
              +-----------------------+-----------------------+
                                      |
                       next moment: rm+1  ->  address +1
                       (after the last rm: k_inner+1 -> address jumps by one row)
```

### 29.3 The same trace on the real kernel (GPU printf)

Instead of reasoning only, `tiny_a_read_trace.sh` copies `gemm_method_0_fixed.cu`, adds one `printf` right after
the `sm_A` read, instantiates the kernel as `halfKernelMM<4,4,4,2,2>` (4x4 tile, 2x2 patches, 2x2 threads) and
fills A with `A[m][k] = 10*m + k`, so you can tell which element is which from the number alone (21 = row 2,
column 1):

```
A in global memory (row m, column k)
        k=0  k=1  k=2  k=3
  m=0 |  0    1    2    3 |
  m=1 | 10   11   12   13 |
  m=2 | 20   21   22   23 |
  m=3 | 30   31   32   33 |
```

The only change to the kernel is the printf:

```cpp
reg_a[rm] = __half2float(aval);
if (bx==0 && by==0) printf("READ_A k_inner=%d rm=%d ty=%d tx=%d addr=%d value=%.0f\n",
                           k_inner, rm, ty, tx, k_inner*BLOCK_SIZE_M + row_in_block, __half2float(aval));
```

The formula under test: with `BLOCK_SIZE_M = 4` and `THREAD_SIZE_M = 2`, `address = k_inner*4 + ty*2 + rm`.
There is no `tx` in it.

Real output (the order of printf lines from different threads is not defined, so the lines are sorted by
`k_inner, rm, ty, tx`; this shows the step each line belongs to, not a measured timing):

```
 step   k_inner rm  |  T0 opens   T1 opens   |  T2 opens   T3 opens
 -------------------+------------------------+------------------------
  1       0     0   |   box 0      box 0     |   box 2      box 2
  2       0     1   |   box 1      box 1     |   box 3      box 3
  3       1     0   |   box 4      box 4     |   box 6      box 6
  4       1     1   |   box 5      box 5     |   box 7      box 7
  5       2     0   |   box 8      box 8     |   box 10     box 10
  6       2     1   |   box 9      box 9     |   box 11     box 11
  7       3     0   |   box 12     box 12    |   box 14     box 14
  8       3     1   |   box 13     box 13    |   box 15     box 15
```

The raw lines for the first step (`k_inner=0 rm=0`), all 4 threads:

```
k_inner=0 rm=0 ty=0 tx=0 addr=0 value=0       <- ty=0: both tx read addr 0
k_inner=0 rm=0 ty=0 tx=1 addr=0 value=0
k_inner=0 rm=0 ty=1 tx=0 addr=2 value=20      <- ty=1: both tx read addr 2
k_inner=0 rm=0 ty=1 tx=1 addr=2 value=20
```

And the set of A values each thread read over the whole loop:

```
T0 (ty=0,tx=0) reads values: [0, 1, 2, 3, 10, 11, 12, 13]
T1 (ty=0,tx=1) reads values: [0, 1, 2, 3, 10, 11, 12, 13]      <- identical to T0
T2 (ty=1,tx=0) reads values: [20, 21, 22, 23, 30, 31, 32, 33]
T3 (ty=1,tx=1) reads values: [20, 21, 22, 23, 30, 31, 32, 33]  <- identical to T2
```

The CPU model in `reader_counts_check.py` (part 4) predicts exactly the same table, so the model and the
hardware agree.

### 29.4 The same thing in plain words: boxes on a shelf

**What does one thread do?** There are 4 threads, and each is responsible for a 2x2 corner of C:

```
              C (4x4 result)
          col0  col1 | col2  col3
        +-----+-----+-----+-----+
  row0  |     T0    |     T1    |      T0 = thread 0 -> fills the top-left 2x2
        |  (2x2)    |  (2x2)    |      T1 = thread 1 -> fills the top-right 2x2
  row1  |           |           |
        +-----+-----+-----+-----+
  row2  |     T2    |     T3    |      T2 = thread 2 -> fills the bottom-left 2x2
        |  (2x2)    |  (2x2)    |      T3 = thread 3 -> fills the bottom-right 2x2
  row3  |           |           |
        +-----+-----+-----+-----+
```

`tx` is the column position and `ty` is the row position: T0 = (ty=0, tx=0), T1 = (ty=0, tx=1),
T2 = (ty=1, tx=0), T3 = (ty=1, tx=1). To fill C, a thread multiplies **rows of A** with **columns of B**:

```
T0 fills C[0][0], C[0][1], C[1][0], C[1][1]   -> needs A rows 0 and 1,  B columns 0 and 1
T1 fills C[0][2], C[0][3], C[1][2], C[1][3]   -> needs A rows 0 and 1,  B columns 2 and 3
                                                      ^^^^^^^^^^^^^^^
                                                      THE SAME A ROWS
```

**This is the whole idea: T0 and T1 fill the same rows of C, so both need the same rows of A.** Only their B
columns differ. The same holds for T2 and T3: both need A rows 2 and 3.

**The shelf.** Shared memory is a shelf of numbered boxes. A "box number" is what the code calls the **address**.
The kernel stores A flipped (transposed), so each group of 4 boxes holds one column of A:

```
box number:   0    1    2    3  |  4    5    6    7  |  8    9   10   11  | 12   13   14   15
contains:     0   10   20   30  |  1   11   21   31  |  2   12   22   32  |  3   13   23   33
             A[0][0] A[1][0] A[2][0] A[3][0] | A[0][1] A[1][1] ...
             \_____ k=0 ______/              \_____ k=1 _____/
```

Which boxes does each thread need?

```
T0 and T1 need A rows 0,1:   boxes  0, 1,   4, 5,   8, 9,   12, 13
T2 and T3 need A rows 2,3:   boxes  2, 3,   6, 7,  10, 11,   14, 15
```

The code line that picks the box is the only line needed:

```cpp
box = k_inner*4 + ty*2 + rm       // the real kernel: k_inner*64 + ty*8 + rm
```

Look for `tx` in it. There is none. T0 and T1 differ only in `tx`, so **T0 and T1 always compute the same box
number.**

**Running the loop, one step at a time.** All 4 threads run the two nested loops together. Each thread reads one
box per step and copies the number into its own private variable `reg_a[rm]`:

Step 1: `k_inner=0`, `rm=0`

```
   shelf:  [0][1][2][3] [4][5][6][7] ...
            ^     ^
            |     |
   T0 ------+     |         T0 opens box 0, copies the number 0
   T1 ------+     |         T1 opens box 0, copies the number 0   <- same box as T0
   T2 ------------+         T2 opens box 2, copies the number 20
   T3 ------------+         T3 opens box 2, copies the number 20  <- same box as T2
```

Step 2: `k_inner=0`, `rm=1`

```
   shelf:  [0][1][2][3] [4][5][6][7] ...
               ^     ^
   T0 ---------+     |      T0 opens box 1  (number 10)
   T1 ---------+     |      T1 opens box 1  (number 10)   <- same box as T0
   T2 ---------------+      T2 opens box 3  (number 30)
   T3 ---------------+      T3 opens box 3  (number 30)   <- same box as T2
```

Step 3: `k_inner=1`, `rm=0`

```
   shelf:  [0][1][2][3] [4][5][6][7] ...
                         ^     ^
   T0, T1 ---------------+     |      both open box 4  (number 1)
   T2, T3 ---------------------+      both open box 6  (number 21)
```

Step 4: `k_inner=1`, `rm=1`: T0 and T1 open box 5 (number 11), T2 and T3 open box 7 (number 31). The full table
for all 8 steps is in 29.3.

**The real kernel, 8 threads per row** (`ty=0`, `k_inner=5`, so `5*64 + 0 = 320`):

```
 step   k_inner rm  |  tx=0   tx=1   tx=2   tx=3   tx=4   tx=5   tx=6   tx=7      (this is ty=0)
 -------------------+-------------------------------------------------------
  1       5     0   |  320    320    320    320    320    320    320    320
  2       5     1   |  321    321    321    321    321    321    321    321
  3       5     2   |  322    322    322    322    322    322    322    322
  ...
  8       5     7   |  327    327    327    327    327    327    327    327
```

Reading **down a column**, one thread's boxes go up by 1 per step. Reading **across a row**, all 8 threads agree.
The `ty=1` threads do the same at the same time, in their own boxes (328, 329, 330, ...).

**Why share the box instead of giving every thread its own?**

```
  shared memory (the shelf)           registers (each thread's private notepad)
  ONE copy of A, many readers         one notepad PER thread

     box 0 = "0"  ------copy------->  T0's notepad:  reg_a[0] = 0
        |         ------copy------->  T1's notepad:  reg_a[0] = 0
        (the box is not used up. Reading does not remove the number.)
```

- **Reading is free to repeat.** Opening a box does not empty it, so 8 threads can all open box 320.
- **Each thread still needs its own copy.** A thread cannot peek into another thread's registers, so 8 threads
  each copy the same number. That is what "8 threads read the same address" means.
- **The hardware helps.** When threads of the same warp open the same box in the same instruction, shared memory
  reads it once and hands the number to all of them (a broadcast).

**Flow chart:**

```
       4 threads start the loop together (real kernel: 64 threads)
                          |
        for k_inner = 0..3                  (real kernel: 0..63)
                          |
          for rm = 0..1                     (real kernel: 0..7)
                          |
        box = k_inner*4 + ty*2 + rm
                          |
          +---------------+---------------+
          |                               |
   threads with the SAME ty        threads with a DIFFERENT ty
   (T0 and T1; they differ in tx)  (T0 versus T2)
          |                               |
   same box number                  different box numbers
   (tx is not in the formula)       (ty is in the formula)
          |                               |
   both copy the same number        each copies from its own box
   into their own notepads
          |
   next step: rm+1 -> box+1
   when rm wraps around: k_inner+1 -> box jumps by one whole row (+4 here, +64 real)
```

### 29.5 Which matrix is it, original or transposed?

A follow-up question: "Which matrix are you talking about, the original A or the transposed one? If original,
10 is in T0 and 30 is in T2. If transposed, 10 is in T0 and 30 is in T1. Which is right?"

**Which matrix.** There are two copies of A, and the compute loop only touches one of them:

```
 ORIGINAL A (global memory)            sm_A = TRANSPOSED COPY (shared memory)
 index = m*4 + k                       index = k*4 + m       <-- this is the "box number"
 used ONLY while loading               used by the compute loop (the code of 29.1 to 29.4)

        k=0  k=1  k=2  k=3                    m=0  m=1  m=2  m=3
  m=0 |  0    1    2    3 |            k=0 |   0   10   20   30 |   boxes  0  1  2  3
  m=1 | 10   11   12   13 |            k=1 |   1   11   21   31 |   boxes  4  5  6  7
  m=2 | 20   21   22   23 |            k=2 |   2   12   22   32 |   boxes  8  9 10 11
  m=3 | 30   31   32   33 |            k=3 |   3   13   23   33 |   boxes 12 13 14 15
```

- The **box number** is a position in the **transposed** `sm_A`. Box 1 holds the value `10`.
- The value `10` is `A[m=1][k=0]` in the original A. It sits in box 1 because the box number is
  `k*4 + m = 0*4 + 1 = 1`.
- So "10 in box 1" is true for the transposed matrix, and "10 is row 1 of A" is true for the original. Both
  describe the same number.

**Is 10 in T0 and 30 in T2, or 30 in T1?** The first one: **10 belongs to T0 and T1, and 30 belongs to T2 and
T3.** The second case (30 in T1) comes from a natural but wrong picture: **laying the 2x2 thread grid over the
matrix A and giving each thread a quadrant.**

```
 transposed sm_A, with a 2x2 thread overlay            <-- THE WRONG PICTURE

            m=0  m=1 | m=2  m=3
      k=0 |   0   10 |  20   30 |
      k=1 |   1   11 |  21   31 |        "top-left = T0, top-right = T1"
          +----------+----------+        -> then 10 is in T0 and 30 is in T1.  WRONG.
      k=2 |   2   12 |  22   32 |
      k=3 |   3   13 |  23   33 |
```

**Why it is wrong:** threads own quadrants of **C**, not of A. A thread's position has two parts, and they pick
different things:

| | picks | from |
|---|---|---|
| `ty` | which **rows `m`** of A (and of C) | A |
| `tx` | which **columns `n`** of B (and of C) | B |

A has no `n` direction, and `tx` is a column of C, so `tx` cannot cut A in half. Only `ty` cuts A, and it cuts A
**by row `m`**:

```
 ORIGINAL A, who reads what
        k=0  k=1  k=2  k=3
  m=0 |  0    1    2    3 |  <-- ty=0  -> read by T0 AND T1
  m=1 | 10   11   12   13 |  <-- ty=0  -> read by T0 AND T1
  m=2 | 20   21   22   23 |  <-- ty=1  -> read by T2 AND T3
  m=3 | 30   31   32   33 |  <-- ty=1  -> read by T2 AND T3
```

In the transposed picture the same rule applies, with `m` now being the column:

```
 TRANSPOSED sm_A, who reads what
            m=0   m=1   m=2   m=3
             |     |     |     |
      k=0 |   0    10  |  20    30 |
      k=1 |   1    11  |  21    31 |
      k=2 |   2    12  |  22    32 |
      k=3 |   3    13  |  23    33 |
             \_ ty=0 _/   \_ ty=1 _/
             T0 and T1    T2 and T3
```

The cut is a **vertical line between m=1 and m=2**, running through the whole height of the matrix. It is not a
2x2 overlay. So `30` (m=3) is in the `ty=1` strip, which is read by T2 and T3, and **T1 never reads it**. The GPU
output in 29.3 confirms it: T0 and T1 read exactly the same 8 numbers.

**The same fact as a formula.**

```
C[0][0] = A[0][0]*B[0][0] + A[0][1]*B[1][0] + A[0][2]*B[2][0] + A[0][3]*B[3][0]    <- T0 computes this
C[0][2] = A[0][0]*B[0][2] + A[0][1]*B[1][2] + A[0][2]*B[2][2] + A[0][3]*B[3][2]    <- T1 computes this
          ^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^
          same A numbers,   different B numbers
```

Both formulas use `A[0][0]` (the value 0 in box 0). T1 is "to the right of T0" in C, so T1's difference from T0
is in **B**, not in A. For T2 to need `30`: `C[2][0] = A[2][0]*B[0][0] + ...` and
`C[3][0] = A[3][0]*B[0][0] + ...`, and `A[3][0]` is the value 30. T2 owns C row 3, so it needs 30. T1 owns C rows
0 and 1 only, so it does not.

**Step 2 again, with every label checked:**

```
 sm_A (the TRANSPOSED copy, box number = k*4 + m)
 box:    [0]   [1]   [2]   [3]  |  [4]  [5] ...
 value:   0    10    20    30   |   1   11  ...
          A[0][0] A[1][0] A[2][0] A[3][0]           (their positions in the ORIGINAL A)

 k_inner=0, rm=1:   box = 0*4 + ty*2 + 1

   T0 (ty=0)  -> box 1  -> value 10  (= original A[1][0])
   T1 (ty=0)  -> box 1  -> value 10                       <- same box as T0 (ty is the same)
   T2 (ty=1)  -> box 3  -> value 30  (= original A[3][0])
   T3 (ty=1)  -> box 3  -> value 30                       <- same box as T2
```

The GPU printed these exact lines:

```
k_inner=0 rm=1 ty=0 tx=0 addr=1 value=10
k_inner=0 rm=1 ty=0 tx=1 addr=1 value=10
k_inner=0 rm=1 ty=1 tx=0 addr=3 value=30
k_inner=0 rm=1 ty=1 tx=1 addr=3 value=30
```

**Flow chart: which A values does a thread read?**

```
   thread (ty, tx)
        |
        +-- tx --> picks which columns of B / C   --> does NOT touch A at all
        |
        +-- ty --> picks which rows m of A / C    --> rows  ty*2 .. ty*2+1   (real: ty*8 .. ty*8+7)
                          |
                          v
              reads A[m][k] for those rows and ALL k
                          |
                          v
        in sm_A these are the boxes  k*4 + m
                          |
                          v
        two threads with the same ty  =>  same rows  =>  same boxes
        (T0 and T1, or T2 and T3)         =>  "8 threads read the same address" in the real kernel
```

**Summary of 29.4 and 29.5:**

> The compute loop reads the **transposed** copy `sm_A`. Box `k*4 + m` holds the original `A[m][k]`. A thread's
> `ty` decides which **rows `m`** of A it reads, and its `tx` plays no part in A. So `10` (row 1) is read by the
> `ty=0` threads, T0 and T1. `30` (row 3) is read by the `ty=1` threads, T2 and T3. You cannot lay the 2x2
> thread grid over A, because A is cut into strips by `ty` only.

Caveat for all of section 29: this is the source order. The compiler may merge or reorder these reads
(section 25.3), but it does not change which threads share a value.

### 29.6 New terms from sections 26 to 29

| Term | Meaning |
|---|---|
| K-step | one pass of the `bk` loop: a 64x64 piece of A and of B is in shared memory and gets used up |
| patch | the `THREAD_SIZE_M x THREAD_SIZE_N` block of C that one thread owns (8x8 here) |
| FMA | fused multiply-add, one `sum += a * b` |
| strip | all of one thread's rows of A (or columns of B) across the whole K dimension |
| reader | a thread that reads a given shared-memory element at some point in the loop |
| box | the plain-words name used in 29.4 for one shared-memory element, i.e. one index of `sm_A` |
| time step | one value of `(k_inner, rm)`; all threads of a warp are at the same time step together |
| quadrant overlay | the wrong picture of putting the thread grid on top of A; threads own quadrants of C, not of A |

---

## 30. The one-file Triton GEMM with tl.dot

You asked for a Triton GEMM that follows the LeetGPU `solve` signature, with detailed comments, debug code and
debug cases, correctness tests, a performance check, printed perf counters, plain Triton, and a single simple
file (no `run()`, no `time_runs`, no buffers, no helper files), in the format of
`prefixSum_kogge_stone_v0_debug.cu`. This section is that file. It replaces the 105-line Triton file that
section 15 describes.

### 30.1 What you asked for and how each request was met

| Your request | How it was met |
|---|---|
| generate Triton code in one file | one file, about 356 lines: header comment, kernel, `pick_cfg`, `solve`, `expected_counters`, then the debug / test / perf blocks |
| follow the exact LeetGPU logic | `solve(a, b, c, M, N, K, alpha, beta)`, fp16 tensors on the GPU, result written into `c` in place |
| detailed comments | a header of about 95 lines: the signature, a CUDA to Triton table, a picture of the tiling, the performance lessons, a worked example, run instructions, the counters |
| debug code and debug cases | mode `debug`: a `DEBUG` constexpr that turns on `tl.device_print`, run on Triton's CPU interpreter, 3 tiny cases |
| correctness test cases | mode `test`: 590 exact cases, a NaN canary, a NaN-in-C check for `beta = 0`, and a counter check |
| performance check | mode `perf`: 10 shapes, a sweep of block configs, compared with cuBLAS |
| print the perf counter values | 8 software counters, printed in `debug` and `perf`, checked against a model in `test` |
| no fancy data structures | only tensors, ints, floats, one tuple per config and a few lists; no classes, no buffer objects |
| fewer call stacks, no `run()` / `time_runs` / buffers | the kernel is launched directly from `solve`; perf calls `solve` and `triton.testing.do_bench` |
| simplest possible code | no `triton.autotune`, no second file, no wrapper layers; every helper that is left is used |

### 30.2 Which file is which

The files were renamed more than once while we worked, so this document refers to the two Triton versions by what
they do:

| Name used here | What it is | Where it lives |
|---|---|---|
| the tl.dot version | this section and section 31: the matmul is `acc = tl.dot(a_tile, b_tile, acc)` (tensor cores) | committed as `triton/leetgpu/gemm/gemm_v0.py` in commit `f6c5ac1` (356 lines) |
| the plain version | section 32: the matmul is written with plain Triton ops (no `tl.dot`) | committed as `triton/leetgpu/gemm/gemm_v1.py` in commit `2ccfb06` (361 lines) |
| run logs | full output of `python <file> all` | `run_log_all_gemm_v0.txt`, `run_log_all_gemm_v1.txt` |

Note on the working tree at the time of writing: the file called `gemm_v0.py` on disk was byte-identical to the
committed plain version, and `gemm_v1.py` was not on disk (uncommitted renames). The committed history is
unaffected. To get the tl.dot version back:

```
git show f6c5ac1:triton/leetgpu/gemm/gemm_v0.py > gemm_tldot.py
```

### 30.3 File layout and how the modes are selected

```
 top to bottom
 +-----------------------------------------------------------------------------+
 | header comment      problem, CUDA->Triton table, picture, lessons, example  |
 | mode selection      reads argv, sets TRITON_INTERPRET=1 for debug           |
 | imports, DEVICE, CONFIGS, COUNTER_NAMES                                     |
 | 1. gemm_kernel      the one @triton.jit kernel                              |
 | 2. pick_cfg, solve, expected_counters                                       |
 | 3. if MODE == "debug" / "test" / "perf":  three blocks at module level      |
 +-----------------------------------------------------------------------------+
```

The mode selection is the only unusual part:

```python
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
if MODE == "all":      # one process per mode: TRITON_INTERPRET is read at `import triton`
    sys.exit(max(subprocess.call([sys.executable, __file__, m]) for m in ("debug", "test", "perf")))
if MODE == "debug":    # CPU interpreter: tl.device_print prints whole tensors
    os.environ["TRITON_INTERPRET"] = "1"
```

Why a separate process per mode: Triton decides at `import triton` whether to use the real compiler or the CPU
interpreter, and it reads `TRITON_INTERPRET` only once. So the `all` mode starts three Python processes, one per
mode, and the exit code is the worst of the three.

### 30.4 The kernel, line by line

```python
@triton.jit(do_not_specialize=["M", "N", "K"])
def gemm_kernel(
    a, b, c, M, N, K, alpha, beta, counters,                 # counters: int64[8], only used when COUNT
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    BETA_IS_ZERO: tl.constexpr,                              # BLAS rule: beta == 0 must not read C
    ALIGN8: tl.constexpr,                                    # K % 8 == 0 and N % 8 == 0: allow 16-byte loads
    DEBUG: tl.constexpr, COUNT: tl.constexpr,                # compiled out when False
):
    if ALIGN8:
        K = K // 8 * 8                                       # same value; the compiler now sees a multiple of 8
        N = N // 8 * 8
    pid_n = tl.program_id(0)                                 # CUDA: blockIdx.x  (which column tile)
    pid_m = tl.program_id(1)                                 # CUDA: blockIdx.y  (which row tile)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)             # the C rows this program owns   (a vector)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)             # the C cols this program owns   (a vector)
    rk = tl.arange(0, BLOCK_K)                               # k offsets inside one chunk     (a vector)
    row_ok = (rm < M)[:, None]                               # [BLOCK_M, 1]: the row exists
    col_ok = (rn < N)[None, :]                               # [1, BLOCK_N]: the col exists

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)     # CUDA: float sum[8][8] per thread; here the WHOLE tile
    for k0 in range(0, K, BLOCK_K):                          # CUDA: for (bk = 0; bk < K; bk += 64)
        k = k0 + rk
        a_mask = row_ok & (k < K)[None, :]                   # the A tile element exists: row < M and k < K
        b_mask = (k < K)[:, None] & col_ok                   # the B tile element exists: k < K and col < N
        a_tile = tl.load(a + rm[:, None] * K + k[None, :], mask=a_mask, other=0.0)   # [BLOCK_M, BLOCK_K]
        b_tile = tl.load(b + k[:, None] * N + rn[None, :], mask=b_mask, other=0.0)   # [BLOCK_K, BLOCK_N]
        acc = tl.dot(a_tile, b_tile, acc)                    # += BLOCK_K outer products (CUDA: the 8x8 FMA loop)
    ...                                                      # epilogue (30.4.4) and counters (30.6)
```

#### 30.4.1 Who am I: program ids

One Triton program is one CUDA block. The grid is `(cdiv(N, BLOCK_N), cdiv(M, BLOCK_M))`, so axis 0 counts column
tiles and axis 1 counts row tiles, exactly as `blockIdx.x` and `blockIdx.y` do in the CUDA file.

```
 Example: M = 3, N = 4, tile 2 x 2          grid = (cdiv(4,2), cdiv(3,2)) = (2, 2)  -> 4 programs

            C columns   0 1 | 2 3
                      +-----+-----+
 C rows 0,1           | pm0 | pm0 |       pid_m = 0 (row tile), pid_n = 0 (left) or 1 (right)
                      | pn0 | pn1 |
                      +-----+-----+
 C row 2 (and 3: past M)  | pm1 | pm1 |   pid_m = 1: row 3 does not exist, it is masked
                      | pn0 | pn1 |
                      +-----+-----+
```

#### 30.4.2 Which elements do I own: index vectors and masks

`rm` is a vector of the C rows this program owns, `rn` the columns, `rk` the offsets inside one K chunk. Example
for the program `pid_m = 1, pid_n = 0` of the grid above, with `BLOCK_M = BLOCK_N = 2`:

```
 rm = 1*2 + [0, 1] = [2, 3]       rn = 0*2 + [0, 1] = [0, 1]
 (rm < M) with M = 3  ->  [True, False]      row 3 does not exist
 row_ok = [[True], [False]]        shape [BLOCK_M, 1]
 col_ok = [[True, True]]           shape [1, BLOCK_N]
```

The masks are what replaces the CUDA kernel's if / else zero-padding code: a masked-out load returns
`other=0.0`, and a zero adds nothing to a dot product.

#### 30.4.3 The two loads and the 2-D address trick

`rm[:, None] * K + k[None, :]` builds a whole 2-D grid of addresses from two vectors (broadcasting). Example with
`K = 5`, `rm = [0, 1]`, `k = [0, 1, 2]`:

```
 rm[:, None] * K          k[None, :]           sum = element offsets of A[rm, k]
 [[0*5],                  [[0, 1, 2]]          [[0, 1, 2],      <- A[0][0], A[0][1], A[0][2]
  [1*5]]  = [[0],[5]]                           [5, 6, 7]]      <- A[1][0], A[1][1], A[1][2]
```

One `tl.load` of that 2-D pointer tensor fetches the whole `[BLOCK_M, BLOCK_K]` tile. B is the same with the
roles swapped: `k[:, None] * N + rn[None, :]` is a `[BLOCK_K, BLOCK_N]` tile.

#### 30.4.4 The epilogue, in two column halves

```python
    # EPILOGUE  C = alpha*acc + beta*C_old, done in two column halves (lo = cols 0..BN/2-1, hi = the rest).
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2)), (0, 2, 1)))
    for h in tl.static_range(2):
        part = lo if h == 0 else hi
        rn_h = pid_n * BLOCK_N + h * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        c_ptrs = c + rm[:, None] * N + rn_h[None, :]
        c_mask = row_ok & (rn_h < N)[None, :]                # the C element exists
        out = alpha * part
        if not BETA_IS_ZERO:
            out += beta * tl.load(c_ptrs, mask=c_mask, other=0.0).to(tl.float32)     # + beta * C_old
        tl.store(c_ptrs, out.to(tl.float16), mask=c_mask)    # rounded to fp16 once, at the end
```

Why halves is explained with measurements in section 31.5. What `acc` is and how it is used is explained in
section 33.

### 30.5 `solve()` and `pick_cfg()`

```python
def pick_cfg(M, N, device):
    """The biggest tile in CONFIGS that fits in shared memory and still gives >= half the SMs a program."""
    props = torch.cuda.get_device_properties(device)
    for cfg in CONFIGS:
        block_m, block_n, block_k, _, num_stages = cfg
        smem = num_stages * (block_m + block_n) * block_k * 2           # bytes of fp16 tiles in flight
        if smem <= props.shared_memory_per_block_optin and \
                triton.cdiv(M, block_m) * triton.cdiv(N, block_n) >= props.multi_processor_count // 2:
            break
    return cfg                                                          # no break: the last (smallest) config

def solve(a, b, c, M, N, K, alpha, beta, cfg=None, debug=False, counters=None):
    block_m, block_n, block_k, num_warps, num_stages = cfg or pick_cfg(M, N, a.device)
    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m))        # x = column tiles, y = row tiles
    return gemm_kernel[grid](
        a, b, c, M, N, K, alpha, beta, c if counters is None else counters,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, BETA_IS_ZERO=(beta == 0.0),
        ALIGN8=(K % 8 == 0 and N % 8 == 0), DEBUG=debug, COUNT=counters is not None,
        num_warps=num_warps, num_stages=num_stages)
```

A config is a tuple `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)` and the list is
`CONFIGS = [(256, 256, 64, 8, 3), (128, 256, 64, 8, 4), (128, 64, 64, 4, 4)]`, biggest tile first. The rule is:
take the first config whose tiles fit in shared memory and which gives at least half the SMs a program. If none
qualifies, the loop ends without `break` and the last (smallest) config is used. A GB200 has 148 SMs, so "half"
is 74 programs. Examples:

| M x N | tiles with 256x256 | tiles with 128x256 | tiles with 128x64 | picked |
|---|---|---|---|---|
| 256 x 256 | 1 | 2 | 8 | 128x64 (last, nothing reaches 74) |
| 1024 x 1024 | 16 | 32 | 128 | 128x64 (last) |
| 2048 x 2048 | 64 (too few) | 128 (>= 74) | 512 | 128x256 |
| 3072 x 3072 | 144 (>= 74) | 288 | 1152 | 256x256 |
| 4096 x 4096 | 256 | 512 | 2048 | 256x256 |
| 4096 x 128 | 16 | 32 | 64 | 128x64 (last) |

`solve` returns the compiled kernel object, so the perf mode can read `n_regs`, `n_spills` and the shared memory
size from it without any wrapper function.

### 30.6 The 8 perf counters

The kernel keeps 8 software tallies in an `int64[8]` tensor, filled with atomic adds (one per counter per
program) when `COUNT=True`. The `test` mode checks every counter against a model computed from `M, N, K` alone.

| # | Counter | Meaning | Model (from M, N, K and the block sizes) |
|---|---|---|---|
| 0 | programs | number of tiles of C | cdiv(M,BM) * cdiv(N,BN) |
| 1 | k steps | total trips through the K loop, all programs | programs * cdiv(K,BK) |
| 2 | A loaded | real elements of A loaded (padding not counted) | M * K * cdiv(N,BN)  (every column tile re-reads all of A) |
| 3 | B loaded | real elements of B loaded | K * N * cdiv(M,BM)  (every row tile re-reads all of B) |
| 4 | MACs executed | what `tl.dot` really computes, padding included | k steps * BM * BN * BK |
| 5 | useful MACs | what the problem needs | M * N * K |
| 6 | C read | elements of old C read | 0 if beta == 0, else M * N |
| 7 | C stored | elements of C written | M * N |

Derived numbers printed by `perf`:

```
 tile efficiency = useful MACs / MACs executed                1.0 means no padding at all
 reuse           = 2 * useful MACs / bytes moved              bytes moved = 2 * (A loaded + B loaded + C read + C stored)
 A re-read x     = A loaded / (M * K)        B re-read x = B loaded / (K * N)
```

Worked example 1, the debug case (M = N = K = 2, tile 4x4x4, beta = 0):

```
 programs 1, k steps 1, A loaded 4, B loaded 4, MACs executed 64 (4*4*4), useful MACs 8 (2*2*2),
 C read 0, C stored 4        -> tile efficiency 8 / 64 = 0.125
```

Worked example 2, a measured line, M = N = K = 4096 with the 256x256x64 tile (beta = 0.5):

```
 programs 256 (16 x 16), k steps 16384 (256 * 64), A loaded 268,435,456 (= 4096*4096*16),
 B loaded 268,435,456, MACs executed = useful MACs = 68,719,476,736, C read = C stored = 16,777,216
 tile efficiency 1.000   reuse 120 FLOP/byte   A re-read x16.0   B re-read x16.0
```

Worked example 3, padding made visible, M = 4000, N = 3000, K = 2000 with the same tile:

```
 programs 192 (16 x 12), k steps 6144 (192 * 32, because ceil(2000 / 64) = 32),
 MACs executed 25,769,803,776 (6144 * 256*256*64), useful MACs 24,000,000,000
 tile efficiency 24.0e9 / 25.77e9 = 0.931       -> 7% of the multiply-adds are work on padding
```

### 30.7 The three modes

#### Mode debug (CPU, Triton interpreter)

Three tiny cases, with values small enough to follow by hand. The kernel prints whole tensors with
`tl.device_print`. Case 1 is the worked example (A = [[1,2],[3,4]], B = [[5,6],[7,8]], tile 4x4x4). The real
output:

```
 ==== program pid_m: [0]   pid_n: [0]
   rows rm            : [0 1 2 3]          cols rn : [0 1 2 3]
   step k0            : [0]
     A tile           : [[1. 2. 0. 0.]     B tile : [[5. 6. 0. 0.]
                         [3. 4. 0. 0.]            [7. 8. 0. 0.]
                         [0. 0. 0. 0.]            [0. 0. 0. 0.]
                         [0. 0. 0. 0.]]           [0. 0. 0. 0.]]
     acc so far       : [[19. 22.  0.  0.]
                         [43. 50.  0.  0.]
                         [ 0.  0.  0.  0.]
                         [ 0.  0.  0.  0.]]
 C = [[19.0, 22.0], [43.0, 50.0]]   reference [[19.0, 22.0], [43.0, 50.0]]   OK
```

| Debug case | Shape and tile | What it shows |
|---|---|---|
| 1 | 2x2x2, tile 4x4x4, one program | masked-out zeros fill the unused part of every tile |
| 2 | 3x4x5, tile 2x2x2, alpha 2, beta 0.5 | 2x2 programs, 3 k steps each, ragged in every dimension, a program whose row 3 does not exist |
| 3 | 4x4x4, tile 4x4x4, beta 1, A = diag(1,2,3,4) | `beta != 0` reads old C: C = C_old + A@B |

Each debug case also compares C with a float64 reference and the counters with the model.

#### Mode test (GPU, 590 cases)

```
 23 shapes x 5 (alpha, beta) pairs x 5 block configs   = 575 exact cases
 3 random-normal shapes x 5 configs                    =  15 tolerance cases
                                                         ---
                                                         590
```

| Check | How |
|---|---|
| exact result | inputs are in {-1, 0, 1} and alpha, beta are dyadic (1, 2, 0.5, -1, 0), so every sum is exact; compare with float64 rounded to half using `torch.equal` (no tolerance) |
| no write past C | C lives inside a buffer with 64 extra NaN elements after it; they must still all be NaN |
| `beta == 0` must not read C | C is pre-filled with NaN; if the kernel read it, `0 * NaN` would leak NaN into the result |
| counters | all 8 compared with `expected_counters(M, N, K, beta, cfg)` |
| random normal data | `torch.randn` fp16, tolerance 2e-3 relative + 2e-2 absolute, the way a real checker would compare |

The 23 shapes include the LeetGPU minimum 16, exact multiples, ragged in each dimension alone and together,
K or N not a multiple of 4 (the CUDA version crashed on those), 1x1x1, thin and tall, and several with K and N
multiples of 8 but not of 16 (the fast path of section 31.3).

Do the tests have teeth? Mutation check: three deliberate breakages of one line each, each run through `test`:

| Mutant (one line changed) | Result |
|---|---|
| the C store ignores the mask (writes past C) | caught (the random-normal cases fail with errors above 14) |
| `beta == 0` still reads C | 230 of 590 cases fail |
| the A tile ignores the `k < K` mask | 125 of 590 cases fail |

#### Mode perf (GPU)

For each of 10 shapes: the auto-picked config at beta 0 and at beta 0.5, then a sweep of other configs at
beta 0.5. Each line gives ms, TFLOP/s, percent of cuBLAS (`torch.addmm` writing into a preallocated output, so
the allocation is not timed), registers, spills and shared memory from the compiled kernel, and correctness
against cuBLAS. The counters of the auto pick follow, with tile efficiency, reuse and the re-read factors.

### 30.8 How to run

```
/home/jupyter/envs/jeff_triton/bin/python gemm_v0.py debug      # 3 cases, whole tensors printed, CPU only
/home/jupyter/envs/jeff_triton/bin/python gemm_v0.py test       # 590 cases, about 25 seconds
/home/jupyter/envs/jeff_triton/bin/python gemm_v0.py perf       # about 15 seconds
/home/jupyter/envs/jeff_triton/bin/python gemm_v0.py all        # the three above, one process each
```

(Use the tl.dot version of the file from section 30.2; the commands are the same for the plain version, with its
file name.)

---

## 31. Making the tl.dot version fast

The old 105-line file of section 15 ran at 667 TFLOP/s at 4096 x 4096 x 4096 with a 64x64x64 tile. The final
rewrite runs at about 1150 to 1200 TFLOP/s with beta = 0. Every step below was measured on the GB200 (Triton 3.8.0,
PyTorch 2.14), in scratch scripts, before it went into the file. Timings vary from run to run, and cuBLAS itself
varied between about 1245 and 1745 TFLOP/s at 4096^3 across all my runs, so percentages are approximate.

### 31.1 The starting point: one tile size is not enough

The first sweep (beta 0.5) over tile sizes, TFLOP/s:

| Config (BM, BN, BK, warps, stages) | 4096^3 | 4000 x 3000 x 2000 |
|---|---|---|
| 64, 64, 64, 4, 3 | 610 | 141 |
| 128, 64, 64, 4, 3 | 742 | 271 |
| 128, 128, 32, 4, 3 | 576 | 203 |
| 128, 128, 64, 8, 3 | 604 | 223 |
| 128, 128, 64, 4, 3 | 852 | 202 |
| 128, 256, 64, 8, 3 | 850 | 207 |
| 256, 128, 64, 8, 3 | 788 | 255 |
| 128, 128, 128, 8, 2 | 510 | 194 |
| cuBLAS | 1245 | 966 |

Two things stood out: the ragged shape was 3 to 6 times slower than the square one for every config, and the
best square config reached only 68 percent of cuBLAS.

### 31.2 Finding the slow shape: the alignment problem

To find out which part of 4000 x 3000 x 2000 was slow, each dimension was made ragged alone (config
128x128x64, 4 warps, 3 stages):

| Shape | TFLOP/s | Spilled registers |
|---|---|---|
| 4096 x 4096 x 4096 | 858 | 28 |
| 4096 x 4096 x 2000 (K ragged, K divisible by 16) | 694 | 28 |
| 4000 x 4096 x 4096 (M ragged) | 816 | 28 |
| 4096 x 3000 x 4096 (N = 3000, not divisible by 16) | 261 | 512 |
| 4000 x 3000 x 2000 | 205 | 512 |

Ragged M and ragged K were fine. The slow case was N = 3000, which is divisible by 8 but not by 16. A sweep of
square sizes with the PTX (the intermediate GPU assembly) inspected showed the mechanism:

| Size S (M = N = K) | TFLOP/s | Spills | `cp.async` instructions | Global load instruction |
|---|---|---|---|---|
| 1024 (divisible by 16) | 127 | 28 | 75 | `ld.global.v4.b32` (16 bytes at once) |
| 1008 (divisible by 16) | 109 | 28 | 75 | `ld.global.v4.b32` |
| 1000 | 21.5 | 410 | 0 | `ld.global.b16` (2 bytes at a time) |
| 1016 (divisible by 8 only) | 22.7 | 410 | 0 | `ld.global.b16` |
| 1001 | 21.7 | 410 | 0 | `ld.global.b16` |

Explanation, consistent with the evidence: Triton can only issue a fast 16-byte load (and the asynchronous
`cp.async` copies that feed the tensor cores) when it can prove that every row of A and B starts on a 16-byte
boundary. A kernel argument that is divisible by 16 gets that proof for free ("argument specialization"). When
K or N is not divisible by 16 Triton knows nothing, falls back to scalar 2-byte loads, loses the asynchronous
pipeline, and spills hundreds of registers. That is a 5x slowdown.

### 31.3 What did not work and what did

Things tried at size 1000 that did NOT change the generated code (still `ld.global.b16`, still 0 `cp.async`):

| Attempt | Result |
|---|---|
| `K = tl.multiple_of(K, 8)` and the same for N | no change (22 TFLOP/s before and after) |
| `tl.multiple_of(rm[:, None] * K, [8, 8])` on the offset tensors | 23.7 to 37.9 TFLOP/s, spills gone, but still scalar loads |
| the same plus `tl.max_contiguous` on the final offsets | 38.0 TFLOP/s, still scalar loads |
| removing every mask (only valid when everything divides) | 40.3 TFLOP/s, still scalar loads, so the mask is not the blocker |
| `tl.assume(K % 8 == 0)`, `tl.assume(N % 8 == 0)` | no change (25.5 TFLOP/s) |
| `tl.assume(K % 16 == 0)`, `tl.assume(N % 16 == 0)` | no change (25.5 TFLOP/s) |

What worked: rewrite the value in a form the compiler's alignment analysis understands.

```python
if ALIGN8:                 # ALIGN8 = (K % 8 == 0 and N % 8 == 0), decided in solve()
    K = K // 8 * 8         # same value, but the compiler now sees "something times 8"
    N = N // 8 * 8
```

| Shape | Without the trick | With the trick | `cp.async` count |
|---|---|---|---|
| 1000^3 | 25.2 TFLOP/s, 92 spills | 120.7 TFLOP/s, 0 spills | 0 -> 75 |
| 1016^3 | 26.0 | 124.2 | 0 -> 75 |
| 1024^3 (already divisible by 16) | 136.6 | 138.1 | 75 -> 75 |
| 4096 x 4000 x 4000 | 825.9 | 831.2 | 75 -> 75 |

Why it works is an inference, not something I verified by reading the compiler: the analysis knows the product of
an unknown value and a constant 8 is a multiple of 8, while it ignores the explicit hint calls. The trick is only
legal when K and N really are multiples of 8, because only then does every row start on a 16-byte boundary (a row
of A starts at element row * K, a row of B at row * N, each element is 2 bytes). That is why `solve()` passes
`ALIGN8=(K % 8 == 0 and N % 8 == 0)`. When it is false the scalar path stays correct but slow (about 28
TFLOP/s at 1001 x 999 x 1003). The code also assumes `a`, `b`, `c` themselves start 16-byte aligned, which
PyTorch allocations do.

### 31.4 Choosing the tile size

For each square size the best of 11 configs (beta 0, no C read), TFLOP/s:

| Size | cuBLAS | Best config | Best | 128x128x64, 4 warps, 3 stages |
|---|---|---|---|---|
| 512 | 32 | 64, 64, 64, 4, 3 | 26 | 24 |
| 1024 | 217 | 128, 64, 64, 4, 4 | 171 | 139 |
| 2048 | 887 | 128, 256, 64, 8, 4 | 741 | 634 |
| 3072 | 1409 | 256, 256, 64, 8, 3 | 1185 | 916 |
| 4096 | 1284 | 256, 256, 64, 8, 3 | 1173 | 896 |

Bigger tiles reuse every loaded byte more (the `reuse` counter: 120 FLOP/byte for 256x256, 62 for 128x128), but
they make fewer programs, so a small matrix cannot fill the GPU. The rule in `pick_cfg` (section 30.5) follows
this table: the biggest tile that still gives half the SMs a program.

Other things tried at 4096^3 with the tl.dot kernel that gave no gain:

| Idea | Result |
|---|---|
| grouped program order (GROUP_M = 8, for L2 reuse) | within 1 to 2 percent of the plain order |
| `tl.range(..., warp_specialize=True)` | within 1 to 2 percent |
| clamping row indices with `% M` instead of masking | only measurable on the K = 2000 shape: 699 vs 694 (the same). On the other shapes my scratch script errored (a bug in how I passed `mask=None`) and I did not retry |

TMA descriptors (the hardware bulk-copy engine) were measured too, with `triton.tools.tensor_descriptor`
(cuBLAS 1437 in that run):

| Config | pointer loads | TMA descriptors |
|---|---|---|
| 128, 256, 64, 8, 3 | 910 | 964 |
| 128, 256, 64, 8, 4 | 969 | 1132 |
| 256, 128, 64, 8, 4 | 897 | 1058 |
| 256, 256, 64, 8, 3 | 1122 | 1238 |
| 128, 256, 64, 4, 4 | 948 | 1127 |

TMA is worth about 10 percent more, but it needs a scratch allocator, descriptor objects, and a separate path for
shapes whose strides are not 16-byte aligned. That is no longer plain Triton, so it was left out.

### 31.5 The epilogue in halves

With a 256x256 tile and `beta != 0`, the whole `acc` tile (256 x 256 fp32) and the loaded C tile were alive at the
same time, and the compiler spilled 628 registers. Splitting the epilogue into two column halves fixed it:

| Config | beta | one piece | two halves | spills (one piece -> halves) |
|---|---|---|---|---|
| 256, 256, 64, 8, 3 | 0 | 1150 | 1150 | 0 -> 0 |
| 256, 256, 64, 8, 3 | 0.5 | 794 | 995 | 628 -> 66 |
| 128, 256, 64, 8, 4 | 0 | 961 | 978 | 0 -> 0 |
| 128, 256, 64, 8, 4 | 0.5 | 898 | 920 | 26 -> 0 |

It never hurt, so it is used for all cases. The three-op trick that cuts `acc` in two:

```
 acc                      [BM, BN]        e.g. [4, 8]
  | tl.reshape(acc, (BM, 2, BN // 2))     [BM, 2, BN/2]    cut the columns into 2 groups of BN/2   [4, 2, 4]
  | tl.permute(..., (0, 2, 1))            [BM, BN/2, 2]    make the group index the LAST axis      [4, 4, 2]
  | tl.split(...)                         two tensors [BM, BN/2]:  lo = columns 0..BN/2-1,  hi = columns BN/2..BN-1
```

`tl.split` only splits a last axis of size 2, which is why the permute is needed. Then `for h in tl.static_range(2)`
handles one half at a time, with its own column indices `rn_h` and its own mask.

### 31.6 Two hardware limits that the tests hit

| Error | Cause | Fix |
|---|---|---|
| `out of resource: shared memory, Required: 262144, Hardware limit: 232448` | the counters summed whole 2-D masks (a 256 x 64 tile of int32) and the reduction needed scratch shared memory on top of the pipeline buffers | the masks are separable (rows times k), so count with two cheap 1-D sums: `real_a += n_rows * n_k`, `real_b += n_k * n_cols` |
| `out of resource: tensor memory, Required: 576, Hardware limit: 512` | for M = N = K = 1 Triton specializes integers equal to 1 and compiled a different kernel, which for the 256x256 tile needed more tensor memory than an SM has | `@triton.jit(do_not_specialize=["M", "N", "K"])`: one compiled kernel for every shape |

`do_not_specialize` has a second benefit: the test run got faster (372 cases took 44 seconds before, 590 cases
took 25 seconds after), because far fewer kernels are compiled (each M, N or K that is 1 or divisible by 16 used
to produce its own variant). The ALIGN8
flag carries the one piece of information that mattered from the specialization.

### 31.7 Final measured results

Auto-picked config, `python gemm_v0.py perf` (tl.dot version), TFLOP/s and percent of cuBLAS in the same run:

| Shape (M x N x K) | Picked config | beta = 0 | beta = 0.5 |
|---|---|---|---|
| 256 x 256 x 256 | 128, 64, 64, 4, 4 | 3.3 (80%) | 3.2 (74%) |
| 1024 x 1024 x 1024 | 128, 64, 64, 4, 4 | 169 (78%) | 145 (69%) |
| 2048 x 2048 x 2048 | 128, 256, 64, 8, 4 | 745 (86%) | 679 (80%) |
| 3072 x 3072 x 3072 | 256, 256, 64, 8, 3 | 1267 (90%) | 988 (77%) |
| 4096 x 4096 x 4096 | 256, 256, 64, 8, 3 | 1148 (84%) | 1018 (83%) |
| 4000 x 3000 x 2000 | 256, 256, 64, 8, 3 | 620 (61%) | 482 (50%) |
| 1000 x 1000 x 1000 | 128, 64, 64, 4, 4 | 138 (71%) | 122 (70%) |
| 4096 x 4096 x 64 | 256, 256, 64, 8, 3 | 119 (68%) | 53 (46%) |
| 4096 x 128 x 4096 | 128, 64, 64, 4, 4 | 137 (51%) | 129 (48%) |
| 1001 x 999 x 1003 (K, N not multiples of 8) | 128, 64, 64, 4, 4 | 29 (47%) | 28 (56%) |

Across the runs I made, the 4096^3 beta = 0 line was between 1148 and 1202 TFLOP/s (84 to 92 percent of cuBLAS,
depending on how fast cuBLAS ran that time).

Where it is still weak, and what is known about why:

| Shape | Observation | Explanation |
|---|---|---|
| 4000 x 3000 x 2000 | 128x128 and 128x256 tiles reach 543 TFLOP/s, the auto pick (256x256) 484 to 620 | hypothesis, not confirmed: 192 tiles on 148 SMs is 1.3 waves, so most of a second wave is wasted; 128x256 gives 384 tiles |
| 4096 x 4096 x 64 at beta 0.5 | 53 TFLOP/s | K is tiny, so the C read / write epilogue dominates; smaller tiles were faster (77 for 128x128) |
| 4096 x 128 x 4096 | 130 to 137 TFLOP/s | N = 128 gives too few tiles to fill the GPU |
| 1001 x 999 x 1003 | 28 TFLOP/s | misaligned rows: scalar loads are the only legal choice |

A rule that fixes the first row would need a cost model (waves times tile cost); it was not written, to keep
`pick_cfg` simple.

### 31.8 The speed journey in one table

| Step | 4096^3 TFLOP/s (beta 0) | Change |
|---|---|---|
| old 105-line file, 64x64x64 tile | 667 | section 15 version |
| 128x128x64, 4 warps, 3 stages | about 850 | bigger tile |
| 128x256x64, 8 warps, 4 stages | about 900 to 970 | more stages |
| 256x256x64, 8 warps, 3 stages, epilogue in halves | 1148 to 1202 | biggest tile; halves avoid the spills at beta != 0 |
| (alignment trick) | same at 4096, 5x at 1000 | `K // 8 * 8` |
| TMA (not adopted) | about 1238 | not plain Triton |
| cuBLAS | about 1245 to 1440 | reference (varies between runs) |

---

## 32. The plain version: GEMM without tl.dot

You then asked for the same file again, with one extra rule: do not use `tl.dot(a_tile, b_tile, acc)`; write the
matmul with plain Triton and Python. This section is that file (committed as `gemm_v1.py`, commit `2ccfb06`, see
section 30.2). Everything outside the multiply is the same as in section 30: the tiles, the masks, fp32
accumulation, the epilogue, the counters, the three modes.

### 32.1 What changes and what does not

| Part | tl.dot version (section 30) | plain version (this section) |
|---|---|---|
| matmul inside the K loop | `acc = tl.dot(a_tile, b_tile, acc)` (tensor cores) | broadcast multiply, `tl.sum`, `acc += chunk_sum` (ordinary FP32 cores) |
| tile | 256x256x64 for large sizes, picked by `pick_cfg` | one fixed `(64, 64, 16, 4 warps, 3 stages)` |
| `pick_cfg` | yes | no, not needed |
| epilogue | two column halves | one piece (the tile is small, nothing spills) |
| counters | MACs | FMAs (same formulas) |
| ALIGN8 trick, `do_not_specialize` | yes | yes |
| speed at 4096^3 | 1150 to 1200 TFLOP/s | about 45 TFLOP/s |

### 32.2 The math written out, and the literal version that is too slow

A matrix product is a sum of outer products (section 4):

```
 A x B = sum over k of ( column k of A )  (x)  ( row k of B )       (x) = every element times every element
```

The CUDA kernel does one outer product per `k`. Written literally in Triton that is:

```python
for k in range(0, K):
    a_col = tl.load(a + rm * K + k, mask=rm < M, other=0.0)    # [BM, 1]  column k of A
    b_row = tl.load(b + k * N + rn, mask=rn < N, other=0.0)    # [1, BN]  row k of B
    acc += a_col * b_row                                       # [BM, BN] one outer product
```

It is correct, but it reached only 3 to 9 TFLOP/s, because every step is two tiny strided loads (a column of A is
K elements apart in memory) and a layout shuffle to broadcast them. Measured (TFLOP/s at 1024^3 and 2048^3; torch's
own fp32 matmul on the same cores gave 45.8 and 58.0):

| Literal outer-product loop | 1024^3 | 2048^3 |
|---|---|---|
| tile 32x32, 4 warps | 5.1 | 6.9 |
| tile 64x64, 4 warps | 3.9 | 4.9 |
| tile 64x64, 8 warps | 3.1 | 3.9 |
| tile 128x64, 8 warps | 3.7 | 4.7 |
| tile 128x128, 8 warps | 1.7 | 3.7 |
| tile 128x128, 16 warps | 2.6 | 5.7 |
| tile 64x64, 4 warps, unroll 4 | 8.9 | 9.5 |
| tile 64x64, 4 warps, unroll 8 | 8.8 | 9.4 |
| tile 128x128, 8 warps, unroll 8 | 0.3 | 0.5 |

Unrolling helped a little (to about 9) and then collapsed for big tiles. It never got near the fp32 library.

### 32.3 The version that is used: BLOCK_K outer products at once

Instead of one `k` at a time, load a whole chunk of `BLOCK_K` values of `k` and do all its outer products with one
broadcast multiply and one sum:

```python
a_tile = tl.load(...)      # [BM, BK]   a slice of A
b_tile = tl.load(...)      # [BK, BN]   a slice of B
product   = a_tile.to(tl.float32)[:, :, None] * b_tile.to(tl.float32)[None, :, :]    # [BM, BK, BN]
chunk_sum = tl.sum(product, axis=1)        # [BM, BN]   (this replaces tl.dot of the tl.dot version)
acc += chunk_sum
```

Shapes, step by step:

```
 a_tile [BM, BK]                       b_tile [BK, BN]
      | [:, :, None]                        | [None, :, :]
 [BM, BK, 1]                           [1, BK, BN]
            \                          /
             *   (broadcast: both are stretched to [BM, BK, BN])
                 product [BM, BK, BN]       product[m, k, n] = A[m, k] * B[k, n]
                          |
                  tl.sum(axis=1)            add up over k: the middle axis disappears
                          |
                 chunk_sum [BM, BN]
```

Tiny example, BM = BN = BK = 2, A = [[1,2],[3,4]], B = [[5,6],[7,8]]:

```
 product[:, 0, :] = [[1*5, 1*6], [3*5, 3*6]] = [[ 5,  6], [15, 18]]     k = 0: column 0 of A (x) row 0 of B
 product[:, 1, :] = [[2*7, 2*8], [4*7, 4*8]] = [[14, 16], [28, 32]]     k = 1: column 1 of A (x) row 1 of B
 sum over k       = [[ 5+14,  6+16], [15+28, 18+32]] = [[19, 22], [43, 50]]
```

The result is the same as A @ B. It is plain broadcasting and reduction: no tensor cores, no inline assembly, no
helper structure. The price is speed: the same work on the tensor cores is about 25 times faster.

A second example with the real 64x64x16 tile: `product` has 64 * 16 * 64 = 65,536 values per program per chunk,
and `tl.sum(axis=1)` collapses the 16 values of `k` for each of the 64 * 64 outputs.

### 32.4 Choosing the config

The broadcast version at 1024^3 and 2048^3 (TFLOP/s), same fp32 yardstick (45.8 and 58.0):

| (BM x BN x BK, warps) | 1024^3 | 2048^3 |
|---|---|---|
| 32 x 32 x 8, 4 | 21.7 | 24.7 |
| 32 x 32 x 16, 4 | 23.1 | 27.9 |
| 64 x 64 x 4, 4 | 12.1 | 20.7 |
| 64 x 64 x 8, 8 | 19.2 | 31.3 |
| 64 x 32 x 8, 4 | 18.1 | 25.5 |
| 16 x 64 x 16, 4 | 22.2 | 27.1 |

That is 3 to 6 times faster than the literal loop. A wider sweep (up to 288 configs tried: BM in 16..128, BN in
32..128, BK in 4..32, 2 to 8 warps, 1 or 3 stages, skipping tiles whose 3-D product was above 65,536 values; at 2048^3,
only configs that compile and give exact results were ranked) gave a flat top:

| Rank | (BM, BN, BK, warps, stages) | TFLOP/s | Registers | Spills |
|---|---|---|---|---|
| 1 | 64, 64, 16, 4, 3 | 40.7 | 102 | 0 |
| 2 | 64, 128, 8, 2, 3 | 40.2 | 240 | 0 |
| 3 | 128, 32, 8, 4, 3 | 40.1 | 78 | 0 |
| 4 | 32, 64, 32, 2, 3 | 39.9 | 96 | 0 |
| 5 | 64, 32, 8, 2, 3 | 39.8 | 72 | 0 |
| 6 | 32, 128, 16, 4, 3 | 39.4 | 96 | 2 |
| 7 | 128, 64, 8, 4, 3 | 39.3 | 122 | 0 |
| 8 | 64, 64, 8, 2, 3 | 39.1 | 120 | 0 |
| 10 | 64, 64, 16, 8, 1 | 37.8 | 64 | 2 |
| 12 | 128, 64, 8, 4, 1 | 37.6 | 120 | 0 |

Observations: many configs are within 5 percent of the best, so there is no `pick_cfg` here and one default is
used; 3 pipeline stages beat 1 stage by about 8 percent (the loads of the next chunk overlap the math of this
one); and big tiles are bad (the 3-D `product` is a large intermediate), for example a 128x128x8 tile with 8 warps
measured 10.3 TFLOP/s at 1001 x 999 x 1003 while the default gave about 25 there.

Default config across shapes, with and without the ALIGN8 trick (`A` = with, `n` = without; torch fp32 for scale):

| Shape | with ALIGN8 | without | torch fp32 |
|---|---|---|---|
| 256^3 | 2.0 | 1.5 | 2.3 |
| 1024^3 | 29.0 | 27.0 | 45.9 |
| 2048^3 | 40.3 | 39.8 | 57.9 |
| 4096^3 | 44.5 | 43.4 | 66.1 |
| 1000^3 | 26.9 | 24.8 | 43.7 |
| 4000 x 3000 x 2000 | 42.9 | 41.8 | 65.0 |
| 4096 x 128 x 4096 | 25.5 | 15.7 | 36.6 |
| 1001 x 999 x 1003 (not allowed) | - | 24.5 | 43.4 |

So the trick is worth a few percent on squares but 60 percent on a thin matrix (N = 128), and it costs two lines.
(The tl.dot version has the long story, section 31.3.)

### 32.5 Final measured results

`python <plain file> perf`, default config (64, 64, 16, 4 warps, 3 stages), compared with cuBLAS fp32 (`torch.addmm`
on fp32 copies, the fair rival on the same CUDA cores). The header of each shape also shows cuBLAS fp16 on tensor
cores for scale.

| Shape | beta = 0: TFLOP/s (% of cuBLAS fp32) | beta = 0.5: TFLOP/s (%) | cuBLAS fp16 tensor cores |
|---|---|---|---|
| 256 x 256 x 256 | 2.0 (85%) | 2.1 (121%) | 3 |
| 1024 x 1024 x 1024 | 28.9 (64%) | 28.8 (74%) | 196 |
| 2048 x 2048 x 2048 | 41.3 (71%) | 41.1 (74%) | 854 |
| 3072 x 3072 x 3072 | 42.5 (64%) | 42.4 (66%) | 1321 |
| 4096 x 4096 x 4096 | 44.8 (68%) | 44.8 (69%) | 1301 |
| 4000 x 3000 x 2000 | 42.9 (66%) | 43.1 (70%) | 980 |
| 1000 x 1000 x 1000 | 27.0 (62%) | 26.9 (77%) | 167 |
| 4096 x 4096 x 64 | 34.7 (95%) | 33.4 (143%) | 118 |
| 4096 x 128 x 4096 | 25.6 (71%) | 25.5 (73%) | 265 |
| 1001 x 999 x 1003 (K, N not multiples of 8) | 24.5 (57%) | 24.6 (72%) | 50 |

The percentages above 100 are small shapes where the fp32 library is itself slow at that beta, not a sign that the
Triton kernel beats it in general. The plain version is about 65 to 70 percent of cuBLAS fp32 on large shapes, about
three times the 15.5 TFLOP/s of the CUDA kernel of section 14, and about 25 times slower than the tl.dot version.

Counters of the default config at 4096^3 (beta 0.5), all matching the model:

```
 programs 4096 (64 x 64), k chunks 1,048,576 (4096 * 256), A loaded 1,073,741,824 (= 4096*4096*64),
 B loaded 1,073,741,824, FMAs executed = useful FMAs = 68,719,476,736, C read = C stored = 16,777,216
 tile efficiency 1.000   reuse 32 FLOP/byte   A re-read x64.0   B re-read x64.0
```

Compare with the tl.dot version's 256x256 tile (section 30.6): reuse 32 instead of 120 FLOP/byte and every A and B
element loaded 64 times instead of 16. Small tiles mean more global traffic. That is a price paid for keeping the
`product` intermediate small.

### 32.6 One numerical difference from the CUDA kernel

The CUDA kernel adds the terms `k = 0, 1, 2, ...` strictly in order. Here `tl.sum` adds the 16 products of one chunk
in its own order, and the chunk total is then added to `acc`.

```
 CUDA:    ((((p0 + p1) + p2) + p3) + ...)                    one long chain
 plain:   acc = acc + (p0 + p1 + ... + p15)  per chunk        a chunk total first, then added
```

The two orders give the same value up to fp32 rounding. Every fp16 x fp16 product is exact in fp32, and the tests
use small integers, where every partial sum is exact too, so the tests compare bit for bit. With random data
the difference is at the level of fp32 rounding, far below what the fp16 output can show.

### 32.7 Tests of the plain version

| Mode | Result |
|---|---|
| debug | 3 cases, all pass; the trace prints the A tile, the B tile, the `chunk sum` and `acc so far` for every chunk |
| test | 590 cases (23 shapes x 5 alpha/beta pairs x 5 configs, plus 15 random-normal), all pass; configs `(16,16,16,4,1)`, `(32,32,8,4,2)`, the default, `(128,64,8,4,3)`, `(64,32,4,2,3)` |
| perf | 10 shapes, all correct against cuBLAS fp32, all counters match the model |

Mutation check (each is one changed line, run through `test`):

| Mutant | Cases failed of 590 |
|---|---|
| the C store ignores the mask | 494 |
| `beta == 0` still reads C | 230 |
| the A tile ignores the `k < K` mask | 90 |
| the chunk sum is multiplied by 1.001 (a 0.1 percent error) | 339 |

All four are caught, including the tiny scaling error, because the exact tests compare bit for bit.

### 32.8 What was not done

- A hand-written FMA loop over shared-memory tiles like the CUDA kernel: Triton has no handle on shared memory, so
  that cannot be written in Triton.
- Any use of `tl.dot`: that is the tl.dot version.
- A lookup of the best config per shape: the sweep showed a flat top, so one default is used.

---

---

## 33. What is acc, and how is it used?

You were lost on `acc`. This section explains it from scratch, using the code you quoted from the plain version.
(In the tl.dot version `acc` plays the same role: the only difference is that
`acc = tl.dot(a_tile, b_tile, acc)` replaces the three lines `product`, `chunk_sum`, `acc += chunk_sum`.)

### 33.1 The one-sentence answer

`acc` is the running total of one tile of C, kept in fp32 registers while the loop walks along K. It starts at
zero and receives one chunk's contribution per loop step. After the loop it holds A @ B for the tile, and the
epilogue turns it into the final C.

```
 acc = "the answer so far, for MY tile of C"          (acc is short for accumulator)
```

### 33.2 Why a running total is needed at all

C[m][n] is a sum of K terms. K can be 4096, but one loop step only handles `BLOCK_K` of them (16 in the plain
version, 64 in the tl.dot version).

```
 C[m][n] = A[m][0]*B[0][n] + A[m][1]*B[1][n] + ... + A[m][K-1]*B[K-1][n]
           \______________ chunk 0 ______________/ \____ chunk 1 ____/ ...
                   (k = 0..15)                        (k = 16..31)
```

No single step can see all K terms, so every step computes its piece and adds it into `acc`:

```
 step 0:  acc = 0      + chunk0_sum   -> acc holds the terms k = 0..15
 step 1:  acc = acc    + chunk1_sum   -> acc holds the terms k = 0..31
 step 2:  acc = acc    + chunk2_sum   -> acc holds the terms k = 0..47
   ...
 last:    acc holds ALL K terms  ==  (A @ B) for this tile
```

### 33.3 The three phases of acc

```
   PHASE 1: BORN             PHASE 2: GROWS (inside the K loop)        PHASE 3: CONSUMED
 +--------------------+   +----------------------------------------+   +---------------------------+
 | acc = tl.zeros(    |   | for k0 in range(0, K, BLOCK_K):        |   | out = alpha * acc         |
 |   (BM, BN), fp32)  |-->|     load a_tile, b_tile                |-->| out += beta * C_old       |
 |                    |   |     product   = a (x) b  [BM,BK,BN]    |   | store(out.to(fp16))       |
 | all zeros          |   |     chunk_sum = sum(product, axis=1)   |   |                           |
 |                    |   |     acc += chunk_sum   <-- ONLY write  |   | acc is not used again     |
 +--------------------+   +----------------------------------------+   +---------------------------+
```

The code of the three phases, as you quoted it:

```python
# phase 1
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)     # CUDA: float sum[8][8] per thread; here the WHOLE tile

# phase 2, inside "for k0 in range(0, K, BLOCK_K):"
product = a_tile.to(tl.float32)[:, :, None] * b_tile.to(tl.float32)[None, :, :]    # [BM, BK, BN]
chunk_sum = tl.sum(product, axis=1)                      # [BM, BN]   (this replaces tl.dot of the tl.dot version)
acc += chunk_sum

# phase 3
out = alpha * acc
if not BETA_IS_ZERO:
    out += beta * tl.load(c_ptrs, mask=c_mask, other=0.0).to(tl.float32)     # + beta * C_old
tl.store(c_ptrs, out.to(tl.float16), mask=c_mask)        # rounded to fp16 once, at the end
```

Nothing is written to global memory until phase 3, so the loop never reads or writes C.

### 33.4 Phase 2 in detail: the shapes

```
 a_tile [BM, BK]        b_tile [BK, BN]
      |                     |
 [:, :, None]           [None, :, :]
      |                     |
 [BM, BK, 1]     x      [1, BK, BN]     (broadcast: each is stretched to [BM, BK, BN])
              \         /
               product [BM, BK, BN]       product[m, k, n] = A[m, k] * B[k, n]
                    |
             tl.sum(axis=1)               add up over k (the middle axis disappears)
                    |
              chunk_sum [BM, BN]          this chunk's contribution to every C element of the tile
                    |
               acc += ...                 [BM, BN] += [BM, BN]: the same shape, so it fits exactly
```

`acc` has shape `[BM, BN]` because it is the tile of C. One `acc[m][n]` is the running sum for one C element.

### 33.5 A real example, step by step (from the debug trace)

This is debug case 2: M = 3, N = 4, K = 5, tile 2x2x2, alpha = 2, beta = 0.5. Follow the program
`pid_m = 0, pid_n = 0`, which owns C rows 0 and 1 and columns 0 and 1. Its K loop has 3 chunks, because K = 5
and BK = 2.

```
 A rows 0-1:  [ 1  0 | 2 -1 | 1 ]        B cols 0-1:   k=0: [ 1  0 ]
              [ 0  1 | 1  2 |-1 ]                      k=1: [ 0  1 ]
               chunk0 chunk1 chunk2                     ---------
              (k=0,1)(k=2,3)(k=4,pad)                  k=2: [ 1  1 ]
                                                       k=3: [ 2  0 ]
                                                        ---------
                                                       k=4: [ 0  1 ]
                                                       k=5: pad (masked, zeros)
```

```
 acc = [[0, 0],
        [0, 0]]                                    <- born

 chunk 0 (k=0,1)
   A tile [[1, 0],        B tile [[1, 0],
           [0, 1]]                [0, 1]]
   chunk_sum = [[1, 0],
                [0, 1]]
   acc       = [[1, 0],
                [0, 1]]

 chunk 1 (k=2,3)
   A tile [[ 2,-1],       B tile [[1, 1],
           [ 1, 2]]               [2, 0]]
   product[0,:,:] = [[2*1, 2*1], [-1*2, -1*0]] = [[ 2, 2], [-2, 0]]     (row m = 0)
   product[1,:,:] = [[1*1, 1*1], [ 2*2,  2*0]] = [[ 1, 1], [ 4, 0]]     (row m = 1)
   chunk_sum = sum over k = [[2-2, 2+0],      = [[0, 2],
                             [1+4, 1+0]]         [5, 1]]
   acc       = old acc + chunk_sum = [[1+0, 0+2],   = [[1, 2],
                                      [0+5, 1+1]]      [5, 2]]

 chunk 2 (k=4; k=5 is past K, masked to 0)
   A tile [[ 1, 0],       B tile [[0, 1],
           [-1, 0]]               [0, 0]]
   chunk_sum = [[0,  1],
                [0, -1]]
   acc       = [[1+0, 2+1],   = [[1, 3],
                [5+0, 2-1]]      [5, 1]]                  <- FINAL acc = (A @ B) for this tile
```

These match the `acc so far` lines that the debug mode prints: `[[1,0],[0,1]]`, then `[[1,2],[5,2]]`, then
`[[1,3],[5,1]]`.

Sanity check of one element by hand: `acc[0][1] = (row 0 of A) . (column 1 of B) = 1*0 + 0*1 + 2*1 + (-1)*0 + 1*1 = 3`.

### 33.6 Phase 3: how acc becomes C

Continue the example with alpha = 2, beta = 0.5. This program's old C is `[[2, 4], [1, 3]]` (rows 0-1, columns 0-1
of the C_old in debug case 2).

```
 acc            = [[1, 3],          alpha*acc = [[ 2, 6],
                   [5, 1]]                       [10, 2]]

 beta * C_old   = 0.5 * [[2, 4],  = [[1.0, 2.0],
                         [1, 3]]     [0.5, 1.5]]

 out = alpha*acc + beta*C_old = [[ 3.0,  8.0],
                                 [10.5,  3.5]]        -> stored to C as fp16
```

That matches the trace, `C tile = [[3, 8], [10.5, 3.5]]`.

### 33.7 Why it is designed this way

| Question | Answer |
|---|---|
| Why fp32 when A, B and C are fp16? | Rounding errors pile up when thousands of terms are added. fp16 has 11 significant bits, so 2048 + 1 = 2049 is not representable and rounds back to 2048: an fp16 accumulator summing 4096 ones would get stuck at 2048. In fp32 it reaches 4096. So everything is added in fp32 and rounded to fp16 once, at the end ("rounded to fp16 once, at the end"). |
| Why not write C directly in each step? | Every step would have to read C, add, and write C back, and the fp16 rounding would happen K / BLOCK_K times. Keeping `acc` in registers gives one write per C element. |
| Why apply alpha and beta after the loop? | `beta * C_old` must be added once. Inside the loop it would be added K / BLOCK_K times. `alpha` could go either way, but multiplying once is cheaper than multiplying every step. |
| Why does `beta == 0` skip the load? | If C holds NaN garbage, `0 * NaN = NaN` would poison the result. When `BETA_IS_ZERO` is true the load is compiled out, so C is never read (the tests check this with NaN in C). |
| Why `acc += chunk_sum` and not `acc = chunk_sum`? | The plus is the whole point. Without it every chunk would overwrite the previous one and only the last `BLOCK_K` values of k would survive. |

### 33.8 How it maps to the CUDA kernel

```
 CUDA (gemm_method_0.cu)                       Triton
 ----------------------------------------      ------------------------------------------
 float sum[8][8]      per thread               acc [BM, BN]        per program (the whole tile)
   = 64 registers, 64 threads                     = 64*64 = 4096 values spread over 128 threads
   an 8x8 patch of C each                         (about 32 registers per thread, chosen by the compiler)
 sum[rm][rn] += reg_a[rm] * reg_b[rn]          acc += tl.sum(a (x) b, axis=1)
   (one k at a time, 64 FMAs)                     (BLOCK_K values of k at a time)
 C = alpha*sum + beta*C_old   per element      out = alpha*acc + beta*C_old   whole tile at once
```

In CUDA each thread owns its own `sum[8][8]` as a private variable. In Triton you write one `acc` for the whole
tile, and the compiler decides which thread holds which elements. That is why the comment says "here the WHOLE
tile". In the tl.dot version with a 256x256 tile, `acc` has 65,536 fp32 values for 256 threads (8 warps), which is
why the epilogue is done in halves (section 31.5).

### 33.9 Flow chart

```
                         start program (pid_m, pid_n)
                                    |
                                    v
                    acc = zeros[BM, BN]  (fp32, in registers)
                                    |
                                    v
                    +------------------------------+
                    |   k0 < K ?                   |<------------------+
                    +------------------------------+                   |
                       | yes                  | no                     |
                       v                      v                        |
        load a_tile [BM,BK], b_tile [BK,BN]   out = alpha * acc        |
        (masked: outside M/N/K reads 0)       if beta != 0:            |
                       |                          out += beta * C_old  |
                       v                      store out as fp16        |
        product   = a (x) b   [BM,BK,BN]      (masked at the edges)    |
        chunk_sum = sum over k [BM,BN]                |                |
                       |                              v                |
                       v                            done               |
                 acc += chunk_sum -------- k0 += BK -------------------+
```

### 33.10 The one thing to remember

> `acc` is a `[BM, BN]` fp32 scratchpad that holds this program's tile of A @ B. It starts at zero, each loop step
> adds one K-chunk's contribution, and after the loop the epilogue turns it into `alpha*acc + beta*C_old` and
> writes it out once.

---

## 34. New terms and what changed compared with sections 15 to 19

### 34.1 New terms from sections 30 to 33

| Term | Meaning |
|---|---|
| program | one instance of a Triton kernel; the Triton name for a CUDA block. It owns one tile of C. |
| `tl.program_id(axis)` | the index of this program along a grid axis (CUDA: `blockIdx`) |
| tile | the `BLOCK_M x BLOCK_N` piece of C that one program computes |
| chunk | `BLOCK_K` consecutive values of `k`, processed in one loop step |
| `acc` | the accumulator: this program's running total of its tile of A @ B, in fp32 registers (section 33) |
| `tl.constexpr` | a value known when the kernel is compiled; different values compile different kernels (`BLOCK_M`, `DEBUG`, `COUNT`, `ALIGN8`, `BETA_IS_ZERO`) |
| mask | a boolean tensor given to `tl.load` / `tl.store`; masked-out loads return `other` (here 0.0) |
| broadcast | stretching a size-1 axis so two tensors of different shapes can be combined element by element |
| `tl.sum(x, axis=1)` | add up along an axis; the axis disappears from the shape |
| `tl.dot` | the tensor-core matrix multiply of two tiles; the tl.dot version uses it, the plain version does not |
| CUDA cores / tensor cores | the ordinary FP32 multiply-add units / the matrix units that do a whole tile product per instruction |
| TFLOP/s | 2 * M * N * K divided by the time, in units of 10^12; a multiply-add counts as 2 FLOPs |
| `ALIGN8` | constexpr flag: K and N are multiples of 8, so every row starts on a 16-byte boundary and wide loads are legal |
| `cp.async` | the GPU instruction that copies global memory to shared memory asynchronously; its presence in the PTX shows the loads are pipelined |
| `ld.global.b16` / `ld.global.v4.b32` | PTX load instructions for 2 bytes / for 16 bytes; seeing `b16` means scalar loads |
| PTX, SASS | PTX is the intermediate GPU assembly Triton emits; SASS is the final machine code (section 25) |
| argument specialization | Triton compiles a separate kernel for integer arguments that are 1 or divisible by 16; `do_not_specialize` turns that off |
| register spill | a variable that does not fit in registers and is kept in slow local memory; the `spills` column of perf |
| tensor memory | a per-SM memory (512 columns) the Blackwell tensor cores keep their accumulators in |
| wave | one round of programs running on all SMs at once; a grid with 1.3 waves wastes most of its second round |
| tile efficiency | useful MACs divided by executed MACs; below 1 means some work was on padding |
| reuse | FLOPs per byte moved between global memory and the tiles; bigger tiles give more |
| canary | known values (NaN here) placed just after C to detect writes past its end |
| mutation test | deliberately breaking one line of the kernel to check that the tests notice |
| TMA | the Tensor Memory Accelerator, a hardware bulk-copy unit; measured at +10 percent but not used |
| plain version / tl.dot version | the two Triton files of this document (section 30.2) |

### 34.2 What sections 30 to 33 change in the earlier sections

| Earlier statement | Now |
|---|---|
| section 15: Triton file of 105 lines, 39 cases, `test` and `perf` only | replaced by the one-file version of section 30: about 356 lines, `debug`, `test`, `perf`, `all`, 590 cases, 8 counters |
| sections 15 and 16: Triton reaches 667 TFLOP/s at 4096^3, about 38 percent of cuBLAS, so about 43 times the CUDA kernel | the tl.dot version reaches 1150 to 1200 TFLOP/s with beta = 0 (84 to 92 percent of cuBLAS), about 75 times the CUDA kernel's 15.5 |
| section 16: the gap is "probably tensor cores versus CUDA cores" | confirmed in the other direction by section 32: the plain version, which uses no tensor cores, reaches 45 TFLOP/s, about 3 times the CUDA kernel and about 25 times slower than the tl.dot version |
| section 18 / 19: "Triton tuning: bigger tiles, num_warps, num_stages, grouped program ids, autotune" is a to-do | done by hand in section 31: bigger tiles (256x256), warps and stages, the epilogue in halves, the alignment trick; grouped ids and warp specialization gave nothing; `triton.autotune` was not used |
| section 19: the usual one-file harness (debug, tests, counters, cuBLAS timing) is a to-do | done for Triton (sections 30 and 32); still to do for CUDA |
| section 15.6: `beta == 0` does not read C | unchanged and now tested with NaN in C |

### 34.3 What is still not done

- Apply the fix to your `gemm_method_0.cu` (it still has the hang bug; only `gemm_method_0_fixed.cu` has the fix).
- The cleaned-up CUDA version and its one-file harness (debug, tests, counters, timing against cuBLAS).
- A tensor-core CUDA kernel (`wmma` / `mma`) to close the gap to cuBLAS.
- A pick rule for odd shapes such as 4000 x 3000 x 2000, which is 10 to 20 percent off the best tile; it would need a
  cost model (waves times tile cost). The explanation in section 31.7 is a hypothesis.
- TMA descriptors for the last 10 percent (not plain Triton).
- Sections 15, 16, 18 and 19 still describe the old state; this section lists the differences instead of
  rewriting them.
- The numbers were measured on one GB200 (CUDA 13.0, Triton 3.8.0, PyTorch 2.14). The tile choice and the
  `pick_cfg` limits (148 SMs, shared memory per block) are specific to it; on another GPU the sweep should be rerun.
- I did not read the LeetGPU page; the problem statement is inferred from the `solve` signature.

---

## 35. Bringing the last session back, again

You asked again to "bring back the last session". This time I checked git first and used memory second, so
the table below is what git showed, not only what I remembered.

### 35.1 What git showed

| Commit | What it did |
|---|---|
| `5956e6f` | `gemm_v0.md`: added sections 30 to 34 (about 1,057 lines): the `tl.dot` version, the speed work, the plain version, "what is `acc`?", and the glossary |
| `2ccfb06` | added the plain Triton GEMM without `tl.dot`: broadcast multiply and `tl.sum` over a `BLOCK_K = 16` chunk; 27 to 45 TFLOP/s, about 65 to 70 percent of cuBLAS fp32 |
| `f6c5ac1` | rewrote the `tl.dot` GEMM as one file; the `K // 8 * 8` trick gives a 5x speedup when K and N are not multiples of 16; 92 percent of cuBLAS at 4096^3 with `beta = 0`, about 1200 TFLOP/s peak |

Both Triton versions share one layout: modes `debug | test | perf | all`, 8 software counters checked against a
model, 590 exact test cases, and mutation tests that catch the 4 mutants that were tried.

### 35.2 Where the files stood (checked with `cmp`, `ls` and `git show`)

| File | State |
|---|---|
| `triton/leetgpu/gemm/gemm_v0.py` | the **plain, no-`tl.dot`** version (361 lines). `cmp` says it is byte-identical to `gemm_v1.py` as committed in `2ccfb06` |
| `triton/leetgpu/gemm/gemm_v1.py` | not on disk |
| the `tl.dot` version (356 lines, 1200 TFLOP/s) | only in git history, at `f6c5ac1` |

To get the `tl.dot` version back next to the plain one without overwriting anything:

```
git show f6c5ac1:triton/leetgpu/gemm/gemm_v0.py > triton/leetgpu/gemm/gemm_v1.py
```

This differs from the file table at the top of this document and from section 30.2, which describe
`gemm_v0.py` as the `tl.dot` version and `gemm_v1.py` as the plain one. The names are the wrong way round on
disk. Nothing was renamed in this session.

### 35.3 Open threads at that moment

1. The file names are backwards compared with the intended story (v0 = `tl.dot`, v1 = plain).
2. Sections 15, 16, 18 and 19 of this document still describe the old 105-line, 667 TFLOP/s Triton version.
   Section 34.2 lists what is superseded; they have not been rewritten.
3. Two explanations in the doc are marked as inferences, not measurements: wave quantization for the
   4000 x 3000 case, and why `K // 8 * 8` works.

The rest of this session is about the CUDA file `gemm_method_0_fixed.cu`: section 36 explains what global and
shared memory hold and who touches what, and section 37 traces a small matrix example through it.

---

## 36. Global and shared memory layout: who reads and who writes

You asked, for `cuda/leetgpu/gemm/gemm_method_0_fixed.cu`: **what is the global memory layout being processed,
for example read by each thread, and what is the shared memory layout being processed, for example written by
each thread?**

Every number below that says "check script" comes from `cuda/leetgpu/gemm/gmem_smem_mapping_check.py`, a CPU
emulation of the kernel's index formulas (output in 36.12). Nothing here was guessed.

### 36.1 Big picture and constants

The kernel computes `C = alpha * (A x B) + beta * C`. A is M x K, B is K x N, C is M x N. All three are fp16 and
row-major. The sums are kept in fp32.

Each thread block computes one 64 x 64 tile of C. It slides along K in chunks of 64.

| Constant | Value | Meaning |
|---|---|---|
| `BLOCK_SIZE_M`, `BLOCK_SIZE_N` | 64, 64 | the tile of C that one block owns |
| `BLOCK_SIZE_K` | 64 | how much of K one step (one chunk) handles |
| `THREAD_SIZE_M`, `THREAD_SIZE_N` | 8, 8 | the patch of C that one thread owns |
| `blockDim` | (8, 8) = **64 threads** | an 8 x 8 grid of 8 x 8 patches fills 64 x 64 |
| shared memory | 64 * (64 + 64) * 2 bytes = **16384 bytes (16 KB)** | one A chunk plus one B chunk |
| per thread | 64 accumulators + 8 + 8 floats | `sum[8][8]`, `reg_a[8]`, `reg_b[8]` |

Flow chart of one block:

```
   block (bx, by) owns C rows by*64 .. by*64+63, cols bx*64 .. bx*64+63
        |
        |   sum[8][8] = 0              (64 fp32 registers per thread)
        v
   for bk = 0; bk < K; bk += 64   <-----------------------------------+
        |                                                             |
        v                                                             |
   PHASE 1: LOAD   (global memory -> registers -> shared memory)      |
        A: 16 x half4 per thread, stored TRANSPOSED  sm_A[k][m]       |
        B: 16 x half4 per thread, stored as is       sm_B[k][n]       |
        |                                                             |
        v                                                             |
   __syncthreads()      "all of shared memory has been written"       |
        |                                                             |
        v                                                             |
   PHASE 2: COMPUTE   (shared memory -> registers -> FMAs)            |
        for k_inner in 0..63:                                         |
            reg_a[0..7] = sm_A[k_inner][ty*8 .. ty*8+7]               |
            reg_b[0..7] = sm_B[k_inner][tx*8 .. tx*8+7]               |
            sum[rm][rn] += reg_a[rm] * reg_b[rn]      (64 FMAs)       |
        |                                                             |
        v                                                             |
   __syncthreads()      "everyone has finished reading"  -------------+
        |
        v   (after the last chunk)
   EPILOGUE: C[row][col] = alpha * sum + beta * C_old   -> global memory
```

The two `__syncthreads()` do different jobs. The first makes sure the tile is complete before anybody reads it.
The second makes sure everybody has finished reading before the next chunk overwrites the tile.

### 36.2 Thread ids and how much each thread loads

```cpp
const int tid = ty * blockDim.x + tx;                 // 0..63

const int thread_nums = thread_blocks_m * thread_blocks_n;           // 8 * 8 = 64
const int ldg_a_num = BLOCK_SIZE_M * BLOCK_SIZE_K / thread_nums / 4; // 64*64/64/4 = 16
const int ldg_b_num = BLOCK_SIZE_N * BLOCK_SIZE_K / thread_nums / 4; // 16
```

Each thread does **16 loads of a `half4`** (4 halves = 8 bytes) for A and 16 for B. The check:
64 threads x 16 loads x 4 halves = 4096 halves = exactly one 64 x 64 tile. The check script confirms that every
element of the A tile and of the B tile is written **exactly once**.

### 36.3 Global memory: who reads A

```cpp
int A_TILE_COL = (tid % (BLOCK_SIZE_K / 4)) * 4;   // 0, 4, 8, ... 60   (16 lanes cover 64 columns)
int A_TILE_ROW =  tid / (BLOCK_SIZE_K / 4);        // 0..3
int A_TILE_ROW_STRIDE = BLOCK_SIZE_M / ldg_a_num;  // 64 / 16 = 4   -> loop i = 0, 4, 8, ... 60

a_row = i + A_TILE_ROW;       // tile row  (the m direction)
a_col = A_TILE_COL;           // tile col  (the k direction)
```

What the first iteration (`i = 0`) does, from the check script (K = 1024 as an example, so one row of A is
2048 bytes):

```
tid  0 -> A[m=0][k= 0.. 3]   byte offset in A =    0
tid  1 -> A[m=0][k= 4.. 7]   byte offset in A =    8
tid 15 -> A[m=0][k=60..63]   byte offset in A =  120
tid 16 -> A[m=1][k= 0.. 3]   byte offset in A = 2048
tid 17 -> A[m=1][k= 4.. 7]   byte offset in A = 2056
tid 31 -> A[m=1][k=60..63]   byte offset in A = 2168
tid 32 -> A[m=2][k= 0.. 3]   byte offset in A = 4096
tid 63 -> A[m=3][k=60..63]   byte offset in A = 6264
```

The A tile in global memory (64 rows of m, 64 columns of k), with the thread that loads each piece:

```
              k:  0-3   4-7   8-11  ...  60-63
   m=0  (i=0)    [t0 ] [t1 ] [t2 ]  ...  [t15]       tids 0..15
   m=1           [t16] [t17] [t18]  ...  [t31]       tids 16..31
   m=2           [t32] [t33] [t34]  ...  [t47]       tids 32..47
   m=3           [t48] [t49] [t50]  ...  [t63]       tids 48..63
   m=4  (i=4)    [t0 ] [t1 ] ...                     the same threads, 2nd load
   m=5           [t16] ...
    ...
   m=63 (i=60)   [t48] ...               [t63]       the 16th (last) load
```

A thread's 16 loads are strided down the rows, 4 rows apart.

**Coalescing.** A warp is tids 0..31. In one load instruction it covers **2 rows x 128 contiguous bytes**. The
check script counts 8 sectors of 32 bytes, 2 lines of 128 bytes, and 256 useful bytes out of 256 fetched: the
loads are fully efficient.

### 36.4 Global memory: who reads B

```cpp
int B_TILE_COL = (tid % (BLOCK_SIZE_N / 4)) * 4;   // 0, 4, ... 60   (the n direction)
int B_TILE_ROW =  tid / (BLOCK_SIZE_N / 4);        // 0..3           (the k direction)
int B_TILE_ROW_STRIDE = BLOCK_SIZE_K / ldg_b_num;  // 4

b_row = i + B_TILE_ROW;       // k index inside the chunk
b_col = B_TILE_COL;           // n index inside the tile
```

The thread pattern is the same as for A. Only the meaning of the axes changes: rows are k, columns are n.

```
              n:  0-3   4-7   8-11  ...  60-63
   k=0  (i=0)    [t0 ] [t1 ] [t2 ]  ...  [t15]
   k=1           [t16] [t17] [t18]  ...  [t31]
   k=2           [t32] ...                [t47]
   k=3           [t48] ...                [t63]
   k=4  (i=4)    [t0 ] ...
```

Coalescing is the same: 2 rows x 128 bytes per warp load, 8 sectors, 100 percent useful.

### 36.5 Pointer arithmetic: the window slides

```cpp
base_A = A + by * 64 * K;     // top-left of this block's strip of rows of A
base_B = B + bx * 64;         // top-left of this block's strip of columns of B
...
base_A += 64;                 // after each chunk: slide RIGHT along K
base_B += 64 * N;             // after each chunk: slide DOWN 64 rows of B
```

```
         A (M x K)                              B (K x N)
   +--------------------+                +---------+---------+---------+
   | strip of block by  |                | strip   |         |         |
   | +----+----+----+   |                | of block|         |         |
   | |bk0 |bk1 |... |   |   slides ->    | bx      |         |         |
   | +----+----+----+   |                |+-------+|         |         |
   |                    |                ||  bk0  ||         |         |
   +--------------------+                |+-------+|         |         |
                                         ||  bk1  ||         |         |
                                         |+-------+|         |         |
                                         +---------+---------+---------+
```

Note the units (see section 23): `by * 64` is a tile number times the tile size, while `bk` already counts
elements.

### 36.6 The two paths at the edges

- **Vector path.** If all 4 elements are inside the matrix, the thread issues one 8-byte `half4` load.
- **Scalar path.** If not, it loads the 4 elements one by one and uses `0` for anything outside. The zeros are
  harmless, because `0 * x` adds nothing to a sum.

### 36.7 Shared memory: who writes what

```cpp
sm_A_matrix = sm_mem;                          // 64 x 64 halves, 8 KB, layout [k][m]
sm_B_matrix = sm_mem + BLOCK_SIZE_K * BLOCK_SIZE_M;   // 64 x 64 halves, 8 KB, layout [k][n]

SM_A(row_k, col_m) = sm_A_matrix[row_k * BLOCK_SIZE_M + col_m]
SM_B(row_k, col_n) = sm_B_matrix[row_k * BLOCK_SIZE_N + col_n]
```

**B is stored as it is** (`[k][n]`): four adjacent values stay adjacent.

```cpp
SM_B(b_row, b_col+0) = v.x;     // sm_B[b_row*64 + b_col + 0]
SM_B(b_row, b_col+1) = v.y;
SM_B(b_row, b_col+2) = v.z;
SM_B(b_row, b_col+3) = v.w;
```

**A is stored TRANSPOSED** (`[k][m]`). The four values that were adjacent along k in global memory are scattered
down a column of shared memory, 128 bytes apart:

```cpp
SM_A(a_col+0, a_row) = v.x;     // A[m][k+0] -> sm_A[(k+0)*64 + m]
SM_A(a_col+1, a_row) = v.y;     // A[m][k+1] -> sm_A[(k+1)*64 + m]
SM_A(a_col+2, a_row) = v.z;
SM_A(a_col+3, a_row) = v.w;
```

```
   global A tile  [m][k]                    shared sm_A  [k][m]

    m0: a00 a01 a02 a03 ...                  k0: a00 a10 a20 a30 ...   (m = 0, 1, 2, 3 ...)
    m1: a10 a11 a12 a13 ...        -->       k1: a01 a11 a21 a31 ...
    m2: a20 a21 a22 a23 ...                  k2: a02 a12 a22 a32 ...
    m3: a30 a31 a32 a33 ...                  k3: a03 a13 a23 a33 ...
```

**Why transpose A?** In the compute loop a thread needs 8 consecutive m values at one fixed k. After the
transpose they sit next to each other in memory (16 bytes), so one vector load can fetch them (section 25.3).

Where does thread 17 write in the first iteration? It has `A_TILE_ROW = 1` and `A_TILE_COL = 4`:

```
sm_A[(4+0)*64 + 1]  = A[1][4]
sm_A[(4+1)*64 + 1]  = A[1][5]
sm_A[(4+2)*64 + 1]  = A[1][6]
sm_A[(4+3)*64 + 1]  = A[1][7]
```

### 36.8 Shared memory is not equally good for all accesses (bank conflicts)

Shared memory has 32 banks of 4 bytes (section 24.2). Lanes of one warp that touch **different words in the same
bank** in one instruction are served one after the other. The check script counts, for warp 0 and one scalar
2-byte store or load, the largest number of different words that land in one bank:

| Access (warp 0) | Result | Why |
|---|---|---|
| write `sm_A[(a_col+vv)*64 + a_row]`, `vv = 0..3` | **16-way conflict** (1 bank used) | the 16 lanes of a row are `4*64 = 256` halves = 128 words apart, and `128 mod 32 = 0`: all land in the same bank |
| write `sm_B[b_row*64 + b_col+vv]`, `vv = 0..3` | **2-way conflict** (16 banks used) | lanes `c` and `c+16` are exactly 32 words apart: same bank, different word |
| read `sm_A[k*64 + ty*8 + rm]` | **none** (4 banks used) | the 8 lanes with the same `ty` read the same word (a broadcast, free); the 4 values of `ty` fall into 4 different banks |
| read `sm_B[k*64 + tx*8 + rn]` | **none** (8 banks used) | the 8 values of `tx` fall into 8 different banks; the lanes with the same `tx` broadcast |

(These counts use the scalar model of section 24. The compiler in fact merges the 8 reads of a thread into one
`LDS.128`, see section 25.3. Conflicts on the stores are what the model says; a profiler run would be needed to
confirm the real counts.)

So the design buys conflict-free reads in the hot loop and pays with conflicted stores of A. Per thread and per
chunk (section 24.1.5):

```
 A copy:    16 vectors x 4 halves  =  64 shared stores      (16-way conflicted)
 A compute: 64 k_inner x 8 rm      = 512 shared reads       (conflict-free)
 B compute: 64 k_inner x 8 rn      = 512 shared reads       (conflict-free)
```

Reads outnumber the stores of A 8 to 1, so the trade is probably a good one. The usual fix for the stores is
padding or an XOR swizzle (see 24.1.7).

### 36.9 The compute loop: who reads what, and who owns which part of C

```cpp
for k_inner in 0..63:
    reg_a[rm] = sm_A[k_inner][ty*8 + rm]     // 8 values: a slice of one column of the A tile
    reg_b[rn] = sm_B[k_inner][tx*8 + rn]     // 8 values: a slice of one row of the B tile
    sum[rm][rn] += reg_a[rm] * reg_b[rn]     // an outer product: 64 FMAs
```

Example, thread `(tx = 1, ty = 0)`:

```
   reg_a  = A-tile[m = 0..7 ][k_inner]      --+
                                               +--> outer product --> sum[8][8]
   reg_b  = B-tile[k_inner][n = 8..15]      --+                      = C-tile[m = 0..7][n = 8..15]
```

Which thread owns which patch of the 64 x 64 C tile:

```
                n (columns inside the block) ->
              0-7     8-15    16-23   ...   56-63
   m  0-7    (0,0)   (1,0)   (2,0)    ...   (7,0)        each cell is thread (tx, ty)
      8-15   (0,1)   (1,1)   ...
      ...
     56-63   (0,7)   ...                    (7,7)
```

One warp is tids 0..31, which means `ty = 0..3` and `tx = 0..7`: the upper half of the block (m = 0..31, all 64
columns). Warp 1 is `ty = 4..7`. The check script prints exactly this.

Arithmetic intensity per `k` step: 16 shared reads (8 + 8) feed 64 FMAs, that is 4 FMAs per read (section 27).

### 36.10 The epilogue

```cpp
for rm, rn:                                   // the thread's own 8 x 8 patch
    global_row = by*64 + ty*8 + rm
    global_col = bx*64 + tx*8 + rn
    C[global_row][global_col] = half( alpha * sum[rm][rn] + beta * C_old )
```

Every store is guarded by `global_row < M` and `global_col < N`.

### 36.11 Things I flagged while reading the file

These were read from the code, **not measured** in this session (sections 11 and 12 cover measured warts):

1. **A dead load.** `half oldh = base_C[rm*N + rn];` is never used, and its address has no `ty*8` / `tx*8`
   offset, so it points at the wrong element anyway. The compiler most likely deletes it. Remove it (YAGNI).
2. **`beta = 0` still reads C.** If C holds NaN, `0 * NaN = NaN`. BLAS says `beta = 0` must not read C
   (section 15.6 covers how the Triton version does it).
3. **Alignment.** A `half4` load needs an 8-byte aligned address, but the checks only test bounds. When
   `K % 4 != 0` (for A) or `N % 4 != 0` (for B) a thread can issue a misaligned load.
4. **Redundant checks.** `a_col + 3 < BLOCK_SIZE_K` is always true, and the inner `if ((global_col + 3) < K)`
   repeats the outer one.
5. **The A-store conflict** (16-way) is the easy performance experiment: pad `sm_A` or swizzle it. Padding the row
   stride to 65 halves would stop the 16-byte vector reads in the compute loop, so a swizzle is the safer try.

### 36.12 The check script and its output

File: `cuda/leetgpu/gemm/gmem_smem_mapping_check.py`. Run: `python3 gmem_smem_mapping_check.py` (CPU only).
Output, shortened:

```
threads=64 ldg_a_num=16 A_STRIDE=4 B_STRIDE=4
A tile covered exactly once: True
B tile covered exactly once: True
warp 0, one A half4 load: 8 sectors of 32 B, 2 lines of 128 B, useful bytes = 256
warp 0, one B half4 load: 8 sectors of 32 B, 2 lines of 128 B, useful bytes = 256

SHARED WRITES, warp 0, per scalar store vv = 0..3
  write sm_A[(a_col+0)*64 + a_row]   -> 16-way (1 bank(s) used)       (same for vv = 1, 2, 3)
  write sm_B[b_row*64 + b_col+0]     ->  2-way (16 bank(s) used)      (same for vv = 1, 2, 3)

SHARED READS in the compute loop, warp 0, k_inner=0, rm=rn=0
  read sm_A[k*64 + ty*8+rm]   -> 1-way (4 distinct banks)
  read sm_B[k*64 + tx*8+rn]   -> 1-way (8 distinct banks)

warp 0: ty in [0, 1, 2, 3], tx in [0, 1, 2, 3, 4, 5, 6, 7]
warp 1: ty in [4, 5, 6, 7], tx in [0, 1, 2, 3, 4, 5, 6, 7]
shared bytes = 16384 (16 KB); per thread: 64 accumulators + 8 + 8 floats
```

---

## 37. A small example: A 4x8, B 8x8, C 4x8, and how many threads

You asked for a small matrix example (A, B, C), with the number of threads worked out. The real kernel uses a
64 x 64 tile, which is too big to follow by hand, so I **shrank only the five tile constants** of
`gemm_method_0_fixed.cu` and left every other line untouched. Then I compiled that shrunken copy and ran it on
the GPU.

### 37.1 The matrices

`M = 4`, `N = 8`, `K = 8`. The rule for A is `A[m][k] = m + k`. The rule for B is `B[k][n] = (k + 2n) mod 3`.
C starts at 0, `alpha = 1`, `beta = 0`.

```
A  (4 rows x 8 cols)                       this is M x K
        k0  k1  k2  k3 | k4  k5  k6  k7
  m0:    0   1   2   3 |  4   5   6   7
  m1:    1   2   3   4 |  5   6   7   8
  m2:    2   3   4   5 |  6   7   8   9
  m3:    3   4   5   6 |  7   8   9  10
         chunk 0 (k 0..3)  chunk 1 (k 4..7)        (BLOCK_SIZE_K = 4)

B  (8 rows x 8 cols)                       this is K x N
        n0  n1  n2  n3  n4  n5  n6  n7
  k0:    0   2   1   0   2   1   0   2     chunk 0
  k1:    1   0   2   1   0   2   1   0     chunk 0
  k2:    2   1   0   2   1   0   2   1     chunk 0
  k3:    0   2   1   0   2   1   0   2     chunk 0
  k4:    1   0   2   1   0   2   1   0     chunk 1
  k5:    2   1   0   2   1   0   2   1     chunk 1
  k6:    0   2   1   0   2   1   0   2     chunk 1
  k7:    1   0   2   1   0   2   1   0     chunk 1

C = A x B  (4 rows x 8 cols)               this is M x N, the GPU result, verified
        n0  n1  n2  n3 | n4  n5  n6  n7
  m0:   26  25  33  26 | 25  33  26  25
  m1:   33  33  42  33 | 33  42  33  33
  m2:   40  41  51  40 | 41  51  40  41
  m3:   47  49  60  47 | 49  60  47  49
        block 0 (bx=0)   block 1 (bx=1)            (BLOCK_SIZE_N = 4)
```

Shape check: A (4 x 8) times B (8 x 8) gives C (4 x 8). The inner size K = 8 matches on both sides.

### 37.2 The constants for this example

```cpp
const int BLOCK_SIZE_M = 4;    // was 64    height of the C tile
const int BLOCK_SIZE_N = 4;    // was 64    width of the C tile
const int BLOCK_SIZE_K = 4;    // was 64    how much of K per step
const int THREAD_SIZE_M = 2;   // was 8     height of a thread's patch
const int THREAD_SIZE_N = 2;   // was 8     width of a thread's patch
```

### 37.3 How many threads?

```
threads per block = (BM / TM) x (BN / TN) = (4 / 2) x (4 / 2) = 2 x 2 = 4
blocks in the grid = ceil(N / BN) x ceil(M / BM) = ceil(8 / 4) x ceil(4 / 4) = 2 x 1 = 2
TOTAL threads      = 4 x 2 = 8
```

Cross-check from the other side: C has 4 x 8 = 32 elements and each thread owns a 2 x 2 patch of 4 elements.
32 / 4 = **8 threads**.

The general formulas:

```
threads per block = (BM / TM) x (BN / TN)
blocks            = ceil(M / BM) x ceil(N / BN)
total threads     = threads per block x blocks
```

The same formulas with the real constants (64 threads per block):

| Matrix (M x N) | Blocks | Threads launched |
|---|---|---|
| 4 x 8 (this example) | 1 x 1 = 1 | **64**; all 64 help to load, but only thread (0,0) has in-bounds outputs (its 8 x 8 patch covers the whole 4 x 8 C) |
| 1024 x 1024 | 16 x 16 = 256 | 16384 |
| 4000 x 3000 | 63 x 47 = 2961 | 189504 |

A tiny matrix on the big configuration wastes threads: the loads pad with zeros and the epilogue guards cut off
the rest.

### 37.4 Who owns which part of C

```
                  C (4 x 8)
           n:  0 1 2 3 | 4 5 6 7
             +---------+---------+
   m = 0,1   | t(0,0)  | t(0,0)  |      ty = 0
             | t(1,0)  | t(1,0)  |
   m = 2,3   | t(0,1)  | t(0,1)  |      ty = 1
             | t(1,1)  | t(1,1)  |
             +---------+---------+
              block 0     block 1
              bx = 0      bx = 1
```

Thread `(tx, ty)` of block `(bx, by)` owns C rows `by*4 + ty*2 + {0, 1}` and columns `bx*4 + tx*2 + {0, 1}`.
Its flat id is `tid = ty*2 + tx`, which is 0..3.

### 37.5 Flow chart of one block

```
   block (bx, by) owns a 4 x 4 tile of C.  4 threads, each starts with sum[2][2] = 0
        |
        v
   for bk = 0, 4 (K = 8, BK = 4: the loop runs 2 times)   <---------------+
        |                                                                 |
        v                                                                 |
   PHASE 1: LOAD   global -> shared                                       |
        each thread loads ONE half4 of A and ONE of B                     |
        A is written TRANSPOSED into sm_A[k][m]                           |
        B is written as is into       sm_B[k][n]                          |
        |                                                                 |
        v                                                                 |
   __syncthreads()     "all of shared memory is filled"                   |
        |                                                                 |
        v                                                                 |
   PHASE 2: COMPUTE                                                       |
        for k_inner = 0..3:                                               |
            reg_a[0..1] = sm_A[k_inner][ty*2 .. ty*2+1]                   |
            reg_b[0..1] = sm_B[k_inner][tx*2 .. tx*2+1]                   |
            sum[rm][rn] += reg_a[rm] * reg_b[rn]       (4 FMAs)           |
        |                                                                 |
        v                                                                 |
   __syncthreads()     "everyone finished reading"  ----------------------+
        |
        v   (after the last chunk)
   EPILOGUE: C[row][col] = alpha * sum + beta * C_old
```

### 37.6 Phase 1: the index math with these constants

```cpp
ldg_a_num = BM * BK / threads / 4 = 4 * 4 / 4 / 4 = 1     // one half4 load of A per thread
ldg_b_num = 1                                              // and one of B

A_TILE_COL = (tid % (BK/4)) * 4 = (tid % 1) * 4 = 0       // always column 0 of the tile
A_TILE_ROW =  tid / (BK/4)      =  tid                    // tid = which row
A_TILE_ROW_STRIDE = BM / 1 = 4                            // the loop i = 0, 4, ... runs once

B_TILE_COL = (tid % (BN/4)) * 4 = 0
B_TILE_ROW =  tid
```

So thread `tid` loads **row `tid` of the A tile** and **row `tid` of the B tile**. The real kernel does the same
thing 16 times per thread.

Block 1 (`bx = 1`, `by = 0`), chunk `bk = 0`. This block reads columns `bx*4 .. +3` = 4..7 of B (block 0 would
read columns 0..3):

| tid | reads from A | reads from B |
|---|---|---|
| 0 | `A[0][0..3]` = [0, 1, 2, 3] (flat index 0..3) | `B[0][4..7]` = [2, 1, 0, 2] (flat 4..7) |
| 1 | `A[1][0..3]` = [1, 2, 3, 4] (flat 8..11) | `B[1][4..7]` = [0, 2, 1, 0] (flat 12..15) |
| 2 | `A[2][0..3]` = [2, 3, 4, 5] (flat 16..19) | `B[2][4..7]` = [1, 0, 2, 1] (flat 20..23) |
| 3 | `A[3][0..3]` = [3, 4, 5, 6] (flat 24..27) | `B[3][4..7]` = [2, 1, 0, 2] (flat 28..31) |

Where those reads sit in the global matrices:

```
   A global (m x k)                          B global (k x n)
         k0..k3 | k4..k7                           n0..n3 | n4..n7
    m0   [ t0 ] |                            k0           | [ t0 ]
    m1   [ t1 ] |                            k1           | [ t1 ]
    m2   [ t2 ] |                            k2           | [ t2 ]
    m3   [ t3 ] |                            k3           | [ t3 ]
         chunk 0 (bk = 0)                    k4..k7 is chunk 1 (bk = 4), same pattern
```

Each thread reads one row of 4 consecutive halves (8 bytes) with one `half4` load.

What lands in shared memory (block 1, chunk 0):

```
   sm_A [k][m]   (A TRANSPOSED)             sm_B [k][n]   (as is; n0..n3 = global n4..n7)
         m0  m1  m2  m3                           n0  n1  n2  n3
    k0:   0   1   2   3                      k0:   2   1   0   2     <- written by tid 0
    k1:   1   2   3   4                      k1:   0   2   1   0     <- written by tid 1
    k2:   2   3   4   5                      k2:   1   0   2   1     <- written by tid 2
    k3:   3   4   5   6                      k3:   2   1   0   2     <- written by tid 3
          ^
          tid 0 wrote this COLUMN: sm_A[0][0] = 0, sm_A[1][0] = 1, sm_A[2][0] = 2, sm_A[3][0] = 3
          tid 1 wrote column m1, and so on
```

The key lines of the kernel:

```cpp
// A: four values adjacent in global memory -> scattered down a column of shared memory
SM_A(a_col+0, a_row) = v.x;     // sm_A[(a_col+0) * BM + a_row]
SM_A(a_col+1, a_row) = v.y;
SM_A(a_col+2, a_row) = v.z;
SM_A(a_col+3, a_row) = v.w;

// B: four values stay adjacent
SM_B(b_row, b_col+0) = v.x;     // sm_B[b_row * BN + b_col + 0]
SM_B(b_row, b_col+1) = v.y;
SM_B(b_row, b_col+2) = v.z;
SM_B(b_row, b_col+3) = v.w;
```

Why transpose A? In the compute loop a thread needs its 2 consecutive m values at one fixed k. After the
transpose they sit side by side in memory.

### 37.7 Phase 2: compute, thread (tx = 0, ty = 0) of block 1

This thread owns C rows 0..1 and columns 4..5. In every `k` step it reads two values from `sm_A`, two from
`sm_B`, and does 4 multiply-adds:

```
reg_a = sm_A[k][ty*2 .. +1] = sm_A[k][0..1]
reg_b = sm_B[k][tx*2 .. +1] = sm_B[k][0..1]
```

**Chunk 0** (`bk = 0`):

| k | reg_a | reg_b | adds `[[a0*b0, a0*b1], [a1*b0, a1*b1]]` |
|---|---|---|---|
| 0 | [0, 1] | [2, 1] | [[0, 0], [2, 1]] |
| 1 | [1, 2] | [0, 2] | [[0, 2], [0, 4]] |
| 2 | [2, 3] | [1, 0] | [[2, 0], [3, 0]] |
| 3 | [3, 4] | [2, 1] | [[6, 3], [8, 4]] |
| | | **sum after chunk 0** | **[[8, 5], [13, 9]]** |

**Chunk 1** (`bk = 4`: the same code, new data in shared memory):

| k | reg_a | reg_b | adds |
|---|---|---|---|
| 0 | [4, 5] | [0, 2] | [[0, 8], [0, 10]] |
| 1 | [5, 6] | [1, 0] | [[5, 0], [6, 0]] |
| 2 | [6, 7] | [2, 1] | [[12, 6], [14, 7]] |
| 3 | [7, 8] | [0, 2] | [[0, 14], [0, 16]] |
| | | **this chunk adds** | **[[17, 28], [20, 33]]** |

```
final sum = [[8, 5], [13, 9]] + [[17, 28], [20, 33]] = [[25, 33], [33, 42]]
```

That equals the GPU's `C[0..1][4..5]` = `25 33 / 33 42`.

### 37.8 The final result of all four threads of block 1

Chunk contributions, then the sum, from `example_4x8_trace.py`:

| Thread | Owns | After chunk 0 | Chunk 1 adds | Final = GPU C |
|---|---|---|---|---|
| (tx=0, ty=0) | rows 0,1, cols 4,5 | [[8, 5], [13, 9]] | [[17, 28], [20, 33]] | **[[25, 33], [33, 42]]** |
| (tx=1, ty=0) | rows 0,1, cols 6,7 | [[5, 8], [8, 13]] | [[21, 17], [25, 20]] | **[[26, 25], [33, 33]]** |
| (tx=0, ty=1) | rows 2,3, cols 4,5 | [[18, 13], [23, 17]] | [[23, 38], [26, 43]] | **[[41, 51], [49, 60]]** |
| (tx=1, ty=1) | rows 2,3, cols 6,7 | [[11, 18], [14, 23]] | [[29, 23], [33, 26]] | **[[40, 41], [47, 49]]** |

All four match the right half of the C table in 37.1 (the script prints `matches reference: True` for each).

### 37.9 One element by hand, and a correction

`C[2][5]` is owned by thread (tx = 0, ty = 1). It is row 2 of A times column 5 of B:

```
A row 2     = 2  3  4  5 | 6  7  8  9
B column 5  = 1  2  0  1 | 2  0  1  2        (B[0][5], B[1][5], ... B[7][5])

chunk 0:  2*1 + 3*2 + 4*0 + 5*1 = 2 + 6 + 0 + 5   = 13
chunk 1:  6*2 + 7*0 + 8*1 + 9*2 = 12 + 0 + 8 + 18 = 38
total                                             = 51        (the GPU says 51)
```

Cross-check with the table in 37.8: thread (0, 1) holds C[2][5] as element `[0][1]` of its patch: 13 after
chunk 0, and chunk 1 adds 38, so 51.

**Correction.** In an earlier chat answer I wrote the two chunk subtotals of this element as 19 and 32. That was a
mistake in my hand arithmetic. The correct subtotals are 13 and 38. The total of 51 was right.

### 37.10 Tiny versus real, and the real kernel on the same problem

| | Tiny (this example) | Real kernel |
|---|---|---|
| block tile | 4 x 4, K step 4 | 64 x 64, K step 64 |
| thread patch | 2 x 2 | 8 x 8 |
| threads per block | 4 | 64 |
| `half4` loads per thread per chunk, for A | **1** | **16** (a loop with stride 4 rows) |
| FMAs per thread per `k` step | 4 | 64 |
| chunks for K = 8 | 2 | 1 (the other 56 of the 64 columns are zero padding) |
| threads launched for this 4 x 8 problem | 8 | 64 |

The logic is identical; the real one just repeats it more often. **Measured:** I also ran the real, unmodified
64 x 64 kernel on this same 4 x 8 x 8 problem. It gives the same C with 0 mismatches against the CPU, so the
zero padding of the ragged edges works for this case.

### 37.11 Why the pasted matrices looked wrong

You said the sizes and values looked wrong and pasted the matrices back. They were the same numbers. In the
first version I printed A and B **side by side in one block**, and copying that block interleaves the rows of
the two matrices (the pasted text read `0 1 2 3 4 5 6 7 0 2 1 0 2 1 0 2 1 2 3 4 ...`). The values and sizes were
not changed. In 37.1 each matrix is printed on its own, with row and column labels. If you meant different
sizes or values, say so and the same scripts can be re-run with other numbers.

### 37.12 How to run it

Files in `cuda/leetgpu/gemm/`:

| File | What it does |
|---|---|
| `example_4x8_run.sh` | builds a tiny-constant copy of `gemm_method_0_fixed.cu` in `/tmp/example_4x8` (the repo file is not edited), runs it, runs the real 64 x 64 file on the same problem, then runs the trace |
| `example_4x8_main.cu` | host program: builds A and B from the two rules, calls `solve`, compares with a CPU product; the kernel file is picked with `-DKERNEL_FILE` |
| `example_4x8_trace.py` | CPU trace of block (1, 0): every global read, both shared tiles, every partial sum, the final values |
| `gmem_smem_mapping_check.py` | the 64 x 64 check script of section 36 |

```
cd kernel/cuda/leetgpu/gemm
bash example_4x8_run.sh          # needs nvcc and a GPU for the first two parts; the trace is CPU only
python3 gmem_smem_mapping_check.py
```

---

## 38. New terms, corrections and what is still open

### 38.1 New terms from sections 35 to 37

| Term | Meaning |
|---|---|
| tile (of C) | the `BLOCK_SIZE_M x BLOCK_SIZE_N` rectangle of C that one block computes |
| chunk | one K step of `BLOCK_SIZE_K` columns of A and rows of B, loaded to shared memory together |
| patch | the `THREAD_SIZE_M x THREAD_SIZE_N` piece of C that one thread owns and keeps in `sum[][]` |
| `half4` | 4 halves = 8 bytes, loaded with one instruction when the address is 8-byte aligned |
| transposed store | writing `sm_A[k][m]` although A is `[m][k]` in global memory, so a thread's 8 consecutive m are adjacent |
| coalescing | the lanes of a warp reading neighbouring bytes, so a warp load touches few 32-byte sectors (here 8 sectors for 256 useful bytes) |
| bank conflict, N-way | N different words in one bank in one warp instruction; costs N cycles instead of 1 |
| threads per block | `(BM / TM) x (BN / TN)` |
| total threads | threads per block x `ceil(M / BM) x ceil(N / BN)` |
| ragged edge | a tile that sticks out past M, N or K; the kernel pads it with zeros and guards the stores |

### 38.2 Corrections to what I said earlier

- The chunk subtotals of `C[2][5]` are 13 and 38, not 19 and 32 (section 37.9).
- The file names on disk are the wrong way round compared with sections 30.2 and the file table at the top
  (section 35.2).

### 38.3 What is still not done

- The 16-way store conflict of A (section 36.8) is **modelled, not measured on the GPU**. A profiler run would
  confirm it; a padded or swizzled `sm_A` has not been tried.
- The items in section 36.11 (dead load, `beta = 0` reading C, `half4` alignment) were read from the code in this
  session. The hang bug and the other warts of sections 11 and 12 were the measured ones. The fixes are not
  applied to `gemm_method_0.cu` (only `gemm_method_0_fixed.cu` has the one-block fix).
- Sections 15, 16, 18 and 19 still describe the old Triton version (section 34.2 lists the differences).
- The file names `gemm_v0.py` and `gemm_v1.py` are still the wrong way round (section 35.2).
- The numbers in this section come from one GB200 (CUDA 13.0), but the index math and thread counts do not depend on the GPU.

---

## 39. Bringing the last session back, a third time

You asked me to bring back the last session. I looked at the project memory and at git, and checked the files
with `cmp`, `grep` and `git show`. Nothing was changed while doing this.

### 39.1 What git showed

Newest commit first (the ones that matter for GEMM):

| Commit | What it is |
|---|---|
| `215e260` | "adding gemm tiny1": creates `cuda/leetgpu/gemm/tiny1/` (tiny kernel, `build.sh`, `trace.py`, `show.py`, a `tiny` binary), adds `mapping_check.py`, and **moves** the 4x8 example helpers into `tiny1/` |
| `ac2591a` | sections 35 to 38 of this document (last session, global / shared memory layout, the 4x8 example) |
| `5956e6f` | sections 30 to 34 (one-file Triton GEMM with `tl.dot`, speed work, plain version without `tl.dot`, what `acc` is) |
| `2ccfb06` | adds `gemm_v1.py`: plain Triton GEMM WITHOUT `tl.dot`, 27 to 45 TFLOP/s (65 to 70 percent of cuBLAS fp32) |
| `f6c5ac1` | rewrites `gemm_v0.py` as one file WITH `tl.dot` (about 1200 TFLOP/s, 92 percent of cuBLAS at 4096^3 with beta = 0) |

### 39.2 Where the files stood

- **The Triton file names are still the wrong way round.** `triton/leetgpu/gemm/gemm_v0.py` in the working
  tree is byte-identical to the no-`tl.dot` file that `2ccfb06` committed as `gemm_v1.py` (checked with
  `git show 2ccfb06:... | cmp`). The `tl.dot` version exists only in git history. To get it back under a new
  name without overwriting anything:

```bash
git show f6c5ac1:triton/leetgpu/gemm/gemm_v0.py > triton/leetgpu/gemm/gemm_v0_dot.py
```

- **The helpers moved.** After `215e260` the 4x8 example helpers are in `cuda/leetgpu/gemm/tiny1/`, not in
  `cuda/leetgpu/gemm/`:

| File | Where it is now |
|---|---|
| `example_4x8_run.sh`, `example_4x8_main.cu`, `example_4x8_trace.py` | `cuda/leetgpu/gemm/tiny1/` |
| `gmem_smem_mapping_check.py`, `mapping_check.py` | `cuda/leetgpu/gemm/` |
| `b_chunk_why.sh`, `thread_tables.py`, `thread_tables.md` (new, sections 40 and 41) | `cuda/leetgpu/gemm/tiny1/` |

- **One of them stopped working because of the move.** `tiny1/example_4x8_run.sh` still builds the kernel path
  as `$here/gemm_method_0_fixed.cu`, and `here` is now `tiny1/`, so it fails with
  `sed: can't read .../tiny1/gemm_method_0_fixed.cu`. The kernel is one folder up (`$here/../`). I ran it to
  confirm. I did not fix it (section 42.3). Sections 37 and 38 of this document quote the old paths.

### 39.3 What was open

1. The `gemm_v0.py` / `gemm_v1.py` names are backwards (section 39.2).
2. Sections 15, 16, 18 and 19 still describe the old Triton version (section 34.2).
3. Two explanations are marked as inferences, not measurements: wave quantization for the 4000 x 3000 case,
   and why `K // 8 * 8` helps.
4. The 16-way bank conflict on the A stores (section 36.8) comes from a model, not from a profiler run.

---

## 40. Why do k0 to k3 belong to "chunk 0"? (and why the columns are not part of a chunk)

You looked at the B matrix of section 37.1, where four rows k0 to k3 are labelled "chunk 0" and four rows k4
to k7 are labelled "chunk 1", and asked why those four rows and all eight columns n0 to n7 belong to chunk 0.
The label in that table is misleading, so this section explains it again, with the real kernel as proof.

### 40.1 The short answer

- **A chunk is a slice of K only.** In B, K is the row index (k0, k1, ...). Chunk 0 means the rows k0 to k3.
- **The columns are cut by something else:** the block index `bx` (which block of the grid). Columns n0 to n3
  belong to block `bx = 0`, columns n4 to n7 to block `bx = 1`.
- **So "n0 to n7 belong to chunk 0" is wrong.** What is true is: chunk 0 is the rows k0 to k3 of all eight
  columns, and those eight columns are loaded by two different blocks, four columns each.
- **The number 4 comes from `BLOCK_SIZE_K = 4`.** That is the shrunken constant of the example. In the real
  file `BLOCK_SIZE_K` is 64.

### 40.2 The loop that makes the chunks

```cpp
for (int bk = 0; bk < K; bk += BLOCK_SIZE_K) {   // bk = 0, 4, 8, ...   <- the chunk loop
    ... load a slice of A and a slice of B into shared memory ...
    ... multiply them and add into sum[][] ...
    base_A += BLOCK_SIZE_K;                      // slide A to the right by 4 columns
    base_B += BLOCK_SIZE_K * N;                  // slide B DOWN by 4 rows
}
```

With `K = 8` and `BLOCK_SIZE_K = 4` the loop runs twice: `bk = 0` is chunk 0 (k0 to k3), `bk = 4` is chunk 1
(k4 to k7).

### 40.3 Two separate axes

There are two independent ways to cut B. One cuts the rows (the chunk, `bk`), the other cuts the columns
(the block, `bx`):

```
                 cut by bx  (which COLUMNS)   BLOCK_SIZE_N = 4
                 +--------------+--------------+
                 | bx = 0       | bx = 1       |
                 | n0 n1 n2 n3  | n4 n5 n6 n7  |
   +-------------+--------------+--------------+
 c | k0          | 0  2  1  0   | 2  1  0  2   |
 u | k1          | 1  0  2  1   | 0  2  1  0   |   CHUNK 0   (bk = 0)
 t | k2          | 2  1  0  2   | 1  0  2  1   |   rows k0..k3
   | k3          | 0  2  1  0   | 2  1  0  2   |
 b +-------------+--------------+--------------+
 y | k4          | 1  0  2  1   | 0  2  1  0   |
   | k5          | 2  1  0  2   | 1  0  2  1   |   CHUNK 1   (bk = 4)
 b | k6          | 0  2  1  0   | 2  1  0  2   |   rows k4..k7
 k | k7          | 1  0  2  1   | 0  2  1  0   |
   +-------------+--------------+--------------+
```

B is cut into four 4 x 4 tiles. Each tile is identified by the pair (`bx`, `bk`):

| | `bx = 0` (n0 to n3) | `bx = 1` (n4 to n7) |
|---|---|---|
| chunk 0 (`bk = 0`, k0 to k3) | tile 0 | tile 1 |
| chunk 1 (`bk = 4`, k4 to k7) | tile 2 | tile 3 |

Chunk 0 is tile 0 and tile 1. They are handled by two different blocks at the same time. Each block only ever
sees four of the eight columns.

### 40.4 Where each piece of the code comes from

1. Pick the column band, once, before the loop:

```cpp
const half* base_B = matrix_b + bx * BLOCK_SIZE_N;   // bx = 1 -> start at column 4
```

2. Pick the chunk, in every pass of the loop. `bk` is the loop variable and `base_B += BLOCK_SIZE_K * N` moves
   down. The global row is:

```cpp
int global_row = bk + b_row;      // bk = 0 -> rows 0..3,   bk = 4 -> rows 4..7
```

3. Pick the piece inside the tile, per thread:

```cpp
int B_TILE_COL = (tid % (BLOCK_SIZE_N / 4)) * 4;   // tid % 1 * 4 = 0
int B_TILE_ROW =  tid / (BLOCK_SIZE_N / 4);        // tid / 1     = tid
```

So thread `tid` takes row `tid` of the tile, 4 columns wide (one `half4`).

4. Copy it into shared memory:

```cpp
const half* gptr = base_B + b_row * N + b_col;
half4_t v = load_half4(gptr);
SM_B(b_row, b_col+0) = v.x;  ...  SM_B(b_row, b_col+3) = v.w;
```

### 40.5 Proof from the GPU

I copied the kernel to `/tmp`, shrank the five constants, and added one `printf` right after the B load. This
is the raw output (by `b_chunk_why.sh`, sorted by block, chunk and thread):

```
bx=0 bk=0 tid=0  b_row=0 b_col=0  -> reads B[k=0][n=0..3] = 0 2 1 0
bx=0 bk=0 tid=1  b_row=1 b_col=0  -> reads B[k=1][n=0..3] = 1 0 2 1
bx=0 bk=0 tid=2  b_row=2 b_col=0  -> reads B[k=2][n=0..3] = 2 1 0 2
bx=0 bk=0 tid=3  b_row=3 b_col=0  -> reads B[k=3][n=0..3] = 0 2 1 0      tile 0
bx=0 bk=4 tid=0  b_row=0 b_col=0  -> reads B[k=4][n=0..3] = 1 0 2 1
bx=0 bk=4 tid=1  b_row=1 b_col=0  -> reads B[k=5][n=0..3] = 2 1 0 2
bx=0 bk=4 tid=2  b_row=2 b_col=0  -> reads B[k=6][n=0..3] = 0 2 1 0
bx=0 bk=4 tid=3  b_row=3 b_col=0  -> reads B[k=7][n=0..3] = 1 0 2 1      tile 2
bx=1 bk=0 tid=0  b_row=0 b_col=0  -> reads B[k=0][n=4..7] = 2 1 0 2
bx=1 bk=0 tid=1  b_row=1 b_col=0  -> reads B[k=1][n=4..7] = 0 2 1 0
bx=1 bk=0 tid=2  b_row=2 b_col=0  -> reads B[k=2][n=4..7] = 1 0 2 1
bx=1 bk=0 tid=3  b_row=3 b_col=0  -> reads B[k=3][n=4..7] = 2 1 0 2      tile 1
bx=1 bk=4 tid=0  b_row=0 b_col=0  -> reads B[k=4][n=4..7] = 0 2 1 0
bx=1 bk=4 tid=1  b_row=1 b_col=0  -> reads B[k=5][n=4..7] = 1 0 2 1
bx=1 bk=4 tid=2  b_row=2 b_col=0  -> reads B[k=6][n=4..7] = 2 1 0 2
bx=1 bk=4 tid=3  b_row=3 b_col=0  -> reads B[k=7][n=4..7] = 0 2 1 0      tile 3
mismatches vs CPU: 0
```

The values are the numbers of the B matrix of section 37.1. For example row k0 is `0 2 1 0 | 2 1 0 2`; the
first half is read by block `bx = 0`, the second half by block `bx = 1`.

### 40.6 One address worked out by hand

Take `bx = 1`, `bk = 4`, `tid = 2`, with `N = 8`. This is the element that should be `B[6][4]`:

```
base_B starts at              B + bx * BN                  = B + 4
after one loop pass (+= 4*8)                               = B + 36
gptr = base_B + b_row*N + b_col = B + 36 + 2*8 + 0         = B + 52
flat index 52  ->  row = 52 / 8 = 6,  col = 52 mod 8 = 4   ->  B[6][4]    OK
```

### 40.7 Why chunks exist: the loop in action

Shared memory is small, so the whole of K cannot fit at once. Each block walks down K one slice at a time and
keeps adding into the same `sum[][]`. Two examples, `C[0][0]` (block `bx = 0`) and `C[0][4]` (block `bx = 1`):

```
A row 0 = 0 1 2 3 | 4 5 6 7

C[0][0]   (B column n0 = 0 1 2 0 | 1 2 0 1)
  chunk 0:  0*0 + 1*1 + 2*2 + 3*0 =  5       sum = 5
  chunk 1:  4*1 + 5*2 + 6*0 + 7*1 = 21       sum = 5 + 21 = 26      GPU says 26   OK

C[0][4]   (B column n4 = 2 0 1 2 | 0 1 2 0)
  chunk 0:  0*2 + 1*0 + 2*1 + 3*2 =  8       sum = 8
  chunk 1:  4*0 + 5*1 + 6*2 + 7*0 = 17       sum = 8 + 17 = 25      GPU says 25   OK
```

### 40.8 Flow chart of one block

```
      start block (bx, by)
              |
        sum[][] = 0
              |
     +--> bk < K ? --no--> write C = alpha*sum + beta*C --> done
     |        | yes
     |        v
     |  threads load the A slice  (4 m x 4 k, rows by*4..)   -> shared memory
     |  threads load the B slice  (4 k x 4 n, rows bk..bk+3,
     |                             cols bx*4..bx*4+3)        -> shared memory
     |        |
     |   __syncthreads()    "everyone finished loading"
     |        |
     |  for k_inner in 0..3:  sum += A[:,k_inner] * B[k_inner,:]
     |        |
     |   __syncthreads()    "everyone finished using it"
     |        |
     |   base_A += 4 ; base_B += 4*N ; bk += 4
     +--------+
```

### 40.9 What changes in the real file

- `BLOCK_SIZE_K = 64`, so for `K = 8` the loop runs **once**, with `bk = 0` only.
- The rows k8 to k63 of that slice are past `K`, so the kernel fills them with zeros (the `global_row < K`
  check). Adding zeros does not change the sum.
- So the real kernel has one chunk for this problem. The split into "chunk 0 / chunk 1" is only visible in the
  shrunken copy, which is why the example uses it.

How to run the proof yourself:

```bash
bash cuda/leetgpu/gemm/tiny1/b_chunk_why.sh        # needs nvcc and a GPU; the repo kernel is not edited
```

---

## 41. Every thread, every step: the six tables

You asked for one table per step of the kernel, with one column per variable, following the code and the loop:

1. for each thread, which A elements it reads from global memory into shared memory
2. for each thread, which B elements it reads from global memory into shared memory
3. for each thread, which A elements it reads from shared memory into registers
4. for each thread, which B elements it reads from shared memory into registers
5. for each thread, which C elements it calculates from registers
6. for each thread, which C elements it reads from registers and writes to global memory

**Nothing here is guessed.** `thread_tables.py` copies `gemm_method_0_fixed.cu` to `/tmp`, shrinks the five
constants (4 / 4 / 4 and 2 / 2), inserts six `printf` probes (one per step), runs the kernel on the GPU,
parses what every thread printed, **checks every value against a formula** (`A[m][k] = m + k`,
`B[k][n] = (k + 2n) mod 3`, `sum += reg_a * reg_b` at every step, final sum against a CPU product), and only
then prints the tables. The kernel in the repo is never edited. The run reports `mismatches vs CPU: 0`.

### 41.1 The setup

The problem: C (4 x 8) = A (4 x 8) times B (8 x 8), `alpha = 1`, `beta = 0`.

| variable | formula in the code | value |
|---|---|---|
| `blockDim` = (x, y) | `(BN / TN, BM / TM)` | (2, 2), so 4 threads per block |
| `gridDim` = (x, y) | `(DIV_UP(N, BN), DIV_UP(M, BM))` | (2, 1), so 2 blocks (`bx` = 0, 1) |
| `thread_nums` | `(BM / TM) * (BN / TN)` | 4 |
| `ldg_a_num`, `ldg_b_num` | `BM * BK / thread_nums / 4` | 1 each |
| `A_TILE_ROW_STRIDE` | `BM / ldg_a_num` | 4 |
| `B_TILE_ROW_STRIDE` | `BK / ldg_b_num` | 4 |
| number of passes of `for bk` | `K / BK` | 2 (`bk` = 0 and 4) |

```
 C (4 x 8) is cut into two 4 x 4 tiles, one per block. Each thread owns a 2 x 2 patch.

          block bx=0                 block bx=1
        n0  n1 | n2  n3          n4  n5 | n6  n7
   m0   [ t0   |  t1 ]          [ t0   |  t1 ]        t0 = (tx0, ty0)   t1 = (tx1, ty0)
   m1   [      |     ]          [      |     ]        t2 = (tx0, ty1)   t3 = (tx1, ty1)
        -------+-------         -------+-------
   m2   [ t2   |  t3 ]          [ t2   |  t3 ]
   m3   [      |     ]          [      |     ]
```

### 41.2 Table 0a: the constants every thread computes at the top of the kernel

```cpp
const int tid = ty * blockDim.x + tx;
int A_TILE_COL = (tid % (BLOCK_SIZE_K / 4)) * 4;   int A_TILE_ROW = tid / (BLOCK_SIZE_K / 4);
int B_TILE_COL = (tid % (BLOCK_SIZE_N / 4)) * 4;   int B_TILE_ROW = tid / (BLOCK_SIZE_N / 4);
```

| bx | by | tx | ty | tid=ty*2+tx | A_TILE_ROW | A_TILE_COL | B_TILE_ROW | B_TILE_COL | C rows owned | C cols owned |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0..1 | 0..1 |
| 0 | 0 | 1 | 0 | 1 | 1 | 0 | 1 | 0 | 0..1 | 2..3 |
| 0 | 0 | 0 | 1 | 2 | 2 | 0 | 2 | 0 | 2..3 | 0..1 |
| 0 | 0 | 1 | 1 | 3 | 3 | 0 | 3 | 0 | 2..3 | 2..3 |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0..1 | 4..5 |
| 1 | 0 | 1 | 0 | 1 | 1 | 0 | 1 | 0 | 0..1 | 6..7 |
| 1 | 0 | 0 | 1 | 2 | 2 | 0 | 2 | 0 | 2..3 | 4..5 |
| 1 | 0 | 1 | 1 | 3 | 3 | 0 | 3 | 0 | 2..3 | 6..7 |

**Each thread has two jobs, and it uses a different name for each:**

- **Loading** (steps 1 and 2) uses the flat number `tid`. Each thread grabs one row of 4 values.
- **Computing** (steps 3 to 5) uses `(tx, ty)`. Each thread owns a 2 x 2 patch of C.

Thread 3 loads row 3 of the tile, but it computes C rows 2 and 3. These are unrelated jobs.

### 41.3 Table 0b and the loop logic

```cpp
for (int bk = 0; bk < K; bk += BLOCK_SIZE_K) {   // steps 1,2: load      -> __syncthreads()
    ...                                          // steps 3,4,5: compute -> __syncthreads()
    base_A += BLOCK_SIZE_K;                      // A slides right
    base_B += BLOCK_SIZE_K * N;                  // B slides down
}
// step 6: write C once, after the loop
```

| iteration | bk | k slice loaded | base_A offset (elements) | base_B offset, bx=0 | base_B offset, bx=1 |
|---|---|---|---|---|---|
| 0 | 0 | 0..3 | 0 | 0 | 4 |
| 1 | 4 | 4..7 | 4 | 32 | 36 |

```
 start block (bx, by)
        |
   sum[2][2] = 0                       (per thread, in registers)
        |
  +--> bk < K ?  --no------------------------------+
  |       | yes                                    |
  |  [1] each thread: A global -> SM_A (transposed)|
  |  [2] each thread: B global -> SM_B             |
  |       |                                        |
  |  __syncthreads()   "the tile is complete"      |
  |       |                                        |
  |  for k_inner = 0..3:                           |
  |     [3] SM_A -> reg_a[0..1]                    |
  |     [4] SM_B -> reg_b[0..1]                    |
  |     [5] sum[rm][rn] += reg_a[rm]*reg_b[rn]  x4 |
  |       |                                        |
  |  __syncthreads()   "everyone is done reading"  |
  |  base_A += 4 ; base_B += 4*N ; bk += 4         |
  +-------+                                        |
                                                   v
                          [6] sum[][] -> global C, then end
```

### 41.4 Table 1: global A into shared SM_A, per thread

```cpp
for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {   // 0; 0 < 4; += 4   -> runs ONCE
    int a_row = i + A_TILE_ROW;   int a_col = A_TILE_COL;     // a_row = tid, a_col = 0
    const half* gptr = base_A + a_row * K + a_col;
    half4_t v = load_half4(gptr);                             // 4 halves in ONE load
    SM_A(a_col+0, a_row) = v.x;   SM_A(a_col+1, a_row) = v.y; // note the swap: (k, m)
    SM_A(a_col+2, a_row) = v.z;   SM_A(a_col+3, a_row) = v.w; // flat index = k * BM + m
}
```

Each thread reads one row of A (4 values along k) and writes it **down a column** of `SM_A`. A is stored
transposed in shared memory. Both blocks (`bx = 0` and `bx = 1`) load the same 8 pieces of A, because both
need all rows of A and differ only in the columns of B.

| bx | tid | ty | tx | bk | i | a_row | a_col | gptr - A (elements) | reads from global | values | writes to shared SM_A(row_k, col_m) | shared flat idx (k*4+m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0*8+0 = 0 | A[0][0..3] | 0 1 2 3 | SM_A(0..3, 0) | 0, 4, 8, 12 |
| 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0*8+4 = 4 | A[0][4..7] | 4 5 6 7 | SM_A(0..3, 0) | 0, 4, 8, 12 |
| 0 | 1 | 0 | 1 | 0 | 0 | 1 | 0 | 1*8+0 = 8 | A[1][0..3] | 1 2 3 4 | SM_A(0..3, 1) | 1, 5, 9, 13 |
| 0 | 1 | 0 | 1 | 4 | 0 | 1 | 0 | 1*8+4 = 12 | A[1][4..7] | 5 6 7 8 | SM_A(0..3, 1) | 1, 5, 9, 13 |
| 0 | 2 | 1 | 0 | 0 | 0 | 2 | 0 | 2*8+0 = 16 | A[2][0..3] | 2 3 4 5 | SM_A(0..3, 2) | 2, 6, 10, 14 |
| 0 | 2 | 1 | 0 | 4 | 0 | 2 | 0 | 2*8+4 = 20 | A[2][4..7] | 6 7 8 9 | SM_A(0..3, 2) | 2, 6, 10, 14 |
| 0 | 3 | 1 | 1 | 0 | 0 | 3 | 0 | 3*8+0 = 24 | A[3][0..3] | 3 4 5 6 | SM_A(0..3, 3) | 3, 7, 11, 15 |
| 0 | 3 | 1 | 1 | 4 | 0 | 3 | 0 | 3*8+4 = 28 | A[3][4..7] | 7 8 9 10 | SM_A(0..3, 3) | 3, 7, 11, 15 |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0*8+0 = 0 | A[0][0..3] | 0 1 2 3 | SM_A(0..3, 0) | 0, 4, 8, 12 |
| 1 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0*8+4 = 4 | A[0][4..7] | 4 5 6 7 | SM_A(0..3, 0) | 0, 4, 8, 12 |
| 1 | 1 | 0 | 1 | 0 | 0 | 1 | 0 | 1*8+0 = 8 | A[1][0..3] | 1 2 3 4 | SM_A(0..3, 1) | 1, 5, 9, 13 |
| 1 | 1 | 0 | 1 | 4 | 0 | 1 | 0 | 1*8+4 = 12 | A[1][4..7] | 5 6 7 8 | SM_A(0..3, 1) | 1, 5, 9, 13 |
| 1 | 2 | 1 | 0 | 0 | 0 | 2 | 0 | 2*8+0 = 16 | A[2][0..3] | 2 3 4 5 | SM_A(0..3, 2) | 2, 6, 10, 14 |
| 1 | 2 | 1 | 0 | 4 | 0 | 2 | 0 | 2*8+4 = 20 | A[2][4..7] | 6 7 8 9 | SM_A(0..3, 2) | 2, 6, 10, 14 |
| 1 | 3 | 1 | 1 | 0 | 0 | 3 | 0 | 3*8+0 = 24 | A[3][0..3] | 3 4 5 6 | SM_A(0..3, 3) | 3, 7, 11, 15 |
| 1 | 3 | 1 | 1 | 4 | 0 | 3 | 0 | 3*8+4 = 28 | A[3][4..7] | 7 8 9 10 | SM_A(0..3, 3) | 3, 7, 11, 15 |

`SM_A` after chunk 0 as a grid (the flat index is `k*4 + m`):

```
            m0  m1  m2  m3
   k0  ->    0   1   2   3       <- tid0 fills column m0, tid1 column m1, tid2 column m2, tid3 column m3
   k1  ->    1   2   3   4          (each thread fills ONE COLUMN)
   k2  ->    2   3   4   5
   k3  ->    3   4   5   6
```

### 41.5 Table 2: global B into shared SM_B, per thread

```cpp
for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {   // runs ONCE
    int b_row = i + B_TILE_ROW;   int b_col = B_TILE_COL;     // b_row = tid, b_col = 0
    const half* gptr = base_B + b_row * N + b_col;            // base_B = B + bx*BN, slides down
    half4_t v = load_half4(gptr);
    SM_B(b_row, b_col+0) = v.x;  ...  SM_B(b_row, b_col+3) = v.w;   // flat index = k * BN + n
}
```

`SM_B` is **not** transposed: each thread writes one row of 4 values straight across.

| bx | tid | ty | tx | bk | i | b_row | b_col | gptr - B (elements) | reads from global | values | writes to shared SM_B(row_k, col_n) | shared flat idx (k*4+n) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0*8+0 = 0 | B[0][0..3] | 0 2 1 0 | SM_B(0, 0..3) | 0, 1, 2, 3 |
| 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 4*8+0 = 32 | B[4][0..3] | 1 0 2 1 | SM_B(0, 0..3) | 0, 1, 2, 3 |
| 0 | 1 | 0 | 1 | 0 | 0 | 1 | 0 | 1*8+0 = 8 | B[1][0..3] | 1 0 2 1 | SM_B(1, 0..3) | 4, 5, 6, 7 |
| 0 | 1 | 0 | 1 | 4 | 0 | 1 | 0 | 5*8+0 = 40 | B[5][0..3] | 2 1 0 2 | SM_B(1, 0..3) | 4, 5, 6, 7 |
| 0 | 2 | 1 | 0 | 0 | 0 | 2 | 0 | 2*8+0 = 16 | B[2][0..3] | 2 1 0 2 | SM_B(2, 0..3) | 8, 9, 10, 11 |
| 0 | 2 | 1 | 0 | 4 | 0 | 2 | 0 | 6*8+0 = 48 | B[6][0..3] | 0 2 1 0 | SM_B(2, 0..3) | 8, 9, 10, 11 |
| 0 | 3 | 1 | 1 | 0 | 0 | 3 | 0 | 3*8+0 = 24 | B[3][0..3] | 0 2 1 0 | SM_B(3, 0..3) | 12, 13, 14, 15 |
| 0 | 3 | 1 | 1 | 4 | 0 | 3 | 0 | 7*8+0 = 56 | B[7][0..3] | 1 0 2 1 | SM_B(3, 0..3) | 12, 13, 14, 15 |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0*8+4 = 4 | B[0][4..7] | 2 1 0 2 | SM_B(0, 0..3) | 0, 1, 2, 3 |
| 1 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 4*8+4 = 36 | B[4][4..7] | 0 2 1 0 | SM_B(0, 0..3) | 0, 1, 2, 3 |
| 1 | 1 | 0 | 1 | 0 | 0 | 1 | 0 | 1*8+4 = 12 | B[1][4..7] | 0 2 1 0 | SM_B(1, 0..3) | 4, 5, 6, 7 |
| 1 | 1 | 0 | 1 | 4 | 0 | 1 | 0 | 5*8+4 = 44 | B[5][4..7] | 1 0 2 1 | SM_B(1, 0..3) | 4, 5, 6, 7 |
| 1 | 2 | 1 | 0 | 0 | 0 | 2 | 0 | 2*8+4 = 20 | B[2][4..7] | 1 0 2 1 | SM_B(2, 0..3) | 8, 9, 10, 11 |
| 1 | 2 | 1 | 0 | 4 | 0 | 2 | 0 | 6*8+4 = 52 | B[6][4..7] | 2 1 0 2 | SM_B(2, 0..3) | 8, 9, 10, 11 |
| 1 | 3 | 1 | 1 | 0 | 0 | 3 | 0 | 3*8+4 = 28 | B[3][4..7] | 2 1 0 2 | SM_B(3, 0..3) | 12, 13, 14, 15 |
| 1 | 3 | 1 | 1 | 4 | 0 | 3 | 0 | 7*8+4 = 60 | B[7][4..7] | 0 2 1 0 | SM_B(3, 0..3) | 12, 13, 14, 15 |

### 41.6 Table 3: shared SM_A into the register reg_a, per thread

```cpp
for (int k_inner = 0; k_inner < BLOCK_SIZE_K; ++k_inner) {      // 0..3
    for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {                // 0..1
        int row_in_block = ty * THREAD_SIZE_M + rm;             // ty picks the rows
        reg_a[rm] = __half2float(SM_A(k_inner, row_in_block));  // shared index = k_inner*4 + row_in_block
    }
```

Both chunks, all eight threads. Threads of the same `ty` read the same A numbers (so threads 0 and 1 are
identical, and threads 2 and 3 are identical), and block `bx = 1` reads exactly the same A numbers as block
`bx = 0` (I checked that the 32 rows of each block match, apart from the `bx` column). For chunk 1 the global
column is `4 + k_inner`.

| bx | tid | ty | tx | bk | k_inner | row_in_block (rm=0) | SM_A flat idx | same element in global | reg_a[0] | row_in_block (rm=1) | SM_A flat idx | same element in global | reg_a[1] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | A[0][0] | 0 | 1 | 1 | A[1][0] | 1 |
| 0 | 0 | 0 | 0 | 0 | 1 | 0 | 4 | A[0][1] | 1 | 1 | 5 | A[1][1] | 2 |
| 0 | 0 | 0 | 0 | 0 | 2 | 0 | 8 | A[0][2] | 2 | 1 | 9 | A[1][2] | 3 |
| 0 | 0 | 0 | 0 | 0 | 3 | 0 | 12 | A[0][3] | 3 | 1 | 13 | A[1][3] | 4 |
| 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | A[0][4] | 4 | 1 | 1 | A[1][4] | 5 |
| 0 | 0 | 0 | 0 | 4 | 1 | 0 | 4 | A[0][5] | 5 | 1 | 5 | A[1][5] | 6 |
| 0 | 0 | 0 | 0 | 4 | 2 | 0 | 8 | A[0][6] | 6 | 1 | 9 | A[1][6] | 7 |
| 0 | 0 | 0 | 0 | 4 | 3 | 0 | 12 | A[0][7] | 7 | 1 | 13 | A[1][7] | 8 |
| 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | A[0][0] | 0 | 1 | 1 | A[1][0] | 1 |
| 0 | 1 | 0 | 1 | 0 | 1 | 0 | 4 | A[0][1] | 1 | 1 | 5 | A[1][1] | 2 |
| 0 | 1 | 0 | 1 | 0 | 2 | 0 | 8 | A[0][2] | 2 | 1 | 9 | A[1][2] | 3 |
| 0 | 1 | 0 | 1 | 0 | 3 | 0 | 12 | A[0][3] | 3 | 1 | 13 | A[1][3] | 4 |
| 0 | 1 | 0 | 1 | 4 | 0 | 0 | 0 | A[0][4] | 4 | 1 | 1 | A[1][4] | 5 |
| 0 | 1 | 0 | 1 | 4 | 1 | 0 | 4 | A[0][5] | 5 | 1 | 5 | A[1][5] | 6 |
| 0 | 1 | 0 | 1 | 4 | 2 | 0 | 8 | A[0][6] | 6 | 1 | 9 | A[1][6] | 7 |
| 0 | 1 | 0 | 1 | 4 | 3 | 0 | 12 | A[0][7] | 7 | 1 | 13 | A[1][7] | 8 |
| 0 | 2 | 1 | 0 | 0 | 0 | 2 | 2 | A[2][0] | 2 | 3 | 3 | A[3][0] | 3 |
| 0 | 2 | 1 | 0 | 0 | 1 | 2 | 6 | A[2][1] | 3 | 3 | 7 | A[3][1] | 4 |
| 0 | 2 | 1 | 0 | 0 | 2 | 2 | 10 | A[2][2] | 4 | 3 | 11 | A[3][2] | 5 |
| 0 | 2 | 1 | 0 | 0 | 3 | 2 | 14 | A[2][3] | 5 | 3 | 15 | A[3][3] | 6 |
| 0 | 2 | 1 | 0 | 4 | 0 | 2 | 2 | A[2][4] | 6 | 3 | 3 | A[3][4] | 7 |
| 0 | 2 | 1 | 0 | 4 | 1 | 2 | 6 | A[2][5] | 7 | 3 | 7 | A[3][5] | 8 |
| 0 | 2 | 1 | 0 | 4 | 2 | 2 | 10 | A[2][6] | 8 | 3 | 11 | A[3][6] | 9 |
| 0 | 2 | 1 | 0 | 4 | 3 | 2 | 14 | A[2][7] | 9 | 3 | 15 | A[3][7] | 10 |
| 0 | 3 | 1 | 1 | 0 | 0 | 2 | 2 | A[2][0] | 2 | 3 | 3 | A[3][0] | 3 |
| 0 | 3 | 1 | 1 | 0 | 1 | 2 | 6 | A[2][1] | 3 | 3 | 7 | A[3][1] | 4 |
| 0 | 3 | 1 | 1 | 0 | 2 | 2 | 10 | A[2][2] | 4 | 3 | 11 | A[3][2] | 5 |
| 0 | 3 | 1 | 1 | 0 | 3 | 2 | 14 | A[2][3] | 5 | 3 | 15 | A[3][3] | 6 |
| 0 | 3 | 1 | 1 | 4 | 0 | 2 | 2 | A[2][4] | 6 | 3 | 3 | A[3][4] | 7 |
| 0 | 3 | 1 | 1 | 4 | 1 | 2 | 6 | A[2][5] | 7 | 3 | 7 | A[3][5] | 8 |
| 0 | 3 | 1 | 1 | 4 | 2 | 2 | 10 | A[2][6] | 8 | 3 | 11 | A[3][6] | 9 |
| 0 | 3 | 1 | 1 | 4 | 3 | 2 | 14 | A[2][7] | 9 | 3 | 15 | A[3][7] | 10 |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | A[0][0] | 0 | 1 | 1 | A[1][0] | 1 |
| 1 | 0 | 0 | 0 | 0 | 1 | 0 | 4 | A[0][1] | 1 | 1 | 5 | A[1][1] | 2 |
| 1 | 0 | 0 | 0 | 0 | 2 | 0 | 8 | A[0][2] | 2 | 1 | 9 | A[1][2] | 3 |
| 1 | 0 | 0 | 0 | 0 | 3 | 0 | 12 | A[0][3] | 3 | 1 | 13 | A[1][3] | 4 |
| 1 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | A[0][4] | 4 | 1 | 1 | A[1][4] | 5 |
| 1 | 0 | 0 | 0 | 4 | 1 | 0 | 4 | A[0][5] | 5 | 1 | 5 | A[1][5] | 6 |
| 1 | 0 | 0 | 0 | 4 | 2 | 0 | 8 | A[0][6] | 6 | 1 | 9 | A[1][6] | 7 |
| 1 | 0 | 0 | 0 | 4 | 3 | 0 | 12 | A[0][7] | 7 | 1 | 13 | A[1][7] | 8 |
| 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | A[0][0] | 0 | 1 | 1 | A[1][0] | 1 |
| 1 | 1 | 0 | 1 | 0 | 1 | 0 | 4 | A[0][1] | 1 | 1 | 5 | A[1][1] | 2 |
| 1 | 1 | 0 | 1 | 0 | 2 | 0 | 8 | A[0][2] | 2 | 1 | 9 | A[1][2] | 3 |
| 1 | 1 | 0 | 1 | 0 | 3 | 0 | 12 | A[0][3] | 3 | 1 | 13 | A[1][3] | 4 |
| 1 | 1 | 0 | 1 | 4 | 0 | 0 | 0 | A[0][4] | 4 | 1 | 1 | A[1][4] | 5 |
| 1 | 1 | 0 | 1 | 4 | 1 | 0 | 4 | A[0][5] | 5 | 1 | 5 | A[1][5] | 6 |
| 1 | 1 | 0 | 1 | 4 | 2 | 0 | 8 | A[0][6] | 6 | 1 | 9 | A[1][6] | 7 |
| 1 | 1 | 0 | 1 | 4 | 3 | 0 | 12 | A[0][7] | 7 | 1 | 13 | A[1][7] | 8 |
| 1 | 2 | 1 | 0 | 0 | 0 | 2 | 2 | A[2][0] | 2 | 3 | 3 | A[3][0] | 3 |
| 1 | 2 | 1 | 0 | 0 | 1 | 2 | 6 | A[2][1] | 3 | 3 | 7 | A[3][1] | 4 |
| 1 | 2 | 1 | 0 | 0 | 2 | 2 | 10 | A[2][2] | 4 | 3 | 11 | A[3][2] | 5 |
| 1 | 2 | 1 | 0 | 0 | 3 | 2 | 14 | A[2][3] | 5 | 3 | 15 | A[3][3] | 6 |
| 1 | 2 | 1 | 0 | 4 | 0 | 2 | 2 | A[2][4] | 6 | 3 | 3 | A[3][4] | 7 |
| 1 | 2 | 1 | 0 | 4 | 1 | 2 | 6 | A[2][5] | 7 | 3 | 7 | A[3][5] | 8 |
| 1 | 2 | 1 | 0 | 4 | 2 | 2 | 10 | A[2][6] | 8 | 3 | 11 | A[3][6] | 9 |
| 1 | 2 | 1 | 0 | 4 | 3 | 2 | 14 | A[2][7] | 9 | 3 | 15 | A[3][7] | 10 |
| 1 | 3 | 1 | 1 | 0 | 0 | 2 | 2 | A[2][0] | 2 | 3 | 3 | A[3][0] | 3 |
| 1 | 3 | 1 | 1 | 0 | 1 | 2 | 6 | A[2][1] | 3 | 3 | 7 | A[3][1] | 4 |
| 1 | 3 | 1 | 1 | 0 | 2 | 2 | 10 | A[2][2] | 4 | 3 | 11 | A[3][2] | 5 |
| 1 | 3 | 1 | 1 | 0 | 3 | 2 | 14 | A[2][3] | 5 | 3 | 15 | A[3][3] | 6 |
| 1 | 3 | 1 | 1 | 4 | 0 | 2 | 2 | A[2][4] | 6 | 3 | 3 | A[3][4] | 7 |
| 1 | 3 | 1 | 1 | 4 | 1 | 2 | 6 | A[2][5] | 7 | 3 | 7 | A[3][5] | 8 |
| 1 | 3 | 1 | 1 | 4 | 2 | 2 | 10 | A[2][6] | 8 | 3 | 11 | A[3][6] | 9 |
| 1 | 3 | 1 | 1 | 4 | 3 | 2 | 14 | A[2][7] | 9 | 3 | 15 | A[3][7] | 10 |

### 41.7 Table 4: shared SM_B into the register reg_b, per thread

```cpp
    for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {                // 0..1
        int col_in_block = tx * THREAD_SIZE_N + rn;             // tx picks the columns
        reg_b[rn] = __half2float(SM_B(k_inner, col_in_block));  // shared index = k_inner*4 + col_in_block
    }
```

Threads of the same `tx` read the same B numbers (threads 0 and 2, threads 1 and 3). Block `bx = 1` reads the
same shared indices as block `bx = 0`, but they hold different numbers because its tile came from columns 4
to 7. Between tables 3 and 4: thread 0 shares its A numbers with thread 1 and its B numbers with thread 2.

| bx | tid | ty | tx | bk | k_inner | col_in_block (rn=0) | SM_B flat idx | same element in global | reg_b[0] | col_in_block (rn=1) | SM_B flat idx | same element in global | reg_b[1] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | B[0][0] | 0 | 1 | 1 | B[0][1] | 2 |
| 0 | 0 | 0 | 0 | 0 | 1 | 0 | 4 | B[1][0] | 1 | 1 | 5 | B[1][1] | 0 |
| 0 | 0 | 0 | 0 | 0 | 2 | 0 | 8 | B[2][0] | 2 | 1 | 9 | B[2][1] | 1 |
| 0 | 0 | 0 | 0 | 0 | 3 | 0 | 12 | B[3][0] | 0 | 1 | 13 | B[3][1] | 2 |
| 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | B[4][0] | 1 | 1 | 1 | B[4][1] | 0 |
| 0 | 0 | 0 | 0 | 4 | 1 | 0 | 4 | B[5][0] | 2 | 1 | 5 | B[5][1] | 1 |
| 0 | 0 | 0 | 0 | 4 | 2 | 0 | 8 | B[6][0] | 0 | 1 | 9 | B[6][1] | 2 |
| 0 | 0 | 0 | 0 | 4 | 3 | 0 | 12 | B[7][0] | 1 | 1 | 13 | B[7][1] | 0 |
| 0 | 1 | 0 | 1 | 0 | 0 | 2 | 2 | B[0][2] | 1 | 3 | 3 | B[0][3] | 0 |
| 0 | 1 | 0 | 1 | 0 | 1 | 2 | 6 | B[1][2] | 2 | 3 | 7 | B[1][3] | 1 |
| 0 | 1 | 0 | 1 | 0 | 2 | 2 | 10 | B[2][2] | 0 | 3 | 11 | B[2][3] | 2 |
| 0 | 1 | 0 | 1 | 0 | 3 | 2 | 14 | B[3][2] | 1 | 3 | 15 | B[3][3] | 0 |
| 0 | 1 | 0 | 1 | 4 | 0 | 2 | 2 | B[4][2] | 2 | 3 | 3 | B[4][3] | 1 |
| 0 | 1 | 0 | 1 | 4 | 1 | 2 | 6 | B[5][2] | 0 | 3 | 7 | B[5][3] | 2 |
| 0 | 1 | 0 | 1 | 4 | 2 | 2 | 10 | B[6][2] | 1 | 3 | 11 | B[6][3] | 0 |
| 0 | 1 | 0 | 1 | 4 | 3 | 2 | 14 | B[7][2] | 2 | 3 | 15 | B[7][3] | 1 |
| 0 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | B[0][0] | 0 | 1 | 1 | B[0][1] | 2 |
| 0 | 2 | 1 | 0 | 0 | 1 | 0 | 4 | B[1][0] | 1 | 1 | 5 | B[1][1] | 0 |
| 0 | 2 | 1 | 0 | 0 | 2 | 0 | 8 | B[2][0] | 2 | 1 | 9 | B[2][1] | 1 |
| 0 | 2 | 1 | 0 | 0 | 3 | 0 | 12 | B[3][0] | 0 | 1 | 13 | B[3][1] | 2 |
| 0 | 2 | 1 | 0 | 4 | 0 | 0 | 0 | B[4][0] | 1 | 1 | 1 | B[4][1] | 0 |
| 0 | 2 | 1 | 0 | 4 | 1 | 0 | 4 | B[5][0] | 2 | 1 | 5 | B[5][1] | 1 |
| 0 | 2 | 1 | 0 | 4 | 2 | 0 | 8 | B[6][0] | 0 | 1 | 9 | B[6][1] | 2 |
| 0 | 2 | 1 | 0 | 4 | 3 | 0 | 12 | B[7][0] | 1 | 1 | 13 | B[7][1] | 0 |
| 0 | 3 | 1 | 1 | 0 | 0 | 2 | 2 | B[0][2] | 1 | 3 | 3 | B[0][3] | 0 |
| 0 | 3 | 1 | 1 | 0 | 1 | 2 | 6 | B[1][2] | 2 | 3 | 7 | B[1][3] | 1 |
| 0 | 3 | 1 | 1 | 0 | 2 | 2 | 10 | B[2][2] | 0 | 3 | 11 | B[2][3] | 2 |
| 0 | 3 | 1 | 1 | 0 | 3 | 2 | 14 | B[3][2] | 1 | 3 | 15 | B[3][3] | 0 |
| 0 | 3 | 1 | 1 | 4 | 0 | 2 | 2 | B[4][2] | 2 | 3 | 3 | B[4][3] | 1 |
| 0 | 3 | 1 | 1 | 4 | 1 | 2 | 6 | B[5][2] | 0 | 3 | 7 | B[5][3] | 2 |
| 0 | 3 | 1 | 1 | 4 | 2 | 2 | 10 | B[6][2] | 1 | 3 | 11 | B[6][3] | 0 |
| 0 | 3 | 1 | 1 | 4 | 3 | 2 | 14 | B[7][2] | 2 | 3 | 15 | B[7][3] | 1 |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | B[0][4] | 2 | 1 | 1 | B[0][5] | 1 |
| 1 | 0 | 0 | 0 | 0 | 1 | 0 | 4 | B[1][4] | 0 | 1 | 5 | B[1][5] | 2 |
| 1 | 0 | 0 | 0 | 0 | 2 | 0 | 8 | B[2][4] | 1 | 1 | 9 | B[2][5] | 0 |
| 1 | 0 | 0 | 0 | 0 | 3 | 0 | 12 | B[3][4] | 2 | 1 | 13 | B[3][5] | 1 |
| 1 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | B[4][4] | 0 | 1 | 1 | B[4][5] | 2 |
| 1 | 0 | 0 | 0 | 4 | 1 | 0 | 4 | B[5][4] | 1 | 1 | 5 | B[5][5] | 0 |
| 1 | 0 | 0 | 0 | 4 | 2 | 0 | 8 | B[6][4] | 2 | 1 | 9 | B[6][5] | 1 |
| 1 | 0 | 0 | 0 | 4 | 3 | 0 | 12 | B[7][4] | 0 | 1 | 13 | B[7][5] | 2 |
| 1 | 1 | 0 | 1 | 0 | 0 | 2 | 2 | B[0][6] | 0 | 3 | 3 | B[0][7] | 2 |
| 1 | 1 | 0 | 1 | 0 | 1 | 2 | 6 | B[1][6] | 1 | 3 | 7 | B[1][7] | 0 |
| 1 | 1 | 0 | 1 | 0 | 2 | 2 | 10 | B[2][6] | 2 | 3 | 11 | B[2][7] | 1 |
| 1 | 1 | 0 | 1 | 0 | 3 | 2 | 14 | B[3][6] | 0 | 3 | 15 | B[3][7] | 2 |
| 1 | 1 | 0 | 1 | 4 | 0 | 2 | 2 | B[4][6] | 1 | 3 | 3 | B[4][7] | 0 |
| 1 | 1 | 0 | 1 | 4 | 1 | 2 | 6 | B[5][6] | 2 | 3 | 7 | B[5][7] | 1 |
| 1 | 1 | 0 | 1 | 4 | 2 | 2 | 10 | B[6][6] | 0 | 3 | 11 | B[6][7] | 2 |
| 1 | 1 | 0 | 1 | 4 | 3 | 2 | 14 | B[7][6] | 1 | 3 | 15 | B[7][7] | 0 |
| 1 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | B[0][4] | 2 | 1 | 1 | B[0][5] | 1 |
| 1 | 2 | 1 | 0 | 0 | 1 | 0 | 4 | B[1][4] | 0 | 1 | 5 | B[1][5] | 2 |
| 1 | 2 | 1 | 0 | 0 | 2 | 0 | 8 | B[2][4] | 1 | 1 | 9 | B[2][5] | 0 |
| 1 | 2 | 1 | 0 | 0 | 3 | 0 | 12 | B[3][4] | 2 | 1 | 13 | B[3][5] | 1 |
| 1 | 2 | 1 | 0 | 4 | 0 | 0 | 0 | B[4][4] | 0 | 1 | 1 | B[4][5] | 2 |
| 1 | 2 | 1 | 0 | 4 | 1 | 0 | 4 | B[5][4] | 1 | 1 | 5 | B[5][5] | 0 |
| 1 | 2 | 1 | 0 | 4 | 2 | 0 | 8 | B[6][4] | 2 | 1 | 9 | B[6][5] | 1 |
| 1 | 2 | 1 | 0 | 4 | 3 | 0 | 12 | B[7][4] | 0 | 1 | 13 | B[7][5] | 2 |
| 1 | 3 | 1 | 1 | 0 | 0 | 2 | 2 | B[0][6] | 0 | 3 | 3 | B[0][7] | 2 |
| 1 | 3 | 1 | 1 | 0 | 1 | 2 | 6 | B[1][6] | 1 | 3 | 7 | B[1][7] | 0 |
| 1 | 3 | 1 | 1 | 0 | 2 | 2 | 10 | B[2][6] | 2 | 3 | 11 | B[2][7] | 1 |
| 1 | 3 | 1 | 1 | 0 | 3 | 2 | 14 | B[3][6] | 0 | 3 | 15 | B[3][7] | 2 |
| 1 | 3 | 1 | 1 | 4 | 0 | 2 | 2 | B[4][6] | 1 | 3 | 3 | B[4][7] | 0 |
| 1 | 3 | 1 | 1 | 4 | 1 | 2 | 6 | B[5][6] | 2 | 3 | 7 | B[5][7] | 1 |
| 1 | 3 | 1 | 1 | 4 | 2 | 2 | 10 | B[6][6] | 0 | 3 | 11 | B[6][7] | 2 |
| 1 | 3 | 1 | 1 | 4 | 3 | 2 | 14 | B[7][6] | 1 | 3 | 15 | B[7][7] | 0 |

### 41.8 Table 5: registers into sum, which C elements each thread calculates

```cpp
for (int rm = 0; rm < THREAD_SIZE_M; ++rm)
    for (int rn = 0; rn < THREAD_SIZE_N; ++rn)
        sum[rm][rn] += reg_a[rm] * reg_b[rn];     // outer product: 2 x 2 = 4 FMAs per k_inner
```

`sum[rm][rn]` belongs to `C[ty*2 + rm][bx*4 + tx*2 + rn]`. It keeps growing across **both** passes of the `bk`
loop.

| bx | tid | ty | tx | rm | rn | sum[rm][rn] is for | sum after chunk 0 (bk=0) | + chunk 1 (bk=4) | sum at loop end | CPU check: sum_k A[m][k]*B[k][n] |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | C[0][0] | 5 | 21 | 26 | 26 |
| 0 | 0 | 0 | 0 | 0 | 1 | C[0][1] | 8 | 17 | 25 | 25 |
| 0 | 0 | 0 | 0 | 1 | 0 | C[1][0] | 8 | 25 | 33 | 33 |
| 0 | 0 | 0 | 0 | 1 | 1 | C[1][1] | 13 | 20 | 33 | 33 |
| 0 | 1 | 0 | 1 | 0 | 0 | C[0][2] | 5 | 28 | 33 | 33 |
| 0 | 1 | 0 | 1 | 0 | 1 | C[0][3] | 5 | 21 | 26 | 26 |
| 0 | 1 | 0 | 1 | 1 | 0 | C[1][2] | 9 | 33 | 42 | 42 |
| 0 | 1 | 0 | 1 | 1 | 1 | C[1][3] | 8 | 25 | 33 | 33 |
| 0 | 2 | 1 | 0 | 0 | 0 | C[2][0] | 11 | 29 | 40 | 40 |
| 0 | 2 | 1 | 0 | 0 | 1 | C[2][1] | 18 | 23 | 41 | 41 |
| 0 | 2 | 1 | 0 | 1 | 0 | C[3][0] | 14 | 33 | 47 | 47 |
| 0 | 2 | 1 | 0 | 1 | 1 | C[3][1] | 23 | 26 | 49 | 49 |
| 0 | 3 | 1 | 1 | 0 | 0 | C[2][2] | 13 | 38 | 51 | 51 |
| 0 | 3 | 1 | 1 | 0 | 1 | C[2][3] | 11 | 29 | 40 | 40 |
| 0 | 3 | 1 | 1 | 1 | 0 | C[3][2] | 17 | 43 | 60 | 60 |
| 0 | 3 | 1 | 1 | 1 | 1 | C[3][3] | 14 | 33 | 47 | 47 |
| 1 | 0 | 0 | 0 | 0 | 0 | C[0][4] | 8 | 17 | 25 | 25 |
| 1 | 0 | 0 | 0 | 0 | 1 | C[0][5] | 5 | 28 | 33 | 33 |
| 1 | 0 | 0 | 0 | 1 | 0 | C[1][4] | 13 | 20 | 33 | 33 |
| 1 | 0 | 0 | 0 | 1 | 1 | C[1][5] | 9 | 33 | 42 | 42 |
| 1 | 1 | 0 | 1 | 0 | 0 | C[0][6] | 5 | 21 | 26 | 26 |
| 1 | 1 | 0 | 1 | 0 | 1 | C[0][7] | 8 | 17 | 25 | 25 |
| 1 | 1 | 0 | 1 | 1 | 0 | C[1][6] | 8 | 25 | 33 | 33 |
| 1 | 1 | 0 | 1 | 1 | 1 | C[1][7] | 13 | 20 | 33 | 33 |
| 1 | 2 | 1 | 0 | 0 | 0 | C[2][4] | 18 | 23 | 41 | 41 |
| 1 | 2 | 1 | 0 | 0 | 1 | C[2][5] | 13 | 38 | 51 | 51 |
| 1 | 2 | 1 | 0 | 1 | 0 | C[3][4] | 23 | 26 | 49 | 49 |
| 1 | 2 | 1 | 0 | 1 | 1 | C[3][5] | 17 | 43 | 60 | 60 |
| 1 | 3 | 1 | 1 | 0 | 0 | C[2][6] | 11 | 29 | 40 | 40 |
| 1 | 3 | 1 | 1 | 0 | 1 | C[2][7] | 18 | 23 | 41 | 41 |
| 1 | 3 | 1 | 1 | 1 | 0 | C[3][6] | 14 | 33 | 47 | 47 |
| 1 | 3 | 1 | 1 | 1 | 1 | C[3][7] | 23 | 26 | 49 | 49 |

**Table 5b: one accumulator over the whole loop** (`bx = 0`, `tid = 0`, `sum[0][0]`, which is C[0][0]):

| bk | k_inner | reg_a[0] | reg_b[0] | product | sum[0][0] after |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 1 | 1 | 1 |
| 0 | 2 | 2 | 2 | 4 | 5 |
| 0 | 3 | 3 | 0 | 0 | 5 |
| 4 | 0 | 4 | 1 | 4 | 9 |
| 4 | 1 | 5 | 2 | 10 | 19 |
| 4 | 2 | 6 | 0 | 0 | 19 |
| 4 | 3 | 7 | 1 | 7 | 26 |

**Table 5c: the four FMAs of each `k_inner` step** (`bx = 1`, `tid = 3`, chunk 0):

| bk | k_inner | rm | rn | reg_a[rm] | reg_b[rn] | sum[rm][rn] after += |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 2 | 0 | sum[0][0] = 0 |
| 0 | 0 | 0 | 1 | 2 | 2 | sum[0][1] = 4 |
| 0 | 0 | 1 | 0 | 3 | 0 | sum[1][0] = 0 |
| 0 | 0 | 1 | 1 | 3 | 2 | sum[1][1] = 6 |
| 0 | 1 | 0 | 0 | 3 | 1 | sum[0][0] = 3 |
| 0 | 1 | 0 | 1 | 3 | 0 | sum[0][1] = 4 |
| 0 | 1 | 1 | 0 | 4 | 1 | sum[1][0] = 4 |
| 0 | 1 | 1 | 1 | 4 | 0 | sum[1][1] = 6 |
| 0 | 2 | 0 | 0 | 4 | 2 | sum[0][0] = 11 |
| 0 | 2 | 0 | 1 | 4 | 1 | sum[0][1] = 8 |
| 0 | 2 | 1 | 0 | 5 | 2 | sum[1][0] = 14 |
| 0 | 2 | 1 | 1 | 5 | 1 | sum[1][1] = 11 |
| 0 | 3 | 0 | 0 | 5 | 0 | sum[0][0] = 11 |
| 0 | 3 | 0 | 1 | 5 | 2 | sum[0][1] = 18 |
| 0 | 3 | 1 | 0 | 6 | 0 | sum[1][0] = 14 |
| 0 | 3 | 1 | 1 | 6 | 2 | sum[1][1] = 23 |

Two numbers come in per side (`reg_a[2]` and `reg_b[2]`) and four products come out. That is the whole reason
for the 2 x 2 patch: each value fetched from shared memory is used twice.

### 41.9 Table 6: registers into global C, per thread

```cpp
for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {
    int global_row = by * BLOCK_SIZE_M + ty * THREAD_SIZE_M + rm;   if (global_row >= M) continue;
    for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {
        int global_col = bx * BLOCK_SIZE_N + tx * THREAD_SIZE_N + rn;  if (global_col >= N) continue;
        half existing = matrix_c[global_row * N + global_col];             // reads the old C
        float newval  = alpha * sum[rm][rn] + beta * __half2float(existing);
        matrix_c[global_row * N + global_col] = __float2half(newval);      // writes C
    }
}
```

| bx | tid | ty | tx | rm | rn | reads register | global_row | global_col | C flat idx | C old value read | alpha*sum + beta*old = written |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | sum[0][0] = 26 | 0 | 0 | 0*8+0 = 0 | 0 | 1*26 + 0*0 = 26 |
| 0 | 0 | 0 | 0 | 0 | 1 | sum[0][1] = 25 | 0 | 1 | 0*8+1 = 1 | 0 | 1*25 + 0*0 = 25 |
| 0 | 0 | 0 | 0 | 1 | 0 | sum[1][0] = 33 | 1 | 0 | 1*8+0 = 8 | 0 | 1*33 + 0*0 = 33 |
| 0 | 0 | 0 | 0 | 1 | 1 | sum[1][1] = 33 | 1 | 1 | 1*8+1 = 9 | 0 | 1*33 + 0*0 = 33 |
| 0 | 1 | 0 | 1 | 0 | 0 | sum[0][0] = 33 | 0 | 2 | 0*8+2 = 2 | 0 | 1*33 + 0*0 = 33 |
| 0 | 1 | 0 | 1 | 0 | 1 | sum[0][1] = 26 | 0 | 3 | 0*8+3 = 3 | 0 | 1*26 + 0*0 = 26 |
| 0 | 1 | 0 | 1 | 1 | 0 | sum[1][0] = 42 | 1 | 2 | 1*8+2 = 10 | 0 | 1*42 + 0*0 = 42 |
| 0 | 1 | 0 | 1 | 1 | 1 | sum[1][1] = 33 | 1 | 3 | 1*8+3 = 11 | 0 | 1*33 + 0*0 = 33 |
| 0 | 2 | 1 | 0 | 0 | 0 | sum[0][0] = 40 | 2 | 0 | 2*8+0 = 16 | 0 | 1*40 + 0*0 = 40 |
| 0 | 2 | 1 | 0 | 0 | 1 | sum[0][1] = 41 | 2 | 1 | 2*8+1 = 17 | 0 | 1*41 + 0*0 = 41 |
| 0 | 2 | 1 | 0 | 1 | 0 | sum[1][0] = 47 | 3 | 0 | 3*8+0 = 24 | 0 | 1*47 + 0*0 = 47 |
| 0 | 2 | 1 | 0 | 1 | 1 | sum[1][1] = 49 | 3 | 1 | 3*8+1 = 25 | 0 | 1*49 + 0*0 = 49 |
| 0 | 3 | 1 | 1 | 0 | 0 | sum[0][0] = 51 | 2 | 2 | 2*8+2 = 18 | 0 | 1*51 + 0*0 = 51 |
| 0 | 3 | 1 | 1 | 0 | 1 | sum[0][1] = 40 | 2 | 3 | 2*8+3 = 19 | 0 | 1*40 + 0*0 = 40 |
| 0 | 3 | 1 | 1 | 1 | 0 | sum[1][0] = 60 | 3 | 2 | 3*8+2 = 26 | 0 | 1*60 + 0*0 = 60 |
| 0 | 3 | 1 | 1 | 1 | 1 | sum[1][1] = 47 | 3 | 3 | 3*8+3 = 27 | 0 | 1*47 + 0*0 = 47 |
| 1 | 0 | 0 | 0 | 0 | 0 | sum[0][0] = 25 | 0 | 4 | 0*8+4 = 4 | 0 | 1*25 + 0*0 = 25 |
| 1 | 0 | 0 | 0 | 0 | 1 | sum[0][1] = 33 | 0 | 5 | 0*8+5 = 5 | 0 | 1*33 + 0*0 = 33 |
| 1 | 0 | 0 | 0 | 1 | 0 | sum[1][0] = 33 | 1 | 4 | 1*8+4 = 12 | 0 | 1*33 + 0*0 = 33 |
| 1 | 0 | 0 | 0 | 1 | 1 | sum[1][1] = 42 | 1 | 5 | 1*8+5 = 13 | 0 | 1*42 + 0*0 = 42 |
| 1 | 1 | 0 | 1 | 0 | 0 | sum[0][0] = 26 | 0 | 6 | 0*8+6 = 6 | 0 | 1*26 + 0*0 = 26 |
| 1 | 1 | 0 | 1 | 0 | 1 | sum[0][1] = 25 | 0 | 7 | 0*8+7 = 7 | 0 | 1*25 + 0*0 = 25 |
| 1 | 1 | 0 | 1 | 1 | 0 | sum[1][0] = 33 | 1 | 6 | 1*8+6 = 14 | 0 | 1*33 + 0*0 = 33 |
| 1 | 1 | 0 | 1 | 1 | 1 | sum[1][1] = 33 | 1 | 7 | 1*8+7 = 15 | 0 | 1*33 + 0*0 = 33 |
| 1 | 2 | 1 | 0 | 0 | 0 | sum[0][0] = 41 | 2 | 4 | 2*8+4 = 20 | 0 | 1*41 + 0*0 = 41 |
| 1 | 2 | 1 | 0 | 0 | 1 | sum[0][1] = 51 | 2 | 5 | 2*8+5 = 21 | 0 | 1*51 + 0*0 = 51 |
| 1 | 2 | 1 | 0 | 1 | 0 | sum[1][0] = 49 | 3 | 4 | 3*8+4 = 28 | 0 | 1*49 + 0*0 = 49 |
| 1 | 2 | 1 | 0 | 1 | 1 | sum[1][1] = 60 | 3 | 5 | 3*8+5 = 29 | 0 | 1*60 + 0*0 = 60 |
| 1 | 3 | 1 | 1 | 0 | 0 | sum[0][0] = 40 | 2 | 6 | 2*8+6 = 22 | 0 | 1*40 + 0*0 = 40 |
| 1 | 3 | 1 | 1 | 0 | 1 | sum[0][1] = 41 | 2 | 7 | 2*8+7 = 23 | 0 | 1*41 + 0*0 = 41 |
| 1 | 3 | 1 | 1 | 1 | 0 | sum[1][0] = 47 | 3 | 6 | 3*8+6 = 30 | 0 | 1*47 + 0*0 = 47 |
| 1 | 3 | 1 | 1 | 1 | 1 | sum[1][1] = 49 | 3 | 7 | 3*8+7 = 31 | 0 | 1*49 + 0*0 = 49 |

Here `alpha = 1` and `beta = 0`, so the written value equals the register, and it matches the GPU's C matrix of
section 37.1.

### 41.10 The whole trip of one number: C[2][6]

It belongs to block `bx = 1`, thread `tid = 3` (`tx = 1`, `ty = 1`).

```
 GLOBAL A row 2 ------[step 1: tid 2 loads it]------> SM_A column m=2 ---[step 3: ty=1]---> reg_a[0]
 GLOBAL B col 6 ------[step 2: tid 0..3 load it]----> SM_B column 2   ---[step 4: tx=1]---> reg_b[0]
                                                                                  |
                          reg_a[0] * reg_b[0]  (x 4 k_inner x 2 bk)  --[step 5]--> sum[0][0] = 40
                                                                                  |
                                                      sum[0][0] --[step 6]--> C[2*8+6] = C[22] = 40   OK
```

### 41.11 How to regenerate the tables

```bash
cd cuda/leetgpu/gemm/tiny1
python3 thread_tables.py > thread_tables.md      # every table, both chunks (needs nvcc and a GPU)
python3 thread_tables.py --bk0-only              # tables 3 and 4 only for chunk 0 (shorter)
```

The tables in this section are the content of `thread_tables.md` (committed as `a593526`).

---

## 42. New terms, corrections and what is still open

### 42.1 New terms from sections 39 to 41

| Term | Meaning |
|---|---|
| chunk | one pass of the `for bk` loop: `BLOCK_SIZE_K` values of K (columns of A and rows of B). It cuts K only, never the columns of B |
| `bx` (block column) | which block of the grid, and so which `BLOCK_SIZE_N` columns of B and C a block works on. It cuts N, not K |
| tile of B | the `BLOCK_SIZE_K x BLOCK_SIZE_N` piece of B that one block holds in `SM_B` during one chunk; identified by the pair (`bx`, `bk`) |
| load role | what a thread does in steps 1 and 2, named by the flat number `tid` (one row of 4 values) |
| compute role | what a thread does in steps 3 to 5, named by `(tx, ty)` (a 2 x 2 patch of C) |
| `reg_a`, `reg_b` | the per-thread registers (2 values each here) that hold one `k_inner` column of the A patch and one row of the B patch |
| outer product step | `sum[rm][rn] += reg_a[rm] * reg_b[rn]`: 2 + 2 loaded values make 4 products |
| probe | a `printf` added to a `/tmp` copy of the kernel to record what each thread really does |

### 42.2 Corrections

- In the B table of section 37.1 the word "chunk 0" sits next to rows that span all eight columns. That reads as
  if a chunk also contains columns. It does not: a chunk is a slice of K only (section 40.1). I did not edit
  section 37.1, I corrected it here.
- The helper files named in sections 37 and 38 (`example_4x8_run.sh`, `example_4x8_main.cu`,
  `example_4x8_trace.py`) are now in `cuda/leetgpu/gemm/tiny1/` (section 39.2).

### 42.3 What is still not done

- `tiny1/example_4x8_run.sh` fails because of the path after the move (section 39.2). The fix is one line:
  `kernel="$here/../gemm_method_0_fixed.cu"`. Not applied.
- The two things seen again in table 6 are the same as in section 36.11 and are not fixed: the epilogue reads
  `existing` from C even when `beta = 0` (the "old C read" column), and `half oldh = base_C[rm*N + rn]` is a
  dead load whose index also ignores `ty` and `tx`.
- The `gemm_v0.py` / `gemm_v1.py` names are still the wrong way round (section 39.2).
- Sections 15, 16, 18 and 19 still describe the old Triton version (section 34.2).
- The 16-way store conflict of A (section 36.8) is modelled, not measured.
- The numbers in sections 40 and 41 come from one GB200 (CUDA 13.0), but the index math, the thread counts and
  the tables do not depend on the GPU.

---

## 43. The formula sheet: addresses, grid, block, thread, chunk, m n k

You asked for a list of formulas about: (1) the address in global memory, (2) the address in shared memory,
(3) the address in registers, (4) grid x and y, (5) block x and y, (6) thread id, `tx`, `ty`, (7) the chunk,
(8) `m`, `n`, `k`, each one explained on the small matrix example, with tables where each column is a variable.

**Every formula below is checked against the real kernel.** Each formula is a small Python function in
`formula_tables.py`. The script computes each table row from those functions and **asserts** that the result
equals the number the GPU printed (probes in a `/tmp` copy of `gemm_method_0_fixed.cu`, section 43.11). If a
formula were wrong the script would stop with an `AssertionError`. The final line of its output is
`all formulas matched the GPU printf output`.

### 43.1 The symbols

The symbols used in 43.2 to 43.4 (addresses) are defined in 43.5 to 43.9 (grid, block, thread, chunk, m n k).
If you get lost, read 43.5 to 43.9 first.

| symbol | meaning | tiny example | real kernel |
|---|---|---|---|
| `M`, `N`, `K` | A is M x K, B is K x N, C is M x N | 4, 8, 8 | any |
| `BM`, `BN`, `BK` | tile height, tile width, K per chunk (`BLOCK_SIZE_M/N/K`) | 4, 4, 4 | 64, 64, 64 |
| `TM`, `TN` | a thread's patch of C (`THREAD_SIZE_M/N`) | 2, 2 | 8, 8 |
| `bx`, `by` | which block (`blockIdx.x`, `blockIdx.y`) | 0..1, 0 | |
| `tx`, `ty`, `tid` | which thread inside the block | 0..1, 0..1, 0..3 | |
| `bk`, `k_inner` | start of the chunk, offset inside the chunk | 0 or 4, 0..3 | |
| `rm`, `rn` | row and column inside a thread's patch | 0..1 | 0..7 |

```
 launch --> grid (gridDim.x, gridDim.y) --> block (bx, by) --> thread (tx, ty, tid)
                                               |                      |
                    which TILE of C            |                      |  which PATCH of C,
                                               v                      v  which ROW to load
                           +------------------ addresses -------------------+
                           | global:   A[m][k]   B[k][n]   C[m][n]   (m,n,k)  |
                           | shared:   SM_A[k][m]   SM_B[k][n]                |
                           | register: reg_a[rm]   reg_b[rn]   sum[rm][rn]    |
                           +--------------------------------------------------+
```

### 43.2 Addresses in global memory (item 1)

All three matrices are fp16 and row-major, so the flat index of `[row][col]` is `row * (number of columns) + col`.

| # | formula | meaning |
|---|---|---|
| g1 | `A[m][k]` is at `m*K + k` | A has K columns |
| g2 | `B[k][n]` is at `k*N + n` | B has N columns |
| g3 | `C[m][n]` is at `m*N + n` | C has N columns |
| g4 | byte offset = `2 * flat` | an fp16 is 2 bytes |
| g5 | `base_A = A + by*BM*K`, plus `bk` after each chunk | first A row of this block |
| g6 | `base_B = B + bx*BN`, plus `bk*N` after each chunk | first B column of this block |
| g7 | `base_C = C + by*BM*N + bx*BN` | top-left of the block's C tile |
| g8 | A load: `gptr = base_A + a_row*K + a_col` | `a_row = tid`, `a_col = 0` here |
| g9 | B load: `gptr = base_B + b_row*N + b_col` | `b_row = tid`, `b_col = 0` here |
| g10 | C store: `matrix_c[global_row*N + global_col]` | `global_row = by*BM + ty*TM + rm`, `global_col = bx*BN + tx*TN + rn` |
| g11 | a `half4` load needs `flat % 4 == 0` | 4 halves = 8 bytes, so the address must be 8-byte aligned |

```cpp
const half* base_A = matrix_a + by * BLOCK_SIZE_M * K;                          // g5
const half* base_B = matrix_b + bx * BLOCK_SIZE_N;                              // g6
half*       base_C = matrix_c + by * BLOCK_SIZE_M * N + bx * BLOCK_SIZE_N;      // g7
...  gptr = base_A + a_row * K + a_col;                                         // g8
...  gptr = base_B + b_row * N + b_col;                                         // g9
     base_A += BLOCK_SIZE_K;   base_B += BLOCK_SIZE_K * N;                      // slide to the next chunk
```

Global memory is one long strip. A's 32 halves, row-major, 8 per row:

```
 flat idx:   0 ........ 7  |  8 ....... 15  | 16 ....... 23  | 24 ....... 31
             row m0 (k0..7) |  row m1        |  row m2        |  row m3
             ^ base_A: bk=0 reads 0..3, bk=4 reads 4..7              (tid 0 = row 0)
```

**1a. Where each thread reads A** (shown for block `bx = 0`; block `bx = 1` reads the same 8 pieces, which the
script asserts):

| tid | by | bk | a_row | a_col | m = by*BM + a_row | k0 = bk + a_col | base_A = by*BM*K + bk | gptr = base_A + a_row*K + a_col | flat = m*K + k0 | byte offset = 2*flat | 8-byte aligned (flat % 4 == 0) | GPU printed gptr - A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | yes | 0 |
| 0 | 0 | 4 | 0 | 0 | 0 | 4 | 4 | 4 | 4 | 8 | yes | 4 |
| 1 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 8 | 8 | 16 | yes | 8 |
| 1 | 0 | 4 | 1 | 0 | 1 | 4 | 4 | 12 | 12 | 24 | yes | 12 |
| 2 | 0 | 0 | 2 | 0 | 2 | 0 | 0 | 16 | 16 | 32 | yes | 16 |
| 2 | 0 | 4 | 2 | 0 | 2 | 4 | 4 | 20 | 20 | 40 | yes | 20 |
| 3 | 0 | 0 | 3 | 0 | 3 | 0 | 0 | 24 | 24 | 48 | yes | 24 |
| 3 | 0 | 4 | 3 | 0 | 3 | 4 | 4 | 28 | 28 | 56 | yes | 28 |

The two ways of computing the address, `gptr` and `flat = m*K + k0`, give the same number in every row. That is
what formulas g1 and g8 claim.

**1b. Where each thread reads B** (both blocks):

| bx | tid | bk | b_row | b_col | k = bk + b_row | n0 = bx*BN + b_col | base_B = bx*BN + bk*N | gptr = base_B + b_row*N + b_col | flat = k*N + n0 | byte offset = 2*flat | 8-byte aligned (flat % 4 == 0) | GPU printed gptr - B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | yes | 0 |
| 0 | 0 | 4 | 0 | 0 | 4 | 0 | 32 | 32 | 32 | 64 | yes | 32 |
| 0 | 1 | 0 | 1 | 0 | 1 | 0 | 0 | 8 | 8 | 16 | yes | 8 |
| 0 | 1 | 4 | 1 | 0 | 5 | 0 | 32 | 40 | 40 | 80 | yes | 40 |
| 0 | 2 | 0 | 2 | 0 | 2 | 0 | 0 | 16 | 16 | 32 | yes | 16 |
| 0 | 2 | 4 | 2 | 0 | 6 | 0 | 32 | 48 | 48 | 96 | yes | 48 |
| 0 | 3 | 0 | 3 | 0 | 3 | 0 | 0 | 24 | 24 | 48 | yes | 24 |
| 0 | 3 | 4 | 3 | 0 | 7 | 0 | 32 | 56 | 56 | 112 | yes | 56 |
| 1 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 4 | 4 | 8 | yes | 4 |
| 1 | 0 | 4 | 0 | 0 | 4 | 4 | 36 | 36 | 36 | 72 | yes | 36 |
| 1 | 1 | 0 | 1 | 0 | 1 | 4 | 4 | 12 | 12 | 24 | yes | 12 |
| 1 | 1 | 4 | 1 | 0 | 5 | 4 | 36 | 44 | 44 | 88 | yes | 44 |
| 1 | 2 | 0 | 2 | 0 | 2 | 4 | 4 | 20 | 20 | 40 | yes | 20 |
| 1 | 2 | 4 | 2 | 0 | 6 | 4 | 36 | 52 | 52 | 104 | yes | 52 |
| 1 | 3 | 0 | 3 | 0 | 3 | 4 | 4 | 28 | 28 | 56 | yes | 28 |
| 1 | 3 | 4 | 3 | 0 | 7 | 4 | 36 | 60 | 60 | 120 | yes | 60 |

**1c. Where each thread writes C** (both blocks, all 32 elements):

| bx | by | tx | ty | rm | rn | m = by*BM + ty*TM + rm | n = bx*BN + tx*TN + rn | flat = m*N + n | byte offset = 2*flat | GPU printed (global_row, global_col) | value written |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C[0][0] | 26 |
| 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 1 | 2 | C[0][1] | 25 |
| 0 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 8 | 16 | C[1][0] | 33 |
| 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 9 | 18 | C[1][1] | 33 |
| 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 2 | 4 | C[0][2] | 33 |
| 0 | 0 | 1 | 0 | 0 | 1 | 0 | 3 | 3 | 6 | C[0][3] | 26 |
| 0 | 0 | 1 | 0 | 1 | 0 | 1 | 2 | 10 | 20 | C[1][2] | 42 |
| 0 | 0 | 1 | 0 | 1 | 1 | 1 | 3 | 11 | 22 | C[1][3] | 33 |
| 0 | 0 | 0 | 1 | 0 | 0 | 2 | 0 | 16 | 32 | C[2][0] | 40 |
| 0 | 0 | 0 | 1 | 0 | 1 | 2 | 1 | 17 | 34 | C[2][1] | 41 |
| 0 | 0 | 0 | 1 | 1 | 0 | 3 | 0 | 24 | 48 | C[3][0] | 47 |
| 0 | 0 | 0 | 1 | 1 | 1 | 3 | 1 | 25 | 50 | C[3][1] | 49 |
| 0 | 0 | 1 | 1 | 0 | 0 | 2 | 2 | 18 | 36 | C[2][2] | 51 |
| 0 | 0 | 1 | 1 | 0 | 1 | 2 | 3 | 19 | 38 | C[2][3] | 40 |
| 0 | 0 | 1 | 1 | 1 | 0 | 3 | 2 | 26 | 52 | C[3][2] | 60 |
| 0 | 0 | 1 | 1 | 1 | 1 | 3 | 3 | 27 | 54 | C[3][3] | 47 |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 8 | C[0][4] | 25 |
| 1 | 0 | 0 | 0 | 0 | 1 | 0 | 5 | 5 | 10 | C[0][5] | 33 |
| 1 | 0 | 0 | 0 | 1 | 0 | 1 | 4 | 12 | 24 | C[1][4] | 33 |
| 1 | 0 | 0 | 0 | 1 | 1 | 1 | 5 | 13 | 26 | C[1][5] | 42 |
| 1 | 0 | 1 | 0 | 0 | 0 | 0 | 6 | 6 | 12 | C[0][6] | 26 |
| 1 | 0 | 1 | 0 | 0 | 1 | 0 | 7 | 7 | 14 | C[0][7] | 25 |
| 1 | 0 | 1 | 0 | 1 | 0 | 1 | 6 | 14 | 28 | C[1][6] | 33 |
| 1 | 0 | 1 | 0 | 1 | 1 | 1 | 7 | 15 | 30 | C[1][7] | 33 |
| 1 | 0 | 0 | 1 | 0 | 0 | 2 | 4 | 20 | 40 | C[2][4] | 41 |
| 1 | 0 | 0 | 1 | 0 | 1 | 2 | 5 | 21 | 42 | C[2][5] | 51 |
| 1 | 0 | 0 | 1 | 1 | 0 | 3 | 4 | 28 | 56 | C[3][4] | 49 |
| 1 | 0 | 0 | 1 | 1 | 1 | 3 | 5 | 29 | 58 | C[3][5] | 60 |
| 1 | 0 | 1 | 1 | 0 | 0 | 2 | 6 | 22 | 44 | C[2][6] | 40 |
| 1 | 0 | 1 | 1 | 0 | 1 | 2 | 7 | 23 | 46 | C[2][7] | 41 |
| 1 | 0 | 1 | 1 | 1 | 0 | 3 | 6 | 30 | 60 | C[3][6] | 47 |
| 1 | 0 | 1 | 1 | 1 | 1 | 3 | 7 | 31 | 62 | C[3][7] | 49 |

**1d. How the base pointers slide:**

| bx | by | bk | base_A offset = by*BM*K + bk | base_B offset = bx*BN + bk*N | base_C offset = by*BM*N + bx*BN |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 0 | 4 | 4 | 32 | 0 |
| 1 | 0 | 0 | 0 | 4 | 4 |
| 1 | 0 | 4 | 4 | 36 | 4 |

`base_A` and `base_B` move with the chunk. `base_C` never moves.

**Edge guards** are formulas that decide whether an address is used at all. They never fire in this example,
because 4, 8 and 8 are exact multiples of the tile sizes:

- `global_row < M` for the A rows and the C rows
- `global_col + 3 < K` for the A `half4` load
- `global_col_base + 3 < N` for the B `half4` load
- `global_row < K` for the B rows

### 43.3 Addresses in shared memory (item 2)

One dynamic array `sm_mem` holds two tiles back to back. `solve()` allocates `BK * (BM + BN) * 2` bytes: 64
bytes here and 16384 in the real kernel.

```
 sm_mem (indices in halves, tiny example)
   idx:   0 .................. 15 | 16 ................. 31
          [      SM_A (BK*BM)     ] [      SM_B (BK*BN)     ]
          SM_A_START = 0            SM_B_START = BK*BM = 16
```

| # | formula | meaning |
|---|---|---|
| s1 | `SM_A(row_k, col_m)` is at `row_k*BM + col_m` | A is stored transposed: k down, m across |
| s2 | `SM_B(row_k, col_n)` is at `row_k*BN + col_n` inside SM_B | B is stored as it is |
| s3 | `SM_B_START = BK*BM`, so the absolute index is `BK*BM + row_k*BN + col_n` | where SM_B begins inside `sm_mem` |
| s4 | write A: `SM_A(a_col+j, a_row)`, j = 0..3 | indices `(a_col+j)*BM + a_row`, stride BM |
| s5 | write B: `SM_B(b_row, b_col+j)`, j = 0..3 | indices `b_row*BN + b_col + j`, stride 1 |
| s6 | read A: `SM_A(k_inner, ty*TM + rm)` | index `k_inner*BM + ty*TM + rm` |
| s7 | read B: `SM_B(k_inner, tx*TN + rn)` | index `k_inner*BN + tx*TN + rn` |
| s8 | byte offset = `2 * absolute index` | fp16 |

**2a. Where each thread writes SM_A** (the same in both blocks, asserted):

| tid | bk | a_row | a_col | SM_A start in sm_mem | indices written (k = a_col+0..3) | stride between them = BM | GPU printed first | GPU printed last | byte offset of first |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 4 8 12 | 4 | 0 | 12 | 0 |
| 1 | 0 | 1 | 0 | 0 | 1 5 9 13 | 4 | 1 | 13 | 2 |
| 2 | 0 | 2 | 0 | 0 | 2 6 10 14 | 4 | 2 | 14 | 4 |
| 3 | 0 | 3 | 0 | 0 | 3 7 11 15 | 4 | 3 | 15 | 6 |
| 0 | 4 | 0 | 0 | 0 | 0 4 8 12 | 4 | 0 | 12 | 0 |
| 1 | 4 | 1 | 0 | 0 | 1 5 9 13 | 4 | 1 | 13 | 2 |
| 2 | 4 | 2 | 0 | 0 | 2 6 10 14 | 4 | 2 | 14 | 4 |
| 3 | 4 | 3 | 0 | 0 | 3 7 11 15 | 4 | 3 | 15 | 6 |

**2b. Where each thread writes SM_B** (absolute indices inside `sm_mem`):

| tid | bk | b_row | b_col | SM_B start in sm_mem = BK*BM | indices written (n = b_col+0..3) | stride between them | GPU printed first (absolute) | GPU printed last (absolute) | byte offset of first |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 16 | 16 17 18 19 | 1 | 16 | 19 | 32 |
| 1 | 0 | 1 | 0 | 16 | 20 21 22 23 | 1 | 20 | 23 | 40 |
| 2 | 0 | 2 | 0 | 16 | 24 25 26 27 | 1 | 24 | 27 | 48 |
| 3 | 0 | 3 | 0 | 16 | 28 29 30 31 | 1 | 28 | 31 | 56 |
| 0 | 4 | 0 | 0 | 16 | 16 17 18 19 | 1 | 16 | 19 | 32 |
| 1 | 4 | 1 | 0 | 16 | 20 21 22 23 | 1 | 20 | 23 | 40 |
| 2 | 4 | 2 | 0 | 16 | 24 25 26 27 | 1 | 24 | 27 | 48 |
| 3 | 4 | 3 | 0 | 16 | 28 29 30 31 | 1 | 28 | 31 | 56 |

Both chunks write the same shared addresses. Chunk 1 overwrites the data of chunk 0 after the second
`__syncthreads()` of the loop.

**2c. Reading SM_A into `reg_a`** (thread `bx = 1`, `tid = 3`, so `ty = 1`; both chunks):

| bk | k_inner | rm | ty | row_in_block = ty*TM + rm | SM_A index = k_inner*BM + row_in_block | register written | same element in global | value |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1 | 1*2+0 = 2 | 0*4+2 = 2 | reg_a[0] | A[2][0] | 2 |
| 0 | 0 | 1 | 1 | 1*2+1 = 3 | 0*4+3 = 3 | reg_a[1] | A[3][0] | 3 |
| 0 | 1 | 0 | 1 | 1*2+0 = 2 | 1*4+2 = 6 | reg_a[0] | A[2][1] | 3 |
| 0 | 1 | 1 | 1 | 1*2+1 = 3 | 1*4+3 = 7 | reg_a[1] | A[3][1] | 4 |
| 0 | 2 | 0 | 1 | 1*2+0 = 2 | 2*4+2 = 10 | reg_a[0] | A[2][2] | 4 |
| 0 | 2 | 1 | 1 | 1*2+1 = 3 | 2*4+3 = 11 | reg_a[1] | A[3][2] | 5 |
| 0 | 3 | 0 | 1 | 1*2+0 = 2 | 3*4+2 = 14 | reg_a[0] | A[2][3] | 5 |
| 0 | 3 | 1 | 1 | 1*2+1 = 3 | 3*4+3 = 15 | reg_a[1] | A[3][3] | 6 |
| 4 | 0 | 0 | 1 | 1*2+0 = 2 | 0*4+2 = 2 | reg_a[0] | A[2][4] | 6 |
| 4 | 0 | 1 | 1 | 1*2+1 = 3 | 0*4+3 = 3 | reg_a[1] | A[3][4] | 7 |
| 4 | 1 | 0 | 1 | 1*2+0 = 2 | 1*4+2 = 6 | reg_a[0] | A[2][5] | 7 |
| 4 | 1 | 1 | 1 | 1*2+1 = 3 | 1*4+3 = 7 | reg_a[1] | A[3][5] | 8 |
| 4 | 2 | 0 | 1 | 1*2+0 = 2 | 2*4+2 = 10 | reg_a[0] | A[2][6] | 8 |
| 4 | 2 | 1 | 1 | 1*2+1 = 3 | 2*4+3 = 11 | reg_a[1] | A[3][6] | 9 |
| 4 | 3 | 0 | 1 | 1*2+0 = 2 | 3*4+2 = 14 | reg_a[0] | A[2][7] | 9 |
| 4 | 3 | 1 | 1 | 1*2+1 = 3 | 3*4+3 = 15 | reg_a[1] | A[3][7] | 10 |

**2d. Reading SM_B into `reg_b`** (the same thread, so `tx = 1`; both chunks):

| bk | k_inner | rn | tx | col_in_block = tx*TN + rn | SM_B index = k_inner*BN + col_in_block | register written | same element in global | value |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1 | 1*2+0 = 2 | 0*4+2 = 2 | reg_b[0] | B[0][6] | 0 |
| 0 | 0 | 1 | 1 | 1*2+1 = 3 | 0*4+3 = 3 | reg_b[1] | B[0][7] | 2 |
| 0 | 1 | 0 | 1 | 1*2+0 = 2 | 1*4+2 = 6 | reg_b[0] | B[1][6] | 1 |
| 0 | 1 | 1 | 1 | 1*2+1 = 3 | 1*4+3 = 7 | reg_b[1] | B[1][7] | 0 |
| 0 | 2 | 0 | 1 | 1*2+0 = 2 | 2*4+2 = 10 | reg_b[0] | B[2][6] | 2 |
| 0 | 2 | 1 | 1 | 1*2+1 = 3 | 2*4+3 = 11 | reg_b[1] | B[2][7] | 1 |
| 0 | 3 | 0 | 1 | 1*2+0 = 2 | 3*4+2 = 14 | reg_b[0] | B[3][6] | 0 |
| 0 | 3 | 1 | 1 | 1*2+1 = 3 | 3*4+3 = 15 | reg_b[1] | B[3][7] | 2 |
| 4 | 0 | 0 | 1 | 1*2+0 = 2 | 0*4+2 = 2 | reg_b[0] | B[4][6] | 1 |
| 4 | 0 | 1 | 1 | 1*2+1 = 3 | 0*4+3 = 3 | reg_b[1] | B[4][7] | 0 |
| 4 | 1 | 0 | 1 | 1*2+0 = 2 | 1*4+2 = 6 | reg_b[0] | B[5][6] | 2 |
| 4 | 1 | 1 | 1 | 1*2+1 = 3 | 1*4+3 = 7 | reg_b[1] | B[5][7] | 1 |
| 4 | 2 | 0 | 1 | 1*2+0 = 2 | 2*4+2 = 10 | reg_b[0] | B[6][6] | 0 |
| 4 | 2 | 1 | 1 | 1*2+1 = 3 | 2*4+3 = 11 | reg_b[1] | B[6][7] | 2 |
| 4 | 3 | 0 | 1 | 1*2+0 = 2 | 3*4+2 = 14 | reg_b[0] | B[7][6] | 1 |
| 4 | 3 | 1 | 1 | 1*2+1 = 3 | 3*4+3 = 15 | reg_b[1] | B[7][7] | 0 |

### 43.4 "Addresses" in registers (item 3)

**Registers have no address.** There is no pointer to `reg_a[1]`. The compiler assigns each array element to a
physical register. That is why `#pragma unroll` matters here: with the loops unrolled, `rm` and `rn` are known
when the program is compiled, so every `reg_a[rm]` is a fixed register. If an array is indexed by a value that
is only known at run time, it usually ends up in slow local memory instead.

So the formulas for registers say what each slot holds:

| # | formula | meaning |
|---|---|---|
| r1 | `reg_a[rm] = SM_A(k_inner, ty*TM + rm)` | the A value for patch row `rm` at this `k_inner` |
| r2 | `reg_b[rn] = SM_B(k_inner, tx*TN + rn)` | the B value for patch column `rn` at this `k_inner` |
| r3 | `sum[rm][rn] += reg_a[rm] * reg_b[rn]` | one FMA; 4 per `k_inner` here |
| r4 | `sum[rm][rn]` belongs to `C[ty*TM + rm][bx*BN + tx*TN + rn]` | which C element the accumulator is for |
| r5 | float registers used = `TM + TN + TM*TN` | the three arrays |

**3a. How many registers:**

| array | size formula | tiny example (TM = TN = 2) | real kernel (TM = TN = 8) |
|---|---|---|---|
| reg_a[TM] | TM | 2 | 8 |
| reg_b[TN] | TN | 2 | 8 |
| sum[TM][TN] | TM * TN | 4 | 64 |
| total float registers | TM + TN + TM*TN | 8 | 80 |
| ... in bytes (4 per float) | 4 * (TM + TN + TM*TN) | 32 | 320 |

This counts only the three named arrays. The compiler also uses registers for pointers and loop counters. The
file also declares `half ldg_a_reg[16]`, which is never used.

**3b. What each register holds** (thread `bx = 1`, `tid = 3`, chunk `bk = 4`, `k_inner = 2`):

| bk | k_inner | rm | rn | reg_a[rm] holds | reg_b[rn] holds | sum[rm][rn] is for | sum[rm][rn] after += reg_a[rm]*reg_b[rn] |
|---|---|---|---|---|---|---|---|
| 4 | 2 | 0 | 0 | reg_a[0] = A[2][6] = 8 | reg_b[0] = B[6][6] = 0 | sum[0][0] is for C[2][6] | 31 |
| 4 | 2 | 0 | 1 | reg_a[0] = A[2][6] = 8 | reg_b[1] = B[6][7] = 2 | sum[0][1] is for C[2][7] | 41 |
| 4 | 2 | 1 | 0 | reg_a[1] = A[3][6] = 9 | reg_b[0] = B[6][6] = 0 | sum[1][0] is for C[3][6] | 37 |
| 4 | 2 | 1 | 1 | reg_a[1] = A[3][6] = 9 | reg_b[1] = B[6][7] = 2 | sum[1][1] is for C[3][7] | 49 |

### 43.5 Grid: x and y (item 4)

| # | formula | meaning |
|---|---|---|
| d1 | `gridDim.x = ceil(N / BN)` | number of blocks across (columns of C) |
| d2 | `gridDim.y = ceil(M / BM)` | number of blocks down (rows of C) |
| d3 | blocks = `gridDim.x * gridDim.y` | |
| d4 | `ceil(a / b) = (a + b - 1) / b` in integer arithmetic | the `DIV_UP` macro |

```cpp
dim3 blockPerGrid(DIV_UP(N, BS_N), DIV_UP(M, BS_M));   // (x, y) = (columns of blocks, rows of blocks)
```

| case | M | N | BM | BN | gridDim.x = ceil(N/BN) | gridDim.y = ceil(M/BM) | blocks |
|---|---|---|---|---|---|---|---|
| tiny example (GPU-checked) | 4 | 8 | 4 | 4 | ceil(8/4) = 2 | ceil(4/4) = 1 | 2 |
| real constants, same 4x8x8 problem | 4 | 8 | 64 | 64 | ceil(8/64) = 1 | ceil(4/64) = 1 | 1 |
| real constants, 4096 x 4096 x 4096 | 4096 | 4096 | 64 | 64 | ceil(4096/64) = 64 | ceil(4096/64) = 64 | 4096 |

`x` goes with the columns (N) and `y` with the rows (M). That is easy to mix up, because matrices are written
`[row][col]`.

### 43.6 Block: x and y (item 5)

| # | formula | meaning |
|---|---|---|
| b1 | `blockDim.x = BN / TN` | threads across a block |
| b2 | `blockDim.y = BM / TM` | threads down a block |
| b3 | threads per block = `blockDim.x * blockDim.y` | |
| b4 | `bx = blockIdx.x`, `by = blockIdx.y` | which block |
| b5 | the block's C rows = `by*BM .. by*BM+BM-1`, C columns = `bx*BN .. bx*BN+BN-1` | its tile of C |
| b6 | the block reads the A rows `by*BM ..` and the B columns `bx*BN ..` | the same row and column ranges |

**5a. Block shape:**

| case | BM | BN | TM | TN | blockDim.x = BN/TN | blockDim.y = BM/TM | threads per block | total threads (this problem) |
|---|---|---|---|---|---|---|---|---|
| tiny example (GPU-checked) | 4 | 4 | 2 | 2 | 4/2 = 2 | 4/2 = 2 | 4 | 4 * 2 = 8 |
| real constants | 64 | 64 | 8 | 8 | 64/8 = 8 | 64/8 = 8 | 64 | 64 * 1 = 64 |

**5b. Which tile of C each block owns:**

| bx = blockIdx.x | by = blockIdx.y | C rows = by*BM .. +BM-1 | C cols = bx*BN .. +BN-1 | A rows read | B cols read | base_C offset = by*BM*N + bx*BN |
|---|---|---|---|---|---|---|
| 0 | 0 | 0..3 | 0..3 | 0..3 | 0..3 | 0 |
| 1 | 0 | 0..3 | 4..7 | 0..3 | 4..7 | 4 |

### 43.7 Thread: `tx`, `ty`, `tid` (item 6)

| # | formula | meaning |
|---|---|---|
| t1 | `tid = ty * blockDim.x + tx` | row-major number of the thread inside its block |
| t2 | `tx = tid % blockDim.x`, `ty = tid / blockDim.x` | the inverse of t1 |
| t3 | `A_TILE_ROW = tid / (BK/4)`, `A_TILE_COL = (tid % (BK/4)) * 4` | which piece of the A tile it loads |
| t4 | `B_TILE_ROW = tid / (BN/4)`, `B_TILE_COL = (tid % (BN/4)) * 4` | which piece of the B tile it loads |
| t5 | first C row = `by*BM + ty*TM`, first C column = `bx*BN + tx*TN` | its patch of C |
| t6 | `thread_nums = (BM/TM) * (BN/TN)` | threads per block (the same as `blockDim.x * blockDim.y`) |
| t7 | `ldg_a_num = BM*BK / thread_nums / 4` | how many `half4` loads of A each thread does per chunk |
| t8 | `ldg_b_num = BN*BK / thread_nums / 4` | how many `half4` loads of B each thread does per chunk |
| t9 | `A_TILE_ROW_STRIDE = BM / ldg_a_num` (= `thread_nums*4 / BK`) | step of the A load loop `for (i = 0; i < BM; i += A_TILE_ROW_STRIDE)` |
| t10 | `B_TILE_ROW_STRIDE = BK / ldg_b_num` (= `thread_nums*4 / BN`) | step of the B load loop `for (i = 0; i < BK; i += B_TILE_ROW_STRIDE)` |
| t11 | each load loop body runs `ldg_a_num` (A) or `ldg_b_num` (B) times; `a_row = i + A_TILE_ROW`, `b_row = i + B_TILE_ROW`, `ldg_index = i / A_TILE_ROW_STRIDE` | which row of the tile the thread loads in each pass |

The load role (t3, t4) uses `tid`. The compute role (t5) uses `(tx, ty)`. The kernel never builds a number for
the thread across the whole grid.

| bx | by | tx | ty | tid = ty*blockDim.x + tx | tx = tid % blockDim.x | ty = tid / blockDim.x | A_TILE_ROW = tid/(BK/4) | A_TILE_COL = (tid%(BK/4))*4 | B_TILE_ROW = tid/(BN/4) | B_TILE_COL = (tid%(BN/4))*4 | first C row = by*BM + ty*TM | first C col = bx*BN + tx*TN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0*2+0 = 0 | 0 % 2 = 0 | 0 / 2 = 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 0 | 0 | 1 | 1*2+0 = 2 | 2 % 2 = 0 | 2 / 2 = 1 | 2 | 0 | 2 | 0 | 2 | 0 |
| 0 | 0 | 1 | 0 | 0*2+1 = 1 | 1 % 2 = 1 | 1 / 2 = 0 | 1 | 0 | 1 | 0 | 0 | 2 |
| 0 | 0 | 1 | 1 | 1*2+1 = 3 | 3 % 2 = 1 | 3 / 2 = 1 | 3 | 0 | 3 | 0 | 2 | 2 |
| 1 | 0 | 0 | 0 | 0*2+0 = 0 | 0 % 2 = 0 | 0 / 2 = 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| 1 | 0 | 0 | 1 | 1*2+0 = 2 | 2 % 2 = 0 | 2 / 2 = 1 | 2 | 0 | 2 | 0 | 2 | 4 |
| 1 | 0 | 1 | 0 | 0*2+1 = 1 | 1 % 2 = 1 | 1 / 2 = 0 | 1 | 0 | 1 | 0 | 0 | 6 |
| 1 | 0 | 1 | 1 | 1*2+1 = 3 | 3 % 2 = 1 | 3 / 2 = 1 | 3 | 0 | 3 | 0 | 2 | 6 |

**6b. How many `half4` loads each thread does** (`ldg_a_num`, `ldg_b_num` and the strides):

```cpp
const int thread_nums = thread_blocks_m * thread_blocks_n;                         // t6
const int ldg_a_num = (BLOCK_SIZE_M * BLOCK_SIZE_K / thread_nums / 4);             // t7
const int ldg_b_num = (BLOCK_SIZE_N * BLOCK_SIZE_K / thread_nums / 4);             // t8
int A_TILE_ROW_STRIDE = BLOCK_SIZE_M;  if (ldg_a_num > 0) A_TILE_ROW_STRIDE /= ldg_a_num;   // t9
int B_TILE_ROW_STRIDE = BLOCK_SIZE_K;  if (ldg_b_num > 0) B_TILE_ROW_STRIDE /= ldg_b_num;   // t10
```

How to read the formulas:

- The A tile has `BM * BK` halves. One `half4` load moves 4 halves, so the block needs `BM*BK / 4` loads.
  Spread over `thread_nums` threads that is `BM*BK / thread_nums / 4` loads per thread: `ldg_a_num` (t7).
  B is the same with `BN * BK` (t8).
- A row of the A tile has `BK` halves = `BK/4` pieces of 4. So `thread_nums` threads cover
  `thread_nums / (BK/4) = thread_nums*4 / BK` rows of the tile in one pass. That is exactly
  `A_TILE_ROW_STRIDE` (t9): after one pass the whole block moves down by that many rows, and the loop
  `i += A_TILE_ROW_STRIDE` repeats until the tile is covered. For B the same holds with `BN` (t10).
- The `if (ldg_a_num > 0)` guards only stop a division by zero.
- The formulas are exact when `thread_nums*4` divides `BM*BK` and `BN*BK` and `BK`, `BN` are multiples of 4.
  Otherwise the integer division truncates and some halves would not be loaded. Both cases below satisfy this
  (the script asserts it); a non-divisible choice of constants was not run.
- This is the fixed file. In the old `gemm_method_0.cu` the B block (lines 55 to 57, marked `//this is the bug`)
  divides `A_TILE_ROW_STRIDE` by `ldg_a_num` a second time instead of dividing `B_TILE_ROW_STRIDE` by
  `ldg_b_num`: the copy-paste bug of sections 11 and 12.

The tiny row was printed by the GPU (probe T11, all 8 threads agree). The real row is computed, and the script
re-runs both load loops in Python for every one of the 64 threads: each loop runs exactly `ldg_*_num` times and
the 64 x 64 tile of A and the 64 x 64 tile of B are each covered exactly once.

| case | BM | BN | BK | TM | TN | thread_nums = (BM/TM)*(BN/TN) | ldg_a_num = BM*BK/thread_nums/4 | ldg_b_num = BN*BK/thread_nums/4 | A_TILE_ROW_STRIDE = BM/ldg_a_num | B_TILE_ROW_STRIDE = BK/ldg_b_num | A halves per block per chunk = thread_nums*ldg_a_num*4 (= BM*BK) | B halves per block per chunk = thread_nums*ldg_b_num*4 (= BN*BK) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tiny example (GPU-checked) | 4 | 4 | 4 | 2 | 2 | (4/2)*(4/2) = 4 | 4*4/4/4 = 1 | 4*4/4/4 = 1 | 4/1 = 4 | 4/1 = 4 | 4*1*4 = 16 | 4*1*4 = 16 |
| real constants (computed; loops re-run in Python) | 64 | 64 | 64 | 8 | 8 | (64/8)*(64/8) = 64 | 64*64/64/4 = 16 | 64*64/64/4 = 16 | 64/16 = 4 | 64/16 = 4 | 64*16*4 = 4096 | 64*16*4 = 4096 |

**6c. One thread's passes through the A load loop** (tiny thread `tid = 3`, real thread `tid = 37`; `i` is the
loop variable, `by` and `bk` are 0 in the example). The tiny thread's single pass matches the GPU's own load
line (table 1a):

| case | tid | i | ldg_index = i / A_TILE_ROW_STRIDE | A_TILE_ROW | a_row = i + A_TILE_ROW | a_col = A_TILE_COL | half4 load reads |
|---|---|---|---|---|---|---|---|
| tiny example | 3 | 0 | 0/4 = 0 | 3 | 0+3 = 3 | 0 | A[by*BM + 3][bk + 0..3] |
| real constants | 37 | 0 | 0/4 = 0 | 2 | 0+2 = 2 | 20 | A[by*BM + 2][bk + 20..23] |
| real constants | 37 | 4 | 4/4 = 1 | 2 | 4+2 = 6 | 20 | A[by*BM + 6][bk + 20..23] |
| real constants | 37 | 8 | 8/4 = 2 | 2 | 8+2 = 10 | 20 | A[by*BM + 10][bk + 20..23] |
| real constants | 37 | 12 | 12/4 = 3 | 2 | 12+2 = 14 | 20 | A[by*BM + 14][bk + 20..23] |
| real constants | 37 | 16 | 16/4 = 4 | 2 | 16+2 = 18 | 20 | A[by*BM + 18][bk + 20..23] |
| real constants | 37 | 20 | 20/4 = 5 | 2 | 20+2 = 22 | 20 | A[by*BM + 22][bk + 20..23] |
| real constants | 37 | 24 | 24/4 = 6 | 2 | 24+2 = 26 | 20 | A[by*BM + 26][bk + 20..23] |
| real constants | 37 | 28 | 28/4 = 7 | 2 | 28+2 = 30 | 20 | A[by*BM + 30][bk + 20..23] |
| real constants | 37 | 32 | 32/4 = 8 | 2 | 32+2 = 34 | 20 | A[by*BM + 34][bk + 20..23] |
| real constants | 37 | 36 | 36/4 = 9 | 2 | 36+2 = 38 | 20 | A[by*BM + 38][bk + 20..23] |
| real constants | 37 | 40 | 40/4 = 10 | 2 | 40+2 = 42 | 20 | A[by*BM + 42][bk + 20..23] |
| real constants | 37 | 44 | 44/4 = 11 | 2 | 44+2 = 46 | 20 | A[by*BM + 46][bk + 20..23] |
| real constants | 37 | 48 | 48/4 = 12 | 2 | 48+2 = 50 | 20 | A[by*BM + 50][bk + 20..23] |
| real constants | 37 | 52 | 52/4 = 13 | 2 | 52+2 = 54 | 20 | A[by*BM + 54][bk + 20..23] |
| real constants | 37 | 56 | 56/4 = 14 | 2 | 56+2 = 58 | 20 | A[by*BM + 58][bk + 20..23] |
| real constants | 37 | 60 | 60/4 = 15 | 2 | 60+2 = 62 | 20 | A[by*BM + 62][bk + 20..23] |

**6d. One thread's passes through the B load loop** (the same two threads; `bx` and `bk` are 0):

| case | tid | i | ldg_index = i / B_TILE_ROW_STRIDE | B_TILE_ROW | b_row = i + B_TILE_ROW | b_col = B_TILE_COL | half4 load reads |
|---|---|---|---|---|---|---|---|
| tiny example | 3 | 0 | 0/4 = 0 | 3 | 0+3 = 3 | 0 | B[bk + 3][bx*BN + 0..3] |
| real constants | 37 | 0 | 0/4 = 0 | 2 | 0+2 = 2 | 20 | B[bk + 2][bx*BN + 20..23] |
| real constants | 37 | 4 | 4/4 = 1 | 2 | 4+2 = 6 | 20 | B[bk + 6][bx*BN + 20..23] |
| real constants | 37 | 8 | 8/4 = 2 | 2 | 8+2 = 10 | 20 | B[bk + 10][bx*BN + 20..23] |
| real constants | 37 | 12 | 12/4 = 3 | 2 | 12+2 = 14 | 20 | B[bk + 14][bx*BN + 20..23] |
| real constants | 37 | 16 | 16/4 = 4 | 2 | 16+2 = 18 | 20 | B[bk + 18][bx*BN + 20..23] |
| real constants | 37 | 20 | 20/4 = 5 | 2 | 20+2 = 22 | 20 | B[bk + 22][bx*BN + 20..23] |
| real constants | 37 | 24 | 24/4 = 6 | 2 | 24+2 = 26 | 20 | B[bk + 26][bx*BN + 20..23] |
| real constants | 37 | 28 | 28/4 = 7 | 2 | 28+2 = 30 | 20 | B[bk + 30][bx*BN + 20..23] |
| real constants | 37 | 32 | 32/4 = 8 | 2 | 32+2 = 34 | 20 | B[bk + 34][bx*BN + 20..23] |
| real constants | 37 | 36 | 36/4 = 9 | 2 | 36+2 = 38 | 20 | B[bk + 38][bx*BN + 20..23] |
| real constants | 37 | 40 | 40/4 = 10 | 2 | 40+2 = 42 | 20 | B[bk + 42][bx*BN + 20..23] |
| real constants | 37 | 44 | 44/4 = 11 | 2 | 44+2 = 46 | 20 | B[bk + 46][bx*BN + 20..23] |
| real constants | 37 | 48 | 48/4 = 12 | 2 | 48+2 = 50 | 20 | B[bk + 50][bx*BN + 20..23] |
| real constants | 37 | 52 | 52/4 = 13 | 2 | 52+2 = 54 | 20 | B[bk + 54][bx*BN + 20..23] |
| real constants | 37 | 56 | 56/4 = 14 | 2 | 56+2 = 58 | 20 | B[bk + 58][bx*BN + 20..23] |
| real constants | 37 | 60 | 60/4 = 15 | 2 | 60+2 = 62 | 20 | B[bk + 62][bx*BN + 20..23] |

Note how the real thread keeps the same column piece (20..23) in every pass and only the row changes by the
stride (4). That is why `ldg_index` can simply be `i / A_TILE_ROW_STRIDE`: it counts the passes 0..15. (16 is
also the size of the array `half ldg_a_reg[16]`, which the file declares but never uses; I did not find any
use of it, so I cannot say whether the two are related.)

### 43.8 Chunk (item 7)

| # | formula | meaning |
|---|---|---|
| c1 | `bk = 0, BK, 2*BK, ...` while `bk < K` | the loop variable of `for bk` |
| c2 | number of chunks = `ceil(K / BK)` | here `ceil(8/4) = 2` |
| c3 | chunk number `c = bk / BK` | |
| c4 | the chunk covers `k = bk .. bk+BK-1` | columns of A, rows of B |
| c5 | `k = bk + k_inner`, `k_inner = 0..BK-1` | the inner loop |
| c6 | after each chunk: `base_A += BK`, `base_B += BK*N` | the slide |
| c7 | `k >= K` is filled with 0 | the ragged last chunk |

| c = chunk number | bk = c*BK | k values (columns of A) | k values (rows of B) | base_A offset (by=0) | base_B offset (bx=0) | base_B offset (bx=1) |
|---|---|---|---|---|---|---|
| 0 | 0*4 = 0 | 0..3 | 0..3 | 0 | 0 | 4 |
| 1 | 1*4 = 4 | 4..7 | 4..7 | 4 | 32 | 36 |

The script also asserts that each of the 8 threads went through exactly `bk = 0` and `bk = 4`. In the real
kernel `BK = 64` gives `ceil(8/64) = 1` chunk, and `k = 8..63` is zero-filled (section 40.9).

### 43.9 `m`, `n`, `k` (item 8)

| # | formula | meaning |
|---|---|---|
| x1 | `m = by*BM + ty*TM + rm` | global row of C and of A |
| x2 | `n = bx*BN + tx*TN + rn` | global column of C and of B |
| x3 | `k = bk + k_inner` | global inner index |
| x4 | `C[m][n] = sum over k = 0..K-1 of A[m][k] * B[k][n]` | the definition of the product |
| x5 | the same sum, split into `sum over chunks c` of `sum over k_inner` | what the kernel does |

**8a. The three matrices:**

| matrix | shape | rows | cols | flat index of [row][col] | elements | bytes (fp16) |
|---|---|---|---|---|---|---|
| A | M x K | 4 | 8 | m*K + k | 32 | 64 |
| B | K x N | 8 | 8 | k*N + n | 64 | 128 |
| C | M x N | 4 | 8 | m*N + n | 32 | 64 |

**8b. `k = bk + k_inner`:**

| k | chunk c = k / BK | bk = c*BK | k_inner = k % BK | k = bk + k_inner |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 + 0 = 0 |
| 1 | 0 | 0 | 1 | 0 + 1 = 1 |
| 2 | 0 | 0 | 2 | 0 + 2 = 2 |
| 3 | 0 | 0 | 3 | 0 + 3 = 3 |
| 4 | 1 | 4 | 0 | 4 + 0 = 4 |
| 5 | 1 | 4 | 1 | 4 + 1 = 5 |
| 6 | 1 | 4 | 2 | 4 + 2 = 6 |
| 7 | 1 | 4 | 3 | 4 + 3 = 7 |

**8c. `C[2][6]` as a sum over `k`** (`m = 2`, `n = 6`):

| k | bk | k_inner | A[m][k]  (m = 2) | B[k][n]  (n = 6) | product | running sum |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | A[2][0] = 2 | B[0][6] = 0 | 0 | 0 |
| 1 | 0 | 1 | A[2][1] = 3 | B[1][6] = 1 | 3 | 3 |
| 2 | 0 | 2 | A[2][2] = 4 | B[2][6] = 2 | 8 | 11 |
| 3 | 0 | 3 | A[2][3] = 5 | B[3][6] = 0 | 0 | 11 |
| 4 | 4 | 0 | A[2][4] = 6 | B[4][6] = 1 | 6 | 17 |
| 5 | 4 | 1 | A[2][5] = 7 | B[5][6] = 2 | 14 | 31 |
| 6 | 4 | 2 | A[2][6] = 8 | B[6][6] = 0 | 0 | 31 |
| 7 | 4 | 3 | A[2][7] = 9 | B[7][6] = 1 | 9 | 40 |

The final 40 is what the GPU wrote into `C[2][6]`. The sum after chunk 0 is 11, and chunk 1 adds 29.

### 43.10 The cheat sheet: every formula on one sample

Sample: `bx = 1`, `by = 0`, `tx = 1`, `ty = 1`, `bk = 4`, `k_inner = 2`, `rm = 1`, `rn = 0`.

| name | formula | numbers put in | value |
|---|---|---|---|
| gridDim.x | ceil(N / BN) | ceil(8/4) | 2 |
| gridDim.y | ceil(M / BM) | ceil(4/4) | 1 |
| blockDim.x | BN / TN | 4/2 | 2 |
| blockDim.y | BM / TM | 4/2 | 2 |
| bx, by | blockIdx.x, blockIdx.y | given | 1, 0 |
| tx, ty | threadIdx.x, threadIdx.y | given | 1, 1 |
| tid | ty * blockDim.x + tx | 1*2+1 | 3 |
| thread_nums | (BM/TM) * (BN/TN) | (4/2)*(4/2) | 4 |
| ldg_a_num | BM*BK / thread_nums / 4 | 4*4/4/4 | 1 |
| ldg_b_num | BN*BK / thread_nums / 4 | 4*4/4/4 | 1 |
| A_TILE_ROW_STRIDE | BM / ldg_a_num | 4/1 | 4 |
| B_TILE_ROW_STRIDE | BK / ldg_b_num | 4/1 | 4 |
| A_TILE_ROW, A_TILE_COL | tid/(BK/4), (tid%(BK/4))*4 | 3/1, (3%1)*4 | 3, 0 |
| B_TILE_ROW, B_TILE_COL | tid/(BN/4), (tid%(BN/4))*4 | 3/1, (3%1)*4 | 3, 0 |
| bk (given), c | c = bk / BK | 4/4 | 1 |
| m | by*BM + ty*TM + rm | 0*4+1*2+1 | 3 |
| n | bx*BN + tx*TN + rn | 1*4+1*2+0 | 6 |
| k | bk + k_inner | 4+2 | 6 |
| global A flat | m*K + k | 3*8+6 | 30 |
| global B flat | k*N + n | 6*8+6 | 54 |
| global C flat | m*N + n | 3*8+6 | 30 |
| base_A | by*BM*K + bk | 0*4*8+4 | 4 |
| base_B | bx*BN + bk*N | 1*4+4*8 | 36 |
| SM_A index | k_inner*BM + (ty*TM + rm) | 2*4+3 | 11 |
| SM_B index (inside SM_B) | k_inner*BN + (tx*TN + rn) | 2*4+2 | 10 |
| SM_B index (inside sm_mem) | BK*BM + k_inner*BN + (tx*TN + rn) | 16+10 | 26 |
| reg_a[rm] holds | A[m][k] | A[3][6] | 9 |
| reg_b[rn] holds | B[k][n] | B[6][6] | 0 |

Read as a story: `A[3][6] = 9` sits in a register, read from `SM_A[11]`, which was loaded from global `A[30]`.
`B[6][6] = 0` is read from `SM_B[10]` (absolute 26) and was loaded from global `B[54]`. Both feed `sum[1][0]`,
which is for `C[3][6]`, stored at `C[30]`.

### 43.11 How the formulas were checked, and how to re-run it

`formula_tables.py` reuses the probe machinery of `thread_tables.py` (section 41) and adds five probes:

| probe | placed at | prints |
|---|---|---|
| T7 | after the last `SM_A(...) = v.w;` store | block, chunk, `tid`, first and last absolute index written, where SM_A starts |
| T8 | after the last `SM_B(...) = v.w;` store | the same for SM_B |
| T9 | right after `const int tid = ...` | `gridDim.x/y`, `blockDim.x/y`, `bx`, `by`, `tx`, `ty`, `tid` |
| T10 | at the top of every pass of `for bk` | `bx`, `by`, `bk`, `tid`, and the offsets of `base_A`, `base_B`, `base_C` |
| T11 | right after `extern __shared__ half sm_mem[];` | `bx`, `tid`, `thread_nums`, `ldg_a_num`, `ldg_b_num`, `A_TILE_ROW_STRIDE`, `B_TILE_ROW_STRIDE` |

Together with the probes T1 to T6 of section 41 that is 11 probes. The run prints 16 lines each of T1, T2, T7,
T8 and T10, 8 each of T9 and T11, 32 of T6, 128 each of T3 and T4, and 256 of T5, so no check compares against an empty list.

To avoid copying code, `thread_tables.py` changed in two small ways: `build_and_run(extra_probes=())` accepts
extra `(anchor, printf)` pairs, and `parse()` accepts any tag of the form `T<number>`. Its output is unchanged
(checked with `cmp` against the committed `thread_tables.md`).

```bash
cd cuda/leetgpu/gemm/tiny1
python3 formula_tables.py > formula_tables.md     # needs nvcc and a GPU; the repo kernel is not edited
```

The tables in this section are the content of `formula_tables.md` (committed as `f1b3ce3`).

---

## 44. New terms, corrections and what is still open

### 44.1 New terms from section 43

| Term | Meaning |
|---|---|
| flat index | the position of an element in a row-major array: `row * (number of columns) + col` |
| `base_A`, `base_B`, `base_C` | the pointers a block starts from; `base_A` and `base_B` slide by `BK` and `BK*N` after every chunk, `base_C` does not move |
| `gptr` | the address one thread loads 4 halves from (`base + row*stride + col`) |
| `sm_mem` | the one dynamic shared-memory array that holds SM_A first and SM_B after it |
| `SM_B_START` | `BK*BM`, the index inside `sm_mem` where SM_B begins |
| absolute index | an index counted from the start of `sm_mem`, not from the start of SM_A or SM_B |
| `gridDim`, `blockDim` | how many blocks the grid has, and how many threads a block has, in x and y |
| `blockIdx`, `threadIdx` | which block and which thread; the kernel names them `bx`, `by`, `tx`, `ty` |
| compile-time register index | `reg_a[rm]` is a fixed register only because the loops are unrolled |
| `thread_nums` | threads per block, `(BM/TM) * (BN/TN)` |
| `ldg_a_num`, `ldg_b_num` | how many `half4` loads of A and of B one thread does per chunk ("ldg" = load from global memory): `BM*BK / thread_nums / 4` and `BN*BK / thread_nums / 4` |
| `A_TILE_ROW_STRIDE`, `B_TILE_ROW_STRIDE` | how many tile rows all threads together cover in one load pass; the step of the load loops |
| `ldg_index` | the number of the current pass of the A load loop, `i / A_TILE_ROW_STRIDE` |

### 44.2 Corrections

None this time. The formulas of section 43 agree with the numbers in sections 36, 37, 40 and 41, and all of
them were checked against the GPU.

### 44.3 What is still not done

- **Only the tiny example is checked on the GPU.** The "real constants" rows of the grid table (43.5) and the
  block table (43.6) and the "real kernel" column of the register table (43.4) are computed from the formulas.
  Their GPU run is limited to the 4 x 8 x 8 problem with 64 / 64 / 64 constants, which section 37.10 measured
  earlier (0 mismatches against the CPU).
- **The edge guards were not exercised.** 4, 8 and 8 are exact multiples of the tiny tiles, so the
  `global_row < M`-style checks and the zero padding never fire. A ragged example (for example M = 3 or K = 6)
  has not been run through these formulas.
- **The `ldg_*_num` formulas assume divisibility.** The script checks them for the tiny and the real constants,
  where `thread_nums*4` divides `BM*BK` and `BN*BK`. Other constants (for example 32 / 32 / 32 with 8 / 8) were
  not run, and the real-constants row is computed and re-run in Python, not run on the GPU.
- **Bank conflicts are not part of the sheet.** The formulas give the shared-memory indices; the 16-way
  conflict on the A stores (section 36.8) is still modelled, not measured.
- `tiny1/example_4x8_run.sh` still fails because of its kernel path after the move into `tiny1/`
  (section 39.2). The fix is one line and is not applied.
- The `gemm_v0.py` / `gemm_v1.py` names are still the wrong way round (section 39.2), and sections 15, 16, 18
  and 19 still describe the old Triton version (section 34.2).

---

## 45. How many loads does each thread do: ldg_a_num and ldg_b_num

You asked me to add the formulas of `ldg_a_num` and `ldg_b_num` to the tables. This section is the standalone,
appended version of that material, with the explanation, the code, the diagrams and the tables in one place.
(The same rows and tables were also put into the formula sheet of section 43, see section 46.2 for why.)

### 45.1 The short answer

- **"ldg"** stands for "load from global memory". `ldg_a_num` is how many `half4` loads of A one thread does
  in one chunk, and `ldg_b_num` is the same for B.
- **They are counted in loads of 4 halves.** The A tile has `BM * BK` halves, one `half4` load moves 4 of them,
  and the work is shared by `thread_nums` threads. So `ldg_a_num = BM*BK / thread_nums / 4`.
- **They also set the step of the load loops.** The stride says how many tile rows all the threads together
  cover in one pass, and the loop repeats `ldg_a_num` (or `ldg_b_num`) times.
- **Tiny example:** `ldg_a_num = ldg_b_num = 1`, so every thread loads once. **Real kernel:** 16 each, so
  every thread loads 16 times per chunk.

### 45.2 The formulas

| # | formula | meaning |
|---|---|---|
| t6 | `thread_nums = (BM/TM) * (BN/TN)` | threads per block (the same as `blockDim.x * blockDim.y`) |
| t7 | `ldg_a_num = BM*BK / thread_nums / 4` | how many `half4` loads of A each thread does per chunk |
| t8 | `ldg_b_num = BN*BK / thread_nums / 4` | how many `half4` loads of B each thread does per chunk |
| t9 | `A_TILE_ROW_STRIDE = BM / ldg_a_num` (= `thread_nums*4 / BK`) | step of the A load loop `for (i = 0; i < BM; i += A_TILE_ROW_STRIDE)` |
| t10 | `B_TILE_ROW_STRIDE = BK / ldg_b_num` (= `thread_nums*4 / BN`) | step of the B load loop `for (i = 0; i < BK; i += B_TILE_ROW_STRIDE)` |
| t11 | each load loop body runs `ldg_a_num` (A) or `ldg_b_num` (B) times; `a_row = i + A_TILE_ROW`, `b_row = i + B_TILE_ROW`, `ldg_index = i / A_TILE_ROW_STRIDE` | which row of the tile the thread loads in each pass |

The numbering t6 to t11 continues the thread formulas t1 to t5 of section 43.7.

### 45.3 The code

```cpp
const int thread_nums = thread_blocks_m * thread_blocks_n;                         // t6
const int ldg_a_num = (BLOCK_SIZE_M * BLOCK_SIZE_K / thread_nums / 4);             // t7
const int ldg_b_num = (BLOCK_SIZE_N * BLOCK_SIZE_K / thread_nums / 4);             // t8

int A_TILE_ROW_STRIDE = BLOCK_SIZE_M;
if (ldg_a_num > 0) { A_TILE_ROW_STRIDE /= ldg_a_num; }                             // t9
int B_TILE_ROW_STRIDE = BLOCK_SIZE_K;
if (ldg_b_num > 0) { B_TILE_ROW_STRIDE /= ldg_b_num; }                             // t10

for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {    // runs ldg_a_num times
    int ldg_index = i / A_TILE_ROW_STRIDE;                     // 0, 1, 2, ... (the pass number)
    int a_row = i + A_TILE_ROW;   int a_col = A_TILE_COL;
    ... one half4 load of A, then 4 stores into SM_A ...
}
for (int i = 0; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {    // runs ldg_b_num times
    int b_row = i + B_TILE_ROW;   int b_col = B_TILE_COL;
    ... one half4 load of B, then 4 stores into SM_B ...
}
```

### 45.4 Where the formulas come from

Step by step for A, first with the tiny numbers, then with the real ones:

| step | formula | tiny (BM = BK = 4, thread_nums = 4) | real (BM = BK = 64, thread_nums = 64) |
|---|---|---|---|
| halves in the A tile | `BM * BK` | 16 | 4096 |
| halves per `half4` load | 4 | 4 | 4 |
| loads the whole block needs | `BM*BK / 4` | 4 | 1024 |
| loads per thread = `ldg_a_num` | `BM*BK / 4 / thread_nums` | 1 | 16 |
| `half4` pieces in one tile row | `BK / 4` | 1 | 16 |
| tile rows all threads cover in one pass | `thread_nums / (BK/4)` = `thread_nums*4 / BK` | 4 | 4 |
| `A_TILE_ROW_STRIDE` | `BM / ldg_a_num` | 4 | 4 |

The last two lines are equal, and that is no accident. In one pass every thread loads one piece, so the block
loads `thread_nums` pieces. A tile row has `BK/4` pieces, so one pass covers `thread_nums / (BK/4)` rows. The
loop `i += A_TILE_ROW_STRIDE` moves down by exactly that many rows, so the passes fit together without gaps and
without overlap. For B the same reasoning gives `thread_nums*4 / BN`.

### 45.5 Who loads which piece (diagram)

A tile row is cut into pieces of 4 halves (`BK/4` pieces). Thread `tid` owns the piece number
`tid % (BK/4)` of the row `tid / (BK/4)` in pass 0, and then the same piece `A_TILE_ROW_STRIDE` rows further
down in every next pass. The diagrams below were printed by `load_owner_map.py`; `tN/pM` means "thread N, pass M".

Tiny example (one piece per row, one pass):

```
 A tile (4 rows m x 4 halves k)       A_TILE_ROW_STRIDE = 4, ldg_a_num = 1
   m0:  [ t0 / p0 ]
   m1:  [ t1 / p0 ]
   m2:  [ t2 / p0 ]
   m3:  [ t3 / p0 ]
```

Real kernel (64 rows, 16 pieces per row, 16 passes of 4 rows each):

```
 A tile (64 rows m x 64 halves k = 16 pieces)     A_TILE_ROW_STRIDE = 4, ldg_a_num = 16

            piece0   piece1   piece2   piece3   ...  piece15
   row  0:  t0 /p0   t1 /p0   t2 /p0   t3 /p0   ...  t15/p0      \
   row  1:  t16/p0   t17/p0   t18/p0   t19/p0   ...  t31/p0       |  pass 0 covers rows 0..3
   row  2:  t32/p0   t33/p0   t34/p0   t35/p0   ...  t47/p0       |  (all 64 threads, once each)
   row  3:  t48/p0   t49/p0   t50/p0   t51/p0   ...  t63/p0      /
   row  4:  t0 /p1   t1 /p1   t2 /p1   t3 /p1   ...  t15/p1      \  pass 1 covers rows 4..7
   row  5:  t16/p1   t17/p1   t18/p1   t19/p1   ...  t31/p1      /  (same threads, same pieces, 4 rows down)
   row  6:  t32/p1   t33/p1   t34/p1   t35/p1   ...  t47/p1
    ...
   row 62:  t32/p15  t33/p15  t34/p15  t35/p15  ...  t47/p15
   row 63:  t48/p15  t49/p15  t50/p15  t51/p15  ...  t63/p15     pass 15 covers rows 60..63
```

Thread 37 owns 16 pieces: the piece at column 20 (`A_TILE_COL = (37 % 16) * 4 = 20`) in the rows
2, 6, 10, ..., 62 (`A_TILE_ROW = 37 / 16 = 2`, then 4 rows further down in every pass). The B tile has the same
shape with `BN` instead of `BK`: its rows are k and its pieces run along n.

### 45.6 Table: the counts

The tiny row was printed by the GPU (probe T11, all 8 threads agree). The real row is computed from the
formulas, and the script re-runs both load loops in Python for every one of the 64 threads.

| case | BM | BN | BK | TM | TN | thread_nums = (BM/TM)*(BN/TN) | ldg_a_num = BM*BK/thread_nums/4 | ldg_b_num = BN*BK/thread_nums/4 | A_TILE_ROW_STRIDE = BM/ldg_a_num | B_TILE_ROW_STRIDE = BK/ldg_b_num | A halves per block per chunk = thread_nums*ldg_a_num*4 (= BM*BK) | B halves per block per chunk = thread_nums*ldg_b_num*4 (= BN*BK) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tiny example (GPU-checked) | 4 | 4 | 4 | 2 | 2 | (4/2)*(4/2) = 4 | 4*4/4/4 = 1 | 4*4/4/4 = 1 | 4/1 = 4 | 4/1 = 4 | 4*1*4 = 16 | 4*1*4 = 16 |
| real constants (computed; loops re-run in Python) | 64 | 64 | 64 | 8 | 8 | (64/8)*(64/8) = 64 | 64*64/64/4 = 16 | 64*64/64/4 = 16 | 64/16 = 4 | 64/16 = 4 | 64*16*4 = 4096 | 64*16*4 = 4096 |

### 45.7 Tables: one thread's passes through the load loops

Tiny thread `tid = 3` and real thread `tid = 37`. `i` is the loop variable; `by`, `bx` and `bk` are 0 in the
example. The tiny thread's single pass matches the GPU's own load line (table 1a of section 43.2).

**A load loop:**

| case | tid | i | ldg_index = i / A_TILE_ROW_STRIDE | A_TILE_ROW | a_row = i + A_TILE_ROW | a_col = A_TILE_COL | half4 load reads |
|---|---|---|---|---|---|---|---|
| tiny example | 3 | 0 | 0/4 = 0 | 3 | 0+3 = 3 | 0 | A[by*BM + 3][bk + 0..3] |
| real constants | 37 | 0 | 0/4 = 0 | 2 | 0+2 = 2 | 20 | A[by*BM + 2][bk + 20..23] |
| real constants | 37 | 4 | 4/4 = 1 | 2 | 4+2 = 6 | 20 | A[by*BM + 6][bk + 20..23] |
| real constants | 37 | 8 | 8/4 = 2 | 2 | 8+2 = 10 | 20 | A[by*BM + 10][bk + 20..23] |
| real constants | 37 | 12 | 12/4 = 3 | 2 | 12+2 = 14 | 20 | A[by*BM + 14][bk + 20..23] |
| real constants | 37 | 16 | 16/4 = 4 | 2 | 16+2 = 18 | 20 | A[by*BM + 18][bk + 20..23] |
| real constants | 37 | 20 | 20/4 = 5 | 2 | 20+2 = 22 | 20 | A[by*BM + 22][bk + 20..23] |
| real constants | 37 | 24 | 24/4 = 6 | 2 | 24+2 = 26 | 20 | A[by*BM + 26][bk + 20..23] |
| real constants | 37 | 28 | 28/4 = 7 | 2 | 28+2 = 30 | 20 | A[by*BM + 30][bk + 20..23] |
| real constants | 37 | 32 | 32/4 = 8 | 2 | 32+2 = 34 | 20 | A[by*BM + 34][bk + 20..23] |
| real constants | 37 | 36 | 36/4 = 9 | 2 | 36+2 = 38 | 20 | A[by*BM + 38][bk + 20..23] |
| real constants | 37 | 40 | 40/4 = 10 | 2 | 40+2 = 42 | 20 | A[by*BM + 42][bk + 20..23] |
| real constants | 37 | 44 | 44/4 = 11 | 2 | 44+2 = 46 | 20 | A[by*BM + 46][bk + 20..23] |
| real constants | 37 | 48 | 48/4 = 12 | 2 | 48+2 = 50 | 20 | A[by*BM + 50][bk + 20..23] |
| real constants | 37 | 52 | 52/4 = 13 | 2 | 52+2 = 54 | 20 | A[by*BM + 54][bk + 20..23] |
| real constants | 37 | 56 | 56/4 = 14 | 2 | 56+2 = 58 | 20 | A[by*BM + 58][bk + 20..23] |
| real constants | 37 | 60 | 60/4 = 15 | 2 | 60+2 = 62 | 20 | A[by*BM + 62][bk + 20..23] |

**B load loop:**

| case | tid | i | ldg_index = i / B_TILE_ROW_STRIDE | B_TILE_ROW | b_row = i + B_TILE_ROW | b_col = B_TILE_COL | half4 load reads |
|---|---|---|---|---|---|---|---|
| tiny example | 3 | 0 | 0/4 = 0 | 3 | 0+3 = 3 | 0 | B[bk + 3][bx*BN + 0..3] |
| real constants | 37 | 0 | 0/4 = 0 | 2 | 0+2 = 2 | 20 | B[bk + 2][bx*BN + 20..23] |
| real constants | 37 | 4 | 4/4 = 1 | 2 | 4+2 = 6 | 20 | B[bk + 6][bx*BN + 20..23] |
| real constants | 37 | 8 | 8/4 = 2 | 2 | 8+2 = 10 | 20 | B[bk + 10][bx*BN + 20..23] |
| real constants | 37 | 12 | 12/4 = 3 | 2 | 12+2 = 14 | 20 | B[bk + 14][bx*BN + 20..23] |
| real constants | 37 | 16 | 16/4 = 4 | 2 | 16+2 = 18 | 20 | B[bk + 18][bx*BN + 20..23] |
| real constants | 37 | 20 | 20/4 = 5 | 2 | 20+2 = 22 | 20 | B[bk + 22][bx*BN + 20..23] |
| real constants | 37 | 24 | 24/4 = 6 | 2 | 24+2 = 26 | 20 | B[bk + 26][bx*BN + 20..23] |
| real constants | 37 | 28 | 28/4 = 7 | 2 | 28+2 = 30 | 20 | B[bk + 30][bx*BN + 20..23] |
| real constants | 37 | 32 | 32/4 = 8 | 2 | 32+2 = 34 | 20 | B[bk + 34][bx*BN + 20..23] |
| real constants | 37 | 36 | 36/4 = 9 | 2 | 36+2 = 38 | 20 | B[bk + 38][bx*BN + 20..23] |
| real constants | 37 | 40 | 40/4 = 10 | 2 | 40+2 = 42 | 20 | B[bk + 42][bx*BN + 20..23] |
| real constants | 37 | 44 | 44/4 = 11 | 2 | 44+2 = 46 | 20 | B[bk + 46][bx*BN + 20..23] |
| real constants | 37 | 48 | 48/4 = 12 | 2 | 48+2 = 50 | 20 | B[bk + 50][bx*BN + 20..23] |
| real constants | 37 | 52 | 52/4 = 13 | 2 | 52+2 = 54 | 20 | B[bk + 54][bx*BN + 20..23] |
| real constants | 37 | 56 | 56/4 = 14 | 2 | 56+2 = 58 | 20 | B[bk + 58][bx*BN + 20..23] |
| real constants | 37 | 60 | 60/4 = 15 | 2 | 60+2 = 62 | 20 | B[bk + 62][bx*BN + 20..23] |

The real thread keeps the same column piece (20..23) in every pass, and only the row changes, by the stride 4.
That is why `ldg_index = i / A_TILE_ROW_STRIDE` is simply the pass number 0..15.

### 45.8 Flow chart of one thread's load phase (one chunk)

```
   start of the chunk (bk)
          |
   i = 0
          |
   +--> i < BM ?  --no-----------------------------+
   |        | yes   (runs ldg_a_num times)         |
   |   a_row = i + A_TILE_ROW,  a_col = A_TILE_COL |
   |   one half4 load of A  ->  4 stores in SM_A   |
   |   i += A_TILE_ROW_STRIDE                      |
   +--------+                                      |
                                                   v
   i = 0 ; same loop for B with BK and B_TILE_ROW_STRIDE   (runs ldg_b_num times)
                                                   |
                                          __syncthreads()   "the tile is complete"
```

### 45.9 The rows added to the cheat sheet

These rows were added to the cheat-sheet table of section 43.10 (sample thread `bx = 1`, `tid = 3`). The values
of the first five come from the GPU (probe T11):

| name | formula | numbers put in | value |
|---|---|---|---|
| thread_nums | (BM/TM) * (BN/TN) | (4/2)*(4/2) | 4 |
| ldg_a_num | BM*BK / thread_nums / 4 | 4*4/4/4 | 1 |
| ldg_b_num | BN*BK / thread_nums / 4 | 4*4/4/4 | 1 |
| A_TILE_ROW_STRIDE | BM / ldg_a_num | 4/1 | 4 |
| B_TILE_ROW_STRIDE | BK / ldg_b_num | 4/1 | 4 |
| A_TILE_ROW, A_TILE_COL | tid/(BK/4), (tid%(BK/4))*4 | 3/1, (3%1)*4 | 3, 0 |
| B_TILE_ROW, B_TILE_COL | tid/(BN/4), (tid%(BN/4))*4 | 3/1, (3%1)*4 | 3, 0 |

### 45.10 What was checked, and how to re-run it

- **On the GPU (tiny example).** Probe T11 sits right after `extern __shared__ half sm_mem[];` and prints
  `thread_nums`, `ldg_a_num`, `ldg_b_num`, `A_TILE_ROW_STRIDE` and `B_TILE_ROW_STRIDE`. All 8 threads print the
  numbers the formulas give. Probe T1 and T2 (section 41) confirm the loop variable and the row of the tiny
  thread's pass.
- **In Python (tiny and real).** For every thread (4 and 64) the script re-runs the two load loops and asserts:
  each loop runs exactly `ldg_*_num` times; the A tile and the B tile are each covered exactly once, 4 halves per
  load; `thread_nums * ldg_num * 4` equals the tile size; and the stride equals `thread_nums*4 / BK` (A) and
  `thread_nums*4 / BN` (B).

```bash
cd cuda/leetgpu/gemm/tiny1
python3 formula_tables.py > formula_tables.md     # needs nvcc and a GPU; tables 6b, 6c, 6d and the cheat sheet
python3 load_owner_map.py                         # CPU only: the ownership diagram of section 45.5
```

`load_owner_map.py` is new in this section. The tables are the content of `formula_tables.md` (commit `c495401`).

### 45.11 Caveats

- **Divisibility.** The formulas are exact when `thread_nums*4` divides `BM*BK` and `BN*BK`, and `BK` and `BN`
  are multiples of 4. Otherwise the integer division truncates and some halves would not be loaded. Both cases
  above satisfy this; a non-divisible choice of constants was not run.
- **The guards.** `if (ldg_a_num > 0)` and `if (ldg_b_num > 0)` only stop a division by zero.
- **The old file.** This is the fixed file. In the old `gemm_method_0.cu` the B block (lines 55 to 57, marked
  `//this is the bug`) divides `A_TILE_ROW_STRIDE` by `ldg_a_num` a second time instead of dividing
  `B_TILE_ROW_STRIDE` by `ldg_b_num` (the copy-paste bug of sections 11 and 12).
- **An unused array.** The file declares `half ldg_a_reg[16]` and never uses it. 16 is also the real kernel's
  `ldg_a_num`, but I found no link between the two, so I cannot say whether they are related.

---

## 46. New terms, corrections and what is still open

### 46.1 New terms from section 45

| Term | Meaning |
|---|---|
| `ldg` | "load from global memory"; the prefix of `ldg_a_num` and `ldg_b_num` |
| `ldg_a_num`, `ldg_b_num` | how many `half4` loads of A and of B one thread does per chunk |
| `thread_nums` | threads per block, `(BM/TM) * (BN/TN)` |
| piece | 4 consecutive halves of a tile row, the unit of one `half4` load; a tile row of A has `BK/4` pieces, a row of B has `BN/4` |
| pass | one run of the body of a load loop; a thread does `ldg_a_num` passes for A and `ldg_b_num` for B |
| `A_TILE_ROW_STRIDE`, `B_TILE_ROW_STRIDE` | the number of tile rows that all threads together cover in one pass, which is the step of the load loops |
| `ldg_index` | the number of the current pass of the A load loop, `i / A_TILE_ROW_STRIDE` |

### 46.2 Corrections

- **I changed section 43 in place, and you wanted appends.** When you asked me to add `ldg_a_num` and
  `ldg_b_num` to the tables, I edited the formula sheet inside sections 43 and 44 (rows t6 to t11, tables 6b to
  6d, rows in the cheat sheet, probe T11, new terms, one open item). That changed 4 old lines instead of only
  appending. This section 45 is the appended version. As a result, tables 6b, 6c and 6d now appear twice in this
  document (in 43.7 and here). If you want only one copy, tell me which to remove.
- In the draft of that edit I first described the bug of the old file wrongly (as "B guarded by `ldg_a_num`").
  The text in 43.7 and in 45.11 is the corrected one: the B block divides `A_TILE_ROW_STRIDE` a second time.

### 46.3 What is still not done

- **A non-divisible choice of constants was not run.** The truncation described in 45.11 is read from the code
  and from the formula, not demonstrated.
- **The real row is not run on the GPU.** It is computed, and the load loops are re-run in Python. On the GPU
  only the tiny constants were probed.
- `tiny1/example_4x8_run.sh` still fails because of its kernel path after the move into `tiny1/`
  (section 39.2). The fix is one line and is not applied.
- The `gemm_v0.py` / `gemm_v1.py` names are still the wrong way round (section 39.2), and sections 15, 16, 18
  and 19 still describe the old Triton version (section 34.2).

---

## 47. Bringing the last session back, a fourth time

You asked me to bring back the last session. I looked at the project memory and at git (`git log`, `git status`).
Nothing was changed while doing this.

### 47.1 What the last session did

| Commit | What it is |
|---|---|
| `925c6dd` | sections 45 and 46 of this document (how many `half4` loads each thread does) and the new helper `cuda/leetgpu/gemm/tiny1/load_owner_map.py` |
| `c495401` | the load-count formulas t6 to t11 added to the formula sheet (`formula_tables.py`, `formula_tables.md`) |
| `6940876` | sections 43 and 44 (the formula sheet: addresses, grid, block, thread, chunk, m n k) |

The formulas of section 45, for the tiny case (tile 4/4/4, patch 2/2) and for the real case (tile 64/64/64,
patch 8/8):

| formula | tiny | real |
|---|---|---|
| `thread_nums = (BM/TM) * (BN/TN)` | 4 | 64 |
| `ldg_a_num = BM*BK / thread_nums / 4` | 1 | 16 |
| `ldg_b_num = BN*BK / thread_nums / 4` | 1 | 16 |
| `A_TILE_ROW_STRIDE = BM / ldg_a_num` | 4 | 4 |
| `B_TILE_ROW_STRIDE = BK / ldg_b_num` | 4 | 4 |

The 4 in the first two formulas is the `half4` load width. The caveat of section 46.2 still stands: tables 6b, 6c
and 6d appear twice in this document (in 43.7 and in 45), and you have not yet said which copy to remove.

### 47.2 What was open

1. A non-divisible choice of constants was never run (section 45.11).
2. The real-kernel row of the load counts is computed, not run on the GPU.
3. `tiny1/example_4x8_run.sh` still has the wrong kernel path (section 39.2).
4. The `gemm_v0.py` / `gemm_v1.py` names are still the wrong way round (section 39.2).
5. Sections 15, 16, 18 and 19 still describe the old Triton version (section 34.2).
6. New in this list: some compiled files were untracked in the working tree (`1DConvolution_v1`,
   `1DConvolution_v2`, `histogramming_v0`, `histogramming_v1`, the `prefixSum_*_debug` files and
   `sparseMatrixVectorMultiplication_ell_v0`). They are build outputs and probably want a `.gitignore` entry.
   They are not part of GEMM and nothing was done about them.

---

## 48. Why is A cut into chunks by columns, but B by rows

You asked (in your words): in `gemm_method_0_fixed.cu`, on the small matrices, why is A divided into chunks by
**columns** (columns 0 to 3 are chunk 0, columns 4 to 7 are chunk 1), but B divided by **rows** (rows 0 to 3 are
chunk 0, rows 4 to 7 are chunk 1)? This section answers it with the formulas, the code, diagrams, a flow chart
and `printf` output from the real kernel.

### 48.1 The short answer

- **Both matrices are cut along K, the shared dimension.** A chunk is a slice of K, not "a slice of columns" and
  not "a slice of rows".
- **K is the column axis in A and the row axis in B.** A is `M x K` (K runs along a row, so K is the columns).
  B is `K x N` (K runs down a column, so K is the rows). Cutting both along K therefore looks like columns for A
  and rows for B.
- **The other axis is cut by the block, not by the chunk.** A's other axis (M) is cut by `by`. B's other axis (N)
  is cut by `bx`. This is why the 8 columns of B are not "chunks" (section 40).
- **In memory the same step looks different** because both matrices are row-major: one chunk step is `+BK`
  elements in A and `+BK*N` elements in B (section 48.5).

### 48.2 The formula

The product is a sum over k:

```
C[m][n] = sum over k = 0 .. K-1 of  A[m][k] * B[k][n]
```

The kernel cannot hold all of K at once, so it cuts k into chunks of `BK = BLOCK_SIZE_K` and adds the partial
sums. The chunk number is `c`, the loop variable `bk` is `c * BK`:

```
C[m][n] = sum over chunks c of ( sum over k = c*BK .. c*BK+BK-1 of  A[m][k] * B[k][n] )
```

For the small example `K = 8` and `BK = 4`, so there are 2 chunks:

| chunk c | bk | k values | A part (a slice of the columns of A) | B part (a slice of the rows of B) |
|---|---|---|---|---|
| 0 | 0 | 0, 1, 2, 3 | `A[m][0..3]` | `B[0..3][n]` |
| 1 | 4 | 4, 5, 6, 7 | `A[m][4..7]` | `B[4..7][n]` |

The index k must be the same in A and in B. It is the index that disappears in the sum. m belongs only to A and
n belongs only to B.

| | A | B |
|---|---|---|
| shape | `M x K` = 4 x 8 | `K x N` = 8 x 8 |
| flat index in memory (row-major) | `m*K + k` | `k*N + n` |
| where K lives | **columns** | **rows** |
| a chunk is | columns `bk .. bk+BK-1` | rows `bk .. bk+BK-1` |
| the other axis | m (rows), cut by `by` | n (columns), cut by `bx` |
| pointer step per chunk | `base_A += BK` (4 elements) | `base_B += BK * N` (32 elements) |

### 48.3 The picture (the 4x8 example, values from the GPU)

The example of section 37: `A[m][k] = m + k` and `B[k][n] = (k + 2n) % 3`. The numbers below are what the
kernel loaded (section 48.4).

```
A  (M = 4 rows, K = 8 columns)              B  (K = 8 rows, N = 8 columns)

        k = 0 1 2 3 | 4 5 6 7                        n = 0 1 2 3 | 4 5 6 7
            chunk 0 | chunk 1                            bx = 0  | bx = 1
  m = 0  [  0 1 2 3 | 4 5 6 7  ]            k = 0  [  0 2 1 0   | 2 1 0 2 ]  \
  m = 1  [  1 2 3 4 | 5 6 7 8  ]            k = 1  [  1 0 2 1   | 0 2 1 0 ]   | chunk 0
  m = 2  [  2 3 4 5 | 6 7 8 9  ]            k = 2  [  2 1 0 2   | 1 0 2 1 ]   |
  m = 3  [  3 4 5 6 | 7 8 9 10 ]            k = 3  [  0 2 1 0   | 2 1 0 2 ]  /
                                                     ---------------------------
  cut by bk, left to right                  k = 4  [  1 0 2 1   | 0 2 1 0 ]  \
  (one block row: by = 0,                   k = 5  [  2 1 0 2   | 1 0 2 1 ]   | chunk 1
   because M = 4 = BLOCK_SIZE_M)            k = 6  [  0 2 1 0   | 2 1 0 2 ]   |
                                            k = 7  [  1 0 2 1   | 0 2 1 0 ]  /

                                            cut by bk, top to bottom (chunks)
                                            AND cut by bx, left to right (blocks)
```

Chunk 0 always pairs the left half of A with the top half of B, and chunk 1 pairs the right half with the
bottom half. The two matrices differ on the second axis only: A's second axis is m (one block row here), B's is n
(two blocks, `bx = 0` and `bx = 1`).

### 48.4 Proof from the GPU

`tiny1/ab_chunk_probe.sh` builds a copy of `gemm_method_0_fixed.cu` with the tile shrunk to 4/4/4 and 2/2, adds
one `printf` after the A store and one after the B load, and runs the 4x8x8 problem. The repo kernel is not
edited. The output (each line is one thread, one chunk):

```
A loads (block bx = 0, by = 0)                          B loads (by = 0, both bx)
bk=0 tid=0 -> A[m=0][k=0..3] = 0 1 2 3                  bx=0 bk=0 tid=0 -> B[k=0][n=0..3] = 0 2 1 0
bk=0 tid=1 -> A[m=1][k=0..3] = 1 2 3 4                  bx=0 bk=0 tid=1 -> B[k=1][n=0..3] = 1 0 2 1
bk=0 tid=2 -> A[m=2][k=0..3] = 2 3 4 5                  bx=0 bk=0 tid=2 -> B[k=2][n=0..3] = 2 1 0 2
bk=0 tid=3 -> A[m=3][k=0..3] = 3 4 5 6                  bx=0 bk=0 tid=3 -> B[k=3][n=0..3] = 0 2 1 0
bk=4 tid=0 -> A[m=0][k=4..7] = 4 5 6 7                  bx=0 bk=4 tid=0 -> B[k=4][n=0..3] = 1 0 2 1
bk=4 tid=1 -> A[m=1][k=4..7] = 5 6 7 8                  bx=0 bk=4 tid=1 -> B[k=5][n=0..3] = 2 1 0 2
bk=4 tid=2 -> A[m=2][k=4..7] = 6 7 8 9                  bx=0 bk=4 tid=2 -> B[k=6][n=0..3] = 0 2 1 0
bk=4 tid=3 -> A[m=3][k=4..7] = 7 8 9 10                 bx=0 bk=4 tid=3 -> B[k=7][n=0..3] = 1 0 2 1
                                                        bx=1 ...        -> the same k, but n=4..7
```

How to read it:

- **A, from chunk 0 to chunk 1:** the k range moves (0..3 to 4..7) and the row stays (the thread number picks m).
  The k range is the column range.
- **B, from chunk 0 to chunk 1:** the k range moves (0..3 to 4..7) and the column range stays (it is set by
  `bx`). The k range is the row index.
- In both matrices chunk 0 covers k = 0..3 and chunk 1 covers k = 4..7, which is what the sum needs.

### 48.5 The code

Both matrices are row-major. The only difference is how far one chunk step moves the pointer:

```cpp
const half* base_A = matrix_a + (size_t)by * BLOCK_SIZE_M * (size_t)K;   // top-left of A's block row
const half* base_B = matrix_b + (size_t)bx * BLOCK_SIZE_N;               // top-left of B's block column

for (int bk = 0; bk < K; bk += BLOCK_SIZE_K) {
    ... load the A tile, load the B tile, __syncthreads(), compute, __syncthreads() ...
    base_A += BLOCK_SIZE_K;                        // A: +4 elements   = 4 columns to the RIGHT
    base_B += (size_t)BLOCK_SIZE_K * (size_t)N;    // B: +4*N elements = 4 ROWS DOWN
}
```

Why the same step in k is a different step in memory:

```
A element (m, k) is at  m*K + k      +BK        on the address  ->  k + BK   (the next column chunk)
B element (k, n) is at  k*N + n      +BK*N      on the address  ->  k + BK   (the next row chunk)
                                     (+BK alone would only move n by BK, which is a different block)
```

The loads inside one chunk follow the same pattern, along different axes:

```cpp
// A: one thread reads 4 consecutive k of ONE row m
gptr = base_A + a_row * K + a_col;      // a_col = (tid % (BK/4)) * 4  -> walks along k
// B: one thread reads 4 consecutive n of ONE row k
gptr = base_B + b_row * N + b_col;      // b_row = tid / (BN/4)        -> walks along k
```

`b_row` is the k index in B, but `a_col` is the k index in A.

**One address worked out by hand** (block `bx = 1, by = 0`, thread `tid = 2`, tiny constants, `K = N = 8`):

| step | A | B |
|---|---|---|
| start of the block | `base_A = A + by*BM*K = A + 0` | `base_B = B + bx*BN = B + 4` |
| load in chunk 0 | `A + 0 + a_row*K + a_col = A + 2*8 + 0 = A + 16` = A[2][0] | `B + 4 + b_row*N + b_col = B + 4 + 2*8 + 0 = B + 20` = B[2][4] |
| after the chunk step | `base_A = A + 4` | `base_B = B + 4 + 32 = B + 36` |
| load in chunk 1 | `A + 4 + 16 + 0 = A + 20` = A[2][4] | `B + 36 + 16 + 0 = B + 52` = B[6][4] |

This matches the printed lines: A[m=2][k=4..7] for `tid=2` in chunk 1, and B[k=6][n=4..7] for `bx=1, tid=2` in chunk 1.

### 48.6 Flow chart

```
                 start: block (bx, by)
                          |
           sum[2][2] = 0 in registers
                          |
             +----> bk = 0, 4, ... while bk < K
             |            |
             |    +-------+---------+
             |    |                 |
             |  load the A tile    load the B tile
             |  rows  by*BM .. +BM-1   rows  bk .. bk+BK-1      <- the K slice is the ROWS of B
             |  cols  bk .. bk+BK-1    cols  bx*BN .. +BN-1
             |  (the K slice is the    (half4 along n)
             |   COLUMNS of A,
             |   half4 along k)
             |    |                 |
             |    +-------+---------+
             |            |
             |       __syncthreads()
             |            |
             |   for k_inner = 0 .. BK-1:
             |      reg_a = SM_A(k_inner, my rows)
             |      reg_b = SM_B(k_inner, my columns)
             |      sum  += reg_a * reg_b           (outer product)
             |            |
             |       __syncthreads()
             |            |
             |   base_A += BK            (right)
             |   base_B += BK * N        (down)
             +------------+
                          |
              bk >= K: write alpha*sum + beta*C
```

### 48.7 Check with real numbers: C[0][0] and C[0][4]

A row 0 is `0 1 2 3 | 4 5 6 7`. B column 0 is `0 1 2 0 | 1 2 0 1`, and B column 4 is `2 0 1 2 | 0 1 2 0`.

| element | chunk | A slice (columns of row 0) | B slice (rows of the column) | dot product |
|---|---|---|---|---|
| C[0][0] | 0 | 0 1 2 3 | 0 1 2 0 | 0 + 1 + 4 + 0 = 5 |
| C[0][0] | 1 | 4 5 6 7 | 1 2 0 1 | 4 + 10 + 0 + 7 = 21 |
| C[0][0] | total | | | **26** |
| C[0][4] | 0 | 0 1 2 3 | 2 0 1 2 | 0 + 0 + 2 + 6 = 8 |
| C[0][4] | 1 | 4 5 6 7 | 0 1 2 0 | 0 + 5 + 12 + 0 = 17 |
| C[0][4] | total | | | **25** |

The GPU printed 26 for C[0][0] and 25 for C[0][4], with 0 mismatches against the CPU.

Cutting B by columns instead would be wrong: n is not summed, so "columns 0 to 3" of B is a different set of
outputs (a different block, `bx = 0`), not an earlier part of the same sum.

### 48.8 In shared memory the asymmetry disappears

A is stored transposed in shared memory (`SM_A(a_col+vv, a_row)`, layout `[k][m]`), and B is stored as is
(`SM_B(b_row, b_col+vv)`, layout `[k][n]`). So in shared memory both tiles have k on the row axis, and the compute
loop reads both with `k_inner` as the first index:

```
global memory:   A is [m][k]   (k = columns)        B is [k][n]   (k = rows)
                       |  transposed while storing        |  copied as is
shared memory:   sm_A is [k][m]                     sm_B is [k][n]       <- both have k as the row
compute loop:    SM_A(k_inner, row_in_block)        SM_B(k_inner, col_in_block)
```

The chunk step is asymmetric only in global memory. The price of the transposed store is discussed in section 49.

### 48.9 What changes in the real file

With `BLOCK_SIZE_K = 64` a chunk is 64 values of k: the A tile is 64 rows (m) by 64 columns (k), the B tile is
64 rows (k) by 64 columns (n), the number of chunks is `ceil(K / 64)`, and the steps are `base_A += 64` and
`base_B += 64 * N`. For the 4x8x8 problem the real kernel runs one chunk, and the other 56 values of k in the
tile are zero padding (section 37).

### 48.10 How to re-run it

```bash
cd cuda/leetgpu/gemm/tiny1
./ab_chunk_probe.sh        # needs nvcc and a GPU; prints the A and B loads of section 48.4 and the result
```

---

## 49. Why does writing A transposed cost a 16-way bank conflict, and writing B a 2-way one

You asked (in your words): why did I say that when writing A^T into shared memory there is a 16-way conflict, and
when writing B a 2-way conflict? This claim is in section 36.8 (table row 1 and row 2). This section derives
both numbers from the code, draws them, and **measures them on the GPU**, which sections 24, 36.8 and 42 had not
done (they said "modelled, not measured").

### 49.1 The short answer

- **Write A^T: 16-way.** In the store `sm_A[(a_col+vv)*64 + a_row]`, the 16 lanes of one tile row write 16
  different k rows of the same m column. One shared row is 64 halves = 32 words = all 32 banks, so rows that are
  64 halves apart land in the same bank. 16 different words in one bank: 16-way.
- **Write B: 2-way by the bank rule.** In `sm_B[b_row*64 + b_col+vv]`, the first 16 lanes use 16 different banks.
  The other 16 lanes are on the next row, exactly 32 words later: the same banks, different words. 2-way.
- **Measured on the GPU:** the A^T store costs **31.97 cycles** per warp (the same as a calibrated 16-way
  conflict, about 8 times the 4.14 cycles of a clean store). The B store costs **4.13 cycles**, the same as a clean
  store, so the 2-way conflict is real by the rule but **costs nothing measurable**.
- **Does it matter for the whole kernel?** Padding A to remove the conflict made the full 4096^3 GEMM only
  about **1.0 to 1.3 percent** faster (section 49.9).

All numbers in this section are for the **real constants** (tile 64/64/64, patch 8/8), not the tiny 4/4/4 ones.

### 49.2 The rules

```
shared memory = 32 banks, each 4 bytes wide                 bank = (byte address / 4) % 32
one warp instruction = 32 lanes at once
a half is 2 bytes, so 2 halves share one word:              word = half index / 2     bank = word % 32
```

| what the 32 lanes do | cost |
|---|---|
| all lanes in different banks | 1 pass (fast) |
| several lanes on the SAME word (any number) | 1 pass (broadcast or merge, free) |
| several lanes in the same bank on DIFFERENT words | serialized: if the worst bank holds N different words, it is an **N-way conflict**, N passes |

The conflict degree of one warp access is "the largest number of different words in any one bank".

### 49.3 What the real kernel does (the setup)

```cpp
// blockDim = (BN/TN, BM/TM) = (8, 8) = 64 threads = 2 warps.  tid = ty*8 + tx.  Warp 0 = tid 0..31, warp 1 = tid 32..63.
// ldg_a_num = ldg_b_num = 16,  A_TILE_ROW_STRIDE = B_TILE_ROW_STRIDE = 4   (section 45)

int A_TILE_COL = (tid % (BLOCK_SIZE_K / 4)) * 4;   // = (tid % 16) * 4   -> 0, 4, ..., 60
int A_TILE_ROW =  tid / (BLOCK_SIZE_K / 4);        // = tid / 16         -> 0, 1 (warp 0)   2, 3 (warp 1)
int B_TILE_COL = (tid % (BLOCK_SIZE_N / 4)) * 4;   // = (tid % 16) * 4
int B_TILE_ROW =  tid / (BLOCK_SIZE_N / 4);        // = tid / 16

auto SM_A = [&](int row_k, int col_m) -> half& { return sm_A_matrix[row_k * BLOCK_SIZE_M + col_m]; };  // [k][m]
auto SM_B = [&](int row_k, int col_n) -> half& { return sm_B_matrix[row_k * BLOCK_SIZE_N + col_n]; };  // [k][n]
// sm_B_matrix = sm_mem + BLOCK_SIZE_K * BLOCK_SIZE_M = 4096 halves = 2048 words (a multiple of 32: it moves no bank)

// the stores, once per pass of the load loops (a_row = i + A_TILE_ROW, b_row = i + B_TILE_ROW, i = 0, 4, ..., 60):
SM_A(a_col+0, a_row) = v.x;  SM_A(a_col+1, a_row) = v.y;  SM_A(a_col+2, a_row) = v.z;  SM_A(a_col+3, a_row) = v.w;
SM_B(b_row, b_col+0) = v.x;  SM_B(b_row, b_col+1) = v.y;  SM_B(b_row, b_col+2) = v.z;  SM_B(b_row, b_col+3) = v.w;
```

Each of the 4 stores is a separate 2-byte store instruction for the whole warp. The conflict is counted per
instruction, for each `vv`.

One row of a shared tile is 64 halves = 128 bytes = **32 words = exactly one sweep over all 32 banks**. This is
the root of the A^T problem: two addresses that are a whole number of rows apart share a bank.

### 49.4 Write A^T: the 16-way conflict, step by step

Warp 0, `vv = 0`, pass `i = 0` (from `tiny1/bank_sim.py`):

```
lane  a_row  a_col   half index = a_col*64 + a_row      word     bank
  0     0      0              0                           0        0
  1     0      4            256                         128        0
  2     0      8            512                         256        0
  3     0     12            768                         384        0
  ...   0     ..            ...                         ...        0
 15     0     60           3840                        1920        0
 16     1      0              1                           0        0    <- the same WORD as lane 0
 17     1      4            257                         128        0    <- the same WORD as lane 1
  ...
 31     1     60           3841                        1920        0
```

1. **Lanes 0 to 15** share `a_row = 0` and have `a_col = 0, 4, ..., 60`.
2. Half index = `a_col * 64 + 0`. One step of `a_col` is 4 rows of 64 halves = 256 halves = **128 words**. 128 is a
   multiple of 32, so **every lane lands in bank 0**.
3. They are **16 different words** in one bank: a **16-way** conflict.
4. **Lanes 16 to 31** have `a_row = 1`: half index `a_col * 64 + 1`, the **other half of the same 4-byte word** as
   lane `l - 16`. The same word is a free merge, so these lanes add nothing.
5. Without that merge it would be 32-way. The merge is why the answer is 16 and not 32.
6. The same holds for every pass: `a_row = i + tid/16` with `i` a multiple of 4, so the two rows of a warp
   (`i` and `i+1`, or `i+2` and `i+3` for warp 1) always form the two halves of one word. And it holds for every
   `vv` (`vv` adds whole rows of 64 halves, which moves no bank).

```
shared A tile  sm_A[k][m]     one row = 32 words = banks 0..31;  the bank of column m is m/2

 bank:        0      1      2    ...   31
 k = 0    [m0 m1][m2 m3][m4 m5] ...         <- lane 0  writes m0   (bank 0)
 k = 4    [m0 m1][m2 m3][m4 m5] ...         <- lane 1  writes m0   (bank 0)   \
 k = 8    [m0 m1][m2 m3][m4 m5] ...         <- lane 2  writes m0   (bank 0)    > 16 lanes, the SAME column
   ...                                                                         /  -> the same bank
 k = 60   [m0 m1][m2 m3][m4 m5] ...         <- lane 15 writes m0   (bank 0)
           ^
           lanes 16..31 write m1: the same 4-byte words as lanes 0..15 (merged, free)
```

**The cause is the transpose.** A is stored `[k][m]`, but each thread holds 4 consecutive k of one m (a half4 read
along a row of A). So one warp writes 16 different k rows of the same m column.

### 49.5 Write B: the 2-way conflict, step by step

```
lane  b_row  b_col   half index = 4096 + b_row*64 + b_col      word     bank
  0     0      0               4096                            2048       0
  1     0      4               4100                            2050       2
  2     0      8               4104                            2052       4
  ...                                                          ...        ...
 15     0     60               4156                            2078      30
 16     1      0               4160                            2080       0   <- the same bank as lane 0, 32 words later
 17     1      4               4164                            2082       2   <- the same bank as lane 1
  ...
 31     1     60               4220                            2110      30
```

1. Inside one row, a lane's 4 halves are 2 words wide, so lane `c` is at word `2c` (plus the base). Lanes 0 to 15
   hit banks 0, 2, 4, ..., 30: **16 different banks**, no conflict among them.
2. Lanes 16 to 31 are on the **next row** (`b_row + 1`): +64 halves = +32 words = **exactly one bank sweep**.
3. So lane `c + 16` has the same bank as lane `c` and a different word: a **2-way** conflict.
4. For `vv = 2, 3` the lanes use the odd banks instead (`vv/2` is added to the word), and the shape is the same.
   The pass offset `i * 64` halves is `i * 32` words, a multiple of 32, so no pass changes the pattern.

```
 sm_B[k][n]    bank 0..31 ->
 row r      : lanes  0..15 -> banks 0 2 4 6 ... 30       (the even banks, all different)
 row r + 1  : lanes 16..31 -> banks 0 2 4 6 ... 30       (the same banks, 32 words later)
                                                          -> every used bank holds 2 words = 2-way
```

### 49.6 The reads: why they are conflict-free (from the model)

| read | half index | word | what the lanes of one warp do | degree |
|---|---|---|---|---|
| `SM_A(k_inner, ty*8+rm)` | `k*64 + ty*8 + rm` | `k*32 + ty*4 + rm/2` | the 8 lanes with the same `ty` read the **same word** (broadcast); the 4 `ty` values of a warp give 4 words 4 apart = 4 different banks | 1 |
| `SM_B(k_inner, tx*8+rn)` | `4096 + k*64 + tx*8 + rn` | `2048 + k*32 + tx*4 + rn/2` | the 8 `tx` values give 8 words 4 apart = 8 different banks; the lanes with the same `tx` (different `ty`) read the same word (broadcast) | 1 |

`bank_sim.py` computes degree 1 for both reads over all 64 values of `k_inner` and all 8 values of `rm` / `rn` and
both warps. **This is from the model only; I did not time the reads on the GPU.**

### 49.7 Flow chart: how to classify one shared store

```
   one warp instruction: take the half index h of each of the 32 lanes
                        |
              word = h / 2        bank = word % 32
                        |
              group the lanes by bank
                        |
              in each bank: how many DIFFERENT words?
                        |
              degree = the largest such count
                        |
          +-------------+-------------+
          | degree 1                  | degree N > 1
          v                           v
       1 pass                      N passes (serialized)

   write A^T [k][64]:  bank 0 holds 16 different words         -> degree 16
   write B   [k][64]:  every used bank holds 2 different words -> degree 2
   write A^T [k][65]:  a row is 65 halves, so every row shifts by half a word
                       -> all 16 lanes of a row land in different banks -> degree 1
```

### 49.8 What the GPU says

`ncu` (Nsight Compute) did not profile anything in this environment (it printed "No kernels were profiled"), so
the conflict counters could not be read. Instead `tiny1/bank_bench.cu` times **one warp** issuing 16-bit shared
stores (`st.shared.u16`) with `clock64()`. First it is **calibrated** with stores of a known degree (lane `l`
stores at word `l*s`, so the degree is `gcd(s, 32)`), then the real patterns are timed the same way:

| pattern | cycles per warp-store |
|---|---|
| calibration, stride 1 word (1-way) | 4.14 |
| calibration, stride 2 words (2-way) | 4.14 |
| calibration, stride 4 words (4-way) | 8.00 |
| calibration, stride 8 words (8-way) | 15.99 |
| calibration, stride 16 words (16-way) | 31.97 |
| calibration, stride 32 words (32-way) | 63.93 |
| **write A^T, `[k][64]`** (the kernel today) | **31.97**: the same as 16-way |
| **write B, `[k][64]`** (the kernel today) | **4.13**: the same as 1-way and 2-way |
| write A^T, padded `[k][65]` | 4.13: conflict-free |

How to read the calibration: the cost is about `max(4, 2 * degree)` cycles. In this benchmark a clean store
takes about 4 cycles (a floor), and a 2-way conflict also takes about 4, so a 2-way conflict is hidden under that
floor. From 4-way on,
every doubling of the degree doubles the time.

- The **16-way A^T claim is confirmed**: the A^T store is 8 times slower than a clean store.
- The **2-way B claim is true by the bank rule but costs nothing measurable** on this GPU (GB200).

Per chunk and per warp, the A^T store loop is 16 passes x 4 `vv` = 64 store instructions, so about
64 x 31.97 = 2046 cycles (computed from the table, not measured as one number), against 64 x 4.14 = 265 cycles
for a clean store. The B store loop costs the same 265 cycles as a clean one.

### 49.9 Does it matter for the whole kernel?

Section 36.8 said "Reads outnumber the stores of A 8 to 1, so the trade is probably a good one". That was an
estimate from the counts, not a measurement. I tested it with a /tmp copy of the real
kernel in which the A tile row length is 65 halves instead of 64 (3 lines changed; the repo kernel is not edited):

```cpp
return sm_A_matrix[(size_t)row_k * BLOCK_SIZE_M + col_m];              // before
return sm_A_matrix[(size_t)row_k * (BLOCK_SIZE_M + 1) + col_m];        // after
half* sm_B_matrix = sm_mem + (size_t)BLOCK_SIZE_K * BLOCK_SIZE_M;      // before
half* sm_B_matrix = sm_mem + (size_t)BLOCK_SIZE_K * (BLOCK_SIZE_M + 1);   // after (B starts after the longer A)
size_t shared_bytes = BS_K * (BS_M + BS_N) * sizeof(half);             // before: 16384 bytes
size_t shared_bytes = BS_K * (BS_M + 1 + BS_N) * sizeof(half);         // after:  16512 bytes
```

`tiny1/bank_padded_timing.sh` times both on a 4096 x 4096 x 4096 GEMM (20 runs after 3 warm-up runs; values in
{-1, 0, 1}), built with `-O3 -std=c++17 -arch=sm_100` like the rest of this document. I ran it three times:

| run | kernel | ms per run | TFLOP/s | checksum of C | padded is faster by |
|---|---|---|---|---|---|
| 1 | original `[k][64]` | 8.646 | 15.9 | -219100 | |
| 1 | padded `[k][65]` | 8.556 | 16.1 | -219100 | 1.0 percent |
| 2 | original `[k][64]` | 8.660 | 15.9 | -219100 | |
| 2 | padded `[k][65]` | 8.549 | 16.1 | -219100 | 1.3 percent |
| 3 | original `[k][64]` | 8.634 | 15.9 | -219100 | |
| 3 | padded `[k][65]` | 8.539 | 16.1 | -219100 | 1.1 percent |

The results are identical (the same checksum), and the padded version is only **1.0 to 1.3 percent** faster.
The conflict is real, but removing it does not change the speed of the whole kernel much.

Padding also changes the instructions of the compute loop. The shared-memory instructions in the SASS
(`cuobjdump -sass`, counted over the whole `sm_100` binary):

| instruction | original | padded |
|---|---|---|
| `LDS.128` (16-byte shared load) | 128 | 112 |
| `LDS.64` | 0 | 32 |
| `LDS` (32-bit) | 0 | 24 |
| `LDS.U16` (scalar 16-bit load) | 0 | 40 |
| `STS.U16` | 224 | 224 |
| `STS.64` | 32 | 32 |
| `STS` | 16 | 16 |

With the row length 65 halves, 16 of the 128 `LDS.128` loads were replaced by smaller loads (32 `LDS.64`, 24
`LDS` and 40 `LDS.U16` appear that the original does not have). My reading, not checked: a row of 65 halves starts
at an odd half index, so the compiler can no longer prove the alignment that a 16-byte load needs. This is the
"stops the 16-byte vector reads" effect that section 36.11 (item 5) warned about. It is confirmed, but it hit only
16 of the 128 vector loads.

Why is the gain so small? **This is a guess, not measured:** the kernel runs 16 TFLOP/s, far from the hardware
peak, so something other than the shared stores limits it, and many blocks are resident per SM, so the stalled
stores of one block can overlap with the arithmetic of another. I did not investigate it.

How many writes and reads there are (per thread and per chunk, from the source):

| what | count |
|---|---|
| scalar shared stores of A | 16 passes x 4 = 64 |
| scalar shared stores of B | 16 passes x 4 = 64 |
| shared loads in the compute loop | 64 k steps x (8 of A + 8 of B) = 1024 (the compiler merges some into 64-bit loads) |
| FMAs | 64 k steps x 8 x 8 = 4096 |

So the A^T stores are the rarer operation, which is why a slow store matters less than a slow read would.

### 49.10 How to re-run it

```bash
cd cuda/leetgpu/gemm/tiny1
python3 bank_sim.py                                  # CPU: the degrees of section 49.4 to 49.6 and the two lane tables
nvcc -O3 -std=c++17 -arch=sm_100 -o /tmp/bank_bench bank_bench.cu && /tmp/bank_bench   # GPU: the calibration table of section 49.8
./bank_padded_timing.sh                              # GPU: the padded-versus-original timing and the SASS counts of 49.9
```

### 49.11 Caveats

- **The reads are from the model only** (section 49.6). Only the stores were timed.
- **The timing is one warp, in isolation** (one block of 32 threads). It shows the cost of a conflict per store
  instruction, not how much of it a full kernel can hide (that is what section 49.9 measures).
- **The padded test is one shape and one machine** (4096^3, GB200). On another GPU or shape the gain could differ.
- **The XOR swizzle was not tried.** Only the padding fix was.
- **The profiler counters were not obtained** because `ncu` printed "No kernels were profiled" here. The numbers
  come from `clock64` timing, with the calibration as the check.

---

## 50. New terms, corrections and what is still open

### 50.1 New terms from sections 47 to 49

| Term | Meaning |
|---|---|
| K slice | the set of k values that one chunk covers (`bk .. bk+BK-1`); it is the columns of A and the rows of B |
| chunk step | one pass of the `bk` loop; it adds `BK` to the pointer of A and `BK*N` to the pointer of B |
| bank conflict degree, N-way | the largest number of different 4-byte words that one warp instruction touches in a single bank; the instruction takes N passes |
| merge (same word) | several lanes writing or reading the same 4-byte word in one instruction; it costs nothing, so two halves of one word do not conflict |
| clean store (floor) | a shared store without a conflict; in `bank_bench.cu` it costs about 4 cycles, and a 2-way conflict is hidden under that floor |
| calibration | timing stores of a known conflict degree (stride 1, 2, 4, 8, 16, 32 words) to read the cost of an unknown pattern off the curve |
| padding (`[k][65]`) | making a shared row 65 halves long instead of 64, so that the rows no longer start in the same bank |
| `LDS` / `STS` | the SASS instructions for a shared-memory load and store; the suffix is the width (`.128` is 16 bytes, `.U16` is 2 bytes) |

### 50.2 Corrections

- **Section 36.8, row 2 ("write `sm_B`: 2-way conflict").** It is correct by the bank rule, but it reads as if it
  costs something. Measured: a 2-way store takes the same 4.13 cycles as a clean store (section 49.8), so it costs
  nothing measurable.
- **Section 36.8 says "16-way" and the notes in sections 38, 39.3, 42 and 44 say "modelled, not measured".** The 16-way
  store conflict is now measured: 31.97 cycles per warp against 4.14 for a clean store,
  equal to the calibrated 16-way point (section 49.8). It is still not read from a profiler counter, because `ncu`
  did not profile anything here.
- **Section 24.1.7 ("a possible fix for the 16-way store conflict, untested on the GPU").** The padded `[k][65]`
  layout is now tested: the store becomes conflict-free (4.13 cycles), the results are identical, and the whole
  kernel is only 1.0 to 1.3 percent faster (section 49.9).
- **Section 36.11 item 5 ("padding the row stride to 65 halves would stop the 16-byte vector reads").** Confirmed
  by the SASS, but small: 16 of the 128 `LDS.128` loads were replaced by smaller loads (section 49.9).
- **The reads of section 36.8 ("none")** are still from the model only.
- **Two of my own measurements in this session were wrong, and I redid them.** (1) The first two micro-benchmarks
  of the store cost had a bad baseline (loop overhead, and then identical-address stores that the hardware merges),
  so the 2-way conflict looked like a 3 times cost in one and like nothing in the other. The calibration of section
  49.8 replaced them. (2) The first whole-kernel timing and SASS counts came from a build **without** `-arch`, which
  is `sm_75` with the CUDA used here, and runs on the GB200 through the PTX. The rest of this document uses
  `-arch=sm_100`. With `sm_100` the kernel takes 8.6 ms instead of 7.9 ms (16 TFLOP/s instead of 17) and the
  vector loads are `LDS.128` instead of `LDS.U.64`. The conclusion did not change (about 1 percent), and the
  calibration changed only in the second decimal. The helper scripts now build with `-arch=sm_100`.

### 50.3 What is still not done

- **The reads were not timed** on the GPU; "conflict-free reads" is from the model (section 49.6).
- **The XOR swizzle was not tried.** Only the padding fix was.
- **No profiler counters.** `ncu` printed "No kernels were profiled" in this environment; the reason was not
  investigated.
- **The padded test is one shape** (4096^3) on one GPU (GB200).
- **Why the whole-kernel gain is so small** (section 49.9) is a guess, not a measurement.
- Everything from section 47.2 is still open: the non-divisible constants, the real-kernel row not run on the GPU,
  the `example_4x8_run.sh` path, the swapped `gemm_v0.py` / `gemm_v1.py` names, the stale sections 15, 16, 18 and
  19, the untracked build outputs, and the duplicate tables 6b, 6c and 6d (sections 43.7 and 45, you have not yet
  said which copy to remove).

---

## 51. Totally lost: all 32 lanes are in bank 0, so why is the A^T store 16-way and not 32-way?

You looked at the lane table of section 49.4 (every one of the 32 lanes of warp 0 lands in bank 0) and asked: if all
32 lanes are in one bank, is that not a 32-way conflict, not a 16-way one? This section goes one step at a time,
with the real numbers of `gemm_method_0_fixed.cu` (tile 64 x 64 x 64, patch 8 x 8, 64 threads = 2 warps), and then
proves the answer on the GPU.

### 51.1 The short answer

- Yes: all 32 lanes of warp 0 are in **bank 0**.
- But the conflict degree is **not** "how many lanes are in the bank". It is **how many different 4-byte words** the
  warp asks for in the busiest bank. Lanes that ask for the **same word** share one slot.
- Lane `c` and lane `c + 16` write the two **halves of one 4-byte word** (half 0 and half 1 of word 0, for
  example). So the 32 lanes are 16 pairs, the pairs need 16 different words, and the bank serves 16 words one after
  the other: **16 passes**.
- The GPU agrees: the real A^T store takes 31.97 cycles, the same as a calibrated 16-way store. A true 32-way store
  takes 63.93 cycles (section 51.11).

```
32 lanes -> 16 pairs -> 16 distinct words in bank 0 -> 16 passes        (not 32)
```

### 51.2 Step 0: what is a bank?

Shared memory is split into 32 lockers (banks). One warp store instruction sends 32 writes at once:

```
different lockers                 -> all 32 writes happen together          (1 pass)
same locker, different addresses  -> the locker serves one address per pass (N passes)
same locker, same address         -> one write serves them all              (no penalty)
```

Which locker an address uses:

```
a half is 2 bytes
a locker slot ("word") is 4 bytes = 2 halves
word = half_index / 2   (integer division)
bank = word % 32        (words go around the 32 lockers like a clock: 0,1,...,31,0,1,...)
```

### 51.3 The setup, in the code

```cpp
const int thread_nums = 8 * 8;                       // 64 threads, 2 warps; tid = ty*8 + tx
A_TILE_COL = (tid % 16) * 4;   A_TILE_ROW = tid / 16;    // lines 44-45
A_TILE_ROW_STRIDE = 64 / 16 = 4;                         // ldg_a_num = 16 trips
for (int i = 0; i < 64; i += 4) {                        // line 91
    int a_row = i + A_TILE_ROW;   int a_col = A_TILE_COL;
    ...
    SM_A(a_col + 0, a_row) = v.x;     // line 108:  SM_A(k, m) = sm_A[k*64 + m]
    SM_A(a_col + 1, a_row) = v.y;     // each vv is a separate warp instruction
    SM_A(a_col + 2, a_row) = v.z;
    SM_A(a_col + 3, a_row) = v.w;
}
```

Where `c` and `r` come from: `c = tid % 16` (the lane's column slot, its first column is `c*4`) and `r = tid / 16`
(the tile row). Lane 3 has `c = 3`, so its first column is 12. Lane 17 has `r = 1`, so it is in tile row 1. Warp 0
is `tid 0..31`: lanes 0 to 15 are tile row `i`, lanes 16 to 31 are tile row `i + 1`.

The transpose swaps the roles: a tile **column** `a_col` becomes the shared-memory **row** `k`, and a tile **row**
`a_row` becomes the shared-memory **column** `m`.

### 51.4 Step 1: which cell does each lane write?

Output of `tiny1/bank_walk.py` (warp 0, trip `i = 0`, `vv = 0`):

```
STEP 1: where each lane writes (i=0, vv=0)
lane | c r | a_col a_row | sm_A[k][m]    | half  | word | bank
   0 | 0 0 |     0     0  | sm_A[ 0][0] |     0 |    0 |  0
   1 | 1 0 |     4     0  | sm_A[ 4][0] |   256 |  128 |  0
   2 | 2 0 |     8     0  | sm_A[ 8][0] |   512 |  256 |  0
   3 | 3 0 |    12     0  | sm_A[12][0] |   768 |  384 |  0
  15 |15 0 |    60     0  | sm_A[60][0] |  3840 | 1920 |  0
  16 | 0 1 |     0     1  | sm_A[ 0][1] |     1 |    0 |  0
  17 | 1 1 |     4     1  | sm_A[ 4][1] |   257 |  128 |  0
  31 |15 1 |    60     1  | sm_A[60][1] |  3841 | 1920 |  0
```

### 51.5 Step 2: the key fact, one row of `sm_A` is one lap around the banks

```
sm_A has 64 halves per row  ->  64 / 2 = 32 words per row  ->  32 words = all 32 banks, exactly once

   column m :   0  1 | 2  3 | 4  5 | ... | 62 63
   word     :     0   |  1   |  2   | ... |  31
   bank     :     0   |  1   |  2   | ... |  31
```

Every row of `sm_A` starts again at bank 0. So **`bank = m / 2`, and `k` has no effect on the bank**: moving down to
another `k` never changes the bank. In the A^T store the lanes differ only by `k` (`k = c*4 + vv`), and `m` is 0 or
1 for the whole warp, so the whole warp lands in bank 0.

Moving from lane 0 to lane 1 jumps 4 rows of `k`: 4 x 32 = 128 words = 4 full laps of the 32 banks. After whole
laps you are back on the same bank (bank 0).

### 51.6 Step 3: the picture

Each cell shows its bank; `*` marks what warp 0 writes in this instruction.

```
STEP 3: picture of sm_A rows k=0..8 (cell = bank of that half); * = written by warp 0
        m= 0  1  2  3  4  5  6  7 ...
  k= 0    0*  0*  1   1   2   2   3   3   <- lane 0 and lane 16
  k= 1    0   0   1   1   2   2   3   3 
  k= 2    0   0   1   1   2   2   3   3 
  k= 3    0   0   1   1   2   2   3   3 
  k= 4    0*  0*  1   1   2   2   3   3   <- lane 1 and lane 17
  k= 5    0   0   1   1   2   2   3   3 
  k= 6    0   0   1   1   2   2   3   3 
  k= 7    0   0   1   1   2   2   3   3 
  k= 8    0*  0*  1   1   2   2   3   3   <- lane 2 and lane 18
```

All the `*` cells are in the left column pair, which is bank 0. The lanes differ only in `k`, and `k` does not
change the bank.

### 51.7 Step 4: the lanes grouped by bank, then by word

```
STEP 4: group lanes by bank, then by word
bank 0: 16 distinct words
    word    0 <- lanes [0, 16]
    word  128 <- lanes [1, 17]
    word  256 <- lanes [2, 18]
    word  384 <- lanes [3, 19]
    word  512 <- lanes [4, 20]
    word  640 <- lanes [5, 21]
    word  768 <- lanes [6, 22]
    word  896 <- lanes [7, 23]
    word 1024 <- lanes [8, 24]
    word 1152 <- lanes [9, 25]
    word 1280 <- lanes [10, 26]
    word 1408 <- lanes [11, 27]
    word 1536 <- lanes [12, 28]
    word 1664 <- lanes [13, 29]
    word 1792 <- lanes [14, 30]
    word 1920 <- lanes [15, 31]
passes needed = max distinct words in any bank = 16
```

The rule is:

```
passes = max over banks of ( number of DISTINCT words requested in that bank )      (not: lanes in the bank)
```

Bank 0 holds 32 lanes but only 16 distinct words (word 0, 128, 256, ..., 1920), so 16 passes. This stays true for
every warp, every trip `i` and every `vv` (only the bank number changes with `i`; table 52.5 shows all 32
combinations).

### 51.8 Why lane 0 and lane 16 share a slot

```
lane  0: half = 0    word = 0 / 2 = 0
lane 16: half = 1    word = 1 / 2 = 0        <- integer division: the same word

          word 0 (4 bytes)
      +-------------+-------------+
      | half 0      | half 1      |
      | lane 0 -->  | <-- lane 16 |
      +-------------+-------------+
       bytes 0-1      bytes 2-3
```

The two lanes write different bytes of the same 4-byte slot. By the bank rule that is one slot, one pass. (My
reading of how the hardware does it: one write with a byte mask. I did not test the mechanism, only the result:
31.97 cycles, section 51.11.)

Lane 0 and lane 1 are different: they write word 0 and word 128. Both are in bank 0, but they are different slots,
so the bank serves one first and then the other.

### 51.9 What a true 32-way conflict would look like

A 32-way conflict needs 32 **different** words in one bank, for example lane `L` writing half `L * 256`, which is
word `L * 128`, always bank 0:

```
 Real A^T store (16 slots):           Hypothetical 32-way store (32 slots):

 bank 0:                              bank 0:
  slot  0 : L0  + L16                  slot   0 : L0
  slot  1 : L1  + L17                  slot   1 : L1
  slot  2 : L2  + L18                  slot   2 : L2
   ...                                  ...
  slot 15 : L15 + L31                  slot  31 : L31
  -> 16 passes                         -> 32 passes
```

### 51.10 Flow chart

```
              32 lanes, one store instruction (one vv)
                         |
                 half -> word = half/2 -> bank = word % 32
                         |
              group the lanes by BANK
                         |
              inside each bank: group by WORD
                         |
          +--------------+---------------+
          |                              |
   same word in a bank            different words in a bank
   (lanes merge)                  (lanes serialize)
          |                              |
       1 slot                         1 slot each
          |                              |
          +--------------+---------------+
                         |
            passes = slots in the busiest bank
                         |
            A^T store: 16 slots = 16 passes (not 32 lanes)
```

Timeline of one instruction:

```
 Ideal (no conflict):     |pass 1: all 32 lanes done|

 Real A^T store:          |pass 1: L0,L16|pass 2: L1,L17|pass 3: L2,L18| ... |pass 16: L15,L31|
```

### 51.11 The GPU proof

Calibration (`bank_conflict/bank/bench3.cu`): lane `l` stores to word `l*s`, so the conflict degree is known
(`gcd(s, 32)`); every store uses a different word, shifted by multiples of 128 bytes so the bank pattern is the same.
Run again for this section:

```
calibration (known conflict degree):
  stride  1 words ->  1-way :   4.14 cycles/warp-store
  stride  2 words ->  2-way :   4.14 cycles/warp-store
  stride  4 words ->  4-way :   8.00 cycles/warp-store
  stride  8 words ->  8-way :  15.99 cycles/warp-store
  stride 16 words -> 16-way :  31.97 cycles/warp-store
  stride 32 words -> 32-way :  63.93 cycles/warp-store

kernel patterns (real constants 64/64/64):
  write A^T [k][64] :  31.97
  write B   [k][64] :   4.14
  write A^T [k][65] :   4.14   (padded fix)
```

| Pattern | Cycles per warp store | Read off the calibration |
|---|---|---|
| A^T store `[k][64]` | 31.97 | the **16-way** point (a 32-way store would be 63.93) |
| B store `[k][64]`, as 4 scalar stores | 4.14 | clean (but see section 52: this is not the instruction the compiler emits for B) |
| A^T store with padded rows `[k][65]` | 4.14 | clean |

So the hardware counts words, not lanes: 16 distinct words cost 16 passes (31.97 cycles), 32 distinct words would
cost 32 passes (63.93 cycles), and the real A^T store sits on the 16 point.

### 51.12 A test of mine that gave misleading numbers

Before re-running the calibration I wrote a quick check (`tiny1/bank_same_address_trap.cu`). Its first version
indexed past the end of its array (garbage numbers). After fixing that, it still gave numbers that cannot be right:

```
clean          (32 banks)                                1.93 cycles/store
REAL A^T       (bank0, 16 words, lane c & c+16 share)     2.00 cycles/store
true 32-way    (bank0, 32 different words)               3.97 cycles/store
32 words/bank0 (c*4*64 + r*128 halves)                   3.98 cycles/store
```

The real A^T pattern looks free (2.00) and the true 32-way pattern only twice as slow (3.97), nothing like 32 times.
The reason: the loop stores to the **same address** in every iteration, and the hardware shortcuts repeated
writes to one address. I ignore this test and trust `bench3.cu`, which uses a different word in every store. The file
is kept in the repo as a warning.

Lesson: when timing bank conflicts, vary the address between stores, but keep the bank pattern (shift by multiples of
128 bytes), and always calibrate against known conflict degrees.

### 51.13 How to re-run it

```
python3 cuda/leetgpu/gemm/tiny1/bank_walk.py                       # CPU: sections 51.4, 51.6, 51.7
nvcc -arch=sm_100 -O2 -o bench3 cuda/leetgpu/gemm/bank_conflict/bank/bench3.cu && ./bench3      # section 51.11
nvcc -arch=sm_100 -O2 -o trap cuda/leetgpu/gemm/tiny1/bank_same_address_trap.cu && ./trap       # section 51.12 (the trap)
```


---

## 52. Totally lost: the same bank analysis per thread, as tables, for A and B (and what the compiler really emits)

You asked for the same pattern as the earlier per-thread tables (section 41), on the small matrix example, for the
bank conflict: for matrix A and for matrix B, (1) for each thread, which elements it reads from global memory and
writes to shared memory, (2) for each thread, which elements it reads from shared memory into registers, following the
code logic, including the loop logic, with one variable per table column. While building them I checked what the
compiler really emits, and that **changed one of my earlier answers** (section 52.1).

### 52.1 The short answer, and a correction

| Access | What the compiler emits | passes / minimum | Verdict |
|---|---|---|---|
| A^T, global to shared | 4 x `STS.U16` per trip (one per `vv`) | 16 / 1 | **16-way conflict (real)** |
| B, global to shared | **1 x `STS.64`** per trip | 2 / 2 | **no conflict** |
| A, shared to register | 1 x `LDS.128` per lane per `k_inner` | 1 / 1 | no conflict (model) |
| B, shared to register | 1 x `LDS.128` per lane per `k_inner` | 1 / 1 | no conflict (model) |

**Correction.** Sections 36.8, 49.1 and 49.5 say that the B store is a "2-way conflict". That is true only for the
**source code read as four scalar stores** (`SM_B(b_row, b_col+0) = v.x;` and the three after it). The compiler
merges those four consecutive halves into **one 8-byte `STS.64`**, and that store has no conflict. The same
reading applied to the reads: the source has 8 scalar reads per matrix per `k_inner`, the compiler emits one
`LDS.128` per matrix. The A^T store is not affected: its four stores go to addresses a whole row apart, so they stay
four scalar `STS.U16`, and the 16-way conflict is real.

### 52.2 Which example, and why not the 4x8x8 one

Bank conflicts come from the 64-wide tile: one row of `sm_A` or `sm_B` is 64 halves = 32 words = all 32 banks once.
So the tables use the **real constants** (tile 64 x 64 x 64, patch 8 x 8, 64 threads = 2 warps) on **one full tile**
(M = N = K = 64: one block, one chunk, `bk = 0` only). The data uses the same formulas as the small example:
`A[m][k] = m + k` and `B[k][n] = (k + 2n) % 3`.

Why not the 4x8x8 problem:

- **With the tiny constants (4 / 4 / 4, patch 2 x 2) there is nothing to show.** A row of the tile is 4 halves = 2
  words, and only 4 threads run. By hand (model, not probed): `A_TILE_COL = 0`, `A_TILE_ROW = tid`, so
  `SM_A(vv, tid) = sm_A[vv*4 + tid]`. For `vv = 0` the four lanes write halves 0, 1, 2, 3 = words 0, 0, 1, 1 = banks
  0, 0, 1, 1: two words in two banks, no conflict.
- **With the real constants on 4x8x8 most lanes take the zero-fill path.** Line 100 needs `global_col + 3 < K`, and
  with `K = 8` only `a_col = 0` and `4` pass; every other lane goes to the `else` branch (line 112) or writes
  zeros (line 122). Different lanes then run each store, and the conflict degree no longer shows the steady state.
  (This is from reading the code, I did not probe it.)

On the full tile every lane takes the fast path (the `row<M` and `col+3<K` columns in the tables say `yes`).

### 52.3 What the compiler really emits (SASS)

`nvcc -arch=sm_100 -O2 -cubin`, then `cuobjdump -sass`, counting the shared-memory instructions of
`gemm_method_0_fixed.cu`:

```
    128 LDS.128
     16 STS
     32 STS.64
    224 STS.U16
```

The A store of one trip (offsets in **bytes**; `+0x80` is 128 bytes = 64 halves = one `k` row, so the four stores
are the four `vv`):

```
/*0af0*/                   STS.U16 [R57], R4 ;
/*0b10*/                   STS.U16 [R57+0x100], R5 ;
/*0b20*/                   STS.U16 [R57+0x80], R58 ;
/*0b30*/                   STS.U16 [R57+0x180], R59 ;
```

The B store of three trips (one 8-byte store each; `0x200` = 512 bytes = 4 rows of 128 bytes = one trip), and its
predicated zero-fill twin:

```
/*6790*/                   STS.64 [R57+0x2000], R4 ;
/*6ea0*/                   STS.64 [R57+0x2200], R4 ;
/*7310*/                   STS.64 [R57+0x2400], R4 ;
/*6670*/               @P0 STS.64 [R5+0x2000], RZ ;
```

The shared loads of the compute loop (one 16-byte load per matrix per `k_inner`):

```
/*ad60*/                   LDS.128 R56, [R4+0x2000] ;
/*ad70*/                   LDS.128 R60, [R5] ;
/*b100*/                   LDS.128 R56, [R4+0x2080] ;
/*b200*/                   LDS.128 R60, [R5+0x80] ;
```

How the counts add up (section 49.9 listed them without this reading):

- `STS.64` = 32: 16 vector stores of B (`STS.64 [R57+0x2000 + 0x200*trip], R4`, one per trip) and 16 predicated
  zero stores (`@P0 STS.64 [...], RZ`), for the rows that do not exist.
- `LDS.128` = 128: 64 values of `k_inner` x 2 matrices (A and B). The source has 16 scalar reads per `k_inner`.
- `STS.U16` = 224 and `STS` = 16: the A^T stores (four per trip, plus the slow and zero paths) and the slow
  path of B. I did not split these 224 by path.

### 52.4 The rule (one rule for every instruction)

```
word    = byte_address / 4          bank = word % 32
passes  = max over banks of DISTINCT words requested by the warp      (same word = merged, free)
minimum = ceil(distinct words / 32)                                   (32 banks x 4 bytes = 128 bytes per pass)
conflict means passes > minimum
```

A lane may touch several words (an `STS.64` touches 2, an `LDS.128` touches 4). The minimum matters: a warp that
moves 256 bytes needs at least 2 passes, so 2 passes is **not** a conflict.

Each table below is built from a `printf` probe in a copy of the real kernel (the repo file is never edited): the
script `tiny1/bank_tables.py` reads back the shared tile after the stores, prints the loads of the compute loop for
`k_inner = 0, 1`, and **asserts every printed value, shared index and bank against the formulas** before printing.
Warp 0 is `tid 0..31`, warp 1 is `tid 32..63`; the tables show warp 0 (warp 1 is in
`tiny1/bank_tables.md`).

### 52.5 Matrix A

Code logic (lines 44-45, 91-111 and 165-171):

```cpp
A_TILE_COL = (tid % 16) * 4;   A_TILE_ROW = tid / 16;          // lines 44-45
for (int i = 0; i < 64; i += 4) {                               // line 91: 16 trips, ldg_index = i / 4
    int a_row = i + A_TILE_ROW;   int a_col = A_TILE_COL;
    int global_row = by*64 + a_row;   int global_col = bk + a_col;
    if (global_row < M && a_col+3 < 64 && global_col+3 < K) {   // lines 99-100: the fast path
        half4_t v = load_half4(base_A + a_row*K + a_col);       // 4 halves from global: A[a_row][a_col..a_col+3]
        SM_A(a_col+0, a_row) = v.x;   ...   SM_A(a_col+3, a_row) = v.w;   // 4 x STS.U16, transposed
    }
}
// after __syncthreads(), for every k_inner:                                 lines 165-171
for (int rm = 0; rm < 8; ++rm)  reg_a[rm] = SM_A(k_inner, ty*8 + rm);        // one LDS.128 per lane
```

**Table A1: global A to shared SM_A** (warp 0, first trip `ldg_index = 0`, `i = 0`). Every column is a variable.

| tid | lane | tx | ty | A_TILE_ROW | A_TILE_COL | ldg_index | i | a_row | a_col | global_row | global_col | row<M | col+3<K | reads from global | values |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | yes | yes | A[0][0..3] | 0 1 2 3 |
| 1 | 1 | 1 | 0 | 0 | 4 | 0 | 0 | 0 | 4 | 0 | 4 | yes | yes | A[0][4..7] | 4 5 6 7 |
| 2 | 2 | 2 | 0 | 0 | 8 | 0 | 0 | 0 | 8 | 0 | 8 | yes | yes | A[0][8..11] | 8 9 10 11 |
| 3 | 3 | 3 | 0 | 0 | 12 | 0 | 0 | 0 | 12 | 0 | 12 | yes | yes | A[0][12..15] | 12 13 14 15 |
| 4 | 4 | 4 | 0 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 16 | yes | yes | A[0][16..19] | 16 17 18 19 |
| 5 | 5 | 5 | 0 | 0 | 20 | 0 | 0 | 0 | 20 | 0 | 20 | yes | yes | A[0][20..23] | 20 21 22 23 |
| 6 | 6 | 6 | 0 | 0 | 24 | 0 | 0 | 0 | 24 | 0 | 24 | yes | yes | A[0][24..27] | 24 25 26 27 |
| 7 | 7 | 7 | 0 | 0 | 28 | 0 | 0 | 0 | 28 | 0 | 28 | yes | yes | A[0][28..31] | 28 29 30 31 |
| 8 | 8 | 0 | 1 | 0 | 32 | 0 | 0 | 0 | 32 | 0 | 32 | yes | yes | A[0][32..35] | 32 33 34 35 |
| 9 | 9 | 1 | 1 | 0 | 36 | 0 | 0 | 0 | 36 | 0 | 36 | yes | yes | A[0][36..39] | 36 37 38 39 |
| 10 | 10 | 2 | 1 | 0 | 40 | 0 | 0 | 0 | 40 | 0 | 40 | yes | yes | A[0][40..43] | 40 41 42 43 |
| 11 | 11 | 3 | 1 | 0 | 44 | 0 | 0 | 0 | 44 | 0 | 44 | yes | yes | A[0][44..47] | 44 45 46 47 |
| 12 | 12 | 4 | 1 | 0 | 48 | 0 | 0 | 0 | 48 | 0 | 48 | yes | yes | A[0][48..51] | 48 49 50 51 |
| 13 | 13 | 5 | 1 | 0 | 52 | 0 | 0 | 0 | 52 | 0 | 52 | yes | yes | A[0][52..55] | 52 53 54 55 |
| 14 | 14 | 6 | 1 | 0 | 56 | 0 | 0 | 0 | 56 | 0 | 56 | yes | yes | A[0][56..59] | 56 57 58 59 |
| 15 | 15 | 7 | 1 | 0 | 60 | 0 | 0 | 0 | 60 | 0 | 60 | yes | yes | A[0][60..63] | 60 61 62 63 |
| 16 | 16 | 0 | 2 | 1 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | yes | yes | A[1][0..3] | 1 2 3 4 |
| 17 | 17 | 1 | 2 | 1 | 4 | 0 | 0 | 1 | 4 | 1 | 4 | yes | yes | A[1][4..7] | 5 6 7 8 |
| 18 | 18 | 2 | 2 | 1 | 8 | 0 | 0 | 1 | 8 | 1 | 8 | yes | yes | A[1][8..11] | 9 10 11 12 |
| 19 | 19 | 3 | 2 | 1 | 12 | 0 | 0 | 1 | 12 | 1 | 12 | yes | yes | A[1][12..15] | 13 14 15 16 |
| 20 | 20 | 4 | 2 | 1 | 16 | 0 | 0 | 1 | 16 | 1 | 16 | yes | yes | A[1][16..19] | 17 18 19 20 |
| 21 | 21 | 5 | 2 | 1 | 20 | 0 | 0 | 1 | 20 | 1 | 20 | yes | yes | A[1][20..23] | 21 22 23 24 |
| 22 | 22 | 6 | 2 | 1 | 24 | 0 | 0 | 1 | 24 | 1 | 24 | yes | yes | A[1][24..27] | 25 26 27 28 |
| 23 | 23 | 7 | 2 | 1 | 28 | 0 | 0 | 1 | 28 | 1 | 28 | yes | yes | A[1][28..31] | 29 30 31 32 |
| 24 | 24 | 0 | 3 | 1 | 32 | 0 | 0 | 1 | 32 | 1 | 32 | yes | yes | A[1][32..35] | 33 34 35 36 |
| 25 | 25 | 1 | 3 | 1 | 36 | 0 | 0 | 1 | 36 | 1 | 36 | yes | yes | A[1][36..39] | 37 38 39 40 |
| 26 | 26 | 2 | 3 | 1 | 40 | 0 | 0 | 1 | 40 | 1 | 40 | yes | yes | A[1][40..43] | 41 42 43 44 |
| 27 | 27 | 3 | 3 | 1 | 44 | 0 | 0 | 1 | 44 | 1 | 44 | yes | yes | A[1][44..47] | 45 46 47 48 |
| 28 | 28 | 4 | 3 | 1 | 48 | 0 | 0 | 1 | 48 | 1 | 48 | yes | yes | A[1][48..51] | 49 50 51 52 |
| 29 | 29 | 5 | 3 | 1 | 52 | 0 | 0 | 1 | 52 | 1 | 52 | yes | yes | A[1][52..55] | 53 54 55 56 |
| 30 | 30 | 6 | 3 | 1 | 56 | 0 | 0 | 1 | 56 | 1 | 56 | yes | yes | A[1][56..59] | 57 58 59 60 |
| 31 | 31 | 7 | 3 | 1 | 60 | 0 | 0 | 1 | 60 | 1 | 60 | yes | yes | A[1][60..63] | 61 62 63 64 |

**Table A1c: the `i` loop** (one row per trip; every lane runs all 16 trips):

| ldg_index | i | a_row warp 0 (tid/16 = 0,1) | a_row warp 1 (tid/16 = 2,3) | global rows loaded |
|---|---|---|---|---|
| 0 | 0 | 0, 1 | 2, 3 | 0..3 |
| 1 | 4 | 4, 5 | 6, 7 | 4..7 |
| 2 | 8 | 8, 9 | 10, 11 | 8..11 |
| 3 | 12 | 12, 13 | 14, 15 | 12..15 |
| 4 | 16 | 16, 17 | 18, 19 | 16..19 |
| 5 | 20 | 20, 21 | 22, 23 | 20..23 |
| 6 | 24 | 24, 25 | 26, 27 | 24..27 |
| 7 | 28 | 28, 29 | 30, 31 | 28..31 |
| 8 | 32 | 32, 33 | 34, 35 | 32..35 |
| 9 | 36 | 36, 37 | 38, 39 | 36..39 |
| 10 | 40 | 40, 41 | 42, 43 | 40..43 |
| 11 | 44 | 44, 45 | 46, 47 | 44..47 |
| 12 | 48 | 48, 49 | 50, 51 | 48..51 |
| 13 | 52 | 52, 53 | 54, 55 | 52..55 |
| 14 | 56 | 56, 57 | 58, 59 | 56..59 |
| 15 | 60 | 60, 61 | 62, 63 | 60..63 |

**Table A2: the shared stores** (warp 0, trip 0). The four `vv` columns are four separate warp instructions; the
bank is the same for all four (the script asserts it).

| tid | lane | a_row = m | a_col = k0 | writes shared | half idx vv=0 (k*64+m) | vv=1 | vv=2 | vv=3 | word vv=0 | bank (all vv) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | SM_A(0..3, 0) | 0 | 64 | 128 | 192 | 0 | 0 |
| 1 | 1 | 0 | 4 | SM_A(4..7, 0) | 256 | 320 | 384 | 448 | 128 | 0 |
| 2 | 2 | 0 | 8 | SM_A(8..11, 0) | 512 | 576 | 640 | 704 | 256 | 0 |
| 3 | 3 | 0 | 12 | SM_A(12..15, 0) | 768 | 832 | 896 | 960 | 384 | 0 |
| 4 | 4 | 0 | 16 | SM_A(16..19, 0) | 1024 | 1088 | 1152 | 1216 | 512 | 0 |
| 5 | 5 | 0 | 20 | SM_A(20..23, 0) | 1280 | 1344 | 1408 | 1472 | 640 | 0 |
| 6 | 6 | 0 | 24 | SM_A(24..27, 0) | 1536 | 1600 | 1664 | 1728 | 768 | 0 |
| 7 | 7 | 0 | 28 | SM_A(28..31, 0) | 1792 | 1856 | 1920 | 1984 | 896 | 0 |
| 8 | 8 | 0 | 32 | SM_A(32..35, 0) | 2048 | 2112 | 2176 | 2240 | 1024 | 0 |
| 9 | 9 | 0 | 36 | SM_A(36..39, 0) | 2304 | 2368 | 2432 | 2496 | 1152 | 0 |
| 10 | 10 | 0 | 40 | SM_A(40..43, 0) | 2560 | 2624 | 2688 | 2752 | 1280 | 0 |
| 11 | 11 | 0 | 44 | SM_A(44..47, 0) | 2816 | 2880 | 2944 | 3008 | 1408 | 0 |
| 12 | 12 | 0 | 48 | SM_A(48..51, 0) | 3072 | 3136 | 3200 | 3264 | 1536 | 0 |
| 13 | 13 | 0 | 52 | SM_A(52..55, 0) | 3328 | 3392 | 3456 | 3520 | 1664 | 0 |
| 14 | 14 | 0 | 56 | SM_A(56..59, 0) | 3584 | 3648 | 3712 | 3776 | 1792 | 0 |
| 15 | 15 | 0 | 60 | SM_A(60..63, 0) | 3840 | 3904 | 3968 | 4032 | 1920 | 0 |
| 16 | 16 | 1 | 0 | SM_A(0..3, 1) | 1 | 65 | 129 | 193 | 0 | 0 |
| 17 | 17 | 1 | 4 | SM_A(4..7, 1) | 257 | 321 | 385 | 449 | 128 | 0 |
| 18 | 18 | 1 | 8 | SM_A(8..11, 1) | 513 | 577 | 641 | 705 | 256 | 0 |
| 19 | 19 | 1 | 12 | SM_A(12..15, 1) | 769 | 833 | 897 | 961 | 384 | 0 |
| 20 | 20 | 1 | 16 | SM_A(16..19, 1) | 1025 | 1089 | 1153 | 1217 | 512 | 0 |
| 21 | 21 | 1 | 20 | SM_A(20..23, 1) | 1281 | 1345 | 1409 | 1473 | 640 | 0 |
| 22 | 22 | 1 | 24 | SM_A(24..27, 1) | 1537 | 1601 | 1665 | 1729 | 768 | 0 |
| 23 | 23 | 1 | 28 | SM_A(28..31, 1) | 1793 | 1857 | 1921 | 1985 | 896 | 0 |
| 24 | 24 | 1 | 32 | SM_A(32..35, 1) | 2049 | 2113 | 2177 | 2241 | 1024 | 0 |
| 25 | 25 | 1 | 36 | SM_A(36..39, 1) | 2305 | 2369 | 2433 | 2497 | 1152 | 0 |
| 26 | 26 | 1 | 40 | SM_A(40..43, 1) | 2561 | 2625 | 2689 | 2753 | 1280 | 0 |
| 27 | 27 | 1 | 44 | SM_A(44..47, 1) | 2817 | 2881 | 2945 | 3009 | 1408 | 0 |
| 28 | 28 | 1 | 48 | SM_A(48..51, 1) | 3073 | 3137 | 3201 | 3265 | 1536 | 0 |
| 29 | 29 | 1 | 52 | SM_A(52..55, 1) | 3329 | 3393 | 3457 | 3521 | 1664 | 0 |
| 30 | 30 | 1 | 56 | SM_A(56..59, 1) | 3585 | 3649 | 3713 | 3777 | 1792 | 0 |
| 31 | 31 | 1 | 60 | SM_A(60..63, 1) | 3841 | 3905 | 3969 | 4033 | 1920 | 0 |

**Table A3: lanes grouped by bank, then word** (warp 0, trip 0, `vv = 0`):

| bank | word | lanes (tid) |
|---|---|---|
| 0 | 0 | 0, 16 |
| 0 | 128 | 1, 17 |
| 0 | 256 | 2, 18 |
| 0 | 384 | 3, 19 |
| 0 | 512 | 4, 20 |
| 0 | 640 | 5, 21 |
| 0 | 768 | 6, 22 |
| 0 | 896 | 7, 23 |
| 0 | 1024 | 8, 24 |
| 0 | 1152 | 9, 25 |
| 0 | 1280 | 10, 26 |
| 0 | 1408 | 11, 27 |
| 0 | 1536 | 12, 28 |
| 0 | 1664 | 13, 29 |
| 0 | 1792 | 14, 30 |
| 0 | 1920 | 15, 31 |

**A^T store, warp 0, trip 0, any vv (STS.U16)**: passes = 16, minimum = 1, conflict = True (16-way vs 1)

**Table A3b: every (warp, trip) gives the same answer** (only the bank number moves with `i`; warp 1 sits in the
rows `i + 2` and `i + 3`):

| warp | trip | i | bank | distinct words | passes | minimum |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 16 | 16 | 1 |
| 0 | 1 | 4 | 2 | 16 | 16 | 1 |
| 0 | 2 | 8 | 4 | 16 | 16 | 1 |
| 0 | 3 | 12 | 6 | 16 | 16 | 1 |
| 0 | 4 | 16 | 8 | 16 | 16 | 1 |
| 0 | 5 | 20 | 10 | 16 | 16 | 1 |
| 0 | 6 | 24 | 12 | 16 | 16 | 1 |
| 0 | 7 | 28 | 14 | 16 | 16 | 1 |
| 0 | 8 | 32 | 16 | 16 | 16 | 1 |
| 0 | 9 | 36 | 18 | 16 | 16 | 1 |
| 0 | 10 | 40 | 20 | 16 | 16 | 1 |
| 0 | 11 | 44 | 22 | 16 | 16 | 1 |
| 0 | 12 | 48 | 24 | 16 | 16 | 1 |
| 0 | 13 | 52 | 26 | 16 | 16 | 1 |
| 0 | 14 | 56 | 28 | 16 | 16 | 1 |
| 0 | 15 | 60 | 30 | 16 | 16 | 1 |
| 1 | 0 | 0 | 1 | 16 | 16 | 1 |
| 1 | 1 | 4 | 3 | 16 | 16 | 1 |
| 1 | 2 | 8 | 5 | 16 | 16 | 1 |
| 1 | 3 | 12 | 7 | 16 | 16 | 1 |
| 1 | 4 | 16 | 9 | 16 | 16 | 1 |
| 1 | 5 | 20 | 11 | 16 | 16 | 1 |
| 1 | 6 | 24 | 13 | 16 | 16 | 1 |
| 1 | 7 | 28 | 15 | 16 | 16 | 1 |
| 1 | 8 | 32 | 17 | 16 | 16 | 1 |
| 1 | 9 | 36 | 19 | 16 | 16 | 1 |
| 1 | 10 | 40 | 21 | 16 | 16 | 1 |
| 1 | 11 | 44 | 23 | 16 | 16 | 1 |
| 1 | 12 | 48 | 25 | 16 | 16 | 1 |
| 1 | 13 | 52 | 27 | 16 | 16 | 1 |
| 1 | 14 | 56 | 29 | 16 | 16 | 1 |
| 1 | 15 | 60 | 31 | 16 | 16 | 1 |

```
 one A^T store instruction (one vv):
 lane -> half = k*64 + m  ->  word = half/2  ->  bank = word % 32
 k*64 halves = k*32 words = k whole laps of the 32 banks -> the laps vanish in "% 32"
 bank = (m/2) % 32, and m is i or i+1 for the whole warp -> all 32 lanes in ONE bank
 lanes c and c+16: same word -> merge        lanes c and c+1: different words -> serialize
 16 words queue in one bank -> 16 passes (minimum 1)
```

**Table A4: shared SM_A to register `reg_a`** (warp 0, `k_inner = 0`). The source reads `rm = 0..7` one by one; the
probe prints each read and the script asserts `row_in_block = ty*8 + rm`, the flat index `k_inner*64 + ty*8 + rm`
and the value `A[row_in_block][k_inner]`. The 8 halves are 16 contiguous bytes, one `LDS.128`:

| tid | lane | tx | ty | k_inner | row_in_block rm=0..7 | SM_A flat idx rm=0 | words | banks | reg_a[0..7] |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 1 2 3 4 5 6 7 |
| 1 | 1 | 1 | 0 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 1 2 3 4 5 6 7 |
| 2 | 2 | 2 | 0 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 1 2 3 4 5 6 7 |
| 3 | 3 | 3 | 0 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 1 2 3 4 5 6 7 |
| 4 | 4 | 4 | 0 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 1 2 3 4 5 6 7 |
| 5 | 5 | 5 | 0 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 1 2 3 4 5 6 7 |
| 6 | 6 | 6 | 0 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 1 2 3 4 5 6 7 |
| 7 | 7 | 7 | 0 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 1 2 3 4 5 6 7 |
| 8 | 8 | 0 | 1 | 0 | 8..15 | 8 | 4..7 | 4..7 | 8 9 10 11 12 13 14 15 |
| 9 | 9 | 1 | 1 | 0 | 8..15 | 8 | 4..7 | 4..7 | 8 9 10 11 12 13 14 15 |
| 10 | 10 | 2 | 1 | 0 | 8..15 | 8 | 4..7 | 4..7 | 8 9 10 11 12 13 14 15 |
| 11 | 11 | 3 | 1 | 0 | 8..15 | 8 | 4..7 | 4..7 | 8 9 10 11 12 13 14 15 |
| 12 | 12 | 4 | 1 | 0 | 8..15 | 8 | 4..7 | 4..7 | 8 9 10 11 12 13 14 15 |
| 13 | 13 | 5 | 1 | 0 | 8..15 | 8 | 4..7 | 4..7 | 8 9 10 11 12 13 14 15 |
| 14 | 14 | 6 | 1 | 0 | 8..15 | 8 | 4..7 | 4..7 | 8 9 10 11 12 13 14 15 |
| 15 | 15 | 7 | 1 | 0 | 8..15 | 8 | 4..7 | 4..7 | 8 9 10 11 12 13 14 15 |
| 16 | 16 | 0 | 2 | 0 | 16..23 | 16 | 8..11 | 8..11 | 16 17 18 19 20 21 22 23 |
| 17 | 17 | 1 | 2 | 0 | 16..23 | 16 | 8..11 | 8..11 | 16 17 18 19 20 21 22 23 |
| 18 | 18 | 2 | 2 | 0 | 16..23 | 16 | 8..11 | 8..11 | 16 17 18 19 20 21 22 23 |
| 19 | 19 | 3 | 2 | 0 | 16..23 | 16 | 8..11 | 8..11 | 16 17 18 19 20 21 22 23 |
| 20 | 20 | 4 | 2 | 0 | 16..23 | 16 | 8..11 | 8..11 | 16 17 18 19 20 21 22 23 |
| 21 | 21 | 5 | 2 | 0 | 16..23 | 16 | 8..11 | 8..11 | 16 17 18 19 20 21 22 23 |
| 22 | 22 | 6 | 2 | 0 | 16..23 | 16 | 8..11 | 8..11 | 16 17 18 19 20 21 22 23 |
| 23 | 23 | 7 | 2 | 0 | 16..23 | 16 | 8..11 | 8..11 | 16 17 18 19 20 21 22 23 |
| 24 | 24 | 0 | 3 | 0 | 24..31 | 24 | 12..15 | 12..15 | 24 25 26 27 28 29 30 31 |
| 25 | 25 | 1 | 3 | 0 | 24..31 | 24 | 12..15 | 12..15 | 24 25 26 27 28 29 30 31 |
| 26 | 26 | 2 | 3 | 0 | 24..31 | 24 | 12..15 | 12..15 | 24 25 26 27 28 29 30 31 |
| 27 | 27 | 3 | 3 | 0 | 24..31 | 24 | 12..15 | 12..15 | 24 25 26 27 28 29 30 31 |
| 28 | 28 | 4 | 3 | 0 | 24..31 | 24 | 12..15 | 12..15 | 24 25 26 27 28 29 30 31 |
| 29 | 29 | 5 | 3 | 0 | 24..31 | 24 | 12..15 | 12..15 | 24 25 26 27 28 29 30 31 |
| 30 | 30 | 6 | 3 | 0 | 24..31 | 24 | 12..15 | 12..15 | 24 25 26 27 28 29 30 31 |
| 31 | 31 | 7 | 3 | 0 | 24..31 | 24 | 12..15 | 12..15 | 24 25 26 27 28 29 30 31 |

**A read, warp 0, k_inner 0 (LDS.128)**: passes = 1, minimum = 1, conflict = False (1-way vs 1)

Lanes with the same `ty` (8 lanes: all `tx`) ask for the same 16 bytes (a broadcast), so the warp asks for only 4
different 16-byte chunks (`ty = 0..3`), words 0..15, 16 different banks:

**A read, warp 0, k_inner 0 (LDS.128)**: passes = 1, minimum = 1, conflict = False (1-way vs 1)

Warp 1 (`ty = 4..7`, words 16..31, banks 16..31):

**A read, warp 1, k_inner 0 (LDS.128)**: passes = 1, minimum = 1, conflict = False (1-way vs 1)

### 52.6 Matrix B

Code logic (lines 51-52, 131-145 and 172-177):

```cpp
B_TILE_COL = (tid % 16) * 4;   B_TILE_ROW = tid / 16;          // lines 51-52
for (int i = 0; i < 64; i += 4) {                               // line 131: 16 trips
    int b_row = i + B_TILE_ROW;   int b_col = B_TILE_COL;
    int global_row = bk + b_row;  int global_col_base = bx*64 + b_col;
    if (global_row < K && global_col_base + 3 < N) {            // lines 137-138: the fast path
        half4_t v = load_half4(base_B + b_row*N + b_col);       // B[b_row][b_col..b_col+3]
        SM_B(b_row, b_col+0) = v.x;   ...   SM_B(b_row, b_col+3) = v.w;   // NOT transposed: ONE STS.64
    }
}
for (int rn = 0; rn < 8; ++rn)  reg_b[rn] = SM_B(k_inner, tx*8 + rn);        // one LDS.128 per lane
```

**Table B1: global B to shared SM_B** (warp 0, trip 0, `i = 0`):

| tid | lane | tx | ty | B_TILE_ROW | B_TILE_COL | ldg_index | i | b_row | b_col | global_row | global_col_base | row<K | col+3<N | reads from global | values |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | yes | yes | B[0][0..3] | 0 2 1 0 |
| 1 | 1 | 1 | 0 | 0 | 4 | 0 | 0 | 0 | 4 | 0 | 4 | yes | yes | B[0][4..7] | 2 1 0 2 |
| 2 | 2 | 2 | 0 | 0 | 8 | 0 | 0 | 0 | 8 | 0 | 8 | yes | yes | B[0][8..11] | 1 0 2 1 |
| 3 | 3 | 3 | 0 | 0 | 12 | 0 | 0 | 0 | 12 | 0 | 12 | yes | yes | B[0][12..15] | 0 2 1 0 |
| 4 | 4 | 4 | 0 | 0 | 16 | 0 | 0 | 0 | 16 | 0 | 16 | yes | yes | B[0][16..19] | 2 1 0 2 |
| 5 | 5 | 5 | 0 | 0 | 20 | 0 | 0 | 0 | 20 | 0 | 20 | yes | yes | B[0][20..23] | 1 0 2 1 |
| 6 | 6 | 6 | 0 | 0 | 24 | 0 | 0 | 0 | 24 | 0 | 24 | yes | yes | B[0][24..27] | 0 2 1 0 |
| 7 | 7 | 7 | 0 | 0 | 28 | 0 | 0 | 0 | 28 | 0 | 28 | yes | yes | B[0][28..31] | 2 1 0 2 |
| 8 | 8 | 0 | 1 | 0 | 32 | 0 | 0 | 0 | 32 | 0 | 32 | yes | yes | B[0][32..35] | 1 0 2 1 |
| 9 | 9 | 1 | 1 | 0 | 36 | 0 | 0 | 0 | 36 | 0 | 36 | yes | yes | B[0][36..39] | 0 2 1 0 |
| 10 | 10 | 2 | 1 | 0 | 40 | 0 | 0 | 0 | 40 | 0 | 40 | yes | yes | B[0][40..43] | 2 1 0 2 |
| 11 | 11 | 3 | 1 | 0 | 44 | 0 | 0 | 0 | 44 | 0 | 44 | yes | yes | B[0][44..47] | 1 0 2 1 |
| 12 | 12 | 4 | 1 | 0 | 48 | 0 | 0 | 0 | 48 | 0 | 48 | yes | yes | B[0][48..51] | 0 2 1 0 |
| 13 | 13 | 5 | 1 | 0 | 52 | 0 | 0 | 0 | 52 | 0 | 52 | yes | yes | B[0][52..55] | 2 1 0 2 |
| 14 | 14 | 6 | 1 | 0 | 56 | 0 | 0 | 0 | 56 | 0 | 56 | yes | yes | B[0][56..59] | 1 0 2 1 |
| 15 | 15 | 7 | 1 | 0 | 60 | 0 | 0 | 0 | 60 | 0 | 60 | yes | yes | B[0][60..63] | 0 2 1 0 |
| 16 | 16 | 0 | 2 | 1 | 0 | 0 | 0 | 1 | 0 | 1 | 0 | yes | yes | B[1][0..3] | 1 0 2 1 |
| 17 | 17 | 1 | 2 | 1 | 4 | 0 | 0 | 1 | 4 | 1 | 4 | yes | yes | B[1][4..7] | 0 2 1 0 |
| 18 | 18 | 2 | 2 | 1 | 8 | 0 | 0 | 1 | 8 | 1 | 8 | yes | yes | B[1][8..11] | 2 1 0 2 |
| 19 | 19 | 3 | 2 | 1 | 12 | 0 | 0 | 1 | 12 | 1 | 12 | yes | yes | B[1][12..15] | 1 0 2 1 |
| 20 | 20 | 4 | 2 | 1 | 16 | 0 | 0 | 1 | 16 | 1 | 16 | yes | yes | B[1][16..19] | 0 2 1 0 |
| 21 | 21 | 5 | 2 | 1 | 20 | 0 | 0 | 1 | 20 | 1 | 20 | yes | yes | B[1][20..23] | 2 1 0 2 |
| 22 | 22 | 6 | 2 | 1 | 24 | 0 | 0 | 1 | 24 | 1 | 24 | yes | yes | B[1][24..27] | 1 0 2 1 |
| 23 | 23 | 7 | 2 | 1 | 28 | 0 | 0 | 1 | 28 | 1 | 28 | yes | yes | B[1][28..31] | 0 2 1 0 |
| 24 | 24 | 0 | 3 | 1 | 32 | 0 | 0 | 1 | 32 | 1 | 32 | yes | yes | B[1][32..35] | 2 1 0 2 |
| 25 | 25 | 1 | 3 | 1 | 36 | 0 | 0 | 1 | 36 | 1 | 36 | yes | yes | B[1][36..39] | 1 0 2 1 |
| 26 | 26 | 2 | 3 | 1 | 40 | 0 | 0 | 1 | 40 | 1 | 40 | yes | yes | B[1][40..43] | 0 2 1 0 |
| 27 | 27 | 3 | 3 | 1 | 44 | 0 | 0 | 1 | 44 | 1 | 44 | yes | yes | B[1][44..47] | 2 1 0 2 |
| 28 | 28 | 4 | 3 | 1 | 48 | 0 | 0 | 1 | 48 | 1 | 48 | yes | yes | B[1][48..51] | 1 0 2 1 |
| 29 | 29 | 5 | 3 | 1 | 52 | 0 | 0 | 1 | 52 | 1 | 52 | yes | yes | B[1][52..55] | 0 2 1 0 |
| 30 | 30 | 6 | 3 | 1 | 56 | 0 | 0 | 1 | 56 | 1 | 56 | yes | yes | B[1][56..59] | 2 1 0 2 |
| 31 | 31 | 7 | 3 | 1 | 60 | 0 | 0 | 1 | 60 | 1 | 60 | yes | yes | B[1][60..63] | 1 0 2 1 |

**Table B1c: the `i` loop** (same shape as A: `b_row = i + tid/16`, 16 trips):

| ldg_index | i | b_row warp 0 (tid/16 = 0,1) | b_row warp 1 (tid/16 = 2,3) | global rows loaded |
|---|---|---|---|---|
| 0 | 0 | 0, 1 | 2, 3 | 0..3 |
| 1 | 4 | 4, 5 | 6, 7 | 4..7 |
| 2 | 8 | 8, 9 | 10, 11 | 8..11 |
| 3 | 12 | 12, 13 | 14, 15 | 12..15 |
| 4 | 16 | 16, 17 | 18, 19 | 16..19 |
| 5 | 20 | 20, 21 | 22, 23 | 20..23 |
| 6 | 24 | 24, 25 | 26, 27 | 24..27 |
| 7 | 28 | 28, 29 | 30, 31 | 28..31 |
| 8 | 32 | 32, 33 | 34, 35 | 32..35 |
| 9 | 36 | 36, 37 | 38, 39 | 36..39 |
| 10 | 40 | 40, 41 | 42, 43 | 40..43 |
| 11 | 44 | 44, 45 | 46, 47 | 44..47 |
| 12 | 48 | 48, 49 | 50, 51 | 48..51 |
| 13 | 52 | 52, 53 | 54, 55 | 52..55 |
| 14 | 56 | 56, 57 | 58, 59 | 56..59 |
| 15 | 60 | 60, 61 | 62, 63 | 60..63 |

**Table B2: the shared store** (warp 0, trip 0), one `STS.64` per lane. The byte offset is exactly `lane * 8`: the
warp writes 256 contiguous bytes. Lanes 16..31 are on the next row, +128 bytes = +32 words = one lap of the banks:

| tid | lane | b_row | b_col | writes shared (one STS.64) | half idx (row*64+col) | byte offset | words | banks |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | SM_B(0, 0..3) | 0 | 0 | 0, 1 | 0, 1 |
| 1 | 1 | 0 | 4 | SM_B(0, 4..7) | 4 | 8 | 2, 3 | 2, 3 |
| 2 | 2 | 0 | 8 | SM_B(0, 8..11) | 8 | 16 | 4, 5 | 4, 5 |
| 3 | 3 | 0 | 12 | SM_B(0, 12..15) | 12 | 24 | 6, 7 | 6, 7 |
| 4 | 4 | 0 | 16 | SM_B(0, 16..19) | 16 | 32 | 8, 9 | 8, 9 |
| 5 | 5 | 0 | 20 | SM_B(0, 20..23) | 20 | 40 | 10, 11 | 10, 11 |
| 6 | 6 | 0 | 24 | SM_B(0, 24..27) | 24 | 48 | 12, 13 | 12, 13 |
| 7 | 7 | 0 | 28 | SM_B(0, 28..31) | 28 | 56 | 14, 15 | 14, 15 |
| 8 | 8 | 0 | 32 | SM_B(0, 32..35) | 32 | 64 | 16, 17 | 16, 17 |
| 9 | 9 | 0 | 36 | SM_B(0, 36..39) | 36 | 72 | 18, 19 | 18, 19 |
| 10 | 10 | 0 | 40 | SM_B(0, 40..43) | 40 | 80 | 20, 21 | 20, 21 |
| 11 | 11 | 0 | 44 | SM_B(0, 44..47) | 44 | 88 | 22, 23 | 22, 23 |
| 12 | 12 | 0 | 48 | SM_B(0, 48..51) | 48 | 96 | 24, 25 | 24, 25 |
| 13 | 13 | 0 | 52 | SM_B(0, 52..55) | 52 | 104 | 26, 27 | 26, 27 |
| 14 | 14 | 0 | 56 | SM_B(0, 56..59) | 56 | 112 | 28, 29 | 28, 29 |
| 15 | 15 | 0 | 60 | SM_B(0, 60..63) | 60 | 120 | 30, 31 | 30, 31 |
| 16 | 16 | 1 | 0 | SM_B(1, 0..3) | 64 | 128 | 32, 33 | 0, 1 |
| 17 | 17 | 1 | 4 | SM_B(1, 4..7) | 68 | 136 | 34, 35 | 2, 3 |
| 18 | 18 | 1 | 8 | SM_B(1, 8..11) | 72 | 144 | 36, 37 | 4, 5 |
| 19 | 19 | 1 | 12 | SM_B(1, 12..15) | 76 | 152 | 38, 39 | 6, 7 |
| 20 | 20 | 1 | 16 | SM_B(1, 16..19) | 80 | 160 | 40, 41 | 8, 9 |
| 21 | 21 | 1 | 20 | SM_B(1, 20..23) | 84 | 168 | 42, 43 | 10, 11 |
| 22 | 22 | 1 | 24 | SM_B(1, 24..27) | 88 | 176 | 44, 45 | 12, 13 |
| 23 | 23 | 1 | 28 | SM_B(1, 28..31) | 92 | 184 | 46, 47 | 14, 15 |
| 24 | 24 | 1 | 32 | SM_B(1, 32..35) | 96 | 192 | 48, 49 | 16, 17 |
| 25 | 25 | 1 | 36 | SM_B(1, 36..39) | 100 | 200 | 50, 51 | 18, 19 |
| 26 | 26 | 1 | 40 | SM_B(1, 40..43) | 104 | 208 | 52, 53 | 20, 21 |
| 27 | 27 | 1 | 44 | SM_B(1, 44..47) | 108 | 216 | 54, 55 | 22, 23 |
| 28 | 28 | 1 | 48 | SM_B(1, 48..51) | 112 | 224 | 56, 57 | 24, 25 |
| 29 | 29 | 1 | 52 | SM_B(1, 52..55) | 116 | 232 | 58, 59 | 26, 27 |
| 30 | 30 | 1 | 56 | SM_B(1, 56..59) | 120 | 240 | 60, 61 | 28, 29 |
| 31 | 31 | 1 | 60 | SM_B(1, 60..63) | 124 | 248 | 62, 63 | 30, 31 |

**Table B3: lanes grouped by bank, then word, for the compiled `STS.64`** (warp 0, trip 0). Each lane touches 2
words, so there are 64 distinct words, 2 in every bank:

| bank | word | lanes (tid) |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 32 | 16 |
| 1 | 1 | 0 |
| 1 | 33 | 16 |
| 2 | 2 | 1 |
| 2 | 34 | 17 |
| 3 | 3 | 1 |
| 3 | 35 | 17 |
| 4 | 4 | 2 |
| 4 | 36 | 18 |
| 5 | 5 | 2 |
| 5 | 37 | 18 |
| 6 | 6 | 3 |
| 6 | 38 | 19 |
| 7 | 7 | 3 |
| 7 | 39 | 19 |
| 8 | 8 | 4 |
| 8 | 40 | 20 |
| 9 | 9 | 4 |
| 9 | 41 | 20 |
| 10 | 10 | 5 |
| 10 | 42 | 21 |
| 11 | 11 | 5 |
| 11 | 43 | 21 |
| 12 | 12 | 6 |
| 12 | 44 | 22 |
| 13 | 13 | 6 |
| 13 | 45 | 22 |
| 14 | 14 | 7 |
| 14 | 46 | 23 |
| 15 | 15 | 7 |
| 15 | 47 | 23 |
| 16 | 16 | 8 |
| 16 | 48 | 24 |
| 17 | 17 | 8 |
| 17 | 49 | 24 |
| 18 | 18 | 9 |
| 18 | 50 | 25 |
| 19 | 19 | 9 |
| 19 | 51 | 25 |
| 20 | 20 | 10 |
| 20 | 52 | 26 |
| 21 | 21 | 10 |
| 21 | 53 | 26 |
| 22 | 22 | 11 |
| 22 | 54 | 27 |
| 23 | 23 | 11 |
| 23 | 55 | 27 |
| 24 | 24 | 12 |
| 24 | 56 | 28 |
| 25 | 25 | 12 |
| 25 | 57 | 28 |
| 26 | 26 | 13 |
| 26 | 58 | 29 |
| 27 | 27 | 13 |
| 27 | 59 | 29 |
| 28 | 28 | 14 |
| 28 | 60 | 30 |
| 29 | 29 | 14 |
| 29 | 61 | 30 |
| 30 | 30 | 15 |
| 30 | 62 | 31 |
| 31 | 31 | 15 |
| 31 | 63 | 31 |

**B store as compiled, warp 0, trip 0 (STS.64)**: passes = 2, minimum = 2, conflict = False (2-way vs 2)

**Table B3b: the same lanes in the source-level scalar view** (what sections 36.8 and 49.5 analysed: one `vv`, one
half per lane, 32 distinct words, the even banks only):

| bank | word | lanes (tid) |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 32 | 16 |
| 2 | 2 | 1 |
| 2 | 34 | 17 |
| 4 | 4 | 2 |
| 4 | 36 | 18 |
| 6 | 6 | 3 |
| 6 | 38 | 19 |
| 8 | 8 | 4 |
| 8 | 40 | 20 |
| 10 | 10 | 5 |
| 10 | 42 | 21 |
| 12 | 12 | 6 |
| 12 | 44 | 22 |
| 14 | 14 | 7 |
| 14 | 46 | 23 |
| 16 | 16 | 8 |
| 16 | 48 | 24 |
| 18 | 18 | 9 |
| 18 | 50 | 25 |
| 20 | 20 | 10 |
| 20 | 52 | 26 |
| 22 | 22 | 11 |
| 22 | 54 | 27 |
| 24 | 24 | 12 |
| 24 | 56 | 28 |
| 26 | 26 | 13 |
| 26 | 58 | 29 |
| 28 | 28 | 14 |
| 28 | 60 | 30 |
| 30 | 30 | 15 |
| 30 | 62 | 31 |

**B store, source-level SCALAR view, one vv (STS.U16)**: passes = 2, minimum = 1, conflict = True (2-way vs 1)

Both views have 2 passes. The difference is the **minimum**. The scalar view could finish in 1 pass and does not
(a conflict). The `STS.64` view moves 256 bytes, which needs at least 2 passes, and takes exactly 2.

**Table B4: shared SM_B to register `reg_b`** (warp 0, `k_inner = 0`). Asserted: `col_in_block = tx*8 + rn`, flat
index `k_inner*64 + tx*8 + rn`, value `B[k_inner][col_in_block]`. One `LDS.128` per lane:

| tid | lane | tx | ty | k_inner | col_in_block rn=0..7 | SM_B flat idx rn=0 | words | banks | reg_b[0..7] |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 2 1 0 2 1 0 2 |
| 1 | 1 | 1 | 0 | 0 | 8..15 | 8 | 4..7 | 4..7 | 1 0 2 1 0 2 1 0 |
| 2 | 2 | 2 | 0 | 0 | 16..23 | 16 | 8..11 | 8..11 | 2 1 0 2 1 0 2 1 |
| 3 | 3 | 3 | 0 | 0 | 24..31 | 24 | 12..15 | 12..15 | 0 2 1 0 2 1 0 2 |
| 4 | 4 | 4 | 0 | 0 | 32..39 | 32 | 16..19 | 16..19 | 1 0 2 1 0 2 1 0 |
| 5 | 5 | 5 | 0 | 0 | 40..47 | 40 | 20..23 | 20..23 | 2 1 0 2 1 0 2 1 |
| 6 | 6 | 6 | 0 | 0 | 48..55 | 48 | 24..27 | 24..27 | 0 2 1 0 2 1 0 2 |
| 7 | 7 | 7 | 0 | 0 | 56..63 | 56 | 28..31 | 28..31 | 1 0 2 1 0 2 1 0 |
| 8 | 8 | 0 | 1 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 2 1 0 2 1 0 2 |
| 9 | 9 | 1 | 1 | 0 | 8..15 | 8 | 4..7 | 4..7 | 1 0 2 1 0 2 1 0 |
| 10 | 10 | 2 | 1 | 0 | 16..23 | 16 | 8..11 | 8..11 | 2 1 0 2 1 0 2 1 |
| 11 | 11 | 3 | 1 | 0 | 24..31 | 24 | 12..15 | 12..15 | 0 2 1 0 2 1 0 2 |
| 12 | 12 | 4 | 1 | 0 | 32..39 | 32 | 16..19 | 16..19 | 1 0 2 1 0 2 1 0 |
| 13 | 13 | 5 | 1 | 0 | 40..47 | 40 | 20..23 | 20..23 | 2 1 0 2 1 0 2 1 |
| 14 | 14 | 6 | 1 | 0 | 48..55 | 48 | 24..27 | 24..27 | 0 2 1 0 2 1 0 2 |
| 15 | 15 | 7 | 1 | 0 | 56..63 | 56 | 28..31 | 28..31 | 1 0 2 1 0 2 1 0 |
| 16 | 16 | 0 | 2 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 2 1 0 2 1 0 2 |
| 17 | 17 | 1 | 2 | 0 | 8..15 | 8 | 4..7 | 4..7 | 1 0 2 1 0 2 1 0 |
| 18 | 18 | 2 | 2 | 0 | 16..23 | 16 | 8..11 | 8..11 | 2 1 0 2 1 0 2 1 |
| 19 | 19 | 3 | 2 | 0 | 24..31 | 24 | 12..15 | 12..15 | 0 2 1 0 2 1 0 2 |
| 20 | 20 | 4 | 2 | 0 | 32..39 | 32 | 16..19 | 16..19 | 1 0 2 1 0 2 1 0 |
| 21 | 21 | 5 | 2 | 0 | 40..47 | 40 | 20..23 | 20..23 | 2 1 0 2 1 0 2 1 |
| 22 | 22 | 6 | 2 | 0 | 48..55 | 48 | 24..27 | 24..27 | 0 2 1 0 2 1 0 2 |
| 23 | 23 | 7 | 2 | 0 | 56..63 | 56 | 28..31 | 28..31 | 1 0 2 1 0 2 1 0 |
| 24 | 24 | 0 | 3 | 0 | 0..7 | 0 | 0..3 | 0..3 | 0 2 1 0 2 1 0 2 |
| 25 | 25 | 1 | 3 | 0 | 8..15 | 8 | 4..7 | 4..7 | 1 0 2 1 0 2 1 0 |
| 26 | 26 | 2 | 3 | 0 | 16..23 | 16 | 8..11 | 8..11 | 2 1 0 2 1 0 2 1 |
| 27 | 27 | 3 | 3 | 0 | 24..31 | 24 | 12..15 | 12..15 | 0 2 1 0 2 1 0 2 |
| 28 | 28 | 4 | 3 | 0 | 32..39 | 32 | 16..19 | 16..19 | 1 0 2 1 0 2 1 0 |
| 29 | 29 | 5 | 3 | 0 | 40..47 | 40 | 20..23 | 20..23 | 2 1 0 2 1 0 2 1 |
| 30 | 30 | 6 | 3 | 0 | 48..55 | 48 | 24..27 | 24..27 | 0 2 1 0 2 1 0 2 |
| 31 | 31 | 7 | 3 | 0 | 56..63 | 56 | 28..31 | 28..31 | 1 0 2 1 0 2 1 0 |

**B read, warp 0, k_inner 0 (LDS.128)**: passes = 1, minimum = 1, conflict = False (1-way vs 1)

Lanes with the same `tx` (4 lanes: all `ty`) ask for the same 16 bytes, and the 8 values of `tx` give 8 different
chunks = words 0..31, one word in every bank:

**B read, warp 0, k_inner 0 (LDS.128)**: passes = 1, minimum = 1, conflict = False (1-way vs 1)

Warp 1:

**B read, warp 1, k_inner 0 (LDS.128)**: passes = 1, minimum = 1, conflict = False (1-way vs 1)

### 52.7 Flow chart: classify one shared access

```
 for each store/load instruction of one warp:
        |
  lane -> byte address            (A^T store: lanes 256 bytes apart; B store: lane*8; reads: 16-byte chunks)
        |
  words = every 4-byte word the lane touches          bank = word % 32
        |
  group the lanes:  bank -> word -> lanes             (same word = merge)
        |
  passes  = most distinct words in one bank
  minimum = ceil(distinct words / 32)
        |
   passes > minimum ?
     yes: A^T store          (16 vs 1)                     -> conflict
     no : B store            ( 2 vs 2)
          A read, B read     ( 1 vs 1)                     -> clean
```

### 52.8 What the GPU measured

Two things were timed, with calibration, on the GB200 (`bank_conflict/bank/bench3.cu` for the scalar store,
`bank_conflict/bank/bench128.cu` for the wide instructions; every store or load uses a different word, shifted by
multiples of 128 bytes, so the bank pattern is unchanged):

```
STS.64 (64-bit store), cycles per warp instruction
  lane stride  1 x 8B (   8 B)         :   6.36
  lane stride  2 x 8B (  16 B)         :   8.01
  lane stride  4 x 8B (  32 B)         :  15.99
  lane stride  8 x 8B (  64 B)         :  31.96
  lane stride 16 x 8B ( 128 B)         :  63.91
  REAL B tile pattern (lane*8B contiguous):   6.36

LDS.128 (128-bit load), cycles per warp instruction
  all lanes same address (broadcast)      :   8.54
  lane stride  1 x 16B (  16 B)        :   8.65
  lane stride  2 x 16B (  32 B)        :   9.13
  lane stride  4 x 16B (  64 B)        :  10.13
  lane stride  8 x 16B ( 128 B)        :  12.13
  REAL A read  (4 distinct 16B chunks)    :   8.54
  REAL B read  (8 distinct 16B chunks)    :   8.65
```

How to read it:

- `STS.64` (the B store). The calibration rises 8.01, 15.99, 31.96, 63.91 cycles for lane strides of 16, 32, 64, 128
  bytes (about 2 cycles per pass above a floor of 6.36). The real B pattern (`lane * 8` bytes, contiguous) sits at
  the floor, 6.36: **no conflict, as the model says.**
- The A^T store, 4 x `STS.U16` (section 51.11): 31.97 cycles, the calibrated 16-way point.
- `LDS.128` (the reads): the real A read (8.54) and B read (8.65) equal the broadcast point (8.54) and the
  contiguous point (8.65). **This is weak evidence:** in this test the loads are latency-bound, and even the worst
  case I could build (32 different chunks in one bank group) only reached 12.13 cycles, so the calibration curve is
  too flat to separate "no conflict" from "a small conflict". The reads are "no conflict" by the word model, not by
  a strong measurement.

Cost per warp and per chunk (derived from the counts and the timings, if nothing overlapped): A^T stores
64 x 31.97 = about 2046 cycles; B stores 16 x 6.36 = about 102 cycles. In passes: A^T 16 trips x 4 x 16 = 1024,
B 16 trips x 1 x 2 = 32. Section 49.9 measured that removing the A^T conflict (padding to 65) made the whole kernel only
about 1 percent faster; why it is so small was not measured (section 50.3).

### 52.9 How to re-run it

```
python3 cuda/leetgpu/gemm/tiny1/bank_tables.py > cuda/leetgpu/gemm/tiny1/bank_tables.md      # GPU: every table above, both warps
nvcc -arch=sm_100 -O2 -o bench128 cuda/leetgpu/gemm/bank_conflict/bank/bench128.cu && ./bench128   # GPU: STS.64 / LDS.128 timing
nvcc -arch=sm_100 -O2 -cubin -o f.cubin cuda/leetgpu/gemm/gemm_method_0_fixed.cu
cuobjdump -sass f.cubin | grep -E "STS|LDS"                                                  # the SASS of section 52.3
```

### 52.10 Caveats

- The tables are for **one full 64 x 64 x 64 tile**, not the 4x8x8 example (section 52.2). For a problem whose
  sizes are not multiples of 64, the edge tiles take the slow and zero paths, which are different instructions
  (scalar, partly predicated); I did not analyse those.
- The `LDS.128` and `STS.64` rules (the word model) are checked against the timing only for the stores; for the
  loads see the weak-evidence note above.
- The stores `STS.U16` = 224 and `STS` = 16 were not split by path (section 52.3).
- `ncu` still printed "No kernels were profiled", so there are no profiler bank-conflict counters.


---

## 53. New terms, corrections and what is still open

### 53.1 New terms from sections 51 and 52

| Term | Meaning |
|---|---|
| slot (a word in a bank) | one 4-byte word of one bank; a bank serves one slot per pass |
| passes | how many times the memory unit has to serve one warp instruction: the largest number of **distinct words** requested in a single bank |
| minimum passes | `ceil(distinct words / 32)`; the fewest passes any layout of that instruction could take (a warp that moves 256 bytes needs at least 2) |
| conflict | `passes > minimum`; "N-way" means N passes where 1 would do |
| merge | several lanes touching the **same** 4-byte word in one instruction; it costs one slot, so the two halves of one word never conflict |
| lanes versus words | the rule of section 51: the conflict degree counts distinct words in the busiest bank, not lanes in the bank (32 lanes in bank 0 can still be only 16 words) |
| one lap of the banks | 32 words = 128 bytes = 64 halves; adding a whole lap to an address does not change its bank |
| `STS.U16` / `STS.64` | SASS shared stores of 2 bytes and of 8 bytes; the compiler merges 4 consecutive halves into one `STS.64` (B) but not 4 halves that are a row apart (A^T) |
| `LDS.128` | SASS shared load of 16 bytes; the 8 scalar halves `reg_a[0..7]` (or `reg_b[0..7]`) become one load |
| same-address trap | a timing loop that stores to the same address every iteration; the hardware shortcuts it and hides every conflict (section 51.12) |
| single-tile problem | `M = N = K = 64` with the real constants: one block, one chunk, every lane on the fast path (the setup of the tables in section 52) |

### 53.2 Corrections

- **Sections 36.8, 49.1, 49.5 and 49.8 (the B store "is a 2-way conflict" and "costs nothing measurable").**
  Right for four scalar stores, wrong for the code the compiler emits: one `STS.64` per trip whose lanes write 256
  contiguous bytes. It needs 2 passes and the minimum is 2, so it is **not a conflict**. Measured: 6.36 cycles, the
  best case of the `STS.64` calibration (section 52.8). The "4.14 cycles" of section 49.8 for B is the timing of the
  scalar pattern, which the kernel does not execute.
- **Section 49.8 for A^T stays correct.** The A^T store really is four scalar `STS.U16` (section 52.3), so the
  scalar calibration applies: 31.97 cycles, the 16-way point.
- **Section 49.6 and the reads of section 36.8 (16 scalar shared loads per `k` step).** That counts the source
  lines. The compiler emits 2 `LDS.128` per `k_inner` (one for A, one for B), 128 in the whole kernel. The
  "no conflict" verdict is unchanged by the word model; the timing evidence for it is weak (section 52.8).
- **Section 49.9's SASS table** listed `STS.64 = 32` and `LDS.128 = 128` without saying which stores they were.
  Now: the 32 are 16 B stores and 16 predicated zero stores, the 128 are 64 `k_inner` x 2 matrices.
- **A test of mine was wrong** (`bank_same_address_trap.cu`, section 51.12): it first indexed past its array, and after
  that it stored to the same address every iteration, so it showed a free conflict. It is kept as a warning; the
  calibrations of `bench3.cu` and `bench128.cu` replace it.

Sections 49 and 50 were **not edited**; this section lists what in them is superseded.

### 53.3 What is still not done

- **The reads were not convincingly timed.** In `bench128.cu` the loads are latency-bound and the worst calibrated
  case is only 12.13 cycles, so the `LDS.128` verdict ("no conflict") rests on the word model.
- **The 4x8x8 example with the real constants** (where most lanes take the zero-fill path) was not analysed; it
  would need the conflict degree per path and per set of active lanes.
- **The slow and zero paths** (problem sizes that are not multiples of 64) were not analysed. The 224 `STS.U16` and 16
  `STS` were not split by path.
- **The XOR swizzle was not tried** (only padding to 65, section 49.9).
- **No profiler counters** (`ncu` printed "No kernels were profiled").
- **Section 49 still says "2-way" for B** in its text; it was left as written and corrected here.
- Everything still open in section 50.3 stays open: the non-divisible constants, the `example_4x8_run.sh` path, the
  swapped `gemm_v0.py` / `gemm_v1.py` names, the stale sections 15, 16, 18 and 19, the untracked build outputs, and
  the duplicate tables 6b, 6c and 6d (you have not yet said which copy to remove).

---

## 54. Totally lost: what does each ++vv, ++k_inner, ++rm and ++rn move in shared memory, one byte, one half or one word?

You asked, for `gemm_method_0_fixed.cu`: (1) when `vv` goes up by one, does the shared-memory address move one byte, one
half (2 bytes) or one word (4 bytes)? (2) the same question for `k_inner`, `rm` and `rn` in the compute loop. This
section answers with the code, measured byte addresses from the GPU, the SASS, a diagram and a flow chart.

### 54.1 The short answer

The step does not depend on the variable. It depends on **which index of `SM_A(row, col)` or `SM_B(row, col)` the
variable is in**. The shared arrays are `half*`, so `+1` in the index is **+1 half = +2 bytes**, never 1 byte and
never 1 word.

| Variable | Sits in | Step in halves | Step in **bytes** | Step in words |
|---|---|---|---|---|
| `vv` in the A store | the row `k` | 64 | **128** | 32 (a full lap of the 32 banks) |
| `vv` in the B store | the column `n` | 1 | **2** | 0.5 |
| `k_inner` (A read and B read) | the row `k` | 64 | **128** | 32 |
| `rm` (A read) | the column `m` | 1 | **2** | 0.5 |
| `rn` (B read) | the column `n` | 1 | **2** | 0.5 |

Rule of thumb: **a row step is 128 bytes, a column step is 2 bytes** (the tile rows are 64 halves wide).

### 54.2 The rule: the pointer is a `half*`

```cpp
extern __shared__ half sm_mem[];                                  // line 58: the pointer type is HALF
half* sm_A_matrix = sm_mem;                                       // byte 0
half* sm_B_matrix = sm_mem + (size_t)BLOCK_SIZE_K * BLOCK_SIZE_M; // byte 64*64*2 = 8192

auto SM_A = [&](int row_k, int col_m)->half& { return sm_A_matrix[(size_t)row_k * BLOCK_SIZE_M + col_m]; };  // lines 62-64
auto SM_B = [&](int row_k, int col_n)->half& { return sm_B_matrix[(size_t)row_k * BLOCK_SIZE_N + col_n]; };  // lines 66-68
```

In C++, `half_pointer[index]` moves `index * sizeof(half)` = `index * 2` bytes. The index is `row * 64 + col`, so:

- the **column** (second argument) up by 1: the index goes up by 1: **+2 bytes**;
- the **row** (first argument) up by 1: the index goes up by 64: **+128 bytes** = 32 words = one whole lap of the 32 banks.

A "word" (4 bytes) is not a unit of the code at all. Words only appear when working out the bank (`word = byte / 4`,
`bank = word % 32`, section 49.2).

```
sm_A as a 64 x 64 grid of halves (row k, column m):

  byte:     0   2   4   6  ...  126 | 128 130 ...        <- row k=0 | row k=1
  column m: 0   1   2   3  ...   63 |  0   1  ...
            <---- +2 bytes per column step ---->
            ^----------- +128 bytes per row step ------------^
```

### 54.3 What `++vv` means in the A store: +128 bytes

A note first: in the **fast path** (lines 108-111 and 142-145) there is **no variable called `vv`**. The code writes
`v.x, v.y, v.z, v.w` to `a_col + 0 .. a_col + 3`. The name `vv` in sections 49, 51 and 52 is shorthand for that 0..3.
A real `for (int vv = 0; vv < 4; ++vv)` loop exists only in the slow and zero-fill paths (lines 113, 123, 147,
157), and it means the same thing:

```cpp
SM_A(a_col + 0, a_row) = v.x;     // vv = 0      a_col + vv is the FIRST argument: the row k
SM_A(a_col + 1, a_row) = v.y;     // vv = 1
SM_A(a_col + 2, a_row) = v.z;     // vv = 2
SM_A(a_col + 3, a_row) = v.w;     // vv = 3
```

The A tile is stored transposed, so the loop index lands in the **row** position, and a row is 64 halves wide.
Measured on the GPU (`tiny1/index_steps.py`; byte offsets from the start of dynamic shared memory, one full 64 x 64 x 64
tile, `tid = ty*8 + tx`; the script asserts every step; trip `i` is the loop of line 91):

tid 0 (tx=0, ty=0), trip i=0

| vv | row k = a_col+vv | col m = a_row | half idx = k*64+m | byte offset | step vs previous vv |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | - |
| 1 | 1 | 0 | 64 | 128 | +128 |
| 2 | 2 | 0 | 128 | 256 | +128 |
| 3 | 3 | 0 | 192 | 384 | +128 |

tid 0 (tx=0, ty=0), trip i=4

| vv | row k = a_col+vv | col m = a_row | half idx = k*64+m | byte offset | step vs previous vv |
|---|---|---|---|---|---|
| 0 | 0 | 4 | 4 | 8 | - |
| 1 | 1 | 4 | 68 | 136 | +128 |
| 2 | 2 | 4 | 132 | 264 | +128 |
| 3 | 3 | 4 | 196 | 392 | +128 |

tid 9 (tx=1, ty=1), trip i=0

| vv | row k = a_col+vv | col m = a_row | half idx = k*64+m | byte offset | step vs previous vv |
|---|---|---|---|---|---|
| 0 | 36 | 0 | 2304 | 4608 | - |
| 1 | 37 | 0 | 2368 | 4736 | +128 |
| 2 | 38 | 0 | 2432 | 4864 | +128 |
| 3 | 39 | 0 | 2496 | 4992 | +128 |

tid 9 (tx=1, ty=1), trip i=4

| vv | row k = a_col+vv | col m = a_row | half idx = k*64+m | byte offset | step vs previous vv |
|---|---|---|---|---|---|
| 0 | 36 | 4 | 2308 | 4616 | - |
| 1 | 37 | 4 | 2372 | 4744 | +128 |
| 2 | 38 | 4 | 2436 | 4872 | +128 |
| 3 | 39 | 4 | 2500 | 5000 | +128 |

The SASS says the same: the four stores of one trip are `STS.U16` at byte offsets `+0`, `+0x80`, `+0x100`,
`+0x180` (`0x80` = 128 bytes):

```
/*0af0*/                   STS.U16 [R57], R4 ;
/*0b10*/                   STS.U16 [R57+0x100], R5 ;
/*0b20*/                   STS.U16 [R57+0x80], R58 ;
/*0b30*/                   STS.U16 [R57+0x180], R59 ;
```

(The registers differ in the listing order, the four offsets are the point.)

### 54.4 What `++vv` means in the B store: +2 bytes

```cpp
SM_B(b_row, b_col + 0) = v.x;     // vv = 0      b_col + vv is the SECOND argument: the column n
SM_B(b_row, b_col + 1) = v.y;     // vv = 1
SM_B(b_row, b_col + 2) = v.z;     // vv = 2
SM_B(b_row, b_col + 3) = v.w;     // vv = 3
```

B is not transposed, so the loop index is in the **column** position:

tid 0, trip i=0

| vv | row k = b_row | col n = b_col+vv | half idx = k*64+n | byte offset (whole smem) | step vs previous vv |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 8192 | - |
| 1 | 0 | 1 | 1 | 8194 | +2 |
| 2 | 0 | 2 | 2 | 8196 | +2 |
| 3 | 0 | 3 | 3 | 8198 | +2 |

tid 9, trip i=0

| vv | row k = b_row | col n = b_col+vv | half idx = k*64+n | byte offset (whole smem) | step vs previous vv |
|---|---|---|---|---|---|
| 0 | 0 | 36 | 36 | 8264 | - |
| 1 | 0 | 37 | 37 | 8266 | +2 |
| 2 | 0 | 38 | 38 | 8268 | +2 |
| 3 | 0 | 39 | 39 | 8270 | +2 |

The four halves of B are 4 neighbours = 8 contiguous bytes, which is why the compiler merges them into one `STS.64`
(section 52.3). A's four halves are 128 bytes apart, so they stay four separate stores:

```
A store, one lane, four vv:                  B store, one lane, four vv:

 row k=36 : [.. h ..]  <- vv=0  byte 4608     row k=0 : [ h0 h1 h2 h3 ] <- bytes 8264..8271
 row k=37 : [.. h ..]  <- vv=1  byte 4736             vv:  0  1  2  3
 row k=38 : [.. h ..]  <- vv=2  byte 4864     (one 8-byte STS.64)
 row k=39 : [.. h ..]  <- vv=3  byte 4992
 (4 scalar STS.U16, 128 bytes apart)
```

### 54.5 `vv` is not the lane

Two different steps are easy to mix up:

- **`vv`** moves **one thread** from its first store to its second, third and fourth store. Those are four different
  instructions, issued one after the other. Step: **128 bytes in A, 2 bytes in B**.
- **The lane** (`tid` to `tid + 1`) moves from one thread to the next **inside one instruction**. This is what the
  bank-conflict analysis compares (sections 49, 51, 52). Step from lane `c` to lane `c + 1` (same `vv`):
  `a_col` goes up by 4, so in A **4 rows = 512 bytes** (`half idx 0, 256, 512, ...` in table A2 of section 52.5);
  in B `b_col` goes up by 4 = **8 bytes** (table B2).

A bank conflict needs two **lanes** of one instruction in the same bank. `vv` never decides it directly; it only
shifts all lanes of an instruction by the same amount (a whole number of bank laps in A, so the bank does not change
from one `vv` to the next, as table A2 of section 52.5 shows: "bank (all vv)").

### 54.6 `++k_inner`: +128 bytes (it is the row, in A and in B)

```cpp
for (int k_inner = 0; k_inner < BLOCK_SIZE_K; ++k_inner) {      // line 165
    for (int rm = 0; rm < THREAD_SIZE_M; ++rm) {                // line 167
        int row_in_block = ty * THREAD_SIZE_M + rm;
        half aval = SM_A(k_inner, row_in_block);                // row = k_inner, column = ty*8 + rm
        reg_a[rm] = __half2float(aval);
    }
    for (int rn = 0; rn < THREAD_SIZE_N; ++rn) {                // line 173
        int col_in_block = tx * THREAD_SIZE_N + rn;
        half bval = SM_B(k_inner, col_in_block);                // row = k_inner, column = tx*8 + rn
        reg_b[rn] = __half2float(bval);
    }
    for (int rm...) for (int rn...)  sum[rm][rn] += reg_a[rm] * reg_b[rn];    // registers only
}
```

`k_inner` is the first argument (the row) of both `SM_A` and `SM_B`, so it moves 128 bytes per step. Measured
(rm = 0, rn = 0):

tid 0

| k_inner | A: row_in_block | A byte offset | A step | B: col_in_block | B byte offset | B step |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | - | 0 | 8192 | - |
| 1 | 0 | 128 | +128 | 0 | 8320 | +128 |
| 2 | 0 | 256 | +128 | 0 | 8448 | +128 |

tid 9

| k_inner | A: row_in_block | A byte offset | A step | B: col_in_block | B byte offset | B step |
|---|---|---|---|---|---|---|
| 0 | 8 | 16 | - | 8 | 8208 | - |
| 1 | 8 | 144 | +128 | 8 | 8336 | +128 |
| 2 | 8 | 272 | +128 | 8 | 8464 | +128 |

The SASS confirms it, and shows something extra: **the `k_inner` loop does not exist at run time**. It is fully
unrolled (`#pragma unroll`), so each step is a constant inside the instruction. The first and last shared loads:

```
/*ad60*/                   LDS.128 R56, [R4+0x2000] ;
/*ad70*/                   LDS.128 R60, [R5] ;
/*b100*/                   LDS.128 R56, [R4+0x2080] ;
/*b200*/                   LDS.128 R60, [R5+0x80] ;
/*b620*/                   LDS.128 R56, [R4+0x2100] ;
/*b720*/                   LDS.128 R60, [R5+0x100] ;
   ...
/*1eed0*/                   LDS.128 R56, [R5+0x1f80] ;
/*1ef20*/                   LDS.128 R60, [R4+0x3f80] ;
```

`+0x80` = 128 bytes per `k_inner` for both A (`[R5+0x80*k]`) and B (`[R4+0x2000+0x80*k]`, where `0x2000` = 8192 is
where `sm_B` starts); the last one, `k_inner = 63`, is `0x1f80` = 63 x 128.

### 54.7 `++rm` and `++rn`: +2 bytes (they are the column)

`rm` is in the column position of `SM_A(k_inner, ty*8 + rm)`, and `rn` is in the column position of
`SM_B(k_inner, tx*8 + rn)`. Measured (k_inner = 0):

tid 0

| rm | A: row_in_block = ty*8+rm | A byte offset | A step | rn | B: col_in_block = tx*8+rn | B byte offset | B step |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | - | 0 | 0 | 8192 | - |
| 1 | 1 | 2 | +2 | 1 | 1 | 8194 | +2 |
| 2 | 2 | 4 | +2 | 2 | 2 | 8196 | +2 |
| 3 | 3 | 6 | +2 | 3 | 3 | 8198 | +2 |
| 4 | 4 | 8 | +2 | 4 | 4 | 8200 | +2 |
| 5 | 5 | 10 | +2 | 5 | 5 | 8202 | +2 |
| 6 | 6 | 12 | +2 | 6 | 6 | 8204 | +2 |
| 7 | 7 | 14 | +2 | 7 | 7 | 8206 | +2 |

tid 9

| rm | A: row_in_block = ty*8+rm | A byte offset | A step | rn | B: col_in_block = tx*8+rn | B byte offset | B step |
|---|---|---|---|---|---|---|---|
| 0 | 8 | 16 | - | 0 | 8 | 8208 | - |
| 1 | 9 | 18 | +2 | 1 | 9 | 8210 | +2 |
| 2 | 10 | 20 | +2 | 2 | 10 | 8212 | +2 |
| 3 | 11 | 22 | +2 | 3 | 11 | 8214 | +2 |
| 4 | 12 | 24 | +2 | 4 | 12 | 8216 | +2 |
| 5 | 13 | 26 | +2 | 5 | 13 | 8218 | +2 |
| 6 | 14 | 28 | +2 | 6 | 14 | 8220 | +2 |
| 7 | 15 | 30 | +2 | 7 | 15 | 8222 | +2 |

The 8 values of `rm` are 8 neighbouring halves = 16 contiguous bytes, and the compiler loads them with **one
`LDS.128`** (the same for `rn`). So `++rm` and `++rn` cost one instruction each in total, not 8 loads.

### 54.8 `rm` and `rn` are not always shared-memory steps

The same names appear in two other places, and there they mean something else:

- **`reg_a[rm]`, `reg_b[rn]` and `sum[rm][rn]` are registers.** They have no byte address; `++rm` only picks another
  register. This works because the loops are unrolled: the SASS has **0** local-memory instructions (`LDL`, `STL`),
  so the arrays stay in registers. It has **4160 `FFMA`**: 4096 for the compute loop (64 `k_inner` x 64 products)
  and 64 for the epilogue `alpha * sum + beta * existing`.
- **In the C write, `rm` and `rn` step through global memory** (`matrix_c[global_row*N + global_col]`, one element =
  one half = 2 bytes), and `rm` moves a whole matrix row. Measured, `N = 64`:

tid 0, N = 64

| rm | rn | global_row | global_col | element index = row*N+col | byte offset |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 | 1 | 2 |
| 0 | 2 | 0 | 2 | 2 | 4 |
| 1 | 0 | 1 | 0 | 64 | 128 |
| 1 | 1 | 1 | 1 | 65 | 130 |
| 1 | 2 | 1 | 2 | 66 | 132 |
| 2 | 0 | 2 | 0 | 128 | 256 |
| 2 | 1 | 2 | 1 | 129 | 258 |
| 2 | 2 | 2 | 2 | 130 | 260 |

tid 9, N = 64

| rm | rn | global_row | global_col | element index = row*N+col | byte offset |
|---|---|---|---|---|---|
| 0 | 0 | 8 | 8 | 520 | 1040 |
| 0 | 1 | 8 | 9 | 521 | 1042 |
| 0 | 2 | 8 | 10 | 522 | 1044 |
| 1 | 0 | 9 | 8 | 584 | 1168 |
| 1 | 1 | 9 | 9 | 585 | 1170 |
| 1 | 2 | 9 | 10 | 586 | 1172 |
| 2 | 0 | 10 | 8 | 648 | 1296 |
| 2 | 1 | 10 | 9 | 649 | 1298 |
| 2 | 2 | 10 | 10 | 650 | 1300 |

Here `++rm` moves `N` elements (128 bytes only because `N = 64`; for another `N` it is `2*N` bytes) and `++rn` moves 1
element = 2 bytes. In the shared tile `++rm` moves 2 bytes: the same name, a different matrix and layout.

### 54.9 Flow chart: from a loop variable to a byte

```
          a loop variable moves by 1  (++vv, ++k_inner, ++rm, ++rn)
                              |
          which argument of SM_A / SM_B is it in?
                              |
        +---------------------+----------------------+
        |                                            |
  first argument (row k)                   second argument (column m or n)
  SM_x(k, c) = base[k*64 + c]              SM_x(k, c) = base[k*64 + c]
        |                                            |
  +64 halves                                 +1 half
        |                                            |
  x 2 bytes per half  = +128 bytes           x 2 bytes per half = +2 bytes
  (= 32 words = a full lap of the banks)     (= half a word)
        |                                            |
  A store vv, k_inner (A and B reads)        B store vv, rm, rn
```

### 54.10 How to re-run it

```
python3 cuda/leetgpu/gemm/tiny1/index_steps.py            # GPU: every table of this section, with the asserted steps
nvcc -arch=sm_100 -O2 -cubin -o f.cubin cuda/leetgpu/gemm/gemm_method_0_fixed.cu
cuobjdump -sass f.cubin | grep -E "STS|LDS|FFMA|LDL|STL"  # the SASS facts of 54.3, 54.6 and 54.8
```

### 54.11 New terms and caveats

| Term | Meaning |
|---|---|
| row step / column step | moving the first / second argument of `SM_A(row, col)` or `SM_B(row, col)` by one: +128 bytes / +2 bytes with 64-half rows |
| `half*` indexing | `pointer[index]` moves `index * 2` bytes for a `half` pointer; the unit of every index in the kernel is one half |
| byte offset (in `sm_mem`) | the distance of a cell from the start of dynamic shared memory; `sm_A` starts at 0 and `sm_B` at 8192 |
| unrolled loop variable | after `#pragma unroll` the loop variable is gone; each iteration's step is a constant in the instruction (`+0x80`) |

Caveats:

- The tables come from **one full 64 x 64 x 64 tile** and show the threads `tid 0` and `tid 9` only (the script asserts the
  step sizes for those two; the stores print the first two trips, the reads `k_inner < 3`, the C write all `rm`, `rn`
  of those threads). The formulas hold for every thread, but I did not assert them for all 64.
- The slow and zero-fill paths (sizes that are not multiples of 64) were not probed; by the code they use the same
  `SM_A` / `SM_B` indexing, so the same steps.
- The `vv` loop of lines 113, 123, 147 and 157 was not probed separately: on the full tile only the fast path
  runs, whose `v.x ... v.w` writes use the same `a_col + 0 .. 3` indexing.

---

## 55. Totally lost: is it correct that each lane (thread) processes one word (4 bytes), which is 2 halves?

You asked, for `gemm_method_0_fixed.cu`: is my understanding correct that each lane (thread) processes one word
(4 bytes), which is 2 halves (2 x 2 bytes)? This section answers with the instructions the compiler emits, the number
of bytes, halves and words that one lane handles in each of them (measured on the GPU), who owns each word, the code that
decides the width, a diagram and a flow chart.

### 55.1 The short answer

**No, not quite.** A word (4 bytes = 2 halves) is the width of one **bank slot** in shared memory. It is **not** the amount
of data that one lane handles. How much one lane handles depends on the instruction, and in this kernel it is 2, 8 or
16 bytes:

| Instruction | What one lane handles | In words |
|---|---|---|
| shared store of A (`STS.U16`) | 1 half = 2 bytes | **half a word** (two lanes share one word) |
| global load of A or B (`LDG.E.64`) | 4 halves = 8 bytes | 2 words |
| shared store of B (`STS.64`) | 4 halves = 8 bytes | 2 words |
| shared read of A or B (`LDS.128`) | 8 halves = 16 bytes | 4 words (several lanes read the same ones) |

So a lane is sometimes narrower than a word, sometimes exactly 2 words, sometimes 4 words. The right rule for bank
conflicts is not "one lane = one word", it is: **count the distinct words per bank across the whole warp**, whatever
the width of each lane is (sections 51 and 52).

### 55.2 Two different questions

| Question | Unit |
|---|---|
| How much data does **one lane** move in one instruction? | set by the instruction: 2, 8 or 16 bytes |
| How wide is **one bank slot** in shared memory? | always 1 word = 4 bytes |

A word is only how shared memory is sliced into banks (`word = byte / 4`, `bank = word % 32`, section 49.2). A lane's data
can be less than a word, exactly a word, or many words.

### 55.3 What the compiler emits (SASS)

`nvcc -arch=sm_100 -O2 -cubin`, then `cuobjdump -sass`, counting the global and shared memory instructions of
`gemm_method_0_fixed.cu` (the suffix is the width: `.U16` is 2 bytes, `.64` is 8 bytes, `.128` is 16 bytes, no suffix is
4 bytes):

```
    224 STS.U16
    160 LDG.E.U16
    128 LDS.128
     64 STG.E.U16
     32 STS.64
     32 LDG.E.64
     16 STS
```

What I could tie to the code (the same reading as sections 52.3 and 54.8):

- `LDG.E.64` = 32: the fast-path loads of `half4` (16 for A and 16 for B, one per trip).
- `STS.64` = 32: 16 stores of B, plus 16 predicated zero stores.
- `LDS.128` = 128: 64 values of `k_inner` x 2 matrices.
- `STG.E.U16` = 64: the C write, one half per store, 64 per thread (the 8 x 8 patch).
- `STS.U16` = 224, `STS` = 16 and `LDG.E.U16` = 160: the stores of A and the slow and zero-fill paths, and the loads of
  those paths (and of the old value of C). I did not split these by path.

### 55.4 What one lane handles: the measured table

`tiny1/lane_widths.py` takes the GPU-verified lane addresses of `bank_tables.py` (real constants, one full
64 x 64 x 64 tile, warp 0, first trip, `k_inner = 0`) and computes, for each instruction, the bytes, halves and words that
one lane touches, the number of distinct words of the warp, and how many lanes share one word:

| instruction (warp 0) | bytes per lane | halves per lane | words touched per lane | distinct words in the warp | lanes per word |
|---|---|---|---|---|---|
| global load A  (LDG.E.64, half4) | 8 | 4 | 2 | 64 | 1..1 |
| global load B  (LDG.E.64, half4) | 8 | 4 | 2 | 64 | 1..1 |
| shared store A (STS.U16, one vv) | 2 | 1 | 1 | 16 | 2..2 |
| shared store B (STS.64) | 8 | 4 | 2 | 64 | 1..1 |
| shared read A  (LDS.128) | 16 | 8 | 4 | 16 | 8..8 |
| shared read B  (LDS.128) | 16 | 8 | 4 | 32 | 4..4 |

Reading it:

- **A store (`STS.U16`)**: 1 half per lane, **2 lanes per word**. The warp touches only 16 words with 32 lanes.
- **B store (`STS.64`)**: 4 halves = 2 words per lane, **1 lane per word**. The warp touches 64 words.
- **Reads (`LDS.128`)**: 8 halves = 4 words per lane, and **8 lanes (A) or 4 lanes (B) per word**: many lanes read the same
  words on purpose (the broadcast of sections 25 and 29).
- **Global loads (`LDG.E.64`)**: 4 halves = 2 words per lane, 1 lane per word, lanes side by side.

### 55.5 Who owns each word

All of this is printed by the script, nothing is typed in.

**A store (`STS.U16`): a lane touches half a word, and two lanes share one word.**

```
  word     0: lane 0 (bytes 0..1 of the word); lane 16 (bytes 2..3 of the word)
  word   128: lane 1 (bytes 0..1 of the word); lane 17 (bytes 2..3 of the word)
  word   256: lane 2 (bytes 0..1 of the word); lane 18 (bytes 2..3 of the word)
```

```
          word 0 (4 bytes)
      +-------------+-------------+
      | half 0      | half 1      |
      | lane 0      | lane 16     |      <- two lanes, one word (the "merge" of section 51)
      +-------------+-------------+
```

**B store (`STS.64`): one lane writes 2 whole words, nobody shares.**

```
  word     0: lane 0 (bytes 0..3 of the word)
  word     1: lane 0 (bytes 0..3 of the word)
  word     2: lane 1 (bytes 0..3 of the word)
  word     3: lane 1 (bytes 0..3 of the word)
  word    32: lane 16 (bytes 0..3 of the word)
```

```
  | word 0 | word 1 | word 2 | word 3 | ...
  |<- lane 0 ->|<- lane 1 ->|  ...              (each lane = 8 bytes = 2 words = 4 halves)
  word 32 belongs to lane 16: the next row, one lap of the banks later
```

**A read (`LDS.128`): one lane reads 4 words, and 8 lanes read the same ones** (the lanes with the same `ty` want the
same 16 bytes):

```
  word     0: lane 0 (bytes 0..3 of the word); lane 1 (bytes 0..3 of the word); ... 8 lanes in total
  word     1: lane 0 (bytes 0..3 of the word); lane 1 (bytes 0..3 of the word); ... 8 lanes in total
  word     4: lane 8 (bytes 0..3 of the word); lane 9 (bytes 0..3 of the word); ... 8 lanes in total
```

**B read (`LDS.128`):** the same 4 words per lane, shared by 4 lanes (the four `ty` values):

```
  word     0: lane 0 (bytes 0..3 of the word); lane 8 (bytes 0..3 of the word); ... 4 lanes in total
  word     1: lane 0 (bytes 0..3 of the word); lane 8 (bytes 0..3 of the word); ... 4 lanes in total
  word     4: lane 1 (bytes 0..3 of the word); lane 9 (bytes 0..3 of the word); ... 4 lanes in total
```

**Global load of A (`LDG.E.64`):** one lane gets one `half4` = 8 bytes = 2 words, and the lanes are contiguous (these are
words of the A matrix in global memory, counted from the first byte of the loaded tile row):

```
  word     0: lane 0 (bytes 0..3 of the word)
  word     1: lane 0 (bytes 0..3 of the word)
  word     2: lane 1 (bytes 0..3 of the word)
  word     3: lane 1 (bytes 0..3 of the word)
  word    32: lane 16 (bytes 0..3 of the word)
```

### 55.6 Where the code decides the width

```cpp
half4_t v = load_half4(gptr);                 // a half4 = 4 halves = 8 bytes   -> one LDG.E.64   (line 105 / 140)
SM_A(a_col + 0, a_row) = v.x;  ...            // 4 halves, 128 bytes apart      -> 4 x STS.U16    (A, lines 108-111)
SM_B(b_row, b_col + 0) = v.x;  ...            // 4 halves, adjacent             -> 1 x STS.64     (B, lines 142-145)
reg_a[rm] = SM_A(k_inner, ty*8 + rm);         // 8 adjacent halves              -> 1 x LDS.128    (lines 167-171)
```

The width is not a property of the lane. It comes from the layout of the data: the compiler merges neighbouring halves
into one wide instruction only when they are adjacent (section 54: a column step is 2 bytes, a row step is 128 bytes).
B's four halves are neighbours, so they become one 8-byte store. A's four halves are a row apart, so they stay four
2-byte stores. A `half4` (8 bytes) is the unit the code loads from global memory, not a word.

### 55.7 Flow chart

```
 one lane, one memory instruction
            |
   how many ADJACENT halves does this lane handle at once?
            |
   +--------+----------+-----------+
   |        |          |           |
   1 half   4 halves   8 halves    (the compiler picks the widest instruction that fits)
   |        |          |
 STS.U16  STS.64 /   LDS.128
 (2 B)    LDG.E.64   (16 B)
          (8 B)
   |        |          |
 1/2 word  2 words    4 words      <- words touched per lane
   |        |          |
 2 lanes    1 lane    several lanes read the same words (broadcast)
 per word   per word
   |        |          |
 (merge)    (clean)   (free, same word)
```

### 55.8 What this changes in the bank-conflict story

- **A store:** the lanes are narrower than a word, so two lanes fit in one word. That is why the 32 lanes are only 16
  slots (section 51).
- **B store:** one lane covers 2 words, the 32 lanes cover 64 words, which needs at least 2 passes; the instruction takes
  exactly 2, so it is conflict-free (section 52).
- **Reads:** one lane covers 4 words and the lanes overlap on purpose (broadcast), which costs nothing extra.

### 55.9 How to re-run it

```
python3 cuda/leetgpu/gemm/tiny1/lane_widths.py                       # GPU: the table and the owner lists of 55.4 and 55.5
nvcc -arch=sm_100 -O2 -cubin -o f.cubin cuda/leetgpu/gemm/gemm_method_0_fixed.cu
cuobjdump -sass f.cubin | grep -oE " (LDG|STG|LDS|STS)[.A-Z0-9]*" | sort | uniq -c    # the counts of 55.3
```

### 55.10 New terms and caveats

| Term | Meaning |
|---|---|
| lane width | the bytes one lane moves in one instruction (2, 8 or 16 here); set by the instruction, not by the hardware word |
| words touched per lane | how many 4-byte words one lane's bytes fall into (half a word counts as 1) |
| lanes per word | how many lanes of the warp touch the same word in one instruction (2 for the A store, 1 for the B store, 8 or 4 for the reads) |
| owner of a word | the lane (and the bytes inside the word) that writes it; for reads, the lanes that read it |

Caveats:

- The table is for **one full 64 x 64 x 64 tile**, **warp 0**, the first trip of the store and load loops and
  `k_inner = 0`. Warp 1 and the other trips have the same widths (the addresses shift by whole rows, section 52.5).
- The C write (`STG.E.U16`, 2 bytes per lane per store) is listed from the SASS only; I did not build an owner list for it.
- The counts of `STS.U16`, `STS` and `LDG.E.U16` were not split by path (section 55.3).

---

## 56. Totally lost: what is the unit of BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, THREAD_SIZE_M and THREAD_SIZE_N (64 bytes, 64 halves or 64 words)?

You asked, for `gemm_method_0_fixed.cu`, what the unit of the five constants of lines 8 to 12 is: 64 bytes, 64 halves or
64 words. This section answers with the code, every conversion measured by a small host program that includes the real
kernel file (`tiny1/units_check.cu`), examples, a diagram and a flow chart.

### 56.1 The short answer

The unit is **matrix elements**, and in memory one element is one `half`. So `64` means **64 halves**: 64 rows of C and A,
64 columns of C and B, or 64 steps along K. It is not 64 bytes and not 64 words. Bytes and words only appear when you
convert (`x 2` for bytes, `/ 4` for words), and the conversions are printed in section 56.4.

### 56.2 The five constants and what they count

```cpp
const int BLOCK_SIZE_M = 64;   // line 8:  rows of C (and of A) that ONE BLOCK computes
const int BLOCK_SIZE_N = 64;   // line 9:  columns of C (and of B) that one block computes
const int BLOCK_SIZE_K = 64;   // line 10: how many k values one CHUNK covers (columns of A / rows of B)
const int THREAD_SIZE_M = 8;   // line 11: rows of C that ONE THREAD computes
const int THREAD_SIZE_N = 8;   // line 12: columns of C that one thread computes
```

| Constant | Counts | Unit |
|---|---|---|
| `BLOCK_SIZE_M` = 64 | rows of the C tile (and of A) per block | elements |
| `BLOCK_SIZE_N` = 64 | columns of the C tile (and of B) per block | elements |
| `BLOCK_SIZE_K` = 64 | the k slice per chunk | elements |
| `THREAD_SIZE_M` = 8 | rows of C per thread | elements |
| `THREAD_SIZE_N` = 8 | columns of C per thread | elements |

None of them is a thread count or a byte count. The thread counts are **derived** from them:

```cpp
const int thread_blocks_m = BLOCK_SIZE_M / THREAD_SIZE_M;   // line 36: 64/8 = 8   (threads along M)
const int thread_blocks_n = BLOCK_SIZE_N / THREAD_SIZE_N;   // line 37: 64/8 = 8   (threads along N)
const int thread_nums = thread_blocks_m * thread_blocks_n;  // line 39: 8*8 = 64 threads = 2 warps
```

Two kinds of "8" must not be mixed up: `THREAD_SIZE_M = 8` is 8 **elements** per thread, `thread_blocks_m = 8` is 8
**threads**. They are equal here by accident.

### 56.3 What one element is, and where the storage type changes

```
global memory    A, B, C        : half  = 2 bytes per element
shared memory    sm_A, sm_B     : half  = 2 bytes per element
registers        sum[8][8], reg_a[8], reg_b[8] : float = 4 bytes per element
```

So the 8 x 8 patch is 64 elements; in the registers it takes 64 x 4 = 256 bytes, while the memory it is computed from
and written to uses halves. The constant itself never changes unit; only the storage type of each element changes.

### 56.4 All the conversions, measured

Output of `tiny1/units_check.cu` (it includes `gemm_method_0_fixed.cu` unchanged and prints each quantity):

```
sizeof(half) = 2 bytes, sizeof(float) = 4 bytes, one bank word = 4 bytes

constants (all are COUNTS OF ELEMENTS): BM=64 BN=64 BK=64 TM=8 TN=8

--- per block (elements -> bytes -> words) ---
  C tile of one block : 64 x 64 =  4096 elements (halves) =   8192 bytes
  A tile per chunk    : 64 x 64 =  4096 halves =   8192 bytes =  2048 words
  B tile per chunk    : 64 x 64 =  4096 halves =   8192 bytes =  2048 words
  one shared row      : 64 halves = 128 bytes = 32 words (= the 32 banks, once)
  shared_bytes (solve): BK*(BM+BN)*sizeof(half) = 64*(64+64)*2 = 16384 bytes

--- per thread ---
  threads per block   : (BM/TM) * (BN/TN) = (64/8)*(64/8) = 64 threads = 2 warps
  C patch per thread  : 8 x 8 = 64 elements; in registers as float: 256 bytes
  reg_a + reg_b       : 8 + 8 floats
  FMAs per chunk      : BK * TM * TN = 64 * 8 * 8 = 4096 per thread

--- the same constants for different problem sizes ---
  M=  64 N=  64 K=  64 -> blockDim=(8,8)=64 threads, gridDim=(1,1)=1 blocks, k-chunks=1
  M=   4 N=   8 K=   8 -> blockDim=(8,8)=64 threads, gridDim=(1,1)=1 blocks, k-chunks=1
  M= 130 N= 200 K= 300 -> blockDim=(8,8)=64 threads, gridDim=(4,3)=12 blocks, k-chunks=5
  M=1000 N= 500 K= 300 -> blockDim=(8,8)=64 threads, gridDim=(8,16)=128 blocks, k-chunks=5

--- what the compiler made of the per-thread arrays (cudaFuncGetAttributes) ---
  registers per thread = 172, local memory = 0 bytes, static shared = 0 bytes
  (sum[8][8] + reg_a[8] + reg_b[8] = 80 floats = 80 registers at least)
```

The only place where bytes enter the source code is `solve()`:

```cpp
size_t shared_bytes = (size_t)BS_K * ((size_t)BS_M + (size_t)BS_N) * sizeof(half);   // 64*128*2 = 16384 bytes
```

Everywhere else the code indexes in halves (`half*` pointer arithmetic: `sm_A_matrix[row_k * 64 + col_m]`, section 54).

### 56.5 Examples: reading the constants as elements

**Which part of C does block `(bx = 1, by = 2)` own?** Element coordinates, from the formulas of lines 194 and 199
(formulas, not a GPU probe for this block):

```
rows    = by * BLOCK_SIZE_M .. +63 = 2*64 .. 2*64+63 = 128..191      (64 elements)
columns = bx * BLOCK_SIZE_N .. +63 = 1*64 .. 1*64+63 =  64..127      (64 elements)
```

**Which 8 x 8 patch does thread `(tx = 3, ty = 5)` own?**

```
rows    = by*64 + ty*8 .. +7 = 128 + 40 .. 128 + 47 = 168..175       (8 elements)
columns = bx*64 + tx*8 .. +7 =  64 + 24 ..  64 + 31 =  88..95        (8 elements)
```

**Which k values does the chunk `bk = 128` cover?** `bk .. bk+63` = k 128..191 (64 elements): the columns 128..191 of A and
the rows 128..191 of B.

The C tile of one block, in elements:

```
        64 elements (BLOCK_SIZE_N) --------------------->
   +---+---+---+---+---+---+---+---+
   |t0 |t1 |t2 | . | . | . | . |t7 |   each cell = one THREAD's patch
   +---+---+---+---+---+---+---+---+   = THREAD_SIZE_M x THREAD_SIZE_N
   |t8 |   |   |                       = 8 x 8 = 64 elements
   +---+---+                           
   | . |                         64 elements (BLOCK_SIZE_M)
   | . |                          = 8 patches x 8 elements
   +---+---+---+---+---+---+---+---+
   |t56|   |   |   |   |   |   |t63|    8 x 8 patches = 64 threads
   +---+---+---+---+---+---+---+---+
```

The same constants for different problem sizes (the four lines under "the same constants for different problem sizes"
in the output above): the constants stay, the grid changes. The number of blocks comes from `DIV_UP(N, 64)` and `DIV_UP(M, 64)` (tiles of 64 elements), the number of
chunks from `DIV_UP(K, 64)`.

### 56.6 Why 64 halves is also 128 bytes and 32 words, and why that matters

```
64 halves  x 2 bytes = 128 bytes   x  (1 word / 4 bytes)  =  32 words  =  exactly one lap of the 32 banks
```

This is a coincidence of the numbers, not another unit. A shared row has 64 halves = 128 bytes = 32 words, so one row is
exactly one lap of the banks. That is why the A^T store conflicts (sections 51 and 52). With a row of 65 halves (the
padding fix of section 49.9) the rows no longer line up with the bank period.

### 56.7 Flow chart: from a constant to a quantity

```
 BLOCK_SIZE_M/N/K, THREAD_SIZE_M/N      <- always: a COUNT OF ELEMENTS (matrix entries)
                  |
     +------------+--------------+------------------+
     |                           |                  |
 divide by each other       multiply together    multiply by the element size
 (BM/TM, BN/TN)             (BM*BK, TM*TN)       (sizeof(half) = 2, sizeof(float) = 4)
     |                           |                  |
 THREADS in a block          ELEMENTS in a tile   BYTES  (8192 per tile, 16384 shared)
 (8 x 8 = 64 threads)        (4096 per tile,      |
                              64 per thread)      divide by 4 -> WORDS  (bank math only)
```

### 56.8 Other places where the 64 shows up

- `ldg_a_num = BM*BK / thread_nums / 4` = 16: the `/ 4` counts how many `half4` loads (4 halves each) one thread needs, so
  that "4" is in halves too.
- `A_TILE_ROW_STRIDE = BM / ldg_a_num` = 4 is a number of rows.
- The loops `i += A_TILE_ROW_STRIDE`, `bk += BLOCK_SIZE_K` and `k_inner < BLOCK_SIZE_K` all step in elements.
- The compiled kernel uses 172 registers per thread and 0 bytes of local memory (printed above). `sum[8][8]`, `reg_a` and
  `reg_b` are 80 floats, so about 92 of the 172 registers are addresses and loop state; I did not break those down.

### 56.9 How to re-run it

```
nvcc -arch=sm_100 -O2 -o units_check cuda/leetgpu/gemm/tiny1/units_check.cu && ./units_check
```

### 56.10 New terms and caveats

| Term | Meaning |
|---|---|
| element | one entry of a matrix; the unit of the five tile constants; one `half` in global and shared memory, one `float` in the accumulator registers |
| tile | a block of elements handled together: the C tile of a block is 64 x 64 elements, the A tile of a chunk is 64 x 64 |
| patch | the part of the C tile one thread owns: 8 x 8 elements |
| chunk | one pass of the `bk` loop: a slice of `BLOCK_SIZE_K` = 64 values of k |

Caveats:

- The rows, columns and patch of the examples in 56.5 come from the formulas of the kernel; the program of 56.4 prints the
  sizes, the grid and the register count, not those coordinates.
- The register count (172) is the compiler's result for `sm_100` with `-O2`; other settings can differ.


---

## 57. Totally lost: from which piece of code does it follow that two lanes access the same word (Table A3)?

You asked, about Table A3 of section 52.5 (lanes grouped by bank, then word: `0, 16` in word 0, `1, 17` in word 128, ...): from
which piece of code does the logic come that exactly these two lanes access the same word? This section traces the real
expressions of `gemm_method_0_fixed.cu` line by line (`tiny1/same_word_trace.py`), checks the result against the GPU,
tests every pair of lanes, and shows what would change if the code were different.

### 57.1 The short answer

There is **no line that says "these two lanes share a word"**. The C++ source never mentions words. The sharing is a
consequence of **six lines working together** (lines 44, 45, 91, 93/95, 108 and 62-64) and of the hardware rule
`word = byte_address / 4`:

- lanes `c` and `c + 16` get the **same column slot** (line 44) but **adjacent tile rows** (line 45);
- the transposed store (line 108 with lines 62-64) turns that into **two adjacent halves of one row** of `sm_A`;
- the row start is **even** (line 91 steps `i` by 4), so the two halves are the two halves of **one** 4-byte word.

### 57.2 The six lines

```cpp
int A_TILE_COL = (tid % (BLOCK_SIZE_K / 4)) * 4;     // line 44:  (tid % 16) * 4   -> the lane's column slot
int A_TILE_ROW = tid / (BLOCK_SIZE_K / 4);           // line 45:  tid / 16         -> lanes 0..15 get 0, lanes 16..31 get 1
...
for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) {   // line 91: i = 0, 4, 8, ... (always EVEN)
    int a_row = i + A_TILE_ROW;                               // line 93
    int a_col = A_TILE_COL;                                   // line 95
    ...
    SM_A(a_col + 0, a_row) = v.x;                             // line 108
}
auto SM_A = [&](int row_k, int col_m)->half& { return sm_A_matrix[(size_t)row_k * BLOCK_SIZE_M + col_m]; };   // lines 62-64
```

### 57.3 Step by step: three pairs of lanes

Warp 0, trip `i = 0`, `vv = 0`. Every expression is evaluated by the script with the formula of the line named in the
first column, and the final half index of every lane is **asserted equal to the one the GPU probe printed**:

```
lanes 0 and 16:
  where              expression                                     lane 0   lane 16 
  line 44            A_TILE_COL = (tid % 16) * 4                    0        0       
  line 45            A_TILE_ROW = tid / 16                          0        1       
  line 93            a_row = i + A_TILE_ROW                         0        1       
  line 95            a_col = A_TILE_COL                             0        0       
  line 108           SM_A(a_col + vv, a_row): k = a_col + vv        0        0       
  line 108                                     m = a_row            0        1       
  lines 62-64        half index = k * 64 + m                        0        1       
  (half = 2 bytes)   byte offset = idx * 2                          0        2       
  (word = 4 bytes)   word = byte / 4                                0        0       
  (word = 4 bytes)   byte inside the word = byte % 4                0        2       
  -> same word? True   (bytes 0..1 and 2..3 of word 0)

lanes 1 and 17:
  where              expression                                     lane 1   lane 17 
  line 44            A_TILE_COL = (tid % 16) * 4                    4        4       
  line 45            A_TILE_ROW = tid / 16                          0        1       
  line 93            a_row = i + A_TILE_ROW                         0        1       
  line 95            a_col = A_TILE_COL                             4        4       
  line 108           SM_A(a_col + vv, a_row): k = a_col + vv        4        4       
  line 108                                     m = a_row            0        1       
  lines 62-64        half index = k * 64 + m                        256      257     
  (half = 2 bytes)   byte offset = idx * 2                          512      514     
  (word = 4 bytes)   word = byte / 4                                128      128     
  (word = 4 bytes)   byte inside the word = byte % 4                0        2       
  -> same word? True   (bytes 0..1 and 2..3 of word 128)

lanes 5 and 21:
  where              expression                                     lane 5   lane 21 
  line 44            A_TILE_COL = (tid % 16) * 4                    20       20      
  line 45            A_TILE_ROW = tid / 16                          0        1       
  line 93            a_row = i + A_TILE_ROW                         0        1       
  line 95            a_col = A_TILE_COL                             20       20      
  line 108           SM_A(a_col + vv, a_row): k = a_col + vv        20       20      
  line 108                                     m = a_row            0        1       
  lines 62-64        half index = k * 64 + m                        1280     1281    
  (half = 2 bytes)   byte offset = idx * 2                          2560     2562    
  (word = 4 bytes)   word = byte / 4                                640      640     
  (word = 4 bytes)   byte inside the word = byte % 4                0        2       
  -> same word? True   (bytes 0..1 and 2..3 of word 640)
```

For lanes 0 and 16 in words:

| Where | Expression | Lane 0 | Lane 16 |
|---|---|---|---|
| line 44 | `A_TILE_COL = (tid % 16) * 4` | 0 | **0** (same) |
| line 45 | `A_TILE_ROW = tid / 16` | 0 | **1** (differs by 1) |
| line 93 | `a_row = i + A_TILE_ROW` | 0 | 1 |
| line 108 | `k = a_col + vv`, `m = a_row` | k 0, m 0 | k 0, m 1 |
| lines 62-64 | half index = `k * 64 + m` | 0 | 1 |
| (half = 2 bytes) | byte offset = `idx * 2` | 0 | 2 |
| (word = 4 bytes) | **word = byte / 4** | **0** | **0** |
| (word = 4 bytes) | byte inside the word = `byte % 4` | 0 | 2 |

Both lanes have the same `k` and `m` values that differ by one. That puts them on adjacent halves of one row: bytes 0..1 and
bytes 2..3 of word 0.

### 57.4 The rule, and what each condition does

```
word = (k*64 + m) / 2 = k*32 + m/2         (integer division; a row of 64 halves is exactly 32 words)

two lanes share a word  <=>  same k  AND  same m/2

 same k    <=> same (tid % 16)            (line 44; vv is the same inside one instruction)
 same m/2  <=> m differs by exactly 1 AND the smaller one is even
               m = i + tid/16   (lines 45, 93)
               i is a multiple of 4 (line 91, stride 4), so i is even
               tid/16 is 0 and 1 (warp 0), or 2 and 3 (warp 1)  ->  m, m+1 with m even
```

### 57.5 Brute force: every pair of lanes

The script tests **every pair of lanes** of both warps, for all 16 trips and all four `vv`:

```
pairs of lanes (lane numbers inside a warp) that ever share a word: 16
they are exactly (c, c+16) for c = 0..15, with A_TILE_ROW differing by 1 and the same k: True
```

So the pairs that share a word are exactly `(c, c+16)` for `c = 0..15` (lane numbers inside a warp; in warp 1 they are the
threads `32+c` and `48+c`). No other pair ever shares one. These 16 pairs are the 16 rows of Table A3.

### 57.6 Which code decisions make it happen

Three decisions in the code are all required:

| Decision | Code | If it were different |
|---|---|---|
| The A tile is stored **transposed**: `k` is the row, `m` is the column | line 108 + lines 62-64 | with a row-major `[m][k]` layout, lane 0 and lane 16 would be in words 0 and 32, so they would not share |
| Lanes 0..15 and 16..31 are **adjacent tile rows** | line 45: `tid / 16` | other row assignments would not give `m` and `m+1` |
| `i` is **even** | line 91: `i += A_TILE_ROW_STRIDE` (stride 4) | if `i` started at an odd number, `m` would be 1 and 2: different words |

The script evaluates the two hypothetical variants with the same formulas (formulas only, not GPU runs):

```
  i = 0 (real, even)                : lane 0 -> half    0 word   0 | lane 16 -> half    1 word   0 | same word: True
  i = 1 (hypothetical odd start)    : lane 0 -> half    1 word   0 | lane 16 -> half    2 word   1 | same word: False
  non-transposed [m][k] layout (hyp.): lane 0 -> word   0 | lane 16 -> word  32 | same word: False
```

So the two lanes share a word through three coincidences: the transposed layout, adjacent tile rows and an even starting row.
The pairing is robust in this kernel, but it would not survive an odd offset or a row-major layout.

### 57.7 Diagram

```
 sm_A row k=0 (the same row for lane 0 and lane 16, because a_col is the same):

   half index:   0      1      2      3     ...
                +------+------+------+------+
                | m=0  | m=1  | m=2  | m=3  | ...        <- column m = a_row
                +------+------+------+------+
                 lane0  lane16  (lanes 0..15 have i+0, lanes 16..31 have i+1)
                \_____ word 0 ____/\__ word 1 __/
                 bytes 0..3          bytes 4..7

   lane 0  : tid%16=0, tid/16=0 -> k=0, m=0 -> half 0 -> bytes 0..1 of word 0
   lane 16 : tid%16=0, tid/16=1 -> k=0, m=1 -> half 1 -> bytes 2..3 of word 0   <- the same word
```

### 57.8 Flow chart: from the source to "same word"

```
  lane A, lane B  (tid, tid')
          |
  line 44: a_col = (tid % 16)*4      same value?  (tid % 16 == tid' % 16)
          |  no -> different k -> different word (a row apart = 32 words per k)
          |  yes
  line 45 + 93: m = i + tid/16
          |
  do the m values differ by exactly 1, with the smaller one even?
          |  no  -> different word
          |  yes
  lines 62-64: index = k*64 + m   ->   word = index / 2 = k*32 + m/2
          |
  m/2 is the same for both  ->  SAME WORD
  (bytes 0..1 for one lane, bytes 2..3 for the other)
          |
  => lanes (c, c+16) for c = 0..15   =   the pairs of Table A3:  (0,16)  (1,17)  (2,18) ...
```

### 57.9 How this connects to the bank conflict

Table A3 is this rule applied to all 32 lanes of warp 0. Each row of the table is one `k` (one `c`), and the lanes column
lists the pair `c` and `c + 16`. All 16 words are in bank 0 because the row is exactly one lap of the banks (section 51.5),
so 16 words in one bank is the 16-way conflict. The sharing of a word is what keeps it from being 32-way (section 51.8).

### 57.10 How to re-run it

```
python3 cuda/leetgpu/gemm/tiny1/same_word_trace.py        # GPU: the trace of 57.3, the brute force of 57.5, the variants of 57.6
```

### 57.11 New terms and caveats

| Term | Meaning |
|---|---|
| column slot | the value `(tid % 16) * 4`: which group of 4 consecutive columns of the A tile a lane loads (line 44) |
| tile row of a lane | the value `tid / 16` (line 45): lanes 0..15 are one tile row, lanes 16..31 the next |
| trace | evaluating the expressions of the source lines one after the other for chosen lanes |

Caveats:

- The line-by-line trace is a **model** (the formulas of the source lines); its only GPU check is the final half index, which
  the script asserts equal to the probe of `bank_tables.py` for the lanes it traces. The pair scan of 57.5 uses the model alone.
- The two variants of 57.6 are hypothetical code, evaluated with formulas; I did not compile or run them.
- Everything is for the real constants (64 / 64 / 64, patch 8 x 8) and the fast path.

---

## 58. Totally lost: which unit do the values of Table A2 use (byte, half, word, or something else)?

You asked, about Table A2 of section 52.5 (the shared stores of warp 0, trip 0): which unit do its values use, for example
`a_col = k0` = 0, 4, 8, 12, ... and the `half idx` of `vv = 0` = 0, 256, 512, 768, ...: bytes, halves, words, or something
else? This section gives the unit of every column, shows all the units side by side for the same lanes (checked against the
GPU), explains why elements and halves look like different units, and ends with a flow chart.

### 58.1 The short answer

Table A2 uses **several different units, one per column**:

- `a_col = k0` (0, 4, 8, 12) and `a_row = m` are in **elements** (coordinates in the A tile; one element is one `half`).
- The `half idx` columns (0, 256, 512, 768, and `vv = 1, 2, 3`) are in **halves**: the position in the `half` array
  `sm_A_matrix[...]`, counted from its start. They are **not bytes**: 256 halves = 512 bytes.
- The `word` column (0, 128, 256, 384) is in **words**: `half idx / 2`.
- The `bank` column is a **label from 0 to 31**, not a size.

The table has no bytes column; section 58.4 adds it so that the conversion is complete.

### 58.2 The unit of every column

| Column | Example | Unit | What it is |
|---|---|---|---|
| `tid`, `lane` | 0, 1, 2, 3 | none (a thread number) | which thread |
| `a_row = m` | 0 or 1 | **elements** | a row index in the A tile (becomes the column of `sm_A`) |
| `a_col = k0` | 0, 4, 8, 12 | **elements** | a column index in the A tile = the k value (becomes the row of `sm_A`) |
| `writes shared`, `SM_A(0..3, 0)` | | elements | `(row k, column m)` coordinates, also in elements |
| `half idx vv=0` | 0, 256, 512, 768 | **halves** | position in the `half` array, counted from the start of `sm_A` |
| `vv=1`, `vv=2`, `vv=3` | 64, 128, 192 | **halves** | the same half index for the next `vv` |
| `word vv=0` | 0, 128, 256, 384 | **words** | `half idx / 2`, the number of the 4-byte slot |
| `bank (all vv)` | 0 | a number from 0 to 31 | `word % 32`, not a memory size |

### 58.3 Why elements and halves look like different units (they are not)

`a_col`, `a_row` and the half index all count halves, because every matrix element is one `half`. The difference is what they
index:

- `a_col` and `a_row` are **coordinates** in a 2-D tile: column 4, row 0.
- `half idx` is a **flat position** in the 1-D `half` array: `k*64 + m`.

```cpp
sm_A_matrix[(size_t)row_k * BLOCK_SIZE_M + col_m]      // lines 62-64: coordinates (k, m) -> flat half index
```

Take lane 1: `k0 = 4`, `m = 0`, so the half index is `4*64 + 0 = 256`. Here 4 means "column 4" and 256 means "the 256th half
in the array". Section 56 gives the unit of the tile constants (elements); section 54 gives the byte steps of `half*` indexing.

### 58.4 All the units side by side

Warp 0, trip 0, `vv = 0`. The half index of every lane is asserted equal to the value the GPU probe printed
(`tiny1/units_in_table.py`):

| tid (thread number) | a_row = m (ELEMENTS, tile row) | a_col = k0 (ELEMENTS, tile column) | half idx (HALVES from start of sm_A) | = byte offset (BYTES) | = word (WORDS) | bank (number 0..31) |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 4 | 256 | 512 | 128 | 0 |
| 2 | 0 | 8 | 512 | 1024 | 256 | 0 |
| 3 | 0 | 12 | 768 | 1536 | 384 | 0 |
| 15 | 0 | 60 | 3840 | 7680 | 1920 | 0 |
| 16 | 1 | 0 | 1 | 2 | 0 | 0 |
| 17 | 1 | 4 | 257 | 514 | 128 | 0 |
| 31 | 1 | 60 | 3841 | 7682 | 1920 | 0 |

The conversions are always:

```
half idx  x 2  = byte offset          (a half is 2 bytes)
half idx  / 2  = word                 (a word is 2 halves)   [= byte offset / 4]
word      % 32 = bank
```

### 58.5 The four `vv` columns of one lane

The four `vv` columns are four separate warp instructions of one thread (sections 54.3 and 54.5). For lane 1 (`k0 = 4`, `m = 0`),
in all four units:

| vv (count) | row k = k0 + vv (ELEMENTS) | half idx (HALVES) | byte offset (BYTES) | word (WORDS) | bank |
|---|---|---|---|---|---|
| 0 | 4 | 256 | 512 | 128 | 0 |
| 1 | 5 | 320 | 640 | 160 | 0 |
| 2 | 6 | 384 | 768 | 192 | 0 |
| 3 | 7 | 448 | 896 | 224 | 0 |

Each `vv` step is +64 halves = +128 bytes = +32 words. That is exactly one lap of the 32 banks, so the bank does not change; this
is what the column "bank (all vv)" of Table A2 means (the script asserts that the bank is the same for the four `vv`).

### 58.6 How to read the lane steps of the table

```
a_col goes 0 -> 4 -> 8 -> 12      (+4 ELEMENTS: each lane loads 4 consecutive columns)
half idx goes 0 -> 256 -> 512     (+256 HALVES = +512 BYTES = +128 WORDS)
```

Why does a step of 4 columns become 256 halves? `a_col` becomes the row `k` of `sm_A`, and each row is 64 halves long, so
4 rows x 64 halves = 256 halves. This is the transposed store: the lane step lands on the row axis (the script asserts this step
between lane 0 and lane 1). 128 words are 4 laps of the 32 banks, which is why all the lanes land in the same bank
(section 51.5).

### 58.7 Flow chart: from a column to a bank

```
 a_col = k0, a_row = m          (ELEMENTS: coordinates in the A tile)
            |
 SM_A(k, m) = sm_A[k*64 + m]    (lines 62-64)
            |
 half idx = k*64 + m            (HALVES: flat position in the half array)
            |
        +---+-----------------+
        |                     |
   x 2 bytes per half     / 2 halves per word
        |                     |
   byte offset (BYTES)    word (WORDS)
                              |
                         word % 32
                              |
                       bank (0..31, just a label)
```

So the table is the same location written in different units, from left to right: coordinates in elements, then the position in
halves, then the word, then the bank number.

### 58.8 How to re-run it

```
python3 cuda/leetgpu/gemm/tiny1/units_in_table.py      # GPU: the tables of 58.4 and 58.5, with the asserted half indices
```

### 58.9 New terms and caveats

| Term | Meaning |
|---|---|
| coordinate | a position given as (row, column) in a tile, counted in elements |
| flat half index | the position in the one-dimensional `half` array: `row * 64 + column` |
| byte offset | the flat half index times 2 |
| word | the flat half index divided by 2 (equal to the byte offset divided by 4) |
| bank | the label `word % 32` (0 to 31); a label, not a quantity of memory |

Caveats:

- The byte column of 58.4 is not part of Table A2 of section 52.5; it is added here from the same half indices.
- The values are for the real constants (64 / 64 / 64, patch 8 x 8), warp 0, trip 0, and the lanes shown (0, 1, 2, 3, 15, 16, 17, 31);
  the other lanes follow the same formulas.

---

## 59. Totally lost: is it correct that a bank conflict needs (1) threads of the same warp, (2) the same bank, (3) the same instruction cycle, (4) different addresses in the same bank?

You asked whether your four conditions for a bank conflict are correct. The answer, tested with a model table and a GPU
benchmark: conditions 1 and 2 are right; condition 3 should say "same warp instruction" (and active lanes) and not "same
cycle"; condition 4 should say different **words**, not different addresses; and even with all four, you also have to
compare the number of passes with the minimum (section 60).

### 59.1 The short answer

Your four conditions are **necessary, but not exactly right, and not sufficient**:

| # | Your wording | Verdict | The precise version |
|---|---|---|---|
| 1 | threads from the same warp | **correct** | the lanes of **one warp**; two different warps never conflict with each other in the bank sense |
| 2 | threads access the same bank | **correct** | the same bank (`word % 32`) |
| 3 | threads access back in the same instruction cycle | **imprecise** | the same **warp instruction** (one load or store executed by the warp), and the lane must be **active** (not masked off). It is about the instruction, not the cycle: a conflict makes that one instruction take several cycles |
| 4 | threads access different addr in the same bank | **imprecise** | different **words** (4 bytes), not different addresses. Two different byte addresses inside one word do not conflict |

### 59.2 Why "different address" is wrong: it must be different words

Lane 0 writes bytes 0..1 and lane 16 writes bytes 2..3 of the A^T store (section 51). Those are different addresses, in the
same warp, the same instruction and the same bank. There is still no conflict, because they are the two halves of word 0:

```
 S2  lanes 0 and 16, word 0:  bytes differ, WORD is the same  ->  passes 1 / minimum 1  ->  no conflict
 S1  lanes 0 and 1, word 0 and word 32 (both bank 0)          ->  passes 2 / minimum 1  ->  CONFLICT
```

Rule: **same word = merge (writes) or broadcast (reads), free. Different words in one bank = serialized.**

### 59.3 Why "same instruction" matters in this kernel

In `gemm_method_0_fixed.cu` the A store runs 4 `STS.U16` per trip (`vv = 0..3`, section 54), and all of them hit bank 0. They are
four separate instructions, so each one is a 16-way conflict on its own, and they are not a 64-way conflict together:

```
 vv=0 instruction: words 0, 128, 256, ...      -> 16 passes
 vv=1 instruction: words 32, 160, 288, ...     -> 16 passes    (also bank 0, but a different instruction)
 if it were ONE instruction: 32 distinct words -> 32 passes     (it is not)
```

The GPU check (last line of the benchmark in 59.4): one lane storing to bank 0 in four successive instructions costs 4.50 cycles per
store, the same as a clean store. There is no extra penalty for the same bank across instructions.

### 59.4 "Active" matters: masked-off lanes do not count

`bank_conflict/bank/bench_conditions.cu` times the same kind of store with only some lanes active (the others are masked off, which
is what a predicated-off lane is). Every store of its loop uses a different word, shifted by multiples of 128 bytes, so the bank
pattern is unchanged (the method of `bench3.cu`; never store to the same address every time, section 51.12):

```
cycles per warp store instruction (model passes in brackets)

  clean, 32 lanes, 32 banks                       [1 pass ] :   4.50
  A^T real: 32 lanes, bank 0, 16 words, pairs     [16     ] :  31.97
  A^T pattern, only lanes 0..15 active (no pairs) [16     ] :  31.97
  A^T pattern, only lanes 0..7 active             [8      ] :  15.99
  A^T pattern, only lanes 0..3 active             [4      ] :   8.00
  pairs share a word, 16 different banks, 32 lanes[1      ] :   4.50
  4 lanes, same bank, 4 different words           [4      ] :   8.00
  4 lanes, 4 different banks                      [1      ] :   4.50
  1 lane (4 instructions, all to bank 0)          [1 each ] :   4.50
```

The A^T store with fewer active lanes (the cost follows the number of **distinct words**, not the number of lanes):

| Active lanes | Distinct words in bank 0 | Model passes | Measured cycles per store |
|---|---|---|---|
| 32 | 16 | 16 | 31.97 |
| 16 | 16 | 16 | 31.97 (no pairs left, still 16 words) |
| 8 | 8 | 8 | 15.99 |
| 4 | 4 | 4 | 8.00 |

32 lanes and 16 lanes cost the same: this is the "lanes versus words" rule of section 51, measured.

### 59.5 Why the four conditions are not sufficient

The same two lanes can be a conflict or not, depending on what the other lanes do (details in section 60):

```
 S7  B store (STS.64), all 32 lanes:  lane 0 -> words 0,1 and lane 16 -> words 32,33
     same warp, same bank, same instruction, different words   -> ALL FOUR conditions hold
     passes 2 / minimum 2                                      -> NO conflict
     (256 bytes need at least 2 passes of 128 bytes anyway)

 S8  the same two lanes, but only lanes 0 and 16 are active
     passes 2 / minimum 1                                      -> CONFLICT
     (4 words fit in one pass, but two of them share a bank)
```

What decides it is whether the instruction takes **more passes than the minimum** that its total number of words requires:
`passes > ceil(distinct words / 32)`. S7 was measured on the GPU earlier (the real B store sits at the best-case floor of 6.36
cycles, section 52.8); S8 was not measured.

### 59.6 The table of scenarios (model)

`tiny1/conflict_conditions.py` evaluates the word model on scenarios that break the conditions one by one:

| scenario | 1 same warp | 2 same bank | 3 same instruction | 4 different address | passes / minimum | result | why |
|---|---|---|---|---|---|---|---|
| S1 two lanes, word 0 and word 32 | yes | yes | yes | yes (different words) | 2 / 1 | **CONFLICT** | all four hold |
| S2 two lanes, the two halves of word 0 | yes | yes | yes | bytes differ, **word** is the same | 1 / 1 | **no conflict** | same word: merged, free |
| S3 two lanes, word 0 and word 1 | yes | **no** (banks 0, 1) | yes | yes | 1 / 1 | **no conflict** | different banks |
| S4 one lane, 2 instructions (word 0, then word 32) | yes | yes | **no** (two instructions) | yes | 1 / 1 | **no conflict** | each instruction alone is 1 pass; as ONE instruction it would be 2 |
| S5 two warps, one lane each (word 0 / word 32) | **no** (two warps) | yes | yes | yes | 1 / 1 | **no conflict** | each warp instruction alone is 1 pass |
| S6 A^T store, 32 lanes active | yes | yes | yes | yes | 16 / 1 | **CONFLICT** | pairs merge |
| S6 A^T store, 16 lanes active | yes | yes | yes | yes | 16 / 1 | **CONFLICT** | one lane per word |
| S6 A^T store, 8 lanes active | yes | yes | yes | yes | 8 / 1 | **CONFLICT** | one lane per word |
| S6 A^T store, 2 lanes active | yes | yes | yes | yes | 2 / 1 | **CONFLICT** | one lane per word |
| S7 B store STS.64, all 32 lanes (lane 0 and lane 16 hit bank 0) | yes | yes | yes | yes (words 0 and 32) | 2 / 2 | **no conflict** | all four hold, but 256 bytes need 2 passes anyway |
| S8 STS.64, only lanes 0 and 16 active | yes | yes | yes | yes (same words as S7) | 2 / 1 | **CONFLICT** | now 2 passes where 1 would do |

### 59.7 The corrected list

```
A shared-memory bank conflict happens when, inside ONE warp instruction,
  the ACTIVE lanes ask for DIFFERENT 4-byte WORDS that live in the SAME bank,
  and that makes the instruction take MORE passes than its total number of words needs
  (passes > ceil(distinct words / 32)).
Same word is free (merge for writes, broadcast for reads).
Different instructions, and different warps, do not conflict with each other.
```

### 59.8 Flow chart

```
 two lane requests of ONE warp instruction (both lanes active)?   no -> no conflict (other lane masked off,
          | yes                                                      or another instruction, or another warp)
          |
 same bank (word % 32)?                 no -> no conflict
          | yes
 same 4-byte WORD?                      yes -> no conflict (merge / broadcast)
          | no (different words, same bank)
          |
 count: passes = most distinct words in one bank
        minimum = ceil(distinct words / 32)
          |
 passes > minimum ?                     no  -> no conflict (e.g. STS.64 over 256 bytes: 2 / 2)
          | yes
        CONFLICT: the instruction takes `passes` passes instead of `minimum`
```

### 59.9 How to re-run it

```
python3 cuda/leetgpu/gemm/tiny1/conflict_conditions.py                                      # the table of 59.6 (CPU)
nvcc -arch=sm_100 -O2 -o bench_conditions cuda/leetgpu/gemm/bank_conflict/bank/bench_conditions.cu && ./bench_conditions   # 59.4
```

### 59.10 New terms and caveats

| Term | Meaning |
|---|---|
| warp instruction | one load or store executed by all active lanes of a warp together; the unit in which bank conflicts are counted |
| active lane | a lane that takes part in the instruction (not masked off by a branch or a predicate) |
| wasted passes | `passes - minimum`: the extra passes a conflict costs |

Caveats:

- The word model is one rule for all widths (the whole warp, distinct words per bank). It agrees with every calibration measured here
  (`bench3`, `bench128`, `bench_conditions`). It was not separated from the other common description of 64-bit and 128-bit
  accesses, which evaluates them per half-warp or quarter-warp; they agree on all the cases tested.
- The two-warps case (S5 in 59.6) is the definition of a bank conflict, not a measurement. Two warps issuing at the same time also
  share the throughput of the shared-memory unit, which is a different effect.
- The clean floor is 4.50 cycles in this benchmark and 4.14 in `bench3.cu` (the loop shape differs a little); the ratios are the same.
- S8 (two lanes alone in an `STS.64`) is a model result, not measured.


---

## 60. Totally lost: why is there NO conflict in S7 (B store, STS.64, all 32 lanes), and how are "passes" and "minimum" calculated?

You asked about the scenario S7 of section 59.5: the B store (`STS.64`), all 32 lanes, lane 0 on words 0 and 1 and lane 16 on words
32 and 33, same warp, same bank, same instruction, different words, so all four conditions hold, yet "passes 2 / minimum 2" means
no conflict. Why, and how are passes and minimum calculated? This section builds both numbers from scratch on the real B store
with the GPU-verified lane addresses (`tiny1/passes_minimum.py`).

### 60.1 The short answer

There is no conflict because the B store needs **64 different words**, and shared memory can serve at most **32 words per pass**. So
2 passes is the **best possible**, and the store takes exactly 2. A conflict means the instruction takes **more passes than the
minimum**; here the passes equal the minimum, so nothing is wasted.

### 60.2 Two facts about the hardware

```
fact A: shared memory has 32 banks, each 4 bytes wide
fact B: in ONE pass, each bank serves exactly ONE word
```

From these two facts: one pass serves at most **32 words** = 32 x 4 = **128 bytes**; two requests for **different words in the same
bank** cannot go in the same pass; two requests for the **same word** can (merge or broadcast).

### 60.3 How "passes" and "minimum" are calculated (four steps)

```
Step 1  lane -> byte address -> the 4-byte words that lane touches          word  = byte / 4
Step 2  which bank holds each word                                          bank  = word % 32
Step 3  group:  bank -> the DISTINCT words in it
Step 4  passes  = the largest number of distinct words in any one bank      (one word per bank per pass)
        minimum = ceil( total distinct words / 32 )                         (at most 32 words per pass)
        conflict  <=>  passes > minimum
```

- **passes** is what the instruction actually needs: the busiest bank decides it, because that bank must serve its words one after
  another.
- **minimum** is what any layout of the same data would need: 64 words cannot fit into fewer than ceil(64/32) = 2 passes, even with
  a perfect layout.

### 60.4 S7 worked out: the real B store (STS.64, 32 lanes)

Output of `tiny1/passes_minimum.py` (the lane addresses are the GPU-verified byte offsets of the B store, warp 0, trip 0):

```
lane -> byte address -> words:  lane 0: 0 -> [0, 1],  lane 1: 8 -> [2, 3],  lane 15: 120 -> [30, 31],  lane 16: 128 -> [32, 33],  lane 31: 248 -> [62, 63]

### S7: B store, 32 lanes

active lanes: 32, bytes per lane: 8, bytes in the instruction: 256

  bank  0: words [0, 32]  (lanes [[0], [16]])
  bank  1: words [1, 33]  (lanes [[0], [16]])
  bank  2: words [2, 34]  (lanes [[1], [17]])
  ... 32 banks used in total

  distinct words        = 64
  banks used            = 32 of 32
  words per bank        = [2]   -> passes = max = 2
  minimum               = ceil(64 / 32) = 2
  passes > minimum ?    = False   ->  no conflict   (the instruction takes 2 passes, 2 would be enough)

  one valid packing into passes:
  pass 1: serves 32 words (words 0..31), for lanes 0..15
  pass 2: serves 32 words (words 32..63), for lanes 16..31
```

Reading it:

- **Step 1.** One lane writes 8 bytes = 2 words (lane 0: words 0, 1; lane 16: words 32, 33).
- **Steps 2 and 3.** Every bank holds exactly 2 words (bank 0: words 0 and 32, bank 1: words 1 and 33, ...), all 32 banks are used.
- **Step 4.** passes = 2 (words per bank), minimum = ceil(64 / 32) = 2, so `2 > 2` is false: **no conflict**.

Lane 0 and lane 16 do hit the same bank with different words, and they do queue up behind each other. But the data needs two passes
anyway, so there is no extra delay: the queue is the unavoidable cost of moving 256 bytes through a 128-byte-per-pass port.

The packing printed by the script (pass 1 serves words 0..31 for lanes 0..15, pass 2 serves words 32..63 for lanes 16..31) is **one
valid way** to reach the minimum. Which lanes the hardware really serves in which pass is not observable here; what was measured is
the cycle count, which matches the best case (60.6).

### 60.5 S8: the same two lanes alone, which IS a conflict

```
### S8: STS.64, only lanes 0 and 16 active

active lanes: 2, bytes per lane: 8, bytes in the instruction: 16

  bank  0: words [0, 32]  (lanes [[0], [16]])
  bank  1: words [1, 33]  (lanes [[0], [16]])

  distinct words        = 4
  banks used            = 2 of 32
  words per bank        = [2]   -> passes = max = 2
  minimum               = ceil(4 / 32) = 1
  passes > minimum ?    = True   ->  CONFLICT   (the instruction takes 2 passes, 1 would be enough)
```

The same pair of lanes (0 and 16, same banks, same words) is a conflict here and not in S7. The difference is what the rest of the
warp does. In S7 the other 30 lanes fill every bank with a second word, so the 2 passes are unavoidable. In S8 nothing else needs the
banks, so a better layout would have used 1 pass (4 words fit in one pass).

### 60.6 Other lane strides and other widths

The same `STS.64` with other lane strides: passes and minimum are computed, the cycles are measured (`bank_conflict/bank/bench128.cu`):

| lane stride | bytes spanned | banks used | passes | minimum | result | measured cycles |
|---|---|---|---|---|---|---|
| 8 B | 256 | 32 | 2 | 2 | no conflict | 6.36 |
| 16 B | 512 | 16 | 4 | 2 | CONFLICT | 8.01 |
| 32 B | 1024 | 8 | 8 | 2 | CONFLICT | 15.99 |
| 64 B | 2048 | 4 | 16 | 2 | CONFLICT | 31.96 |
| 128 B | 4096 | 2 | 32 | 2 | CONFLICT | 63.91 |

From the stride 16 B upward the measured cycles are about 2 cycles per pass (4 passes: 8.01, 8: 15.99, 16: 31.96, 32: 63.91). The
stride-8 case with 2 passes sits at the floor of 6.36 cycles, so the floor is the measured price of the best case.

Other widths, 32 lanes contiguous (`lane * width`), all at the minimum:

| instruction | bytes per instruction | distinct words | passes | minimum | result |
|---|---|---|---|---|---|
| STS.U16 (2 B) | 64 | 16 | 1 | 1 | no conflict |
| STS (4 B) | 128 | 32 | 1 | 1 | no conflict |
| STS.64 (8 B) | 256 | 64 | 2 | 2 | no conflict |
| LDS.128 (16 B) | 512 | 128 | 4 | 4 | no conflict |

### 60.7 Diagram: S7 versus a real conflict

```
S7: B store, 64 words, 32 banks, 2 words per bank       a real conflict (A^T store): 16 words, ALL in bank 0

 bank:   0  1  2  3 ... 30 31                            bank:   0  1  2  3 ... 31
 pass 1: w0 w1 w2 w3 .. w30 w31   <- 32 words             pass 1: w0
 pass 2: w32 w33 w34 ... w62 w63  <- 32 words             pass 2: w128
 (every bank busy in both passes)                          pass 3: w256
                                                           ...   (31 banks idle in every pass)
 passes 2 = minimum 2  -> nothing wasted                   pass 16: w1920
                                                           passes 16 vs minimum 1 -> 15 wasted passes
```

### 60.8 Flow chart

```
 one warp instruction, its active lanes
              |
 lane -> bytes -> words touched          (Step 1: word = byte / 4)
              |
 bank = word % 32, group distinct words per bank       (Steps 2-3)
              |
      +-------+---------------------------+
      |                                   |
 passes = max words in one bank     minimum = ceil(distinct words / 32)
 (busiest bank decides)             (32 banks x 4 bytes = 128 bytes per pass)
      |                                   |
      +-------------------+---------------+
                          |
                 passes > minimum ?
                    |           |
                   no          yes
                    |           |
              no conflict    CONFLICT: wasted passes = passes - minimum
        (S7: 2 vs 2)      (S8: 2 vs 1,   A^T store: 16 vs 1)
```

### 60.9 How to re-run it

```
python3 cuda/leetgpu/gemm/tiny1/passes_minimum.py      # GPU: all the worked examples of 60.4 to 60.6 (the lane addresses come from a probe)
```

### 60.10 New terms and caveats

| Term | Meaning |
|---|---|
| pass | one round of the shared-memory unit: at most one word per bank, so at most 32 words (128 bytes) |
| passes | the number of rounds one warp instruction needs: the largest number of distinct words in any one bank |
| minimum | the fewest rounds any layout of the same words could need: `ceil(distinct words / 32)` |
| wasted passes | `passes - minimum` |

Caveats:

- The cost of 2 cycles per pass and the floor of 6.36 cycles are measured, but the hardware reason for the floor is not known here.
- The packing of 60.4 is one valid schedule; the hardware schedule is not observable here.
- S8 (two lanes alone in an `STS.64`) is a model result, not measured; the measured evidence is S7 and the stride table of 60.6.

---

## 61. Totally lost: explain it again from the kernel code: why is there NO conflict in the B store (STS.64, all 32 lanes), and how are "passes" and "minimum" calculated?

You asked the question of section 60 again, this time with `gemm_method_0_fixed.cu` open and a request for detailed code: lane 0 on
words 0 and 1 and lane 16 on words 32 and 33, same warp, same bank, same instruction, different words, so all four conditions hold,
and yet "passes 2 / minimum 2" means no conflict, because 256 bytes need at least 2 passes of 128 bytes anyway. Section 60 gives the
theory. This section adds three things that section 60 does not have: the lane addresses derived from the kernel's own index lines
(not from a probe), one small self-contained script that does the whole calculation (`bank_conflict/explain_no_conflict.py`), and
the exact place where the sentence "all four conditions hold, so it is a conflict" goes wrong.

### 61.1 The short answer

The four conditions are **necessary but not sufficient**. They say two lanes could collide. They do not say the collision costs
anything. The real test is one comparison:

```
conflict  <=>  passes  >  minimum
```

For the B store it is `2 > 2`, which is false, so there is no conflict. The store needs 64 different words, one pass serves at most
32 words, so 2 passes is the best any layout could do, and the store takes exactly 2.

### 61.2 Two facts about the hardware

```
fact A: shared memory = 32 banks, each 4 bytes wide
fact B: in ONE pass, each bank can serve exactly ONE word
```

- One pass serves at most 32 words, which is 128 bytes.
- Two lanes asking for the **same word** in the same bank share it for free.
- Two lanes asking for **different words** in the same bank must go in different passes.

### 61.3 How passes and minimum are calculated (four steps)

```
Step 1  lane -> byte address -> the 4-byte words it touches   (word = byte / 4)
Step 2  word -> bank                                          (bank = word % 32)
Step 3  per bank: collect the DISTINCT words
Step 4  passes  = the largest number of distinct words in any one bank
        minimum = ceil( total distinct words / 32 )
```

- **passes** is what this instruction actually needs. The busiest bank decides it, because that bank serves its words one after
  another.
- **minimum** is what a perfect layout of the same data would need. You cannot beat it.

In code (the core of `explain_no_conflict.py`):

```python
words_by_bank = defaultdict(set)
for addr in lane_byte_addrs.values():
    for w in range(addr // 4, (addr + bytes_per_lane - 1) // 4 + 1):
        words_by_bank[w % 32].add(w)
passes  = max(len(s) for s in words_by_bank.values())
minimum = ceil(len(all_words) / 32)
```

### 61.4 Where the lane addresses come from in gemm_method_0_fixed.cu

The B store is the loop at lines 131-146 of `gemm_method_0_fixed.cu`. The lines that decide who writes where:

```cpp
// lines 51-55: set up once per thread
int B_TILE_COL = (tid % (BLOCK_SIZE_N / 4)) * 4;   // (tid % 16) * 4   -> column, in halves
int B_TILE_ROW =  tid / (BLOCK_SIZE_N / 4);        //  tid / 16        -> row
int B_TILE_ROW_STRIDE = BLOCK_SIZE_K;              // 64
B_TILE_ROW_STRIDE /= ldg_b_num;                    // 64 / 16 = 4 rows per trip

// lines 131-146: the loop, fast path
for (int i=0; i<BLOCK_SIZE_K; i+= B_TILE_ROW_STRIDE) {   // 16 trips
    int b_row = i + B_TILE_ROW;
    int b_col = B_TILE_COL;
    ...
    SM_B(b_row, b_col+0) = v.x;     // sm_B[row*64 + col]
    SM_B(b_row, b_col+1) = v.y;     // the compiler fuses these four halves
    SM_B(b_row, b_col+2) = v.z;     // into ONE STS.64 per trip
    SM_B(b_row, b_col+3) = v.w;     // (SASS-verified, section 52.3)
}
```

Working out the address of lane `l` in warp 0, first trip (`i = 0`, so `tid = l`):

```
b_col = (l % 16) * 4          (halves)
b_row =  l / 16
byte offset in sm_B = (b_row * 64 + b_col) * 2        (one half = 2 bytes)
                    = ( (l / 16) * 64 + (l % 16) * 4 ) * 2
                    = (l / 16) * 128 + (l % 16) * 8
                    = l * 8                           (because 128 = 16 * 8)
```

So the lane stride is **8 bytes**, and the 32 lanes cover 256 contiguous bytes. Two more details:

- `sm_B` starts after `sm_A`, at byte `64 * 64 * 2 = 8192`. 8192 is a multiple of 128, so the banks line up as if `sm_B` started at 0.
  That is why the script prints words 2048 and 2080 for bank 0 (8192 / 4 = 2048, and 2048 % 32 = 0).
- Warp 1 has `tid = 32..63`, so `b_row = 2, 3`: the same pattern shifted by 256 bytes. It is a different instruction, so it
  cannot collide with warp 0.

### 61.5 The demo script

`cuda/leetgpu/gemm/bank_conflict/explain_no_conflict.py` (51 lines, pure Python, no GPU needed). It uses the kernel's own constants and index
formulas, runs the four-step calculation on the real B store, then on lanes 0 and 16 alone (S8), then on the A^T store for contrast.

```python
from collections import defaultdict
from math import ceil

# ---- constants copied from gemm_method_0_fixed.cu ----
BM = BN = BK = 64
TM = TN = 8
THREADS = (BM // TM) * (BN // TN)                # 64 threads = 2 warps
LDG_B = BN * BK // THREADS // 4                  # 16 trips of the B store loop
B_ROW_STRIDE = BK // LDG_B                       # 4 rows per trip
SM_B_BASE = BK * BM * 2                          # bytes: sm_B starts after sm_A


def analyze(name, lane_byte_addrs, bytes_per_lane):
    """lane_byte_addrs: {lane: starting byte address}"""
    words_by_bank = defaultdict(set)             # bank -> set of DISTINCT words
    for addr in lane_byte_addrs.values():
        for w in range(addr // 4, (addr + bytes_per_lane - 1) // 4 + 1):
            words_by_bank[w % 32].add(w)         # bank = word % 32
    all_words = set().union(*words_by_bank.values())
    passes = max(len(s) for s in words_by_bank.values())
    minimum = ceil(len(all_words) / 32)
    print(f"{name}: distinct words={len(all_words)}  busiest bank={passes} words"
          f"  -> passes={passes}  minimum={minimum}  ->"
          f" {'CONFLICT' if passes > minimum else 'no conflict'}")
    return words_by_bank


# ---- the REAL B store, first trip (i = 0), warp 0 ----
b_addr = {}
for lane in range(32):
    tid = lane                                   # warp 0
    b_col = (tid % (BN // 4)) * 4                # B_TILE_COL
    b_row = tid // (BN // 4)                     # B_TILE_ROW  (i = 0)
    b_addr[lane] = SM_B_BASE + (b_row * BN + b_col) * 2   # SM_B(row, col), half = 2 B
for l in (0, 1, 15, 16, 31):
    print(f"  lane {l:2d}: byte {b_addr[l]-SM_B_BASE:3d} -> words "
          f"{(b_addr[l]-SM_B_BASE)//4}, {(b_addr[l]-SM_B_BASE)//4+1}")
banks = analyze("B store  STS.64, 32 lanes", b_addr, 8)
print("  bank 0 holds words", sorted(banks[0]), " (lane 0 and lane 16)")

# ---- S8: only lanes 0 and 16 alone ----
analyze("S8 lanes 0+16 alone, STS.64", {0: b_addr[0], 16: b_addr[16]}, 8)

# ---- contrast: the A^T store, first STS.U16 (vv = 0) ----
a_addr = {}
for lane in range(32):
    tid = lane
    a_col = (tid % (BK // 4)) * 4                # A_TILE_COL
    a_row = tid // (BK // 4)                     # A_TILE_ROW (i = 0)
    a_addr[lane] = (a_col * BM + a_row) * 2      # SM_A(a_col, a_row), transposed!
analyze("A^T store STS.U16, 32 lanes", a_addr, 2)
```

### 61.6 What the script prints, and how to read it

```
  lane  0: byte   0 -> words 0, 1
  lane  1: byte   8 -> words 2, 3
  lane 15: byte 120 -> words 30, 31
  lane 16: byte 128 -> words 32, 33
  lane 31: byte 248 -> words 62, 63
B store  STS.64, 32 lanes: distinct words=64  busiest bank=2 words  -> passes=2  minimum=2  -> no conflict
  bank 0 holds words [2048, 2080]  (lane 0 and lane 16)
S8 lanes 0+16 alone, STS.64: distinct words=4  busiest bank=2 words  -> passes=2  minimum=1  -> CONFLICT
A^T store STS.U16, 32 lanes: distinct words=16  busiest bank=16 words  -> passes=16  minimum=1  -> CONFLICT
```

- Lines 1-5: the lane addresses. Lane 16 (byte 128) lands on words 32 and 33, the same banks (0 and 1) as lane 0.
- `B store STS.64, 32 lanes`: 64 distinct words, and the busiest bank holds only 2 of them. passes = 2, minimum = ceil(64/32) = 2.
  2 > 2 is false, so **no conflict**.
- `bank 0 holds words [2048, 2080]`: lane 0 and lane 16 do hit the same bank with different words. That is condition 4 holding. It
  costs nothing extra, because the second pass has to exist anyway.

The calculation as steps:

```
Step 1  32 lanes x 2 words each = 64 distinct words
Step 2  bank = word % 32      word 0 -> bank 0, word 32 -> bank 0
                              word 1 -> bank 1, word 33 -> bank 1  ...
Step 3  every bank holds exactly 2 distinct words: { b, b + 32 }
Step 4  passes  = max words in one bank = 2
        minimum = ceil(64 / 32)         = 2
        2 > 2 ?  NO  ->  NO CONFLICT
```

### 61.7 Diagram

```
byte:   0        128       256
        |---------|---------|
word:   0 ...... 31 32 ..... 63
        [lanes 0-15][lanes 16-31]
          PASS 1       PASS 2

PASS 1: words 0..31 hit banks 0..31, one word each      full, no waste
PASS 2: words 32..63 hit banks 0..31, one word each     full, no waste

bank 0:  word 0 (lane 0)  in pass 1 | word 32 (lane 16) in pass 2
bank 1:  word 1 (lane 0)  in pass 1 | word 33 (lane 16) in pass 2
```

Lane 0 and lane 16 do hit the same bank with different words. That costs nothing extra: 256 bytes cannot fit in one 128-byte pass,
so the second pass would exist even with a perfect layout.

### 61.8 Flow chart

```
        one warp-wide shared-memory instruction
                         |
          lane -> byte address -> words      (word = byte/4)
                         |
              word -> bank                   (bank = word % 32)
                         |
        per bank: count DISTINCT words
                         |
     +-------------------+--------------------+
     |                                        |
passes = max count                  minimum = ceil(distinct words / 32)
     |                                        |
     +-------------------+--------------------+
                         |
                  passes > minimum ?
                   /            \
                 NO              YES
                  |               |
          NO CONFLICT         CONFLICT
        (B store: 2 vs 2)   (extra passes wasted)
```

### 61.9 The same lanes, other cases: S8 and the A^T store

The last two result lines of the script in 61.6:

```
S8 lanes 0+16 alone, STS.64: distinct words=4  busiest bank=2 words  -> passes=2  minimum=1  -> CONFLICT
A^T store STS.U16, 32 lanes: distinct words=16  busiest bank=16 words  -> passes=16  minimum=1  -> CONFLICT
```

- **S8** (only lanes 0 and 16 active): the same two lanes and the same banks as in S7. Now there are only 4 distinct words, so one
  pass would be enough, and the second pass is wasted. It is a model result, not measured.
- **The A^T store** (`SM_A(a_col+vv, a_row)`, lines 108-111) is a real conflict, measured at 31.97 cycles in section 59. Every
  lane's address is `(a_col * 64 + a_row) * 2` bytes, and `a_col` is a multiple of 4, so every lane lands in the same bank. Lanes
  `c` and `c + 16` write the two halves of one word and merge, which leaves 16 distinct words in one bank: 16 passes against a
  minimum of 1.

### 61.10 How to re-run it, new terms and caveats

```
python3 cuda/leetgpu/gemm/bank_conflict/explain_no_conflict.py      # pure Python, no GPU
```

| Term | Meaning |
|---|---|
| necessary but not sufficient | the four conditions must all hold for a collision to be possible, but they do not decide that the collision costs extra passes |
| passes | the largest number of distinct words in any one bank, for one warp instruction |
| minimum | `ceil(distinct words / 32)`: the fewest passes any layout of the same words could need |

Caveats:

- The script is a model. The lane addresses are derived from the kernel's formulas, not read from the GPU. The GPU evidence is in
  sections 52, 59 and 60 (SASS shows one `STS.64` per trip; measured 6.36 cycles).
- The packing "pass 1 = lanes 0 to 15, pass 2 = lanes 16 to 31" is one valid schedule (it is what section 60 prints). The hardware
  schedule is not observable here.
- S8 is a model result.

---

## 62. Totally lost: why does lane stride 16 B use 16 banks, and lane stride 32 B use 8 banks (the table of section 60.6)?

You asked about the table in 60.6, where the same `STS.64` is repeated with the lanes spaced further apart: stride 8 B uses 32
banks, stride 16 B uses 16, stride 32 B uses 8, stride 64 B uses 4. Why does doubling the stride halve the banks used? This section
builds the bank list lane by lane (`bank_conflict/stride_banks.py`).

### 62.1 The short answer

A lane writing 8 bytes touches 2 words, so 2 banks. Banks wrap around every 32 words (128 bytes). The further apart the lanes are,
the sooner their addresses wrap onto banks that are already used. With `S` = the lane stride in words (stride in bytes / 4):

```
banks used = 64 / S          passes = S          minimum = 2
```

### 62.2 What the table is: a thought experiment

The table is not about your kernel. Your B store uses only the first row (stride 8 B). The other rows ask: if the same `STS.64`
had its lanes spaced 16, 32 or 64 bytes apart, what would happen? Every row writes the same 64 distinct words in total (32 lanes x
2 words), so the minimum is always `ceil(64 / 32) = 2`.

### 62.3 The one idea: bank = word % 32, two banks per lane

```
bank = (byte_address / 4) % 32
```

"How many banks are used" is the same as "how many different values does `% 32` produce". A lane at byte `b` writing 8 bytes
touches words `b/4` and `b/4 + 1`, so banks `(b/4) % 32` and `(b/4 + 1) % 32`.

### 62.4 Stride 8 B: all 32 banks

```
lane  0: byte   0 -> words  0, 1  -> banks  0, 1
lane  1: byte   8 -> words  2, 3  -> banks  2, 3
lane  2: byte  16 -> words  4, 5  -> banks  4, 5
...
lane 15: byte 120 -> words 30,31  -> banks 30,31
lane 16: byte 128 -> words 32,33  -> banks  0, 1   <- wrapped around
```

Each lane starts 2 banks after the previous one. Lanes 0 to 15 fill banks 0 to 31 exactly once, and lanes 16 to 31 go around a
second time. Every bank gets 2 distinct words, so passes = 2.

### 62.5 Stride 16 B: 16 banks

16 bytes is 4 words, so each lane starts 4 banks after the previous one:

```
lane  0: byte   0 -> words   0,  1 -> banks  0, 1
lane  1: byte  16 -> words   4,  5 -> banks  4, 5
lane  2: byte  32 -> words   8,  9 -> banks  8, 9
lane  3: byte  48 -> words  12, 13 -> banks 12,13
lane  4: byte  64 -> words  16, 17 -> banks 16,17
lane  5: byte  80 -> words  20, 21 -> banks 20,21
lane  6: byte  96 -> words  24, 25 -> banks 24,25
lane  7: byte 112 -> words  28, 29 -> banks 28,29
lane  8: byte 128 -> words  32, 33 -> banks  0, 1    <- back to bank 0
```

- The start bank is 0, 4, 8, ..., 28: 8 different starts.
- Each start uses 2 banks (itself and the next one): 8 x 2 = **16 banks**. Banks 2, 3, 6, 7 and so on are never touched.
- 32 lanes share 8 starts, so each start gets 4 lanes. Bank 0 is hit by lanes 0, 8, 16, 24 with 4 different words: **4 passes**.

### 62.6 Stride 32 B: 8 banks

32 bytes is 8 words, so each lane starts 8 banks after the previous one:

```
lane 0: byte   0 -> banks  0, 1
lane 1: byte  32 -> banks  8, 9
lane 2: byte  64 -> banks 16,17
lane 3: byte  96 -> banks 24,25
lane 4: byte 128 -> banks  0, 1    <- already back at bank 0 after only 4 lanes
```

- There are only 4 different starts (0, 8, 16, 24): 4 x 2 = **8 banks**.
- 32 lanes over 4 starts gives 8 lanes per start. Bank 0 is hit by lanes 0, 4, 8, 12, 16, 20, 24, 28 with 8 different words: **8 passes**.

### 62.7 Stride 64 B: 4 banks

64 bytes is 16 words, so the start banks are 0 and 16 only: 2 x 2 = **4 banks** (0, 1, 16, 17). Bank 0 is hit by 16 lanes (every
second lane) with 16 different words: **16 passes**.

### 62.8 Diagram: which banks get touched (# = used, . = idle)

```
bank:        0         1         2         3
             01234567890123456789012345678901
stride  8 B  ################################   32 banks, 2 words each
stride 16 B  ##..##..##..##..##..##..##..##..   16 banks, 4 words each
stride 32 B  ##......##......##......##......    8 banks, 8 words each
stride 64 B  ##..............##..............    4 banks, 16 words each
```

### 62.9 The pattern in one formula

Let `S` be the lane stride in words (stride in bytes / 4). Each lane touches 2 banks.

```
distinct start banks = 32 / S
banks used           = 2 x (32 / S) = 64 / S
lanes per start bank = S            <- these all fight over the same banks
passes               = S            (all different words)
minimum              = ceil(64 / 32) = 2    (the same 64 words in every row)
```

| lane stride | S (words) | banks used = 64 / S | passes = S | minimum | result | measured cycles (bank_conflict/bank/bench128.cu, section 60.6) |
|---|---|---|---|---|---|---|
| 8 B (your B store) | 2 | 32 | 2 | 2 | no conflict | 6.36 |
| 16 B | 4 | 16 | 4 | 2 | CONFLICT | 8.01 |
| 32 B | 8 | 8 | 8 | 2 | CONFLICT | 15.99 |
| 64 B | 16 | 4 | 16 | 2 | CONFLICT | 31.96 |
| 128 B | 32 | 2 | 32 | 2 | CONFLICT | 63.91 |

- Doubling the stride halves the banks used and doubles the passes. The minimum stays 2.
- The measured cycles roughly double from 16 B on (8.01, 15.99, 31.96, 63.91). The 8 B row at 6.36 includes fixed overhead.
- The formula holds for S = 2, 4, 8, 16, 32. The script below checks 8, 16, 32 and 64 B; the 128 B row is the formula plus the
  measured value of section 60.6.

### 62.10 The demo script

`cuda/leetgpu/gemm/bank_conflict/stride_banks.py` (31 lines, pure Python). For each stride it builds the bank list lane by lane, then prints
the banks used, which lanes hit the first bank, and the passes and minimum.

```python
from collections import defaultdict
from math import ceil

BYTES_PER_LANE = 8          # STS.64 = 8 bytes = 2 words per lane


def banks_for_stride(stride_bytes, show_lanes=0):
    words_by_bank = defaultdict(set)
    lanes_by_bank = defaultdict(list)
    for lane in range(32):
        byte_addr = lane * stride_bytes
        first_word = byte_addr // 4
        for w in (first_word, first_word + 1):          # 8 B = 2 words
            words_by_bank[w % 32].add(w)
            lanes_by_bank[w % 32].append(lane)
        if lane < show_lanes:
            print(f"  lane {lane:2d}: byte {byte_addr:4d} -> words {first_word:4d},{first_word+1:4d}"
                  f" -> banks {first_word % 32:2d},{(first_word+1) % 32:2d}")
    all_words = set().union(*words_by_bank.values())
    passes = max(len(s) for s in words_by_bank.values())
    minimum = ceil(len(all_words) / 32)
    used = sorted(words_by_bank)
    print(f"  banks used = {len(used)}: {used}")
    print(f"  bank {used[0]} is hit by lanes {sorted(set(lanes_by_bank[used[0]]))}"
          f" ({len(words_by_bank[used[0]])} distinct words)")
    print(f"  passes={passes}  minimum={minimum}\n")


for stride in (8, 16, 32, 64):
    print(f"=== lane stride {stride} B ({stride // 4} words) ===")
    banks_for_stride(stride, show_lanes=10 if stride in (16, 32) else 0)
```

Its output:

```
=== lane stride 8 B (2 words) ===
  banks used = 32: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
  bank 0 is hit by lanes [0, 16] (2 distinct words)
  passes=2  minimum=2

=== lane stride 16 B (4 words) ===
  lane  0: byte    0 -> words    0,   1 -> banks  0, 1
  lane  1: byte   16 -> words    4,   5 -> banks  4, 5
  lane  2: byte   32 -> words    8,   9 -> banks  8, 9
  lane  3: byte   48 -> words   12,  13 -> banks 12,13
  lane  4: byte   64 -> words   16,  17 -> banks 16,17
  lane  5: byte   80 -> words   20,  21 -> banks 20,21
  lane  6: byte   96 -> words   24,  25 -> banks 24,25
  lane  7: byte  112 -> words   28,  29 -> banks 28,29
  lane  8: byte  128 -> words   32,  33 -> banks  0, 1
  lane  9: byte  144 -> words   36,  37 -> banks  4, 5
  banks used = 16: [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29]
  bank 0 is hit by lanes [0, 8, 16, 24] (4 distinct words)
  passes=4  minimum=2

=== lane stride 32 B (8 words) ===
  lane  0: byte    0 -> words    0,   1 -> banks  0, 1
  lane  1: byte   32 -> words    8,   9 -> banks  8, 9
  lane  2: byte   64 -> words   16,  17 -> banks 16,17
  lane  3: byte   96 -> words   24,  25 -> banks 24,25
  lane  4: byte  128 -> words   32,  33 -> banks  0, 1
  lane  5: byte  160 -> words   40,  41 -> banks  8, 9
  lane  6: byte  192 -> words   48,  49 -> banks 16,17
  lane  7: byte  224 -> words   56,  57 -> banks 24,25
  lane  8: byte  256 -> words   64,  65 -> banks  0, 1
  lane  9: byte  288 -> words   72,  73 -> banks  8, 9
  banks used = 8: [0, 1, 8, 9, 16, 17, 24, 25]
  bank 0 is hit by lanes [0, 4, 8, 12, 16, 20, 24, 28] (8 distinct words)
  passes=8  minimum=2

=== lane stride 64 B (16 words) ===
  banks used = 4: [0, 1, 16, 17]
  bank 0 is hit by lanes [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30] (16 distinct words)
  passes=16  minimum=2
```

### 62.11 Flow chart

```
              lane stride in bytes
                      |
            S = stride / 4  (words)
                      |
     lane l starts at bank (l * S) % 32, uses 2 banks
                      |
       how many different start banks?   32 / S
                      |
        banks used = 2 x (32 / S)
                      |
    lanes per start bank = 32 / (32/S) = S
                      |
      all those lanes hit different words
      in the same bank -> they queue up
                      |
       passes = S      minimum = 2
                      |
             passes > 2 ?
              /          \
        S = 2: NO        S >= 4: YES
      NO CONFLICT          CONFLICT
```

### 62.12 How this ties back to the kernel

- The B store has a lane stride of 8 B (`b_col = (tid % 16) * 4` halves is 8 bytes, and the next lane is the next 4 columns). That
  is the first row of the table.
- The A^T store is the bad case. Lane `c` has `a_col = 4c`, so its byte address is `4c * 64 * 2 = 512 c`. That is 128 words per
  lane, and 128 % 32 = 0, so every lane starts in the same bank: the formula's extreme case (and the store is 2 bytes, so each
  lane touches one bank, not two). Lanes `c` and `c + 16` share a word, which leaves 16 distinct words in one bank: the 16-way
  conflict.

### 62.13 How to re-run it, new terms and caveats

```
python3 cuda/leetgpu/gemm/bank_conflict/stride_banks.py      # pure Python, no GPU
```

| Term | Meaning |
|---|---|
| lane stride | the byte distance between the addresses of lane `l` and lane `l + 1` in one warp instruction |
| S | the lane stride in words (stride in bytes / 4) |
| start bank | the first bank a lane touches: `(l * S) % 32` |

Caveats:

- The stride table is a model of an `STS.64` with spaced lanes. The kernel does not contain such a store. The cycles come from the
  separate benchmark `bank_conflict/bank/bench128.cu`, not from the kernel.
- `banks used = 64 / S` is exact only when S divides 32 (2, 4, 8, 16, 32); it is not meant for odd strides.

---

## 63. Totally lost: which piece of code makes warp 0 read rows 0,1, then warp 1 rows 2,3, then warp 0 rows 4,5 for matrix A (and not warp 0 rows 0 to 31, warp 1 rows 32 to 63)?

You asked (using "wrap" for warp): why does the A-tile load go warp 0 rows 0 and 1, warp 1 rows 2 and 3, warp 0 rows 4 and 5, warp 1
rows 6 and 7, and so on, and not warp 0 rows 0 to 31, then warp 1 rows 32 to 63? Which code decides it? This section finds the
lines, traces them, writes the alternative as code, and compares the two with a script (`bank_conflict/a_rows.py`).

### 63.1 The short answer

Your reading of the kernel is correct. The code behind it is `a_row = i + tid / 16` with a stride of 4 rows per trip (lines 45, 91
and 93 of `gemm_method_0_fixed.cu`). Nothing in the code mentions warps; the hardware cuts the 64 threads into warp 0 (`tid` 0 to
31) and warp 1 (`tid` 32 to 63). Your alternative is equally valid: both load every element exactly once, both read the same global
memory sectors per warp instruction, and both have the same 16-way A^T store conflict. The interleaved pattern is a convenience
(one formula from `tid`), not a requirement.

### 63.2 The code that does it

```cpp
const int tid = ty * blockDim.x + tx;                       // block is 8x8 = 64 threads

const int ldg_a_num = (BLOCK_SIZE_M * BLOCK_SIZE_K / thread_nums / 4);   // line 41: 64*64/64/4 = 16 trips

int A_TILE_COL = (tid % (BLOCK_SIZE_K / 4)) * 4;            // line 44: (tid % 16) * 4  -> column
int A_TILE_ROW =  tid / (BLOCK_SIZE_K / 4);                 // line 45:  tid / 16       -> row
int A_TILE_ROW_STRIDE = BLOCK_SIZE_M;                       // line 46
A_TILE_ROW_STRIDE /= ldg_a_num;                             // line 48: 64 / 16 = 4 rows per trip

for (int i = 0; i < BLOCK_SIZE_M; i += A_TILE_ROW_STRIDE) { // line 91: i = 0, 4, 8, ... 60
    int a_row = i + A_TILE_ROW;                             // line 93: THE ROW THIS THREAD LOADS
    ...
}
```

B uses the same pattern (lines 52-55 and 131): `B_TILE_ROW = tid / 16` and a stride of 4.

### 63.3 Working it out for the first trip (i = 0)

One row of the tile is 64 halves = 128 bytes. Each thread loads 4 halves (8 bytes), so a row needs 16 threads. 64 threads therefore
cover 4 rows per trip:

```
tid  0..15  -> tid/16 = 0 -> row 0 \  warp 0 (tid 0..31)
tid 16..31  -> tid/16 = 1 -> row 1 /
tid 32..47  -> tid/16 = 2 -> row 2 \  warp 1 (tid 32..63)
tid 48..63  -> tid/16 = 3 -> row 3 /
```

### 63.4 All trips

The next trip adds `i = 4`, which shifts everything down by 4 rows:

```
trip  0: warp 0 -> rows [0, 1]    | warp 1 -> rows [2, 3]
trip  1: warp 0 -> rows [4, 5]    | warp 1 -> rows [6, 7]
trip  2: warp 0 -> rows [8, 9]    | warp 1 -> rows [10, 11]
...
trip 15: warp 0 -> rows [60, 61]  | warp 1 -> rows [62, 63]
```

That matches your description: the two warps alternate through the tile, taking 2 rows each per trip.

### 63.5 Diagram

```
 A tile (64 rows x 128 bytes)                one trip = 4 consecutive rows

 row  0  [ warp0 tid 0-15  ]  \
 row  1  [ warp0 tid 16-31 ]  /  trip 0
 row  2  [ warp1 tid 32-47 ]  \
 row  3  [ warp1 tid 48-63 ]  /
 row  4  [ warp0 ... ]        \
 row  5  [ warp0 ... ]        /  trip 1
 row  6  [ warp1 ... ]        \
 row  7  [ warp1 ... ]        /
 ...
 row 62  [ warp1 ... ]        \  trip 15
 row 63  [ warp1 ... ]        /
```

### 63.6 Your alternative (blocked) as code

Warp 0 owns rows 0 to 31 and warp 1 owns rows 32 to 63. In the kernel it would look like this (a sketch: I did not compile it or
run it on the GPU; only its Python model below was run):

```cpp
int A_TILE_ROW = (tid / 32) * 32 + (tid % 32) / 16;     // warp 0: rows 0.., warp 1: rows 32..
int A_TILE_ROW_STRIDE = 2;                              // each warp takes 2 rows per trip
for (int i = 0; i < BLOCK_SIZE_M / 2; i += A_TILE_ROW_STRIDE) {    // 16 trips
    int a_row = i + A_TILE_ROW;
    ...
}
```

```
trip 0:  warp 0 -> rows [0, 1]    | warp 1 -> rows [32, 33]
trip 1:  warp 0 -> rows [2, 3]    | warp 1 -> rows [34, 35]
...
trip 15: warp 0 -> rows [30, 31]  | warp 1 -> rows [62, 63]
```

It hard-codes 2 warps (64 threads), while the kernel's version follows from `thread_nums` without mentioning warps.

### 63.7 The demo script

`cuda/leetgpu/gemm/bank_conflict/a_rows.py` (67 lines, pure Python). It implements both mappings (`kernel_mapping` and `option2_mapping`),
prints which rows each warp loads per trip, checks that every element is loaded exactly once, counts the 32-byte global-memory
sectors one warp instruction touches, and runs the four-step bank calculation of section 61.3 on the A^T store.

```python
from collections import defaultdict
from math import ceil

# ---- constants from gemm_method_0_fixed.cu ----
BM = BK = 64
THREADS = 64                                  # 8x8 block = 2 warps
LDG_A = BM * BK // THREADS // 4               # 16 trips
STRIDE = BM // LDG_A                          # A_TILE_ROW_STRIDE = 4
K = 1024                                      # any K works for the comparison


def kernel_mapping(warp, lane, trip):
    """what the real kernel does: row = i + tid/16, i = trip*4"""
    tid = warp * 32 + lane
    return trip * STRIDE + tid // 16, (tid % 16) * 4


def option2_mapping(warp, lane, trip):
    """your option 2: warp 0 owns rows 0..31, warp 1 owns rows 32..63"""
    return warp * 32 + trip * 2 + lane // 16, (lane % 16) * 4


def show_rows(name, mapping, trips):
    print(name)
    for trip in range(trips):
        parts = []
        for warp in (0, 1):
            rows = sorted({mapping(warp, l, trip)[0] for l in range(32)})
            parts.append(f"warp {warp} -> rows {rows}")
        print(f"  trip {trip:2d}: " + " | ".join(parts))


def coverage_ok(mapping, trips):
    seen = defaultdict(int)
    for trip in range(trips):
        for warp in (0, 1):
            for lane in range(32):
                seen[mapping(warp, lane, trip)] += 1
    return len(seen) == BM * BK // 4 and set(seen.values()) == {1}


def global_sectors(mapping, warp, trip):          # 32-byte sectors read by one warp instr.
    sectors = set()
    for lane in range(32):
        row, col = mapping(warp, lane, trip)
        byte = (row * K + col) * 2
        sectors.update(range(byte // 32, (byte + 7) // 32 + 1))
    return len(sectors)


def a_t_store_passes(mapping, warp, trip, vv=0):  # SM_A(col+vv, row): sm_A[col*64+row]
    words_by_bank = defaultdict(set)
    for lane in range(32):
        row, col = mapping(warp, lane, trip)
        byte = ((col + vv) * BM + row) * 2
        words_by_bank[(byte // 4) % 32].add(byte // 4)
    return max(len(s) for s in words_by_bank.values())


show_rows("KERNEL mapping (A_TILE_ROW = tid/16, stride 4)", kernel_mapping, 4)
print()
show_rows("OPTION 2 (warp 0 = rows 0..31, warp 1 = rows 32..63)", option2_mapping, 4)
print()
for name, m in (("kernel ", kernel_mapping), ("option2", option2_mapping)):
    print(f"{name}: every element loaded exactly once = {coverage_ok(m, LDG_A)}"
          f" | global 32B sectors per warp instr = {global_sectors(m, 0, 0)}"
          f" | A^T store passes per STS = {a_t_store_passes(m, 0, 0)}")
```

### 63.8 What it prints

```
KERNEL mapping (A_TILE_ROW = tid/16, stride 4)
  trip  0: warp 0 -> rows [0, 1] | warp 1 -> rows [2, 3]
  trip  1: warp 0 -> rows [4, 5] | warp 1 -> rows [6, 7]
  trip  2: warp 0 -> rows [8, 9] | warp 1 -> rows [10, 11]
  trip  3: warp 0 -> rows [12, 13] | warp 1 -> rows [14, 15]

OPTION 2 (warp 0 = rows 0..31, warp 1 = rows 32..63)
  trip  0: warp 0 -> rows [0, 1] | warp 1 -> rows [32, 33]
  trip  1: warp 0 -> rows [2, 3] | warp 1 -> rows [34, 35]
  trip  2: warp 0 -> rows [4, 5] | warp 1 -> rows [36, 37]
  trip  3: warp 0 -> rows [6, 7] | warp 1 -> rows [38, 39]

kernel : every element loaded exactly once = True | global 32B sectors per warp instr = 8 | A^T store passes per STS = 16
option2: every element loaded exactly once = True | global 32B sectors per warp instr = 8 | A^T store passes per STS = 16
```

| What I checked | Kernel (interleaved) | Option 2 (blocked) |
|---|---|---|
| Every tile element loaded exactly once | yes | yes |
| Global memory: 32 B sectors per warp instruction | 8 | 8 |
| A^T store: passes per `STS.U16` | 16 | 16 |

- **Global loads:** each warp reads 2 rows, 128 contiguous bytes per row, in both mappings.
- **Shared A^T store:** the conflict depends on the lanes' rows being `r` and `r + 1` (lanes `c` and `c + 16` share a word). It does
  not depend on which two rows. Warp 0 and warp 1 run different instructions, so they never conflict with each other. Both
  mappings give the same 16-way conflict.
- **Correctness:** `__syncthreads()` (line 162) waits for the whole tile before anyone reads it, so the order of loading does not matter.

### 63.9 So why is the interleaved one in the kernel?

I cannot prove the author's intent. These are the reasons that fit the code:

1. **One formula from `tid`.** `row = tid / 16`, `col = (tid % 16) * 4`, and a constant stride. It needs no warp id and no
   per-warp base offset.
2. **It is the usual "the block covers a rectangle" pattern.** The block sweeps the tile from top to bottom, 4 rows at a time. B
   uses the same idea.
3. **It adapts to a different block shape.** If `thread_nums` changes, `ldg_a_num` and the stride change with it.
4. **At any instant the block touches 4 adjacent rows.** That may be slightly friendlier to the cache and DRAM than two regions 32
   rows apart. This is a guess; I did not measure it.

### 63.10 Flow chart

```
           tid (0..63)
               |
       +-------+--------+
       |                |
  tid / 16          (tid % 16) * 4
   = row in trip      = column (4 halves = 8 B)
       |                |
       +-------+--------+
               |
     a_row = i + tid/16          (i = 0, 4, 8, ... 60)
               |
     hardware splits tid into warps: 0..31 | 32..63
               |
     +---------+----------+
     |                    |
 warp 0: rows i,i+1   warp 1: rows i+2,i+3
     |                    |
     +---------+----------+
               |
       i += 4, repeat 16 trips
               |
      all 64 rows loaded exactly once
```

### 63.11 How to re-run it, new terms and caveats

```
python3 cuda/leetgpu/gemm/bank_conflict/a_rows.py      # pure Python, no GPU
```

| Term | Meaning |
|---|---|
| warp | a group of 32 threads that run one instruction together (you wrote "wrap") |
| trip | one pass of the load loop (`i` goes up by `A_TILE_ROW_STRIDE`); there are `ldg_a_num` = 16 trips |
| interleaved | the kernel's mapping: each trip covers 4 adjacent rows, 2 per warp |
| blocked | your option 2: each warp owns half of the rows |

Caveats:

- Option 2 is a Python model, not compiled or timed on the GPU.
- The sector count assumes `K = 1024`, 32-byte sectors and rows that start on a 32-byte boundary (`K * 2` a multiple of 32). It
  counts the sectors one warp instruction touches; it does not measure bandwidth or cache behavior.
- Nothing in this section was timed. The claim that the two mappings cost the same is a counting result (sectors and passes),
  not a measurement.

#endif