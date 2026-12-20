// ============================================================================
// cuda_kernels.cu — 第一批 CUDA 内核: 逐元素 + GEMM + 优化器
// (第二批见 cuda_kernels2.cu, 第三批见 cuda_kernels3.cu)
// ============================================================================
#include "operator.hpp"
#include "backends/cuda/cuda_backend.hpp"
#include "dynlib.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace znn {
namespace cuda_backend {

// 显存地址取回(标记类型; 头文件内 Tensor 不完整, 定义置此)
float* dptr(const Tensor& t) {
    return reinterpret_cast<float*>(t.data<Tensor::CudaDataPtr>());
}
const float* dptr_const(const Tensor& t) {
    return reinterpret_cast<const float*>(t.data<Tensor::CudaDataPtr>());
}
int64_t* dptr_i64(const Tensor& t) {
    return reinterpret_cast<int64_t*>(t.data<Tensor::CudaDataPtr>());
}

namespace {

constexpr int kBlock = 256;

int blocks(long long n) {
    return static_cast<int>((n + kBlock - 1) / kBlock);
}

void require_contiguous2(const Tensor& a, const Tensor& b, const Tensor& y) {
    if (!a.is_contiguous() || !b.is_contiguous() || !y.is_contiguous()) {
        throw std::runtime_error("znn cuda: elementwise needs contiguous (v1)");
    }
}

void require_contiguous1(const Tensor& x, const Tensor& y) {
    if (!x.is_contiguous() || !y.is_contiguous()) {
        throw std::runtime_error("znn cuda: elementwise needs contiguous (v1)");
    }
}

} // namespace

// ---- 逐元素设备内核 ----
#define ZNN_UNARY_KERNEL(fname, expr)                                         \
    __global__ void fname(const float* x, float* y, long long n) {            \
        const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; \
        if (i < n) { const float v = x[i]; y[i] = (expr); }                   \
    }

ZNN_UNARY_KERNEL(neg_k, -v)
ZNN_UNARY_KERNEL(exp_k, expf(v))
ZNN_UNARY_KERNEL(log_k, logf(v))
ZNN_UNARY_KERNEL(sqrt_k, sqrtf(v))
ZNN_UNARY_KERNEL(relu_k, v > 0 ? v : 0)
ZNN_UNARY_KERNEL(sigmoid_k, 1.f / (1.f + expf(-v)))
ZNN_UNARY_KERNEL(tanh_k, tanhf(v))
ZNN_UNARY_KERNEL(silu_k, v / (1.f + expf(-v)))

__global__ void gelu_k(const float* x, float* y, long long n) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        const float k = 0.7978845608f * (v + 0.044715f * v * v * v);
        y[i] = 0.5f * v * (1.f + tanhf(k));
    }
}

// ---- 朴素 GEMM ----
__global__ void matmul_k(const float* a, const float* b, float* c,
                         int M, int K, int N) {
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || n >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        acc += a[m * K + k] * b[k * N + n];
    }
    c[m * N + n] = acc;
}

__global__ void small_gemm_k(const float* a, const float* b, float* c,
                             int M, int K, int N) {
    __shared__ float sa[16][16];
    __shared__ float sb[16][16];
    const int row = blockIdx.y * 16 + threadIdx.y;
    const int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.f;
    for (int base = 0; base < K; base += 16) {
        sa[threadIdx.y][threadIdx.x] =
            (row < M && base + threadIdx.x < K) ? a[row * K + base + threadIdx.x] : 0.f;
        sb[threadIdx.y][threadIdx.x] =
            (base + threadIdx.y < K && col < N) ? b[(base + threadIdx.y) * N + col] : 0.f;
        __syncthreads();
        for (int k = 0; k < 16; ++k) acc += sa[threadIdx.y][k] * sb[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) c[row * N + col] = acc;
}

// ---- 优化器设备内核 ----
__global__ void sgd_k(float* p, const float* g, float* vel,
                      long long n, float lr, float momentum, float wd) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (momentum > 0.f) {
        vel[i] = momentum * vel[i] + g[i] + wd * p[i];
        p[i] -= lr * vel[i];
    } else {
        p[i] -= lr * (g[i] + wd * p[i]);
    }
}

__global__ void adam_k(float* p, const float* g, float* m, float* v,
                       long long n, float lr, float b1, float b2,
                       float eps, float wd, float decay, float bias1, float bias2) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float grad = g[i] + wd * p[i];
    m[i] = b1 * m[i] + (1.f - b1) * grad;
    v[i] = b2 * v[i] + (1.f - b2) * grad * grad;
    const float mh = m[i] / bias1;
    const float vh = v[i] / bias2;
    p[i] = p[i] * (1.f - lr * decay) - lr * mh / (sqrtf(vh) + eps);
}

// ---- 二元逐元素: 广播内核(广播维步长 0; op: 0+ 1- 2* 3/) ----
// 旧同形内核不支持广播, 标量×矩阵越界读 —— 存量缺口, 本块修复
struct BinMap {
    int rank;
    long long dims[8];
    long long sa[8];
    long long sb[8];
    int op;
};

__global__ void binary_bcast_k(const float* a, const float* b, float* y,
                               long long total, BinMap m) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    long long t = i, oa = 0, ob = 0;
    for (int d = m.rank - 1; d >= 0; --d) {
        const long long idx = t % m.dims[d];
        t /= m.dims[d];
        oa += idx * m.sa[d];
        ob += idx * m.sb[d];
    }
    const float va = a[oa], vb = b[ob];
    y[i] = m.op == 0 ? va + vb : m.op == 1 ? va - vb
         : m.op == 2 ? va * vb : va / vb;
}

namespace {
// 右对齐广播步长(维长 1 → 步长 0); 不可广播返回 false
bool bcast_map(const Tensor& a, const Tensor& b, const Shape& out, BinMap& m) {
    m.rank = (int)out.rank;
    long long ca = 1, cb = 1;                     // a/b 连续步长(右起累积)
    for (int d = m.rank - 1; d >= 0; --d) {
        const int64_t ad = d - (int64_t)(out.rank - a.dim_count());
        const int64_t bd = d - (int64_t)(out.rank - b.dim_count());
        const int64_t av = ad < 0 ? 1 : a.size(ad);
        const int64_t bv = bd < 0 ? 1 : b.size(bd);
        if ((av != out.dims[d] && av != 1) || (bv != out.dims[d] && bv != 1)) {
            return false;
        }
        m.dims[d] = out.dims[d];
        m.sa[d] = av == 1 ? 0 : ca;
        m.sb[d] = bv == 1 ? 0 : cb;
        ca *= av;
        cb *= bv;
    }
    return true;
}

void binary_bcast_host(Span<const Tensor*> in, Span<Tensor*> out, int op) {
    Tensor a = in[0]->is_contiguous() ? *in[0] : in[0]->clone();   // 视图材料化
    Tensor b = in[1]->is_contiguous() ? *in[1] : in[1]->clone();
    Tensor& y = *out[0];
    BinMap m;
    m.op = op;
    if (!bcast_map(a, b, y.shape(), m)) {
        throw std::runtime_error("znn: shapes not broadcastable");
    }
    const long long n = y.numel();
    binary_bcast_k<<<blocks(n), kBlock, 0, znn::cuda_backend::stream()>>>(dptr(a), dptr(b),
                                          dptr(y), n, m);
}
} // namespace

void add_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) { binary_bcast_host(in, out, 0); }
void sub_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) { binary_bcast_host(in, out, 1); }
void mul_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) { binary_bcast_host(in, out, 2); }
void div_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) { binary_bcast_host(in, out, 3); }

#define ZNN_UNARY_HOST(fname, kname)                                          \
    void fname(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,     \
               const void*) {                                                 \
        Tensor a = in[0]->is_contiguous() ? *in[0] : in[0]->clone();          \
        const long long n = out[0]->numel();                                  \
        kname<<<blocks(n), kBlock, 0, znn::cuda_backend::stream()>>>(dptr(a), dptr(*out[0]), n);       \
    }

ZNN_UNARY_HOST(neg_cuda, neg_k)
ZNN_UNARY_HOST(exp_cuda, exp_k)
ZNN_UNARY_HOST(log_cuda, log_k)
ZNN_UNARY_HOST(sqrt_cuda, sqrt_k)
ZNN_UNARY_HOST(relu_cuda, relu_k)
ZNN_UNARY_HOST(gelu_cuda, gelu_k)
ZNN_UNARY_HOST(sigmoid_cuda, sigmoid_k)
ZNN_UNARY_HOST(tanh_cuda, tanh_k)
ZNN_UNARY_HOST(silu_cuda, silu_k)

// leaky_relu: 斜率是运行时标量, 走不了 UnaryBwd 无参宏 —— 专核
__global__ void leaky_relu_k(const float* x, float* y, long long n, float slope) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = x[i] > 0.f ? x[i] : slope * x[i];
}
void leaky_relu_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                     const void* options) {
    struct LO { float slope; };                 // operators/leaky.cpp 选项镜像
    const float slope = static_cast<const LO*>(options)->slope;
    Tensor a = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    const long long n = out[0]->numel();
    leaky_relu_k<<<blocks(n), kBlock, 0, znn::cuda_backend::stream()>>>(
        dptr(a), dptr(*out[0]), n, slope);
}

// prelu: 逐通道斜率(s 元素数 = 通道数); c = (i/inner)%C
__global__ void prelu_k(const float* x, const float* s, float* y,
                        long long n, int c, long long inner) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    y[i] = v > 0.f ? v : s[(i / inner) % c] * v;
}
void prelu_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                const void*) {
    Tensor a = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    Tensor sp = in[1]->is_contiguous() ? *in[1] : in[1]->clone();
    const long long n = out[0]->numel();
    const int c = (int)a.size(1);
    const long long inner = n / (a.size(0) * c);
    prelu_k<<<blocks(n), kBlock, 0, znn::cuda_backend::stream()>>>(
        dptr(a), dptr(sp), dptr(*out[0]), n, c, inner);
}

void matmul_cuda(KernelContext& ctx, Span<const Tensor*> in, Span<Tensor*> out,
                 const void*) {
    // 非连续视图(如反向里的转置)先材料化(GPU 原生 d2d 拷贝;
    // 后续可用步长识别直接映射 cuBLAS OP_T 免拷贝)
    Tensor a = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    Tensor b = in[1]->is_contiguous() ? *in[1] : in[1]->clone();
    Tensor& y = *out[0];
    const int M = a.size(0), K = a.size(1), N = b.size(1);

    if (ctx.precision == Precision::FP32 && M <= 128 && N <= 128 && K <= 128) {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        small_gemm_k<<<grid, block, 0, znn::cuda_backend::stream()>>>(dptr(a), dptr(b), dptr(y), M, K, N);
        return;
    }

    // 快速路径: 共享 GEMM 原语(cuBLAS, DLL 缺失时 false → 朴素内核)
    if (gemm_cuda(dptr(a), K, dptr(b), N,
                  dptr(y), N, M, N, K,
                  /*b_transposed=*/false, ctx.precision)) {
        return;
    }

    // 备选路径: 朴素内核(DLL 缺失时)
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    matmul_k<<<grid, block, 0, znn::cuda_backend::stream()>>>(dptr(a), dptr(b),
                              dptr(y), M, K, N);
}

// ---- 优化器 host 入口 ----
void sgd_step_cuda(float* p, const float* g, float* vel, long long n,
                   float lr, float momentum, float wd) {
    sgd_k<<<blocks(n), kBlock, 0, znn::cuda_backend::stream()>>>(p, g, vel, n, lr, momentum, wd);
}

void adam_step_cuda(float* p, const float* g, float* m, float* v, long long n,
                    float lr, float b1, float b2, float eps, float wd, float decay,
                    float bias1, float bias2) {
    adam_k<<<blocks(n), kBlock, 0, znn::cuda_backend::stream()>>>(p, g, m, v, n, lr, b1, b2, eps, wd, decay,
                                  bias1, bias2);
}

// ---- unary 反向内部算子(9 算子导数表, 与 shared.cpp unary_deriv 同步) ----
__device__ float unary_deriv_d(int fn, float x, float y, float slope) {
    switch (fn) {
    case 0: return -1.f;                                  // Neg
    case 1: return y;                                     // Exp
    case 2: return 1.f / x;                               // Log
    case 3: return 0.5f / y;                              // Sqrt
    case 4: return x > 0.f ? 1.f : 0.f;                   // ReLU
    case 5: {                                             // GELU
        const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
        const float t = tanhf(inner);
        const float dt = (1.f - t * t) * 0.7978845608f * (1.f + 3.f * 0.044715f * x * x);
        return 0.5f * (1.f + t) + 0.5f * x * dt;
    }
    case 6: return y * (1.f - y);                         // Sigmoid
    case 7: return 1.f - y * y;                           // Tanh
    case 8: {                                             // Silu
        const float sg = 1.f / (1.f + expf(-x));
        return sg + x * sg * (1.f - sg);
    }
    default: return x > 0.f ? 1.f : slope;                // Leaky
    }
}

__global__ void unary_bwd_k(const float* g, const float* x, const float* y,
                            float* gi, long long n, int fn, float slope,
                            const float* ps = nullptr, int c = 0,
                            long long inner = 0) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (fn == 10) {                              // Prelu: 逐通道斜率
        gi[i] = g[i] * (x[i] > 0.f ? 1.f : ps[(i / inner) % c]);
        return;
    }
    gi[i] = g[i] * unary_deriv_d(fn, x[i], y[i], slope);
}

void unary_bwd_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                    const void* options) {
    struct Pc { unsigned char fn; float slope; };   // shared.hpp UnaryBwdPc 布局镜像
    const Pc pc = *static_cast<const Pc*>(options);
    const long long n = out[0]->numel();
    if (pc.fn == 10) {                           // Prelu: in[3] = 斜率缓冲
        const int c = (int)in[1]->size(1);
        const long long inner = n / (in[1]->size(0) * c);
        unary_bwd_k<<<blocks(n), kBlock, 0, znn::cuda_backend::stream()>>>(
            dptr(*in[0]), dptr(*in[1]), dptr(*in[2]), dptr(*out[0]),
            n, 10, 0.f, dptr(*in[3]), c, inner);
        return;
    }
    unary_bwd_k<<<blocks(n), kBlock, 0, znn::cuda_backend::stream()>>>(dptr(*in[0]), dptr(*in[1]),
                                       dptr(*in[2]), dptr(*out[0]),
                                       n, (int)pc.fn, pc.slope);
}

// ---- 通用梯度广播/置换拷贝(sum/mean/permute 反向共用) ----
// out[i] = scale × g[Σ idx[d]·eff[d]]: eff 由宿主按语义预计算
// (sum: 被求和维 eff=0 即广播; mean: 再乘 1/n; permute: 逆置换步长)
struct GradMap {
    int rank;
    long long dims[8];
    long long eff[8];
    float scale;
};

__global__ void grad_bcast_k(const float* g, float* out, long long total,
                             GradMap m) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    long long go = 0, t = i;
    for (int d = m.rank - 1; d >= 0; --d) {
        go += (t % m.dims[d]) * m.eff[d];
        t /= m.dims[d];
    }
    out[i] = m.scale * g[go];
}

void grad_bcast_cuda(const float* g, float* out, long long total, int rank,
                     const long long* dims, const long long* eff, float scale) {
    GradMap m;
    m.rank = rank;
    m.scale = scale;
    for (int d = 0; d < rank; ++d) {
        m.dims[d] = dims[d];
        m.eff[d] = eff[d];
    }
    grad_bcast_k<<<blocks(total), kBlock, 0, znn::cuda_backend::stream()>>>(g, out, total, m);
}

// ---- GradScaler: 梯度 ×(1/s) + inf/nan 检测 ----
__global__ void grad_unscale_k(float* g, float* bad, long long n, float inv) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = g[i] * inv;
    g[i] = v;
    if (!isfinite(v)) *bad = 1.f;   // 各写者写同值, 免原子
}

void grad_unscale_cuda(float* g, float* bad, long long n, float inv) {
    grad_unscale_k<<<blocks(n), kBlock, 0, znn::cuda_backend::stream()>>>(g, bad, n, inv);
}

void memset0_cuda(void* p, size_t bytes) {
    cudaMemsetAsync(p, 0, bytes, stream());
}

} // namespace cuda_backend
} // namespace znn
