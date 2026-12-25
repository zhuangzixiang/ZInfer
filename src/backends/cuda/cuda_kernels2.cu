#include "operator.hpp"
#include "backends/cuda/cuda_backend.hpp"
// ============================================================================
// cuda_kernels2.cu — 第二批 CUDA 内核: softmax / 规约 / 损失 / 卷积 / 池化
// (逐元素与 GEMM 见 cuda_kernels.cu)
// ============================================================================
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace znn {

// 从 shared.hpp 精简(避免 nvcc include 链问题)
struct PoolCallOptions {
    Pool2dOptions pool;
    Shape kernel;
};
namespace cuda_backend {

namespace {
// Optional diagnostic: time 1x1 dense dW vs dX in conv2d_grad_cuda.
struct ConvGradProfile {
    double dw_ms = 0.0, dx_ms = 0.0;
    int calls = 0;
    ~ConvGradProfile() {
        if (std::getenv("ZNN_CONV_GRAD_PROFILE") && calls > 0)
            std::fprintf(stderr, "[conv_grad_profile] 1x1 calls=%d dW=%.2fms dX=%.2fms\n",
                         calls, dw_ms, dx_ms);
    }
};
ConvGradProfile g_conv_grad_profile;

inline void profile_sync(znn::cuda_backend::cuda_stream_raw s) {
    cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(s));
}

} // namespace

namespace {

constexpr int kBlock = 256;

void require_contiguous1c(const Tensor& x, const Tensor& y) {
    if (!x.is_contiguous() || !y.is_contiguous()) {
        throw std::runtime_error("znn cuda: needs contiguous (v1)");
    }
}

void require_contiguous2c(const Tensor& a, const Tensor& b, const Tensor& y) {
    if (!a.is_contiguous() || !b.is_contiguous() || !y.is_contiguous()) {
        throw std::runtime_error("znn cuda: needs contiguous (v1)");
    }
}

} // namespace

// ---- softmax(末维; 行内多线程两遍归约, 数值稳定) ----
__global__ void softmax_lastdim_k(const float* x, float* y, int64_t n, int64_t d) {
    const int64_t r = blockIdx.x * (int64_t)blockDim.y + threadIdx.y;
    if (r >= n) return;
    const float* xr = x + r * d;
    float* yr = y + r * d;
    extern __shared__ float red[];                       // [2][blockDim.y][blockDim.x]
    float* smax = red;
    float* ssum = red + blockDim.y * blockDim.x;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int lane = ty * blockDim.x + tx;

    float local_max = -3.4e38f;                          // 1) 行最大
    for (int64_t i = tx; i < d; i += blockDim.x) {
        local_max = local_max < xr[i] ? xr[i] : local_max;
    }
    smax[lane] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {       // warp 树归约
        if (tx < s) smax[lane] = smax[lane] < smax[lane + s] ? smax[lane + s] : smax[lane];
        __syncthreads();
    }
    const float row_max = smax[ty * blockDim.x];

    float local_sum = 0.f;                               // 2) exp 求和
    for (int64_t i = tx; i < d; i += blockDim.x) {
        yr[i] = expf(xr[i] - row_max);
        local_sum += yr[i];
    }
    ssum[lane] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s) ssum[lane] += ssum[lane + s];
        __syncthreads();
    }
    const float row_sum = ssum[ty * blockDim.x];
    for (int64_t i = tx; i < d; i += blockDim.x) {
        yr[i] /= row_sum;                                // 3) 归一化
    }
}

// One warp per row avoids the shared-memory two-dimensional reduction used by
// the general kernel. This is the common small-classifier/attention case.
__global__ void softmax_small_k(const float* x, float* y, int64_t n, int d) {
    const int64_t r = blockIdx.x;
    if (r >= n) return;
    const int lane = threadIdx.x;
    const float* xr = x + r * d;
    float* yr = y + r * d;
    float m = -3.4e38f;
    for (int i = lane; i < d; i += 32) m = fmaxf(m, xr[i]);
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffff, m, off));
    m = __shfl_sync(0xffffffff, m, 0);
    float s = 0.f;
    for (int i = lane; i < d; i += 32) {
        yr[i] = expf(xr[i] - m);
        s += yr[i];
    }
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
    s = __shfl_sync(0xffffffff, s, 0);
    for (int i = lane; i < d; i += 32) yr[i] /= s;
}

// 任意 dim 的 softmax: 每 warp 负责一行(沿 dim 的 stride 步进),
// 外层下标经 odims/xstr 步长表折算基址(与 reduce_any_k 同构)。
struct SoftmaxDimIn {
    int rank;                  // 去掉 softmax 维后的维数
    long long odims[8];
    long long xstr[8];
    long long n_dim;
    long long s_dim;           // x/y 同形(连续化后)步长一致
};

__global__ void softmax_dim_k(const float* x, float* y, long long rows,
                              SoftmaxDimIn m) {
    const int64_t r = blockIdx.x * (int64_t)blockDim.y + threadIdx.y;
    if (r >= rows) return;
    int64_t t = r, base = 0;
    for (int d = m.rank - 1; d >= 0; --d) {
        base += (t % m.odims[d]) * m.xstr[d];
        t /= m.odims[d];
    }
    const int lane = threadIdx.x;
    const float* xr = x + base;
    float* yr = y + base;
    float mx = -3.4e38f;
    for (int64_t i = lane; i < m.n_dim; i += 32)
        mx = fmaxf(mx, xr[i * m.s_dim]);
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    mx = __shfl_sync(0xffffffff, mx, 0);
    float s = 0.f;
    for (int64_t i = lane; i < m.n_dim; i += 32) {
        yr[i * m.s_dim] = expf(xr[i * m.s_dim] - mx);
        s += yr[i * m.s_dim];
    }
    for (int off = 16; off > 0; off >>= 1)
        s += __shfl_down_sync(0xffffffff, s, off);
    s = __shfl_sync(0xffffffff, s, 0);
    for (int64_t i = lane; i < m.n_dim; i += 32) yr[i * m.s_dim] /= s;
}

// upsample2x_nearest: 每线程写 2×2 块(单遍直写, 免 cat+reshape 组合拷贝)
__global__ void upsample2x_k(const float* x, float* y, long long total,
                             long long w_in, long long w_out) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long w = i % w_in;
    const long long r = i / w_in;
    const float v = x[i];
    float* dst = y + r * 2 * w_out + w * 2;
    dst[0] = v;
    dst[1] = v;
    dst[w_out] = v;
    dst[w_out + 1] = v;
}

void upsample2x_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                     const void*) {
    const Tensor& x = *in[0];
    const long long w_in = x.size(3);
    const long long hw_in = x.size(2) * w_in;
    const long long total = x.numel();
    // 输入连续时按平面索引; 非连续走 ref 级材料化
    Tensor xc = x.is_contiguous() ? x : x.clone();
    upsample2x_k<<<(unsigned)((total + kBlock - 1) / kBlock), kBlock, 0, znn::cuda_backend::stream()>>>(
        dptr(xc), dptr(*out[0]), total, w_in, w_in * 2);
}

// pixel_shuffle: 子像素重排(NCHW)。inv=0: y[N,C,H·r,W·r] ← x[N,C·r²,H·W];
// inv=1: 逆映射(反传伴随, 纯置换无归约)。相邻线程 → 相邻输出元素 = 合并写。
__global__ void pixel_shuffle_k(const float* x, float* y, long long total,
                                long long c, long long h, long long w,
                                long long r, int inv) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (!inv) {
        const long long wr = w * r, hr = h * r;
        const long long ow = i % wr;
        const long long t0 = i / wr;
        const long long oh = t0 % hr;
        const long long t1 = t0 / hr;
        const long long cc = t1 % c, n = t1 / c;
        y[i] = x[((n * c + cc) * r * r + (oh % r) * r + ow % r) * h * w
                 + (oh / r) * w + ow / r];
    } else {
        const long long wv = i % w;
        const long long t0 = i / w;
        const long long hv = t0 % h;
        const long long t1 = t0 / h;
        const long long cr2 = c * r * r;
        const long long k = t1 % cr2, n = t1 / cr2;
        const long long cc = k / (r * r), ki = (k / r) % r, kj = k % r;
        const long long wr = w * r, hr = h * r;
        y[i] = x[((n * c + cc) * hr + hv * r + ki) * wr + wv * r + kj];
    }
}
void pixel_shuffle_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                        const void* options) {
    struct PS { int64_t r; int32_t inverse; };   // operators/pixel_shuffle.cpp 选项镜像
    const auto* ps = static_cast<const PS*>(options);
    Tensor xc = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    const Tensor& x = xc;
    const long long r = ps->r;
    // c/h/w 统一取"小边"语义: inv=0 时来自输入, inv=1 时来自输入(=dx 形状的缩小侧)
    const long long c = ps->inverse ? x.size(1) : x.size(1) / (r * r);
    const long long h = ps->inverse ? x.size(2) / r : x.size(2);
    const long long w = ps->inverse ? x.size(3) / r : x.size(3);
    const long long total = out[0]->numel();
    pixel_shuffle_k<<<(unsigned)((total + kBlock - 1) / kBlock), kBlock, 0,
                      znn::cuda_backend::stream()>>>(
        dptr(xc), dptr(*out[0]), total, c, h, w, r, ps->inverse);
}

void softmax_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                  const void* options) {
    Tensor xc = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    const Tensor& x = xc;
    // softmax 维来自选项(此前无视 dim 恒取末维 —— 语义错误)
    const int64_t dim_req = static_cast<const int64_t*>(options)[0];
    const int64_t dim = dim_req < 0 ? dim_req + x.dim_count() : dim_req;
    if (dim == x.dim_count() - 1) {              // 末维: 专用快路径
        const int64_t d = x.size(-1);
        const int64_t n = x.numel() / d;
        if (d <= 32) {
            softmax_small_k<<<static_cast<unsigned>(n), 32, 0, znn::cuda_backend::stream()>>>(dptr(x), dptr(*out[0]),
                                                              n, static_cast<int>(d));
            return;
        }
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned>((n + 7) / 8));
        softmax_lastdim_k<<<grid, block, 2 * 8 * 32 * sizeof(float), znn::cuda_backend::stream()>>>(
            dptr(x), dptr(*out[0]), n, d);
        return;
    }
    // 一般维: 连续输入上按步长表逐行 softmax
    SoftmaxDimIn m;
    m.n_dim = x.size(dim);
    m.s_dim = x.strides()[dim];
    m.rank = 0;
    int64_t rows = 1;
    for (int64_t d = 0; d < x.dim_count(); ++d) {
        if (d == dim) continue;
        m.odims[m.rank] = x.size(d);
        m.xstr[m.rank] = x.strides()[d];
        ++m.rank;
        rows *= x.size(d);
    }
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned>((rows + 7) / 8));
    softmax_dim_k<<<grid, block, 0, znn::cuda_backend::stream()>>>(dptr(x), dptr(*out[0]), rows, m);
}

// ---- sum / mean 任意维规约: 每线程沿 dim 求和(与 CPU 语义一致;
// 此前内核只支持末维, 无视 dim 选项 —— 存量缺口, 本块修复) ----
// options 布局与 shared.hpp 的 ReduceAttrs 保持一致(规避 nvcc 包含链)
struct ReduceCallOptions {
    int64_t dim;
    bool keepdim;
};

struct ReduceIn {
    int rank;                  // 去掉被规约维后的维数
    long long odims[8];
    long long xstr[8];
    long long n_dim;
    long long s_dim;
    float scale;               // sum 传 1, mean 传 1/n
};

// 两段式规约: 每输出由 nseg 个块分段求和(块内树归约, 固定分段 → 确定性),
// 再由末核逐输出合并。此前一线程一输出串行扫全维, 输出数少(dim0/标量)
// 时整卡只有一两个块在跑, 万元素级规约达 10ms 量级。
constexpr int kRedBlk = 256;

__global__ void reduce_part_k(const float* x, float* part, long long seg,
                              ReduceIn m) {
    const long long o = blockIdx.x;            // 输出
    const long long p = blockIdx.y;            // 段号
    __shared__ float sh[kRedBlk];
    long long t = o, base = 0;
    for (int d = m.rank - 1; d >= 0; --d) {
        base += (t % m.odims[d]) * m.xstr[d];
        t /= m.odims[d];
    }
    const long long begin = p * seg;
    const long long end = begin + seg < m.n_dim ? begin + seg : m.n_dim;
    float acc = 0.f;
    for (long long j = begin + threadIdx.x; j < end; j += kRedBlk)
        acc += x[base + j * m.s_dim];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = kRedBlk / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[o * gridDim.y + p] = sh[0];
}

__global__ void reduce_final_k(const float* part, float* y, long long total, long long nseg,
                               float scale) {
    const long long o = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (o >= total) return;
    float acc = 0.f;
    for (long long p = 0; p < nseg; ++p) acc += part[o * nseg + p];
    y[o] = acc * scale;
}

static void reduce_host(Span<const Tensor*> in, Span<Tensor*> out,
                        const void* options, bool is_mean) {
    Tensor xc = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    const Tensor& x = xc;
    const ReduceCallOptions* a = static_cast<const ReduceCallOptions*>(options);
    const int64_t dim = a->dim < 0 ? a->dim + x.dim_count() : a->dim;
    ReduceIn m;
    m.n_dim = x.size(dim);
    m.s_dim = x.strides()[dim];
    m.scale = is_mean ? 1.f / (float)m.n_dim : 1.f;
    m.rank = 0;
    for (int64_t d = 0; d < x.dim_count(); ++d) {   // keepdim 的 1 长维贡献 0, 可跳过
        if (d == dim) continue;
        m.odims[m.rank] = x.size(d);
        m.xstr[m.rank] = x.strides()[d];
        ++m.rank;
    }
    const long long total = out[0]->numel();
    // 分段策略: 段长约 4×kRedBlk, 输出少时提高并行(上限防爆显存)
    long long nseg = (m.n_dim + 4 * kRedBlk - 1) / (4 * kRedBlk);
    if (nseg > 4096) nseg = 4096;
    if (nseg < 1) nseg = 1;
    const long long seg = (m.n_dim + nseg - 1) / nseg;
    Tensor part = Tensor::empty(Shape{total * nseg}, DType::F32, Device::CUDA);
    dim3 grid((unsigned)total, (unsigned)nseg);
    reduce_part_k<<<grid, kRedBlk, 0, znn::cuda_backend::stream()>>>(dptr(x), dptr(part), seg, m);
    reduce_final_k<<<(unsigned)((total + kRedBlk - 1) / kRedBlk), kRedBlk, 0, znn::cuda_backend::stream()>>>(
        dptr(part), dptr(*out[0]), total, nseg, m.scale);
}

void sum_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
              const void* options) {
    reduce_host(in, out, options, /*is_mean=*/false);
}

void mean_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
               const void* options) {
    reduce_host(in, out, options, /*is_mean=*/true);
}

// ---- cross_entropy(logits[N,C] + targets[N] → 标量, 单块两遍) ----
__global__ void cross_entropy_k(const float* x, const int64_t* t, float* loss,
                                int64_t n, int64_t c) {
    extern __shared__ float acc[];
    float l = 0.f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float* row = x + i * c;
        float m = row[0];
        for (int64_t j = 1; j < c; ++j) m = m < row[j] ? row[j] : m;
        float s = 0.f;
        for (int64_t j = 0; j < c; ++j) s += expf(row[j] - m);
        l += m + logf(s) - row[t[i]];
    }
    acc[threadIdx.x] = l;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < blockDim.x; ++i) s += acc[i];
        loss[0] = s / static_cast<float>(n);
    }
}

void cross_entropy_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                        const void*) {
    require_contiguous2c(*in[0], *in[1], *out[0]);
    const Tensor& x = *in[0];
    cross_entropy_k<<<1, kBlock, kBlock * sizeof(float), znn::cuda_backend::stream()>>>(
        dptr(x), dptr_i64(*in[1]), dptr(*out[0]),
        x.size(0), x.size(1));
}

// ---- mse(同形 → 标量) ----
__global__ void mse_k(const float* p, const float* t, float* loss, int64_t n) {
    extern __shared__ float acc[];
    float l = 0.f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = p[i] - t[i];
        l += d * d;
    }
    acc[threadIdx.x] = l;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < blockDim.x; ++i) s += acc[i];
        loss[0] = s / static_cast<float>(n);
    }
}

void mse_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    require_contiguous2c(*in[0], *in[1], *out[0]);
    mse_k<<<1, kBlock, kBlock * sizeof(float), znn::cuda_backend::stream()>>>(
        dptr(*in[0]), dptr(*in[1]), dptr(*out[0]),
        in[0]->numel());
}

// ---- conv2d(每线程一个输出元素, 直接朴素含分组) ----
// 尾部偏置+激活(b 为空指针时跳过; act: 0 无 / 1 relu / 2 silu)
__device__ __forceinline__ float conv_tail(float v, const float* b, int oc, int act) {
    if (b) v += b[oc];
    if (act == 1) return v > 0.f ? v : 0.f;
    if (act == 2) return v / (1.f + expf(-v));
    return v;
}
__global__ void conv2d_k(const float* x, const float* w, const float* b, float* y,
                         int N, int C, int H, int W, int O, int KH, int KW,
                         int HO, int WO,
                         int sh, int sw, int ph, int pw, int dh, int dw, int G,
                         int act) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * O * HO * WO;
    if (i >= total) return;
    const int wo = i % WO;
    const int64_t t0 = i / WO;
    const int ho = t0 % HO;
    const int64_t t1 = t0 / HO;
    const int oc = t1 % O;
    const int n = t1 / O;
    const int Cg = C / G;
    const int Og = O / G;
    const int g = oc / Og;
    float acc = 0.f;
    for (int c = g * Cg; c < (g + 1) * Cg; ++c) {
        for (int ki = 0; ki < KH; ++ki) {
            const int ii = ho * sh + ki * dh - ph;
            if (ii < 0 || ii >= H) continue;
            for (int kj = 0; kj < KW; ++kj) {
                const int jj = wo * sw + kj * dw - pw;
                if (jj < 0 || jj >= W) continue;
                acc += x[((n * C + c) * H + ii) * W + jj]
                     * w[(((int64_t)oc * Cg + (c - g * Cg)) * KH + ki) * KW + kj];
            }
        }
    }
    y[i] = conv_tail(acc, b, int(oc), act);
}

// ---- 3×3 密集卷积 implicit GEMM 寄存器块内核(VK conv_tile 的 CUDA 同构) ----
// 免全局 im2col 物化(im2col 路径每层搬 151MB, 34 层 x4v3 ≈10GB, TF32/FP16
// 均无收益 = 搬运墙铁证)。线程块 32×8(行 = warp), 工作组算 (8·TM) 通道 ×
// (32·TN) 空间位置的输出块, 每线程持 TM×TN 寄存器累加块; K = 输入通道 × 9
// 抽头, 每步一个通道的 9 抽头经共享双缓冲喂寄存器, DEPTH 组寄存器轮转预取。
// 累加次序与 VK 同构(通道外层/抽头内层), 越界一律钳制下标 + 置零, 稳态循环
// 无分支。尾部偏置+激活直接写出。步幅/填充任意, 膨胀恒 1, groups 恒 1。
// 分块按 VK 同款实测代价表选(换 GPU 量级后须重标; VK 端 SLOTS≤4 会用
// DEPTH=8 的更深预取, 这里统一 4/2 两档 —— 小分块本就少在大赛形状胜出)。
#define CT_TAPS 9
template <int TM, int TN, int DEPTH>
__global__ void __launch_bounds__(256)
conv_tile3x3_k(const float* __restrict__ x, const float* __restrict__ wt,
               const float* __restrict__ bs, float* __restrict__ y,
               int n, int c, int h, int w, int o, int ho, int wo,
               int sh, int sw, int ph, int pw, int act, int has_bias) {
    constexpr int CT_BM = 8 * TM;
    constexpr int CT_BN = 32 * TN;
    constexpr int CT_NAS = (CT_BM * CT_TAPS + 255) / 256;   // 每线程权重槽数
    constexpr int CT_NSLOT = (CT_BN * CT_TAPS + 255) / 256; // 每线程输入槽数
    constexpr int CT_SLOTS = CT_NAS + CT_NSLOT;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int lr = threadIdx.y, lc = threadIdx.x;
    const int bn = blockIdx.z;
    const int oc0 = blockIdx.y * CT_BM, pos0 = blockIdx.x * CT_BN;
    const int spatial = ho * wo;
    const int pj = tid % CT_BN;                  // 本线程装载的块内位置
    const int tr = tid / CT_BN, step = 256 / CT_BN;  // 轮转到的抽头槽位
    const bool pos_ok = pos0 + pj < spatial;
    int base_row = 0, base_col = 0;              // 输入窗口左上角(可为负)
    if (pos_ok) {
        const int hpo = (pos0 + pj) / wo, wpo = (pos0 + pj) - hpo * wo;
        base_row = hpo * sh - ph;
        base_col = wpo * sw - pw;
    }
    const int64_t plane = (int64_t)bn * c * h * w;
    __shared__ float4 sAv[2][CT_TAPS + 1][CT_BM / 4];   // 权重块 [抽头][通道]
    __shared__ float4 sBv[2][CT_TAPS + 1][CT_BN / 4];   // 输入块 [抽头][位置]
    // 多出的末行是废弃行: 越界槽写进去, 免分支
    // 权重槽(线程序号 → 抽头主序): 行偏移钳制在组内, 读后由装载守卫置零
    int arow[CT_NAS];
    #pragma unroll
    for (int k = 0; k < CT_NAS; ++k) {
        const int e = tid + k * 256;
        int row = oc0 + e % CT_BM;
        row = row < o ? row : o - 1;
        arow[k] = e < CT_BM * CT_TAPS ? row * (c * CT_TAPS) + e / CT_BM : 0;
    }
    // 输入槽: 偏移/有效性循环外一次算好(偏移钳制在图像内, 读后置 0)
    int xoff[CT_NSLOT];
    bool xval[CT_NSLOT];
    #pragma unroll
    for (int k = 0; k < CT_NSLOT; ++k) {
        const int e = tr + k * step;
        const int ih = base_row + e / 3;
        const int iw = base_col + e % 3;
        xval[k] = e < CT_TAPS && pos_ok && ih >= 0 && ih < h && iw >= 0 && iw < w;
        xoff[k] = (ih < 0 ? 0 : (ih >= h ? h - 1 : ih)) * w
                + (iw < 0 ? 0 : (iw >= w ? w - 1 : iw));
    }

    // 装第 LI 步(K 步 = 输入通道): 权重按预算行偏移, 输入按预算像素偏移;
    // 步号 ≥ K 时钳位重读但权重置零 → 多算的步不贡献累加
#define ZNN_LOAD(LI, RL)                                                       \
    {                                                                          \
        const int li = min(LI, c - 1);                                         \
        const int64_t xb = plane + (int64_t)li * h * w;                        \
        const int64_t wb = (int64_t)li * CT_TAPS;                              \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NAS; ++k)                                       \
            RL[k] = (LI) < c ? __ldg(wt + wb + arow[k]) : 0.f;                 \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NSLOT; ++k) {                                   \
            const float r = __ldg(x + xb + xoff[k]);                           \
            RL[CT_NAS + k] = xval[k] ? r : 0.f;                                \
        }                                                                      \
    }
    // 寄存器组写入共享块: 权重槽 → (抽头, 通道), 输入槽 → (抽头, 位置)
#define ZNN_STORE(RS, SB)                                                      \
    {                                                                          \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NAS; ++k) {                                     \
            const int e = min(tid + k * 256, CT_BM * CT_TAPS), oc = e % CT_BM; \
            (&sAv[SB][e / CT_BM][oc >> 2].x)[oc & 3] = RS[k];                  \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NSLOT; ++k)                                     \
            (&sBv[SB][min(tr + k * step, CT_TAPS)][pj >> 2].x)[pj & 3]         \
                = RS[CT_NAS + k];                                              \
    }
    // 累加第 Q 步: 每线程 TM 通道 × TN 位置的外积; a/b 支持 4 的倍数(vec4)
    // 与非倍数(标量分量)两种取法 —— 与 VK 着色器同构
#define ZNN_MAC(Q, CB)                                                         \
    {                                                                          \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < CT_TAPS; ++t) {                                    \
            float a[TM], b[TN];                                                \
            if (TM % 4 == 0) {                                                 \
                _Pragma("unroll")                                              \
                for (int u = 0; u < TM / 4; ++u) {                             \
                    const float4 v = sAv[CB][t][TM / 4 * lr + u];              \
                    a[4 * u] = v.x; a[4 * u + 1] = v.y;                        \
                    a[4 * u + 2] = v.z; a[4 * u + 3] = v.w;                    \
                }                                                              \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int u = 0; u < TM; ++u)                                   \
                    a[u] = (&sAv[CB][t][(TM * lr + u) >> 2].x)[(TM * lr + u) & 3]; \
            }                                                                  \
            if (TN % 4 == 0) {                                                 \
                _Pragma("unroll")                                              \
                for (int u = 0; u < TN / 4; ++u) {                             \
                    const float4 v = sBv[CB][t][TN / 4 * lc + u];              \
                    b[4 * u] = v.x; b[4 * u + 1] = v.y;                        \
                    b[4 * u + 2] = v.z; b[4 * u + 3] = v.w;                    \
                }                                                              \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int u = 0; u < TN; ++u)                                   \
                    b[u] = (&sBv[CB][t][(TN * lc + u) >> 2].x)[(TN * lc + u) & 3]; \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int u = 0; u < TM; ++u)                                       \
                _Pragma("unroll")                                              \
                for (int v = 0; v < TN; ++v)                                   \
                    acc[u][v] += a[u] * b[v];                                  \
        }                                                                      \
    }
#define ZNN_STEP(Q, CB, RS, LI, RL)                                            \
    {                                                                          \
        ZNN_MAC(Q, CB)                                                         \
        ZNN_STORE(RS, 1 - (CB))                                                \
        ZNN_LOAD(LI, RL)                                                       \
        __syncthreads();                                                       \
    }

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    // 序言: 前 DEPTH 步装进 DEPTH 组寄存器, 第 0 步写入共享块 0; 主循环手写
    // 展开(每组下标都是编译期常量), 进第 q 步时 r[(q+1)%DEPTH] 放着第 q+1 步
    float r0[CT_SLOTS], r1[CT_SLOTS], r2[CT_SLOTS], r3[CT_SLOTS];
    ZNN_LOAD(0, r0)
    if (DEPTH > 1) ZNN_LOAD(1, r1)
    if (DEPTH > 2) ZNN_LOAD(2, r2)
    if (DEPTH > 3) ZNN_LOAD(3, r3)
    ZNN_STORE(r0, 0)
    __syncthreads();
    if (DEPTH == 2) {
        for (int q = 0; q < c; q += 2) {
            ZNN_STEP(q, q & 1, r1, q + 2, r0)
            ZNN_STEP(q + 1, (q + 1) & 1, r0, q + 3, r1)
        }
    } else {
        for (int q = 0; q < c; q += 4) {
            ZNN_STEP(q, q & 1, r1, q + 4, r0)
            ZNN_STEP(q + 1, (q + 1) & 1, r2, q + 5, r1)
            ZNN_STEP(q + 2, (q + 2) & 1, r3, q + 6, r2)
            ZNN_STEP(q + 3, (q + 3) & 1, r0, q + 7, r3)
        }
    }

    const int orow = oc0 + TM * lr;            // 本线程首个输出通道
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int oc = orow + i;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int p = pos0 + TN * lc + j;
            if (oc < o && p < spatial) {
                float v = acc[i][j];
                if (has_bias) v += __ldg(bs + oc);
                y[((int64_t)bn * o + oc) * spatial + p] =
                    act == 1 ? fmaxf(v, 0.f)
                             : act == 2 ? v / (1.f + __expf(-v)) : v;
            }
        }
    }
}

// halo 变体(sw==1 且 WO % BN == 0 专属): 块内位置同输出行、输入列窗连续,
// 输入侧改存"每行抽头一条 BN+2 光环行"—— MAC 时每线程每行抽头只装
// TN+2 值滑窗, 3 个列抽头共享(b 侧共享读减半), 且协作装载列连续=全局
// 访问合并。累加次序 3ki+kj 与基础版逐位相同。
template <int TM, int TN, int DEPTH>
__global__ void __launch_bounds__(256)
conv_tile3x3h_k(const float* __restrict__ x, const float* __restrict__ wt,
                const float* __restrict__ bs, float* __restrict__ y,
                int n, int c, int h, int w, int o, int ho, int wo,
                int sh, int ph, int pw, int act, int has_bias) {
    constexpr int CT_BM = 8 * TM;
    constexpr int CT_BN = 32 * TN;
    constexpr int CT_NAS = (CT_BM * CT_TAPS + 255) / 256;
    constexpr int CT_NHV = 3 * (CT_BN + 2);                  // halo 值总数
    constexpr int CT_NHS = (CT_NHV + 255) / 256;             // 每线程 halo 槽
    constexpr int CT_SLOTS = CT_NAS + CT_NHS;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int lr = threadIdx.y, lc = threadIdx.x;
    const int bn = blockIdx.z;
    const int oc0 = blockIdx.y * CT_BM, pos0 = blockIdx.x * CT_BN;
    const int spatial = ho * wo;
    const int ho0 = pos0 / wo;                               // 块内统一输出行
    const int rb = ho0 * sh - ph;                            // 输入行基
    const int cb = int(pos0 % wo) - pw;                      // 输入列基(左光环)
    const int64_t plane = (int64_t)bn * c * h * w;
    __shared__ float4 sAv[2][CT_TAPS + 1][CT_BM / 4];
    __shared__ float sH[2][3][CT_BN + 2];
    int arow[CT_NAS];
    #pragma unroll
    for (int k = 0; k < CT_NAS; ++k) {
        const int e = tid + k * 256;
        int row = oc0 + e % CT_BM;
        row = row < o ? row : o - 1;
        arow[k] = e < CT_BM * CT_TAPS ? row * (c * CT_TAPS) + e / CT_BM : 0;
    }
    // halo 槽: s = tid + k·256 → (ki, q); 行出界整行零, 列出界单点零
    int hki[CT_NHS], hq[CT_NHS];
    bool hval[CT_NHS];
    int64_t hoff[CT_NHS];
    #pragma unroll
    for (int k = 0; k < CT_NHS; ++k) {
        const int s = tid + k * 256;
        const bool ok = s < CT_NHV;
        const int ss = ok ? s : CT_NHV - 1;
        hki[k] = ss / (CT_BN + 2);
        hq[k] = ss - hki[k] * (CT_BN + 2);
        const int ih = rb + hki[k], iw = cb + hq[k];
        hval[k] = ok && ih >= 0 && ih < h && iw >= 0 && iw < w;
        hoff[k] = (ih < 0 ? 0 : (ih >= h ? h - 1 : ih)) * (int64_t)w
                + (iw < 0 ? 0 : (iw >= w ? w - 1 : iw));
    }

#define ZH_LOAD(LI, RL)                                                       \
    {                                                                          \
        const int li = min(LI, c - 1);                                         \
        const int64_t xb = plane + (int64_t)li * h * w;                        \
        const int64_t wb = (int64_t)li * CT_TAPS;                              \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NAS; ++k)                                       \
            RL[k] = (LI) < c ? __ldg(wt + wb + arow[k]) : 0.f;                 \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NHS; ++k) {                                     \
            const float r = __ldg(x + xb + hoff[k]);                           \
            RL[CT_NAS + k] = hval[k] ? r : 0.f;                                \
        }                                                                      \
    }
#define ZH_STORE(RS, SB)                                                      \
    {                                                                          \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NAS; ++k) {                                     \
            const int e = min(tid + k * 256, CT_BM * CT_TAPS), oc = e % CT_BM; \
            (&sAv[SB][e / CT_BM][oc >> 2].x)[oc & 3] = RS[k];                  \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NHS; ++k)                                       \
            if (tid + k * 256 < CT_NHV)                                        \
                sH[SB][hki[k]][hq[k]] = RS[CT_NAS + k];                        \
    }
#define ZH_MAC(Q, CB)                                                         \
    {                                                                          \
        _Pragma("unroll")                                                      \
        for (int ki = 0; ki < 3; ++ki) {                                       \
            float win[TN + 2];                                                 \
            _Pragma("unroll")                                                  \
            for (int u = 0; u < TN + 2; ++u)                                   \
                win[u] = sH[CB][ki][TN * lc + u];                              \
            _Pragma("unroll")                                                  \
            for (int kj = 0; kj < 3; ++kj) {                                   \
                float a[TM], b[TN];                                            \
                if (TM % 4 == 0) {                                             \
                    _Pragma("unroll")                                          \
                    for (int u = 0; u < TM / 4; ++u) {                         \
                        const float4 v = sAv[CB][3 * ki + kj][TM / 4 * lr + u];\
                        a[4 * u] = v.x; a[4 * u + 1] = v.y;                    \
                        a[4 * u + 2] = v.z; a[4 * u + 3] = v.w;                \
                    }                                                          \
                } else {                                                       \
                    _Pragma("unroll")                                          \
                    for (int u = 0; u < TM; ++u)                               \
                        a[u] = (&sAv[CB][3 * ki + kj][(TM * lr + u) >> 2].x)[(TM * lr + u) & 3]; \
                }                                                              \
                _Pragma("unroll")                                              \
                for (int u = 0; u < TN; ++u) b[u] = win[kj + u];               \
                _Pragma("unroll")                                              \
                for (int u = 0; u < TM; ++u)                                   \
                    _Pragma("unroll")                                          \
                    for (int v = 0; v < TN; ++v)                               \
                        acc[u][v] += a[u] * b[v];                              \
            }                                                                  \
        }                                                                      \
    }
#define ZH_STEP(Q, CB, RS, LI, RL)                                            \
    {                                                                          \
        ZH_MAC(Q, CB)                                                          \
        ZH_STORE(RS, 1 - (CB))                                                 \
        ZH_LOAD(LI, RL)                                                        \
        __syncthreads();                                                       \
    }

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    float r0[CT_SLOTS], r1[CT_SLOTS], r2[CT_SLOTS], r3[CT_SLOTS];
    ZH_LOAD(0, r0)
    if (DEPTH > 1) ZH_LOAD(1, r1)
    if (DEPTH > 2) ZH_LOAD(2, r2)
    if (DEPTH > 3) ZH_LOAD(3, r3)
    ZH_STORE(r0, 0)
    __syncthreads();
    if (DEPTH == 2) {
        for (int q = 0; q < c; q += 2) {
            ZH_STEP(q, q & 1, r1, q + 2, r0)
            ZH_STEP(q + 1, (q + 1) & 1, r0, q + 3, r1)
        }
    } else {
        for (int q = 0; q < c; q += 4) {
            ZH_STEP(q, q & 1, r1, q + 4, r0)
            ZH_STEP(q + 1, (q + 1) & 1, r2, q + 5, r1)
            ZH_STEP(q + 2, (q + 2) & 1, r3, q + 6, r2)
            ZH_STEP(q + 3, (q + 3) & 1, r0, q + 7, r3)
        }
    }

    const int orow = oc0 + TM * lr;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int oc = orow + i;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int p = pos0 + TN * lc + j;
            if (oc < o && p < spatial) {
                float v = acc[i][j];
                if (has_bias) v += __ldg(bs + oc);
                y[((int64_t)bn * o + oc) * spatial + p] =
                    act == 1 ? fmaxf(v, 0.f)
                             : act == 2 ? v / (1.f + __expf(-v)) : v;
            }
        }
    }
}

// NCHW im2col: adjacent threads visit adjacent spatial positions. Columns
// are [N, C*KH*KW, HO*WO], allowing W*col to write NCHW directly.
__global__ void im2col_k(const float* x, float* col,
 int N,int C,int H,int W,int HO,int WO,int KH,int KW,
 int sh,int sw,int ph,int pw,int dh,int dw) {
 const int64_t i=blockIdx.x*int64_t(blockDim.x)+threadIdx.x;
 const int64_t spatial=int64_t(HO)*WO;
 if(i>=int64_t(N)*C*spatial)return;
 const int64_t pos=i%spatial,nc=i/spatial;
 const int ho=pos/WO,wo=pos%WO;
 const float* src=x+nc*H*W;
 for(int ki=0;ki<KH;++ki)for(int kj=0;kj<KW;++kj) {
  int h=ho*sh+ki*dh-ph,w=wo*sw+kj*dw-pw;
  col[(nc*KH*KW+ki*KW+kj)*spatial+pos]=(h<0||h>=H||w<0||w>=W)?0.f:src[h*W+w];
 }
}

// ---- 池化反向(每线程一个输出元素, 重算窗口后原子散射) ----
__global__ void max_pool_grad_k(const float* x, const float* g, float* dx,
                                long long total, int H, int W, int HO, int WO,
                                int kh, int kw, int sh, int sw, int ph, int pw) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int wo = i % WO;
    const long long t = i / WO;
    const int ho = t % HO;
    const long long nc = t / HO;
    const float* xc = x + nc * (long long)H * W;
    long long bmax = -1;
    float m = -3.4e38f;
    for (int ki = 0; ki < kh; ++ki) {
        const int ii = ho * sh + ki - ph;
        if (ii < 0 || ii >= H) continue;
        for (int kj = 0; kj < kw; ++kj) {
            const int jj = wo * sw + kj - pw;
            if (jj < 0 || jj >= W) continue;
            if (xc[(long long)ii * W + jj] > m) {
                m = xc[(long long)ii * W + jj];
                bmax = (long long)ii * W + jj;
            }
        }
    }
    if (bmax >= 0) {
        atomicAdd(dx + nc * (long long)H * W + bmax, g[i]);
    }
}

__global__ void avg_pool_grad_k(const float* g, float* dx, long long total,
                                int H, int W, int HO, int WO,
                                int kh, int kw, int sh, int sw, int ph, int pw) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int wo = i % WO;
    const long long t = i / WO;
    const int ho = t % HO;
    const long long nc = t / HO;
    int cnt = 0;
    for (int ki = 0; ki < kh; ++ki) {
        const int ii = ho * sh + ki - ph;
        if (ii < 0 || ii >= H) continue;
        for (int kj = 0; kj < kw; ++kj) {
            const int jj = wo * sw + kj - pw;
            if (jj < 0 || jj >= W) continue;
            ++cnt;
        }
    }
    const float share = g[i] / (float)cnt;
    for (int ki = 0; ki < kh; ++ki) {
        const int ii = ho * sh + ki - ph;
        if (ii < 0 || ii >= H) continue;
        for (int kj = 0; kj < kw; ++kj) {
            const int jj = wo * sw + kj - pw;
            if (jj < 0 || jj >= W) continue;
            atomicAdd(dx + nc * (long long)H * W + ii * W + jj, share);
        }
    }
}

void max_pool_grad_cuda(const float* x, const float* g, float* dx, long long total,
                        int H, int W, int HO, int WO,
                        int kh, int kw, int sh, int sw, int ph, int pw) {
    max_pool_grad_k<<<(unsigned)((total + kBlock - 1) / kBlock), kBlock, 0, znn::cuda_backend::stream()>>>(x, g, dx, total, H, W, HO, WO,
                                               kh, kw, sh, sw, ph, pw);
}

void avg_pool_grad_cuda(const float* g, float* dx, long long total,
                        int H, int W, int HO, int WO,
                        int kh, int kw, int sh, int sw, int ph, int pw) {
    avg_pool_grad_k<<<(unsigned)((total + kBlock - 1) / kBlock), kBlock, 0, znn::cuda_backend::stream()>>>(g, dx, total, H, W, HO, WO,
                                               kh, kw, sh, sw, ph, pw);
}

namespace {
// GEMM 路径的偏置+激活尾声(cuBLAS 无 epilogue; 单遍原地写出)
__global__ void conv_gemm_tail_k(float* y, const float* b,
                                 long long total, int plane, int O, int act) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = y[i] + (b ? b[(i / plane) % O] : 0.f);
    y[i] = act == 1 ? (v > 0.f ? v : 0.f) : act == 2 ? v / (1.f + expf(-v)) : v;
}
void conv_epilogue(const Tensor& bias, const Conv2dOptions& o, Tensor& y) {
    if (!bias && o.activation == ConvActivation::None) return;
    const long long n = y.numel();
    const int plane = int(y.size(2) * y.size(3)), O = int(y.size(1));
    conv_gemm_tail_k<<<unsigned((n + kBlock - 1) / kBlock), kBlock, 0,
                       znn::cuda_backend::stream()>>>(
        dptr(y), bias ? dptr(bias) : nullptr, n, plane, O,
        int(o.activation));
}
}

void conv2d_cuda(KernelContext& ctx, Span<const Tensor*> in, Span<Tensor*> out,
                 const void* options) {
    Tensor xm = in[0]->is_contiguous() ? *in[0] : in[0]->clone();   // 视图材料化
    Tensor wm = in[1]->is_contiguous() ? *in[1] : in[1]->clone();
    const Conv2dOptions* o = static_cast<const Conv2dOptions*>(options);
    const Tensor& bias = in.size() > 2 ? *in[2] : Tensor{};
    const Tensor& x = xm;
    const Tensor& w = wm;
    Tensor& y = *out[0];
    const int N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int O = w.size(0), KH = w.size(2), KW = w.size(3);
    const int HO = y.size(2), WO = y.size(3);
    const int G = o->groups, Cg = C / G, Og = O / G;
    const int64_t M = (int64_t)N * HO * WO;
    const int CK = C * KH * KW;
    const int act = int(o->activation);

    if (KH == 1 && KW == 1 && o->stride[0] == 1 && o->stride[1] == 1
        && o->pad[0] == 0 && o->pad[1] == 0) {
        bool ok = true;
        for (int n=0;n<N && ok;++n) for(int g=0;g<G && ok;++g)
            ok = gemm_cuda(dptr(w)+(int64_t)g*Og*Cg,Cg,
                           dptr(x)+((int64_t)n*C+g*Cg)*H*W,H*W,
                           dptr(y)+((int64_t)n*O+g*Og)*H*W,H*W,
                           Og,H*W,Cg,false,ctx.precision);
        if(ok){conv_epilogue(bias,*o,y);return;}
    }
    if (G > 1) {
        // 分组走直接内核: im2col 列切片路径在 kit 矩阵对拍中暴露数值错
        // (ztestkit conv2d groups), 朴素内核与 CPU ref 逐位一致
        conv2d_k<<<static_cast<unsigned>((y.numel() + kBlock - 1) / kBlock), kBlock, 0, znn::cuda_backend::stream()>>>(
            dptr(x), dptr(w), bias ? dptr(bias) : nullptr, dptr(y),
            N, C, H, W, O, KH, KW, HO, WO,
            o->stride[0], o->stride[1], o->pad[0], o->pad[1],
            o->dilation[0], o->dilation[1], G, act);
        return;
    }
    // 3×3 密集隐式 GEMM: 免 im2col 物化(ZNN_CUDA_CONV_TILE=0 回退对照,
    // "TMxTN" 固定分块复测)。分块按 VK conv_tile 同款实测代价表选:
    // 总代价 = 波数 ceil(块数/64) × K × 单位代价(kConvTiles::cost)。
    static const char* tile_env = std::getenv("ZNN_CUDA_CONV_TILE");
    static const bool tile_off = tile_env && std::string(tile_env) == "0";
    if (!tile_off && KH == 3 && KW == 3
        && o->dilation[0] == 1 && o->dilation[1] == 1) {
        constexpr int kWave = 64;
        struct Tile { int tm, tn, cost; };
        constexpr Tile tiles[] = {{1, 1, 100}, {1, 2, 140}, {2, 1, 134}, {2, 2, 190},
                                  {2, 4, 177}, {4, 2, 175}, {4, 4, 226}, {4, 8, 513},
                                  {8, 4, 333}, {8, 8, 932}};
        int64_t best = -1;
        int tm = 4, tn = 4;
        for (const Tile& t : tiles) {
            const int64_t blocks = ((O + 8 * t.tm - 1) / (8 * t.tm))
                                 * (((int64_t)HO * WO + 32 * t.tn - 1) / (32 * t.tn)) * N;
            const int64_t cost = ((blocks + kWave - 1) / kWave) * C * t.cost;
            if (tile_env && std::strchr(tile_env, 'x')) {   // 固定分块复测
                int ftm = 0, ftn = 0;
                if (sscanf(tile_env, "%dx%d", &ftm, &ftn) != 2 || ftm != t.tm || ftn != t.tn)
                    continue;
            }
            if (best < 0 || cost < best) { best = cost; tm = t.tm; tn = t.tn; }
        }
        const unsigned sb = static_cast<unsigned>(((int64_t)HO * WO + 32 * tn - 1) / (32 * tn));
        const unsigned cb = static_cast<unsigned>((O + 8 * tm - 1) / (8 * tm));
        dim3 grid(sb, cb, static_cast<unsigned>(N));
        auto launch = [&](auto kern) {
            kern<<<grid, dim3(32, 8), 0, znn::cuda_backend::stream()>>>(
                dptr(x), dptr(w), bias ? dptr(bias) : nullptr, dptr(y),
                N, C, H, W, O, HO, WO,
                o->stride[0], o->stride[1], o->pad[0], o->pad[1],
                act, bias ? 1 : 0);
        };
        // halo 变体: sw==1 且块整行(WO % BN == 0)时 b 侧共享读减半(滑窗复用)
        auto launch_h = [&](auto kern) {
            kern<<<grid, dim3(32, 8), 0, znn::cuda_backend::stream()>>>(
                dptr(x), dptr(w), bias ? dptr(bias) : nullptr, dptr(y),
                N, C, H, W, O, HO, WO,
                o->stride[0], o->pad[0], o->pad[1],
                act, bias ? 1 : 0);
        };
        const bool halo = o->stride[1] == 1 && WO % (32 * tn) == 0;
        // DEPTH 随分块槽数: (NAS+NSLOT) ≤8 → 4 档, 否则 2 档(寄存器预算)
        if (halo) {
            if (tm == 8 && tn == 4)       launch_h(conv_tile3x3h_k<8, 4, 4>);
            else if (tm == 4 && tn == 4)  launch_h(conv_tile3x3h_k<4, 4, 4>);
            else if (tm == 2 && tn == 4)  launch_h(conv_tile3x3h_k<2, 4, 4>);
            else if (tm == 4 && tn == 2)  launch_h(conv_tile3x3h_k<4, 2, 4>);
            else if (tm == 2 && tn == 2)  launch_h(conv_tile3x3h_k<2, 2, 4>);
            else if (tm == 1 && tn == 2)  launch_h(conv_tile3x3h_k<1, 2, 4>);
            else if (tm == 2 && tn == 1)  launch_h(conv_tile3x3h_k<2, 1, 4>);
            else if (tm == 4 && tn == 8)  launch_h(conv_tile3x3h_k<4, 8, 2>);
            else                          launch_h(conv_tile3x3h_k<8, 8, 2>);
        } else if (tm == 8 && tn == 4)       launch(conv_tile3x3_k<8, 4, 4>);
        else if (tm == 4 && tn == 4)  launch(conv_tile3x3_k<4, 4, 4>);
        else if (tm == 2 && tn == 4)  launch(conv_tile3x3_k<2, 4, 4>);
        else if (tm == 4 && tn == 2)  launch(conv_tile3x3_k<4, 2, 4>);
        else if (tm == 2 && tn == 2)  launch(conv_tile3x3_k<2, 2, 4>);
        else if (tm == 1 && tn == 2)  launch(conv_tile3x3_k<1, 2, 4>);
        else if (tm == 2 && tn == 1)  launch(conv_tile3x3_k<2, 1, 4>);
        else if (tm == 4 && tn == 8)  launch(conv_tile3x3_k<4, 8, 2>);
        else                          launch(conv_tile3x3_k<8, 8, 2>);
        return;
    }

    const int spatial=HO*WO;
    Tensor col=Tensor::empty(Shape{N,CK,spatial},DType::F32,Device::CUDA);
    im2col_k<<<unsigned((M*C+kBlock-1)/kBlock),kBlock, 0, znn::cuda_backend::stream()>>>(
        dptr(x),dptr(col),N,C,H,W,HO,WO,KH,KW,
        o->stride[0],o->stride[1],o->pad[0],o->pad[1],o->dilation[0],o->dilation[1]);
    bool ok=true;
    for(int n=0;n<N && ok;++n)
        ok=gemm_cuda(dptr(w),CK,dptr(col)+int64_t(n)*CK*spatial,spatial,
                     dptr(y)+int64_t(n)*O*spatial,spatial,O,spatial,CK,false,ctx.precision);
    if(ok){conv_epilogue(bias,*o,y);return;}

    // 兜底: 朴素卷积(cuBLAS 缺失或 GEMM 失败)
    conv2d_k<<<static_cast<unsigned>((y.numel() + kBlock - 1) / kBlock), kBlock, 0, znn::cuda_backend::stream()>>>(
        dptr(x), dptr(w), bias ? dptr(bias) : nullptr, dptr(y),
        N, C, H, W, O, KH, KW, HO, WO,
        o->stride[0], o->stride[1], o->pad[0], o->pad[1],
        o->dilation[0], o->dilation[1], G, act);
}

// ---- max/avg pool(每线程一个输出元素) ----
__global__ void max_pool_k(const float* x, float* y,
                           int N, int C, int H, int W, int HO, int WO,
                           int kh, int kw, int sh, int sw, int ph, int pw) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * C * HO * WO;
    if (i >= total) return;
    const int wo = i % WO;
    const int64_t t0 = i / WO;
    const int ho = t0 % HO;
    const int64_t nc = t0 / HO;
    const int64_t base = nc * H * W;
    float m = -3.4e38f;
    for (int ki = 0; ki < kh; ++ki) {
        const int ii = ho * sh + ki - ph;
        if (ii < 0 || ii >= H) continue;
        for (int kj = 0; kj < kw; ++kj) {
            const int jj = wo * sw + kj - pw;
            if (jj < 0 || jj >= W) continue;
            const float v = x[base + ii * W + jj];
            m = m < v ? v : m;
        }
    }
    y[i] = m;
}

__global__ void avg_pool_k(const float* x, float* y,
                           int N, int C, int H, int W, int HO, int WO,
                           int kh, int kw, int sh, int sw, int ph, int pw) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * C * HO * WO;
    if (i >= total) return;
    const int wo = i % WO;
    const int64_t t0 = i / WO;
    const int ho = t0 % HO;
    const int64_t nc = t0 / HO;
    const int64_t base = nc * H * W;
    float acc = 0.f;
    int cnt = 0;
    for (int ki = 0; ki < kh; ++ki) {
        const int ii = ho * sh + ki - ph;
        if (ii < 0 || ii >= H) continue;
        for (int kj = 0; kj < kw; ++kj) {
            const int jj = wo * sw + kj - pw;
            if (jj < 0 || jj >= W) continue;
            acc += x[base + ii * W + jj];
            ++cnt;
        }
    }
    y[i] = cnt ? acc / cnt : 0.f;
}

void max_pool2d_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                     const void* options) {
    require_contiguous1c(*in[0], *out[0]);
    const PoolCallOptions* o = static_cast<const PoolCallOptions*>(options);
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    max_pool_k<<<static_cast<unsigned>((y.numel() + kBlock - 1) / kBlock), kBlock, 0, znn::cuda_backend::stream()>>>(
        dptr(x), dptr(y),
        x.size(0), x.size(1), x.size(2), x.size(3), y.size(2), y.size(3),
        o->kernel[0], o->kernel[1], o->pool.stride[0], o->pool.stride[1],
        o->pool.pad[0], o->pool.pad[1]);
}

__global__ void global_avg_pool_k(const float* x,float* y,int spatial) {
    __shared__ float sums[256];
    const int lane=threadIdx.x;const int64_t base=int64_t(blockIdx.x)*spatial;
    float sum=0;for(int i=lane;i<spatial;i+=256)sum+=x[base+i];
    sums[lane]=sum;__syncthreads();
    for(int s=128;s;s>>=1){if(lane<s)sums[lane]+=sums[lane+s];__syncthreads();}
    if(lane==0)y[blockIdx.x]=sums[0]/spatial;
}

void avg_pool2d_cuda(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                     const void* options) {
    require_contiguous1c(*in[0], *out[0]);
    const PoolCallOptions* o = static_cast<const PoolCallOptions*>(options);
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    if(y.size(2)==1 && y.size(3)==1 && o->pool.pad[0]==0 && o->pool.pad[1]==0
       && o->kernel[0]==x.size(2) && o->kernel[1]==x.size(3)) {
        global_avg_pool_k<<<unsigned(y.numel()),256, 0, znn::cuda_backend::stream()>>>(dptr(x),dptr(y),int(x.size(2)*x.size(3)));return;
    }
    avg_pool_k<<<static_cast<unsigned>((y.numel() + kBlock - 1) / kBlock), kBlock, 0, znn::cuda_backend::stream()>>>(
        dptr(x), dptr(y),
        x.size(0), x.size(1), x.size(2), x.size(3), y.size(2), y.size(3),
        o->kernel[0], o->kernel[1], o->pool.stride[0], o->pool.stride[1],
        o->pool.pad[0], o->pool.pad[1]);
}


// ---- conv2d 梯度 CUDA 内核(专用, 铁律: 不允许 CPU 桥接) ----
__global__ void conv2d_dw_k(const float* x, const float* g, float* dw,
                            int N, int C, int H, int W, int O,
                            int KH, int KW, int HO, int WO,
                            int sh, int sw, int ph, int pw, int dh, int dw_, int G) {
    // dw[oc, c, ki, kj] = Σ_{n,ho,wo} g[n,oc,ho,wo] · x[n,c,ho·sh+ki·dh-p, wo·sw+kj·dw_-pw]
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)O * (C / G) * KH * KW;
    if (i >= total) return;
    const int kj = i % KW;
    const int64_t t0 = i / KW;
    const int ki = t0 % KH;
    const int64_t t1 = t0 / KH;
    const int cg = t1 % (C / G);                           // 组内通道
    const int oc = t1 / (C / G);
    const int Cg = C / G;
    const int Og = O / G;
    const int grp = oc / Og;
    const int c = grp * Cg + cg;                           // 全局输入通道
    float acc = 0.f;
    for (int n = 0; n < N; ++n) {
        for (int ho = 0; ho < HO; ++ho) {
            const int ii = ho * sh + ki * dh - ph;
            if (ii < 0 || ii >= H) continue;
            for (int wo = 0; wo < WO; ++wo) {
                const int jj = wo * sw + kj * dw_ - pw;
                if (jj < 0 || jj >= W) continue;
                acc += g[((n * O + oc) * HO + ho) * WO + wo]
                     * x[((n * C + c) * H + ii) * W + jj];
            }
        }
    }
    dw[i] = acc;
}

__global__ void conv2d_dx_k(const float* g, const float* w, float* dx,
                            int N, int C, int H, int W, int O,
                            int KH, int KW, int HO, int WO,
                            int sh, int sw, int ph, int pw, int dh, int dw_, int G) {
    // dx[n,c,i,j] = Σ_{oc,ki,kj} g[n,oc,ho,wo] · w[oc,c,ki,kj]
    //   where ho·sh + ki·dh - ph = i AND wo·sw + kj·dw_ - pw = j
    //   → ho = (i + ph - ki·dh) / sh (须整除且在范围内)
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * C * H * W;
    if (i >= total) return;
    const int j = i % W;
    const int64_t t0 = i / W;
    const int ii = t0 % H;
    const int64_t t1 = t0 / H;
    const int c = t1 % C;
    const int n = t1 / C;
    const int Cg = C / G;
    const int Og = O / G;
    const int grp = c / Cg;
    float acc = 0.f;
    for (int oc = grp * Og; oc < (grp + 1) * Og; ++oc) {
        for (int ki = 0; ki < KH; ++ki) {
            const int ho_num = ii + ph - ki * dh;
            if (ho_num < 0 || ho_num % sh != 0) continue;
            const int ho = ho_num / sh;
            if (ho >= HO) continue;
            for (int kj = 0; kj < KW; ++kj) {
                const int wo_num = j + pw - kj * dw_;
                if (wo_num < 0 || wo_num % sw != 0) continue;
                const int wo = wo_num / sw;
                if (wo >= WO) continue;
                const int cg = c - grp * Cg;
                acc += g[((n * O + oc) * HO + ho) * WO + wo]
                     * w[(((int64_t)oc * Cg + cg) * KH + ki) * KW + kj];
            }
        }
    }
    dx[i] = acc;
}

// Depthwise 3x3, stride 1, pad 1 (NAFNet's depthwise branch).  The generic
// kernels below are correct but re-read each x/g element nine times and do
// not give the compiler a depthwise-specific loop.  One thread per input
// element for dx, and one block per channel for dw.
// NAFNet downsample: dense 2x2 stride 2, pad 0.  dW and dX are 4-offset
// im2col GEMMs; the input-to-output map is one-to-one, so col2im is a direct
// scatter (no atomics).  A single temp buffer is reused for dW then dX.
__global__ void down_2x2_col2im_k(const float* col, float* dx,
                                  int N, int C, int H, int W, int HO, int WO) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * C * H * W;
    if (i >= total) return;
    const int w = i % W;
    const int64_t t0 = i / W;
    const int h = t0 % H;
    const int64_t t1 = t0 / H;
    const int c = t1 % C;
    const int n = t1 / C;
    const int ho = h >> 1, wo = w >> 1;
    const int ki = h & 1, kj = w & 1;
    const int ck = c * 4 + ki * 2 + kj;
    dx[i] = col[(size_t(n) * (C * 4) + ck) * (HO * WO) + ho * WO + wo];
}



// Dense 3x3 stride1 pad1 dX: gather the nine dcol entries for each input
// element, equivalent to col2im after W^T * G.
__global__ void col2im3x3_k(const float* col, float* dx,
                            int N, int C, int H, int W) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * C * H * W;
    if (i >= total) return;
    const int w = int(i % W);
    const int64_t t0 = i / W;
    const int h = int(t0 % H);
    const int64_t t1 = t0 / H;
    const int c = int(t1 % C);
    const int n = int(t1 / C);
    const int spatial = H * W;
    const int64_t base = (int64_t(n) * C + c) * 9;
    float s = 0.f;
    #pragma unroll
    for (int ki = 0; ki < 3; ++ki) {
        const int ho = h + 1 - ki;
        if (ho < 0 || ho >= H) continue;
        #pragma unroll
        for (int kj = 0; kj < 3; ++kj) {
            const int wo = w + 1 - kj;
            if (wo < 0 || wo >= W) continue;
            s += col[(base + ki * 3 + kj) * spatial + ho * W + wo];
        }
    }
    dx[i] = s;
}

__global__ void depthwise3x3_dx_k(const float* g, const float* w, float* dx,
                                  int N, int C, int H, int W) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * C * H * W;
    if (i >= total) return;
    const int xj = i % W;
    const int64_t t0 = i / W;
    const int h = t0 % H;
    const int64_t t1 = t0 / H;
    const int c = t1 % C;
    const int n = t1 / C;
    const float* gp = g + ((size_t(n) * C + c) * H) * W;
    const float* wp = w + size_t(c) * 9;
    float acc = 0.f;
    #pragma unroll
    for (int ki = 0; ki < 3; ++ki) {
        const int ii = h + 1 - ki;
        if (ii < 0 || ii >= H) continue;
        #pragma unroll
        for (int kj = 0; kj < 3; ++kj) {
            const int jj = xj + 1 - kj;
            if (jj < 0 || jj >= W) continue;
            acc += gp[size_t(ii) * W + jj] * wp[ki * 3 + kj];
        }
    }
    dx[i] = acc;
}

__global__ void depthwise3x3_dw_k(const float* x, const float* g, float* dw,
                                  int N, int C, int H, int W) {
    __shared__ float sh[9][256];
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    float s[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int HW = H * W;
    const int64_t total = (int64_t)N * HW;
    for (int64_t p = tid; p < total; p += blockDim.x) {
        const int n = int(p / HW);
        const int hw = int(p - int64_t(n) * HW);
        const int h = hw / W;
        const int w = hw - h * W;
        const float gv = g[(size_t(n) * C + c) * HW + hw];
        const float* xp = x + (size_t(n) * C + c) * HW;
        #pragma unroll
        for (int ki = 0; ki < 3; ++ki) {
            const int ii = h + ki - 1;
            if (ii < 0 || ii >= H) continue;
            #pragma unroll
            for (int kj = 0; kj < 3; ++kj) {
                const int jj = w + kj - 1;
                if (jj < 0 || jj >= W) continue;
                s[ki * 3 + kj] += gv * xp[ii * W + jj];
            }
        }
    }
    for (int k = 0; k < 9; ++k) sh[k][tid] = s[k];
    __syncthreads();
    for (int k = 0; k < 9; ++k) {
        float* r = sh[k];
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (tid < off) r[tid] += r[tid + off];
            __syncthreads();
        }
    }
    if (tid == 0) {
        float* out = dw + size_t(c) * 9;
        for (int k = 0; k < 9; ++k) out[k] = sh[k][0];
    }
}

void conv2d_grad_cuda(const float* x, const float* w, const float* g,
                      float* dx, float* dw,
                      int N, int C, int H, int W, int O,
                      int KH, int KW, int HO, int WO,
                      int sh, int sw, int ph, int pw, int dh, int dw_, int G) {
    static const bool fast_env = [] {
        const char *v = std::getenv("ZNN_CONV_GRAD_FAST");
        return !v || std::string(v) != "0";
    }();
    // NAFNet's depthwise branch: groups=C=O, 3x3, stride 1, pad 1, dilation 1.
    if (fast_env && G == C && O == C && KH == 3 && KW == 3 &&
        sh == 1 && sw == 1 && ph == 1 && pw == 1 && dh == 1 && dw_ == 1) {
        const int64_t total = (int64_t)N * C * H * W;
        depthwise3x3_dx_k<<<(int)((total + 255) / 256), 256, 0, znn::cuda_backend::stream()>>>(
            g, w, dx, N, C, H, W);
        depthwise3x3_dw_k<<<(unsigned)C, 256, 0, znn::cuda_backend::stream()>>>(
            x, g, dw, N, C, H, W);
        return;
    }
    // NAFNet downsample: dense 2x2 stride 2, pad 0.  Use im2col + GEMM for
    // both dW and dX; the generic direct kernels are much slower here.
    if (fast_env && G == 1 && KH == 2 && KW == 2 && sh == 2 && sw == 2 &&
        ph == 0 && pw == 0 && dh == 1 && dw_ == 1 &&
        HO * 2 == H && WO * 2 == W) {
        const int spatial = HO * WO;
        const int CK = C * 4;
        const size_t bytes = size_t(N) * CK * spatial * sizeof(float);
        float* col = static_cast<float*>(znn::cuda_backend::alloc(bytes));
        bool ok = true;
        im2col_k<<<unsigned((int64_t(N) * C * spatial + kBlock - 1) / kBlock), kBlock,
                   0, znn::cuda_backend::stream()>>>(
            x, col, N, C, H, W, HO, WO, KH, KW, sh, sw, ph, pw, dh, dw_);
        for (int n = 0; n < N && ok; ++n) {
            ok = gemm_cuda_bt(g + int64_t(n) * O * spatial, spatial,
                              col + int64_t(n) * CK * spatial, spatial,
                              dw, CK, O, CK, spatial, n > 0);
        }
        for (int n = 0; n < N && ok; ++n) {
            ok = gemm_cuda_at(w, CK,
                              g + int64_t(n) * O * spatial, spatial,
                              col + int64_t(n) * CK * spatial, spatial,
                              CK, spatial, O);
        }
        if (ok) {
            down_2x2_col2im_k<<<unsigned((int64_t(N) * C * H * W + kBlock - 1) / kBlock),
                                kBlock, 0, znn::cuda_backend::stream()>>>(
                col, dx, N, C, H, W, HO, WO);
            znn::cuda_backend::free(col);
            return;
        }
        znn::cuda_backend::free(col);
        // cuBLAS unavailable: fall through to the generic kernels.
    }
    // Dense 3x3 (NAFNet intro/ending).  The generic direct dW/dX kernels are
    // extremely slow for C=3/32 at 256x256; im2col + GEMM + col2im is the
    // standard wgrad/dgrad path.  The large col buffer is reused for dW and
    // then dX, so only one allocation is needed.
    if (fast_env && G == 1 && KH == 3 && KW == 3 && sh == 1 && sw == 1 &&
        ph == 1 && pw == 1 && dh == 1 && dw_ == 1 &&
        HO == H && WO == W) {
        const int spatial = H * W;
        const int CK = C * 9;
        float* col = static_cast<float*>(
            znn::cuda_backend::alloc(size_t(N) * CK * spatial * sizeof(float)));
        bool ok = true;
        im2col_k<<<unsigned((int64_t(N) * C * spatial + kBlock - 1) / kBlock), kBlock,
                   0, znn::cuda_backend::stream()>>>(
            x, col, N, C, H, W, HO, WO, KH, KW, sh, sw, ph, pw, dh, dw_);
        for (int n = 0; n < N && ok; ++n) {
            ok = gemm_cuda_bt(g + int64_t(n) * O * spatial, spatial,
                              col + int64_t(n) * CK * spatial, spatial,
                              dw, CK, O, CK, spatial, n > 0);
        }
        for (int n = 0; n < N && ok; ++n) {
            ok = gemm_cuda_at(w, CK,
                              g + int64_t(n) * O * spatial, spatial,
                              col + int64_t(n) * CK * spatial, spatial,
                              CK, spatial, O);
        }
        if (ok)
            col2im3x3_k<<<unsigned((int64_t(N) * C * spatial + kBlock - 1) / kBlock),
                          kBlock, 0, znn::cuda_backend::stream()>>>(
                col, dx, N, C, H, W);
        znn::cuda_backend::free(col);
        if (ok) return;
    }
    // 1x1 dense conv is a GEMM.  The direct dw/dx kernels below are correct
    // but many-times slower than cuBLAS, and NAFNet training is dominated by
    // these 1x1 gradients.  Use cuBLAS for the common training shape; fall
    // back to the naive kernels if cuBLAS is unavailable.
    if (fast_env && G == 1 && KH == 1 && KW == 1 && sh == 1 && sw == 1 &&
        ph == 0 && pw == 0 && HO == H && WO == W) {
        const int spatial = H * W;
        const bool prof = std::getenv("ZNN_CONV_GRAD_PROFILE") != nullptr;
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        if (prof) profile_sync(stream());
        bool ok = true;
        for (int n = 0; n < N && ok; ++n) {
            ok = gemm_cuda_bt(g + int64_t(n) * O * spatial, spatial,
                              x + int64_t(n) * C * spatial, spatial,
                              dw, C, O, C, spatial, n > 0);
        }
        if (prof) {
            profile_sync(stream());
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            g_conv_grad_profile.dw_ms += ms;
        }
        auto tx = Clock::now();
        if (prof) profile_sync(stream());
        bool okx = ok;
        if (okx && N > 1) {
            // dX = W^T * G for all N batches.  W is shared (sa=0); one
            // batched GEMM avoids N separate cuBLAS calls per 1x1 conv.
            okx = gemm_batched_at(w, C, 0,
                                  g, spatial, int64_t(O) * spatial,
                                  dx, spatial, int64_t(C) * spatial,
                                  C, spatial, O, N);
        }
        if (okx && N == 1) {
            okx = gemm_cuda_at(w, C, g, spatial, dx, spatial, C, spatial, O);
        }
        if (!okx) {
            okx = true;
            for (int n = 0; n < N && okx; ++n) {
                okx = gemm_cuda_at(w, C,
                                   g + int64_t(n) * O * spatial, spatial,
                                   dx + int64_t(n) * C * spatial, spatial,
                                   C, spatial, O);
            }
        }
        if (prof) {
            profile_sync(stream());
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tx).count();
            g_conv_grad_profile.dx_ms += ms;
            ++g_conv_grad_profile.calls;
        }
        if (ok && okx) return;
    }
    const int64_t dw_total = (int64_t)O * (C / G) * KH * KW;
    conv2d_dw_k<<<(int)((dw_total + 255) / 256), 256, 0, znn::cuda_backend::stream()>>>(
        x, g, dw, N, C, H, W, O, KH, KW, HO, WO, sh, sw, ph, pw, dh, dw_, G);
    const int64_t dx_total = (int64_t)N * C * H * W;
    conv2d_dx_k<<<(int)((dx_total + 255) / 256), 256, 0, znn::cuda_backend::stream()>>>(
        g, w, dx, N, C, H, W, O, KH, KW, HO, WO, sh, sw, ph, pw, dh, dw_, G);
}

__global__ void mul_grad_channel_k(const float* g, const float* a, const float* b,
                                   float* ga, float* gb,
                                   int N, int C, int HW, bool per_batch) {
    __shared__ float sh[256];
    const int tid = threadIdx.x;
    const int nc = blockIdx.x;
    const int n = nc / C;
    const int c = nc - n * C;
    const float bv = b[per_batch ? nc : c];
    const float* gp = g + (size_t(nc) * HW);
    const float* ap = a + (size_t(nc) * HW);
    float* gap = ga + (size_t(nc) * HW);
    float sum = 0.f;
    for (int p = tid; p < HW; p += blockDim.x) {
        const float gv = gp[p];
        gap[p] = gv * bv;
        sum += gv * ap[p];
    }
    sh[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        if (per_batch) gb[nc] = sh[0];
        else atomicAdd(gb + c, sh[0]);
    }
    (void)N;
}

void mul_grad_channel_cuda(const float* g, const float* a, const float* b,
                           float* ga, float* gb,
                           int N, int C, int H, int W, bool per_batch) {
    const int HW = H * W;
    if (!per_batch) memset0(gb, size_t(C) * sizeof(float));
    mul_grad_channel_k<<<unsigned(N * C), 256, 0,
                         znn::cuda_backend::stream()>>>(
        g, a, b, ga, gb, N, C, HW, per_batch);
}

__global__ void simple_gate_fwd_k(const float* x, float* y,
                                  int N, int C, int HW) {
    const int64_t total = (int64_t)N * C * HW;
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int hw = int(i % HW);
    const int64_t t = i / HW;
    const int c = int(t % C);
    const int n = int(t / C);
    const int C2 = C * 2;
    y[i] = x[((int64_t(n) * C2 + c) * HW) + hw] *
           x[((int64_t(n) * C2 + C + c) * HW) + hw];
}

__global__ void simple_gate_bwd_k(const float* g, const float* x, float* dx,
                                  int N, int C, int HW) {
    const int64_t total = (int64_t)N * C * HW;
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int hw = int(i % HW);
    const int64_t t = i / HW;
    const int c = int(t % C);
    const int n = int(t / C);
    const int64_t x1 = ((int64_t(n) * (C * 2) + c) * HW) + hw;
    const int64_t x2 = ((int64_t(n) * (C * 2) + C + c) * HW) + hw;
    const float gv = g[i];
    dx[x1] = gv * x[x2];
    dx[x2] = gv * x[x1];
}

void simple_gate_cuda(KernelContext&, Span<const Tensor*> in,
                      Span<Tensor*> out, const void*) {
    const Tensor& x = *in[0];
    const int N = int(x.size(0));
    const int C = int(x.size(1) / 2);
    const int HW = int(x.size(2) * x.size(3));
    const int64_t total = (int64_t)N * C * HW;
    Tensor& y = *out[0];
    simple_gate_fwd_k<<<(int)((total + 255) / 256), 256, 0,
                        znn::cuda_backend::stream()>>>(
        dptr_const(x), dptr(y), N, C, HW);
}

void simple_gate_bwd_cuda(const float* g, const float* x, float* dx,
                          int N, int C, int H, int W) {
    const int HW = H * W;
    const int64_t total = (int64_t)N * (C / 2) * HW;
    simple_gate_bwd_k<<<(int)((total + 255) / 256), 256, 0,
                        znn::cuda_backend::stream()>>>(
        g, x, dx, N, C / 2, HW);
}

__global__ void reduce_bias_k(const float* g, float* out, int N, int C, int HW) {
    const int c = blockIdx.x;
    float sum = 0.f;
    for (int n = 0; n < N; ++n) {
        const float* p = g + (size_t(n) * C + c) * HW;
        for (int i = threadIdx.x; i < HW; i += blockDim.x) sum += p[i];
    }
    __shared__ float sm[256];
    sm[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sm[threadIdx.x] += sm[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[c] = sm[0];
}

Tensor reduce_bias_cuda(const Tensor& g) {
    const int64_t N = g.size(0), C = g.size(1), H = g.size(2), W = g.size(3);
    Tensor out = Tensor::empty(Shape{1, C, 1, 1}, DType::F32, Device::CUDA);
    reduce_bias_k<<<static_cast<unsigned>(C), 256, 0, znn::cuda_backend::stream()>>>(
        dptr_const(g), dptr(out), int(N), int(C), int(H * W));
    return out;
}

} // namespace cuda_backend
} // namespace znn
