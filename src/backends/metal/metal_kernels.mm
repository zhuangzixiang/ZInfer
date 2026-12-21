// ============================================================================
// metal_kernels.mm — Metal 算子内核(MSL 运行时编译)
//
// MSL 着色器内嵌为字符串常量(与 Vulkan 的构建期 SPIR-V 相对 —— Metal 的
// 官方推荐路径是运行时编译, 无离线工具依赖)。数学与已验证的
// Vulkan/CUDA 版逐行对应; 本机无 Apple 硬件, 首次 macOS 构建即验证。
// ============================================================================
#include "operator.hpp"
#include "backends/metal/metal_backend.hpp"
#include "backends/metal/metal_device.hpp"

#if defined(__APPLE__) && defined(ZNN_METAL)

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include "operators/shared.hpp"
#include "operators/batch_norm_options.hpp"
#include <array>
#include <list>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace znn {
namespace metal_backend {

namespace {

device::MBuf mbuf(const Tensor& t) {
    return device::MBuf{device::buf_of(t.data<Tensor::MetalDataPtr>()),
                        (uint64_t)(t.storage_offset() * 4)};
}

uint32_t rup(uint32_t n, uint32_t a) { return (n + a - 1) / a * a; }  // 向上取整到组宽

// MSL: 通用逐元素(13 算子共用; 二元全维广播, 右对齐步长表)
const char* kMslElementwise = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void elementwise(device const float* a [[buffer(0)]],
                        device const float* b [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant const int* pc [[buffer(3)]], uint3 tpig [[thread_position_in_grid]]) {
    // pc[0]=n pc[1]=op pc[2]=rank
    // pc[10+d]=dims pc[20+d]=sa pc[30+d]=sb(维长 1 → 步长 0)
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    int t = i, oa = 0, ob = 0;
    for (int d = pc[2] - 1; d >= 0; --d) {
        const int idx = t % pc[10 + d];
        t /= pc[10 + d];
        oa += idx * pc[20 + d];
        ob += idx * pc[30 + d];
    }
    const float va = a[oa];
    const int op = pc[1];
    float r;
    if (op == 0) r = va + b[ob];
    else if (op == 1) r = va - b[ob];
    else if (op == 2) r = va * b[ob];
    else if (op == 3) r = va / b[ob];
    else if (op == 4) r = -va;
    else if (op == 5) r = exp(va);
    else if (op == 6) r = log(va);
    else if (op == 7) r = sqrt(va);
    else if (op == 8) r = va > 0.0f ? va : 0.0f;
    else if (op == 9) { const float k = 0.7978845608f * (va + 0.044715f * va * va * va);
                        r = 0.5f * va * (1.0f + tanh(k)); }
    else if (op == 10) r = 1.0f / (1.0f + exp(-va));
    else if (op == 11) r = tanh(va);
    else if (op == 12) r = va / (1.0f + exp(-va));
    else if (op == 16) r = va > 0.0f ? va : b[ob] * va;     // prelu: B=逐通道斜率
    else r = va > 0.0f ? va : as_type<float>(pc[4]) * va;   // 15 leaky(pc[4]=斜率位型)
    y[i] = r;
}
)MSL";

// MSL: GEMM 行主序 C[M,N]=A×op(B); TB=1 时 B 为 [N,K](× w^T)
// 8x8 threadgroup 分块, threadgroup memory 缓冲
// pc[7] = 精度档(0=F32, 1=FP16, 2=BF16, 3=TF32): 输入按 RN 量化后进 FP32 累加,
// 与 CUDA(cublasEx)/Vulkan(特化常量)数值对称 —— uniform 分支, 全组同向。
const char* kMslGemm = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

float q_f16(float v) {
    const uint x = as_type<uint>(v);
    const uint s = x & 0x80000000u, e = (x >> 23) & 0xFFu, m = x & 0x7FFFFFu;
    if (e < 113u) return as_type<float>(s);
    if (e > 142u) return e == 255u ? v : as_type<float>(s | 0x7F800000u);
    uint t = m >> 13;
    if (((m >> 12) & 1u) == 1u && ((m & 0xFFFu) != 0u || (t & 1u) == 1u)) ++t;
    const uint h = ((e - 112u) << 10) | t;
    if (h >= 0x7C00u) return as_type<float>(s | 0x7F800000u);
    return as_type<float>(s | (((h >> 10) + 112u) << 23) | ((h & 0x3FFu) << 13));
}
float q_bf16(float v) { uint x = as_type<uint>(v); x += 0x7FFFu + ((x >> 16) & 1u); return as_type<float>(x & 0xFFFF0000u); }
float q_tf32(float v) { uint x = as_type<uint>(v); x += 0x1FFFu + ((x >> 13) & 1u); return as_type<float>(x & 0xFFFFE000u); }
#define ZNN_Q(v) (P == 1 ? q_f16(v) : (P == 2 ? q_bf16(v) : (P == 3 ? q_tf32(v) : (v))))

kernel void gemm_small(device const float* a [[buffer(0)]],device const float* b [[buffer(1)]],
 device float* y [[buffer(2)]],constant const int* pc [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 tid [[thread_position_in_threadgroup]]) {
 int row=int(gid.y),col=int(gid.x),lr=int(tid.y),lc=int(tid.x);
 const int P=pc[7];
 threadgroup float aa[16][17],bb[16][17];float acc=0;
 for(int base=0;base<pc[2];base+=16) {
   int ka=base+lc,kb=base+lr;
   aa[lr][lc]=(row<pc[0]&&ka<pc[2])?ZNN_Q(a[row*pc[3]+ka]):0.f;
   bb[lr][lc]=(col<pc[1]&&kb<pc[2])?ZNN_Q(b[pc[6]?col*pc[4]+kb:kb*pc[4]+col]):0.f;
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(int k=0;k<16;++k)acc+=aa[lr][k]*bb[k][lc];
   threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 if(row<pc[0]&&col<pc[1])y[row*pc[5]+col]=acc;
}

kernel void gemm(device const float* a [[buffer(0)]],
                 device const float* b [[buffer(1)]],
                 device float* y [[buffer(2)]],
                 constant const int* pc [[buffer(8)]],   // dispatch_bufs 推送常量=缓冲 8
                 uint2 group [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
    // 32x32 tile, 128 线程(4 SIMD 组), 每组 4 个硬件 8x8 矩阵累加(16x16 子块);
    // K 步长 16, 组内存 Kx32 暂存(+1 步长防 bank 冲突), 尾部经组内存守卫写出。
    const int P=pc[7];
    const int row=int(group.y)*32,col=int(group.x)*32;
    const int mr=int(sg/2)*16,mc=int(sg%2)*16;
    threadgroup float aa[32*17],bb[16*33];   // aa[m][k](步长 17), bb[k][n](步长 33)
    auto c00=make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto c01=make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto c10=make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto c11=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(int base=0;base<pc[2];base+=16) {
        for(int z=int(tid);z<512;z+=128) {   // aa: m = z>>4, k 局部 = z&15
            const int k=base+(z&15);
            aa[(z>>4)*17+(z&15)]=(row+(z>>4)<pc[0]&&k<pc[2])
                ?ZNN_Q(a[uint(row+(z>>4))*uint(pc[3])+uint(k)]):0.f;
        }
        for(int z=int(tid);z<512;z+=128) {   // bb: k 局部 = z>>5, n = z&31
            const int k=base+(z>>5);
            bb[(z>>5)*33+(z&31)]=(col+(z&31)<pc[1]&&k<pc[2])
                ?ZNN_Q(pc[6]?b[uint(col+(z&31))*uint(pc[4])+uint(k)]
                            :b[uint(k)*uint(pc[4])+uint(col+(z&31))]):0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 a0,a1,a2,a3,b0,b1,b2,b3;
        simdgroup_load(a0,aa+mr*17,17);simdgroup_load(a1,aa+(mr+8)*17,17);
        simdgroup_load(a2,aa+mr*17+8,17);simdgroup_load(a3,aa+(mr+8)*17+8,17);
        simdgroup_load(b0,bb+mc,33);simdgroup_load(b1,bb+mc+8,33);
        simdgroup_load(b2,bb+8*33+mc,33);simdgroup_load(b3,bb+8*33+mc+8,33);
        simdgroup_multiply_accumulate(c00,a0,b0,c00);simdgroup_multiply_accumulate(c01,a0,b1,c01);
        simdgroup_multiply_accumulate(c10,a1,b0,c10);simdgroup_multiply_accumulate(c11,a1,b1,c11);
        simdgroup_multiply_accumulate(c00,a2,b2,c00);simdgroup_multiply_accumulate(c01,a2,b3,c01);
        simdgroup_multiply_accumulate(c10,a3,b2,c10);simdgroup_multiply_accumulate(c11,a3,b3,c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float result[32*33];
    simdgroup_store(c00,result+mr*33+mc,33);simdgroup_store(c01,result+mr*33+mc+8,33);
    simdgroup_store(c10,result+(mr+8)*33+mc,33);simdgroup_store(c11,result+(mr+8)*33+mc+8,33);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int z=int(tid);z<1024;z+=128) {
        const int r=row+(z>>5),c=col+(z&31);
        if(r<pc[0]&&c<pc[1])y[uint(r)*uint(pc[5])+uint(c)]=result[(z>>5)*33+(z&31)];
    }
}
)MSL";

// MSL: 任意维规约(每 threadgroup 一输出, 线程沿 dim 协作 + 组内存树归约;
// 与 CUDA/Vulkan 版同构 —— 此前一线程一输出, 少输出场景整卡欠载)
const char* kMslReduce = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void reduce(device const float* x [[buffer(0)]],
                   device float* y [[buffer(2)]],
                   constant const int* pc [[buffer(3)]],
                   uint3 tpig [[thread_position_in_grid]],
                   uint3 tptg [[thread_position_in_threadgroup]]) {
    // pc[0]=total pc[1]=n_dim pc[2]=s_dim pc[3]=RANK pc[4]=MEAN
    // pc[10+d]=odims[d], pc[20+d]=xstr[d]
    const int out = (int)(tpig.x) / 256;      // 每组一输出 → 组号 = 线程序/256
    if (out >= pc[0]) return;
    int t = out;
    int base = 0;
    for (int d = pc[3] - 1; d >= 0; --d) {
        base += (t % pc[10 + d]) * pc[20 + d];
        t /= pc[10 + d];
    }
    threadgroup float sh[256];
    const int lane = (int)(tptg.x);
    float acc = 0.0f;
    for (int j = lane; j < pc[1]; j += 256) {
        acc += x[base + j * pc[2]];
    }
    sh[lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
        if (lane < s) sh[lane] += sh[lane + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        y[out] = (pc[4] == 1) ? sh[0] / (float)pc[1] : sh[0];
    }
}
)MSL";

// MSL: 任意 dim 的 softmax(每 threadgroup 一行, 组内协作 max/sum; 数值稳定)
const char* kMslSoftmaxDim = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void softmax_dim(device const float* x [[buffer(0)]],
                        device float* y [[buffer(2)]],
                        constant const int* pc [[buffer(3)]],
                        uint3 tpig [[thread_position_in_grid]],
                        uint3 tptg [[thread_position_in_threadgroup]]) {
    // pc[0]=rows pc[1]=n_dim pc[2]=s_dim pc[3]=RANK
    // pc[10+d]=odims[d], pc[20+d]=xstr[d]
    const int r = (int)(tpig.x) / 256;        // 每组一行 → 组号 = 线程序/256
    if (r >= pc[0]) return;
    int t = r;
    int base = 0;
    for (int d = pc[3] - 1; d >= 0; --d) {
        base += (t % pc[10 + d]) * pc[20 + d];
        t /= pc[10 + d];
    }
    threadgroup float sh[256];
    const int lane = (int)(tptg.x);
    float m = -3.4e38f;
    for (int j = lane; j < pc[1]; j += 256) {
        m = fmax(m, x[base + j * pc[2]]);
    }
    sh[lane] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
        if (lane < s) sh[lane] = fmax(sh[lane], sh[lane + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mx = sh[0];
    // All lanes must consume the maximum before sh is reused for sums.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (int j = lane; j < pc[1]; j += 256) {
        const float e = exp(x[base + j * pc[2]] - mx);
        y[base + j * pc[2]] = e;
        acc += e;
    }
    sh[lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
        if (lane < s) sh[lane] += sh[lane + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sum = sh[0];
    for (int j = lane; j < pc[1]; j += 256) {
        y[base + j * pc[2]] /= sum;
    }
}
)MSL";

// MSL: softmax 沿末维(每线程一行, 数值稳定)
const char* kMslSoftmax = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void softmax(device const float* x [[buffer(0)]],
                    device float* y [[buffer(2)]],
                    constant const int* pc [[buffer(3)]], uint3 tpig [[thread_position_in_grid]]) {
    const int r = (int)(tpig.x);
    if (r >= pc[0]) return;
    const int base = r * pc[1];
    float m = -3.4e38f;
    for (int j = 0; j < pc[1]; ++j) {
        const float v = x[base + j];
        if (v > m) m = v;
    }
    float s = 0.0f;
    for (int j = 0; j < pc[1]; ++j) {
        s += exp(x[base + j] - m);
    }
    for (int j = 0; j < pc[1]; ++j) {
        y[base + j] = exp(x[base + j] - m) / s;
    }
}
)MSL";

const char* kMslAttention = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct AttentionPc { int bh; int L; int D; float scale; int causal; };
kernel void attention_fused(device const float* q [[buffer(0)]],
                            device const float* k [[buffer(1)]],
                            device const float* v [[buffer(2)]],
                            device float* o [[buffer(3)]],
                            constant AttentionPc& pc [[buffer(8)]],
                            uint id [[thread_position_in_grid]]) {
    const int total = pc.bh * pc.L * pc.D;
    if ((int)id >= total) return;
    const int head = (int)id / (pc.L * pc.D);
    const int rem = (int)id % (pc.L * pc.D);
    const int row = rem / pc.D, col = rem % pc.D;
    const int limit = pc.causal ? row + 1 : pc.L;
    const int qb = (head * pc.L + row) * pc.D;
    float m = -3.4e38f;
    for (int j = 0; j < limit; ++j) {
        float s = 0.0f;
        const int kb = (head * pc.L + j) * pc.D;
        for (int d = 0; d < pc.D; ++d) s += q[qb + d] * k[kb + d];
        m = max(m, s * pc.scale);
    }
    float den = 0.0f, acc = 0.0f;
    for (int j = 0; j < limit; ++j) {
        float s = 0.0f;
        const int kb = (head * pc.L + j) * pc.D;
        for (int d = 0; d < pc.D; ++d) s += q[qb + d] * k[kb + d];
        const float w = exp(s * pc.scale - m);
        den += w;
        acc += w * v[(head * pc.L + j) * pc.D + col];
    }
    o[id] = acc / den;
}
)MSL";

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("znn metal: ") + what);
}

// 通用逐元素 host 入口(op 编码与 CUDA/Vulkan 一致; 二元全维广播)
void elementwise(Span<const Tensor*> in, Span<Tensor*> out, int op,
                  float alpha = 0.f) {
    Tensor a = in[0]->is_contiguous() ? *in[0] : in[0]->clone();   // 视图材料化
    Tensor& y = *out[0];
    static id<MTLComputePipelineState> p = nil;   // 管线复用(同源码)
    if (!p) p = device::pipeline(kMslElementwise, "elementwise");
    int pc[40] = {0};
    pc[0] = (int)y.numel();
    pc[1] = op;
    std::memcpy(&pc[4], &alpha, sizeof(float));   // 15 leaky 的斜率位型
    if (op <= 3 || op == 16) {                     // 二元: 广播步长图(16 = prelu 斜率)
        Tensor b = in[1]->is_contiguous() ? *in[1] : in[1]->clone();
        pc[2] = (int)y.dim_count();
        int64_t ca = 1, cb = 1;
        for (int64_t d = y.dim_count() - 1; d >= 0; --d) {
            const int64_t ad = d - (int64_t)(y.dim_count() - a.dim_count());
            const int64_t bd = d - (int64_t)(y.dim_count() - b.dim_count());
            const int64_t av = ad < 0 ? 1 : a.size(ad);
            const int64_t bv = bd < 0 ? 1 : b.size(bd);
            if ((av != y.size(d) && av != 1) || (bv != y.size(d) && bv != 1)) {
                throw std::runtime_error("znn: shapes not broadcastable");
            }
            pc[10 + d] = (int)y.size(d);
            pc[20 + d] = av == 1 ? 0 : (int)ca;
            pc[30 + d] = bv == 1 ? 0 : (int)cb;
            ca *= av;
            cb *= bv;
        }
        const uint32_t n = (uint32_t)y.numel();
        device::dispatch(p, mbuf(a), mbuf(b), mbuf(y), pc, sizeof(pc),
                         MTLSizeMake(rup(n, 256), 1, 1), MTLSizeMake(256, 1, 1), nil);
        return;
    }
    require(a.is_contiguous() && y.is_contiguous(), "elementwise needs contiguous");
    pc[2] = 1;                                    // 一元: 平凡图
    pc[10] = pc[0];
    pc[20] = 1;
    pc[30] = 1;
    const uint32_t n = (uint32_t)y.numel();
    device::dispatch(p, mbuf(a), mbuf(a), mbuf(y), pc, sizeof(pc),
                     MTLSizeMake(rup(n, 256), 1, 1), MTLSizeMake(256, 1, 1), nil);
}

} // namespace

// ---- 逐元素 13 算子 ----
void add_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 0);
}
void sub_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 1);
}
void mul_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 2);
}
void div_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 3);
}
void neg_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 4);
}
void exp_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 5);
}
void log_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 6);
}
void sqrt_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 7);
}
void relu_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 8);
}
void gelu_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 9);
}
void sigmoid_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 10);
}
void tanh_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 11);
}
void silu_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    elementwise(in, out, 12);
}

void leaky_relu_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                      const void* options) {
    struct LO { float slope; };                 // operators/leaky.cpp 选项镜像
    elementwise(in, out, 15, static_cast<const LO*>(options)->slope);
}

// prelu: slope 经广播图作 B 缓冲(重排为 x 秩的 (1,C,1,..) 视图)
void prelu_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                 const void*) {
    const Tensor& x = *in[0];
    znn::Shape sh;
    sh.rank = x.dim_count();
    for (int64_t d = 0; d < sh.rank; ++d) sh.dims[d] = 1;
    sh.dims[1] = x.size(1);
    Tensor s4 = in[1]->reshape(sh);
    const Tensor* ins[2] = {&x, &s4};
    elementwise(Span<const Tensor*>(ins, 2), out, 16);
}

// ---- GEMM / linear ----
namespace {
// 精度档 → 内核代码(与 Vulkan 的 precision_code 同映射; AUTO 在 Metal 上无
// 更快档位, 取 F32)
unsigned precision_code(Precision p) {
    return p == Precision::FP16 ? 1u : p == Precision::BF16 ? 2u
         : p == Precision::TF32 ? 3u : 0u;
}
void gemm_run(const Tensor& a, const Tensor& b, Tensor& y,
              int M, int N, int K, int lda, int ldb, int tb, unsigned prec) {
    if(const char* enabled=std::getenv("ZNN_METAL_MPS")) {
        if(std::strcmp(enabled,"0")!=0 && M>0 && N>0 && K>0) {
            device::mps_gemm(mbuf(a),mbuf(b),mbuf(y),M,N,K,lda,ldb,N,tb!=0);
            return;   // MPS 实验路径: FP32 矩阵核, 不读精度档
        }
    }
    static id<MTLComputePipelineState> p = nil,small=nil;
    if(M<16 || N<16) {
        if(!small)small=device::pipeline(kMslGemm,"gemm_small");
        const int pc[8]={M,N,K,lda,ldb,N,tb,int(prec)};
        device::dispatch(small,mbuf(a),mbuf(b),mbuf(y),pc,sizeof(pc),
            MTLSizeMake(rup(N,16),rup(M,16),1),MTLSizeMake(16,16,1),nil);
        return;
    }
    if (!p) p = device::pipeline(kMslGemm, "gemm");
    // Output is a logical M x N matrix even when y is an NCHW tensor.
    // 128 线程/组(4 SIMD 组), 每组 32x32 输出块 —— 硬件 8x8 矩阵累加。
    // dispatch_bufs 走 dispatchThreads: grid 按线程数计(x = 块数×128,
    // 块数 = ceil(N/32); rup 是"取整到 32 倍", 直接乘会 32× 过量派发)。
    const int pc[8] = {M, N, K, lda, ldb, N, tb, int(prec)};
    const device::MBuf bufs[3] = {mbuf(a), mbuf(b), mbuf(y)};
    device::dispatch_bufs(p, bufs, 3, pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)N, 32) / 32 * 128, rup((uint32_t)M, 32) / 32, 1),
                          MTLSizeMake(128, 1, 1));
}
} // namespace

void matmul_metal(KernelContext& ctx, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    const Tensor& a = *in[0];
    const Tensor& b = *in[1];
    Tensor& y = *out[0];
    require(a.is_contiguous() && b.is_contiguous() && y.is_contiguous(),
            "matmul needs contiguous");
    gemm_run(a, b, y, (int)a.size(0), (int)b.size(1), (int)a.size(1),
             (int)a.size(1), (int)b.size(1), 0, precision_code(ctx.precision));
}

void linear_metal(KernelContext& ctx, Span<const Tensor*> in, Span<Tensor*> out,
                  const void*) {
    const Tensor& x = *in[0];
    const Tensor& w = *in[1];
    Tensor& y = *out[0];
    require(x.is_contiguous() && w.is_contiguous() && y.is_contiguous(),
            "linear needs contiguous");
    gemm_run(x, w, y, (int)x.size(0), (int)w.size(0), (int)x.size(1),
             (int)x.size(1), (int)w.size(1), 1, precision_code(ctx.precision));
    if (in.size() > 2 && in[2]) {
        // Native Metal broadcast add into the existing output; no host fallback.
        const Tensor* args[2] = {&y, in[2]};
        elementwise(Span<const Tensor*>(args, 2), out, 0);
    }
}

// ---- 规约 / softmax ----
namespace {
void reduce_run(Span<const Tensor*> in, Span<Tensor*> out, int64_t dim, bool mean) {
    Tensor xm = in[0]->is_contiguous() ? *in[0] : in[0]->clone();   // 视图材料化
    const Tensor& x = xm;
    Tensor& y = *out[0];
    if (dim < 0) dim += x.dim_count();
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslReduce, "reduce");
    int pc[40] = {0};                       // total,n,s,RANK,MEAN + 表
    pc[0] = (int)y.numel();
    pc[1] = (int)x.size(dim);
    pc[2] = (int)x.strides()[dim];
    pc[3] = (int)(x.dim_count() - 1);
    pc[4] = mean ? 1 : 0;
    int r = 0;
    for (int64_t d = 0; d < x.dim_count(); ++d) {
        if (d == dim) continue;
        pc[10 + r] = (int)x.size(d);
        pc[20 + r] = (int)x.strides()[d];
        ++r;
    }
    const uint32_t total = (uint32_t)pc[0];
    device::dispatch(p, mbuf(x), mbuf(x), mbuf(y), pc, sizeof(pc),
                     MTLSizeMake(size_t(total) * 256, 1, 1), MTLSizeMake(256, 1, 1), nil);
}
} // namespace

void sum_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
               const void* options) {
    struct RA { int64_t dim; bool keepdim; };
    reduce_run(in, out, static_cast<const RA*>(options)->dim, false);
}

void mean_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                const void* options) {
    struct RA { int64_t dim; bool keepdim; };
    reduce_run(in, out, static_cast<const RA*>(options)->dim, true);
}

const char* kMslUpsample = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void upsample2x(device const float* x [[buffer(0)]],
                       device float* y [[buffer(2)]],
                       constant const int* pc [[buffer(3)]],
                       uint3 tpig [[thread_position_in_grid]]) {
    // pc[0]=total pc[1]=w_in pc[2]=w_out; 每线程写 2x2 块
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    const int w = i % pc[1];
    const int r = i / pc[1];
    const float v = x[i];
    const int base = r * 2 * pc[2] + w * 2;
    y[base] = v;
    y[base + 1] = v;
    y[base + pc[2]] = v;
    y[base + pc[2] + 1] = v;
}

// pixel_shuffle: 子像素重排(NCHW) 单遍直写。pc: total/c/h/w/r/inv —— c/h/w 取
// 缩小侧语义(与 CUDA/VK 同式); inv=1 为逆映射(反传伴随)。
kernel void pixel_shuffle(device const float* x [[buffer(0)]],
                          device float* y [[buffer(1)]],
                          constant const int* pc [[buffer(8)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= uint(pc[0])) return;
    if (pc[5] == 0) {
        const int wr = pc[3] * pc[4], hr = pc[2] * pc[4];
        const int ow = i % wr;
        const int t0 = i / wr;
        const int oh = t0 % hr;
        const int t1 = t0 / hr;
        const int c = t1 % pc[1], n = t1 / pc[1];
        y[i] = x[((n * pc[1] + c) * pc[4] * pc[4]
                  + (oh % pc[4]) * pc[4] + ow % pc[4]) * pc[2] * pc[3]
                 + (oh / pc[4]) * pc[3] + ow / pc[4]];
    } else {
        const int w = i % pc[3];
        const int t0 = i / pc[3];
        const int h = t0 % pc[2];
        const int t1 = t0 / pc[2];
        const int cr2 = pc[1] * pc[4] * pc[4];
        const int k = t1 % cr2, n = t1 / cr2;
        const int c = k / (pc[4] * pc[4]), ki = (k / pc[4]) % pc[4], kj = k % pc[4];
        const int wr = pc[3] * pc[4], hr = pc[2] * pc[4];
        y[i] = x[((n * pc[1] + c) * hr + h * pc[4] + ki) * wr + w * pc[4] + kj];
    }
}
)MSL";

void upsample2x_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                      const void*) {
    Tensor xm = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    const Tensor& x = xm;
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslUpsample, "upsample2x");
    const int pc[3] = {(int)x.numel(), (int)x.size(3), (int)(x.size(3) * 2)};
    // Shader uses x=0, y=2, constants=3 (not the buffer-list ABI at 8).
    device::dispatch(p, mbuf(x), mbuf(x), mbuf(*out[0]), pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)pc[0], 256), 1, 1),
                          MTLSizeMake(256, 1, 1), nil);
}

void pixel_shuffle_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                         const void* options) {
    struct PS { int64_t r; int32_t inverse; };   // operators/pixel_shuffle.cpp 选项镜像
    const auto* ps = static_cast<const PS*>(options);
    Tensor xm = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    const Tensor& x = xm;
    const int64_t r = ps->r;
    const int64_t c = ps->inverse ? x.size(1) : x.size(1) / (r * r);
    const int64_t h = ps->inverse ? x.size(2) / r : x.size(2);
    const int64_t w = ps->inverse ? x.size(3) / r : x.size(3);
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslUpsample, "pixel_shuffle");
    const int pc[6] = {(int)out[0]->numel(), (int)c, (int)h, (int)w,
                       (int)r, ps->inverse};
    const device::MBuf bufs[2] = {mbuf(x), mbuf(*out[0])};
    device::dispatch_bufs(p, bufs, 2, pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)pc[0], 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

void softmax_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                   const void* options) {
    Tensor xm = in[0]->is_contiguous() ? *in[0] : in[0]->clone();   // 视图材料化
    const Tensor& x = xm;
    Tensor& y = *out[0];
    struct SO { int64_t dim; };
    const int64_t dim = static_cast<const SO*>(options)->dim;
    const int64_t d = dim < 0 ? dim + x.dim_count() : dim;
    if (d == x.dim_count() - 1) {             // 末维: 每线程一行
        static id<MTLComputePipelineState> p = nil;
        if (!p) p = device::pipeline(kMslSoftmax, "softmax");
        const int pc[2] = {(int)(x.numel() / x.size(d)), (int)x.size(d)};
        const uint32_t rows = (uint32_t)pc[0];
        device::dispatch(p, mbuf(x), mbuf(x), mbuf(y), pc, sizeof(pc),
                         MTLSizeMake(rup(rows, 256), 1, 1), MTLSizeMake(256, 1, 1), nil);
        return;
    }
    // 一般维: 每 threadgroup 一行(此前直接抛错降级 —— 现原生)
    static id<MTLComputePipelineState> pd = nil;
    if (!pd) pd = device::pipeline(kMslSoftmaxDim, "softmax_dim");
    int pc[40] = {0};
    pc[1] = (int)x.size(d);
    pc[2] = (int)x.strides()[d];
    pc[3] = (int)(x.dim_count() - 1);
    pc[0] = 1;
    int r = 0;
    for (int64_t k = 0; k < x.dim_count(); ++k) {
        if (k == d) continue;
        pc[10 + r] = (int)x.size(k);
        pc[20 + r] = (int)x.strides()[k];
        ++r;
        pc[0] *= (int)x.size(k);
    }
    device::dispatch(pd, mbuf(x), mbuf(x), mbuf(y), pc, sizeof(pc),
                     MTLSizeMake(size_t(pc[0]) * 256, 1, 1), MTLSizeMake(256, 1, 1), nil);
}

// ---- 直连内核(unary_bwd 经注册表槽位; 其余经 backend_slots 宏直调) ----
namespace {

// MSL: 一元反向 gi = g × f'(x, y); FN 0Neg..8Silu(与 CUDA unary_deriv_d 同表)
const char* kMslUnaryBwd = R"MSL(
#include <metal_stdlib>
using namespace metal;

float deriv(int fn, float xv, float yv, float slope) {
    if (fn == 0) return -1.0f;
    if (fn == 1) return yv;
    if (fn == 2) return 1.0f / xv;
    if (fn == 3) return 0.5f / yv;
    if (fn == 4) return xv > 0.0f ? 1.0f : 0.0f;
    if (fn == 5) {
        const float inner = 0.7978845608f * (xv + 0.044715f * xv * xv * xv);
        const float t = tanh(inner);
        const float dt = (1.0f - t * t) * 0.7978845608f
                       * (1.0f + 3.0f * 0.044715f * xv * xv);
        return 0.5f * (1.0f + t) + 0.5f * xv * dt;
    }
    if (fn == 6) return yv * (1.0f - yv);
    if (fn == 7) return 1.0f - yv * yv;
    if (fn == 8) {                                // Silu
        const float sg = 1.0f / (1.0f + exp(-xv));
        return sg + xv * sg * (1.0f - sg);
    }
    return xv > 0.0f ? 1.0f : slope;             // 9 Leaky
}

kernel void unarybwd(device const float* g [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device const float* yo [[buffer(2)]],
                     device float* gi [[buffer(3)]],
                     device const float* sl [[buffer(4)]],   // Prelu(fn10) 逐通道斜率
                     constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    if (pc[1] == 10) {                     // pc[3]=C pc[4]=inner(通道 = i/inner%C)
        gi[i] = g[i] * (x[i] > 0.0f ? 1.0f : sl[i / pc[4] % pc[3]]);
        return;
    }
    gi[i] = g[i] * deriv(pc[1], x[i], yo[i], as_type<float>(pc[2]));
}
)MSL";

// MSL: 双步长拷贝(reshape/slice/transpose/permute/cat/stack 底层原语)
const char* kMslCopy = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void stridedcopy(device const float* s [[buffer(0)]],
                        device float* d [[buffer(1)]],
                        constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    // pc[0]=total pc[1]=rank pc[10+d]=ss pc[20+d]=ds pc[30+d]=sh
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    int t = i, so = 0, dof = 0;
    for (int d2 = pc[1] - 1; d2 >= 0; --d2) {
        const int idx = t % pc[30 + d2];
        t /= pc[30 + d2];
        so += idx * pc[10 + d2];
        dof += idx * pc[20 + d2];
    }
    d[dof] = s[so];
}
)MSL";

// MSL: 梯度广播/置换 out[i] = scale × g[Σ idx·eff]
const char* kMslBcastGrad = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void bcastgrad(device const float* g [[buffer(0)]],
                      device float* outv [[buffer(1)]],
                      constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    // pc[0]=total pc[1]=rank pc[10+d]=dims pc[20+d]=eff; scale 存 pc[30] 位型
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    int t = i, go = 0;
    for (int d2 = pc[1] - 1; d2 >= 0; --d2) {
        go += (t % pc[10 + d2]) * pc[20 + d2];
        t /= pc[10 + d2];
    }
    const float scale = *(constant float*)(&pc[30]);
    outv[i] = scale * g[go];
}
)MSL";

// MSL: 优化器步进(0=SGD momentum / 1=Adam, 与 CUDA sgd_k/adam_k 同构)
const char* kMslOpt = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void optstep(device float* p [[buffer(0)]],
                    device const float* g [[buffer(1)]],
                    device float* u1 [[buffer(2)]],
                    device float* u2 [[buffer(3)]],
                    constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    // pc[0]=n pc[1]=opt; pc[2..] 存 float 位型(lr,p1..p7)
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    const constant float* pf = (constant float*)&pc[2];
    const float lr = pf[0];
    if (pc[1] == 0) {
        if (pf[1] > 0.0f) {
            u1[i] = pf[1] * u1[i] + g[i] + pf[2] * p[i];
            p[i] -= lr * u1[i];
        } else {
            p[i] -= lr * (g[i] + pf[2] * p[i]);
        }
    } else {
        const float grad = g[i] + pf[4] * p[i];
        u1[i] = pf[1] * u1[i] + (1.0f - pf[1]) * grad;
        u2[i] = pf[2] * u2[i] + (1.0f - pf[2]) * grad * grad;
        const float mh = u1[i] / pf[5];
        const float vh = u2[i] / pf[6];
        p[i] = p[i] * (1.0f - lr * pf[7]) - lr * mh / (sqrt(vh) + pf[3]);
    }
}
)MSL";

} // namespace

void unary_bwd_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                     const void* options) {
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslUnaryBwd, "unarybwd");
    struct Pc { unsigned char fn; float slope; };  // shared.hpp UnaryBwdPc 镜像
    const Pc op = *static_cast<const Pc*>(options);
    const uint32_t n = (uint32_t)out[0]->numel();
    if (op.fn == 10) {                             // Prelu: in[3] = 斜率缓冲
        const Tensor& x = *in[1];
        const int32_t c = (int32_t)x.size(1);
        int pc[5] = {(int)n, 10, 0, c, (int)(n / (x.size(0) * c))};
        const device::MBuf bufs[5] = {mbuf(*in[0]), mbuf(*in[1]), mbuf(*in[2]),
                                      mbuf(*out[0]), mbuf(*in[3])};
        device::dispatch_bufs(p, bufs, 5, pc, sizeof(pc),
                              MTLSizeMake(rup(n, 256), 1, 1), MTLSizeMake(256, 1, 1));
        return;
    }
    int pc[3] = {(int)n, (int)op.fn, 0};
    std::memcpy(&pc[2], &op.slope, sizeof(float));
    const device::MBuf bufs[4] = {mbuf(*in[0]), mbuf(*in[1]), mbuf(*in[2]),
                                  mbuf(*out[0])};
    device::dispatch_bufs(p, bufs, 4, pc, sizeof(pc),
                          MTLSizeMake(rup(n, 256), 1, 1), MTLSizeMake(256, 1, 1));
}

namespace {
void copy_pc_fill(int* pc, long long total, int rank, const long long* ss,
                  const long long* ds, const long long* sh) {
    pc[0] = (int)total;
    pc[1] = rank;
    for (int d = 0; d < rank; ++d) {
        pc[10 + d] = (int)ss[d];
        pc[20 + d] = (int)ds[d];
        pc[30 + d] = (int)sh[d];
    }
}
} // namespace

void grad_bcast_metal(const Tensor& g, Tensor& out, long long total, int rank,
                      const long long* dims, const long long* eff, float scale) {
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslBcastGrad, "bcastgrad");
    int pc[34] = {0};
    pc[0] = (int)total;
    pc[1] = rank;
    for (int d = 0; d < rank; ++d) {
        pc[10 + d] = (int)dims[d];
        pc[20 + d] = (int)eff[d];
    }
    std::memcpy(&pc[30], &scale, sizeof(scale));   // 尾部 float 位型
    const device::MBuf bufs[2] = {mbuf(g), mbuf(out)};
    const uint32_t n = (uint32_t)total;
    device::dispatch_bufs(p, bufs, 2, pc, sizeof(pc),
                          MTLSizeMake(rup(n, 256), 1, 1), MTLSizeMake(256, 1, 1));
}

void strided_copy_metal(const Tensor& src, Tensor& dst, int rank,
                        const long long* ss, const long long* ds,
                        const long long* sh, long long total) {
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslCopy, "stridedcopy");
    int pc[40] = {0};
    copy_pc_fill(pc, total, rank, ss, ds, sh);
    const device::MBuf bufs[2] = {mbuf(src), mbuf(dst)};
    const uint32_t n = (uint32_t)total;
    device::dispatch_bufs(p, bufs, 2, pc, sizeof(pc),
                          MTLSizeMake(rup(n, 256), 1, 1), MTLSizeMake(256, 1, 1));
}

void strided_copy_raw_mt(const void* src, uint64_t soff, void* dst, uint64_t doff,
                         int rank, const long long* ss, const long long* ds,
                         const long long* sh, long long total) {
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslCopy, "stridedcopy");
    int pc[40] = {0};
    copy_pc_fill(pc, total, rank, ss, ds, sh);
    const device::MBuf bufs[2] = {{device::buf_of(const_cast<void*>(src)), soff},
                                  {device::buf_of(dst), doff}};
    const uint32_t n = (uint32_t)total;
    device::dispatch_bufs(p, bufs, 2, pc, sizeof(pc),
                          MTLSizeMake(rup(n, 256), 1, 1), MTLSizeMake(256, 1, 1));
}

void sgd_step_metal(const Tensor& p, const Tensor& g, const Tensor& vel,
                    long long n, float lr, float momentum, float wd) {
    static id<MTLComputePipelineState> pl = nil;
    if (!pl) pl = device::pipeline(kMslOpt, "optstep");
    int pc[9] = {0};
    pc[0] = (int)n;
    pc[1] = 0;
    const float pf[3] = {lr, momentum, wd};
    std::memcpy(&pc[2], pf, sizeof(pf));
    const device::MBuf bufs[4] = {mbuf(p), mbuf(g), mbuf(vel), mbuf(vel)};
    device::dispatch_bufs(pl, bufs, 4, pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)n, 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

void adam_step_metal(const Tensor& p, const Tensor& g, const Tensor& m,
                     const Tensor& v, long long n, float lr, float b1,
                     float b2, float eps, float wd, float decay, float bias1, float bias2) {
    static id<MTLComputePipelineState> pl = nil;
    if (!pl) pl = device::pipeline(kMslOpt, "optstep");
    int pc[10] = {0};
    pc[0] = (int)n;
    pc[1] = 1;
    const float pf[8] = {lr, b1, b2, eps, wd, bias1, bias2, decay};
    std::memcpy(&pc[2], pf, sizeof(pf));
    const device::MBuf bufs[4] = {mbuf(p), mbuf(g), mbuf(m), mbuf(v)};
    device::dispatch_bufs(pl, bufs, 4, pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)n, 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

// ============================================================ SB2-SB4: 17 算子

namespace {
// Metal 共享内存: 句柄→mapped 指针可直接 memcpy(d2d 免命令缓冲)
void* mh(const Tensor& t) {
    return device::mapped_of(t.data<Tensor::MetalDataPtr>());
}
} // namespace

// ---- MSL: 填充(arange) + 嵌入(前向收集 / CAS 梯度散射) ----
const char* kMslFill = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void fillarange(device float* y [[buffer(0)]],
                       constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    y[i] = (float)i;
}

kernel void embedfwd(device const float* w [[buffer(0)]],
                     device const ulong* idx [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    const int v = (int)idx[i / pc[1]];
    y[i] = (v >= 0 && v < pc[2]) ? w[v * pc[1] + i % pc[1]] : 0.0f;
}

kernel void embedgrad(device const float* g [[buffer(0)]],
                      device const ulong* idx [[buffer(1)]],
                      device float* dw [[buffer(2)]],
                      device atomic_uint* dwu [[buffer(3)]],
                      constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    const int v = (int)idx[i / pc[1]];
    const uint slot = (uint)(v * pc[1] + i % pc[1]);
    const float add = g[i];
    uint old = atomic_load_explicit(dwu + slot, memory_order_relaxed);
    for (;;) {
        const uint neu = as_type<uint>(as_type<float>(old) + add);
        uint expected = old;
        if (atomic_compare_exchange_weak_explicit(dwu + slot, &expected, neu,
                memory_order_relaxed, memory_order_relaxed)) break;
        old = expected;
    }
    (void)dw;
}
)MSL";

// ---- MSL: LN(每 threadgroup 一行) + BN(每 threadgroup 一通道) ----
const char* kMslNorm = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void lnrow(device const float* x [[buffer(0)]],
                  device const float* w [[buffer(1)]],
                  device const float* b [[buffer(2)]],
                  device float* y [[buffer(5)]],
                  constant const int* pc [[buffer(8)]],
                  threadgroup float* sm [[threadgroup(0)]],
                  threadgroup float* sv [[threadgroup(1)]], uint3 tpig [[thread_position_in_grid]], uint3 tpit [[thread_position_in_threadgroup]]) {
    const int r = (int)(tpig.y);
    if (r >= pc[0]) return;
    const int lid = (int)(tpit.x);
    const int base = r * pc[1];
    float ls = 0.0f, lq = 0.0f;
    for (int i = lid; i < pc[1]; i += 256) {
        ls += x[base + i];
        lq += x[base + i] * x[base + i];
    }
    sm[lid] = ls; sv[lid] = lq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float s = 0.0f, q = 0.0f;
        for (int i = 0; i < 256; ++i) { s += sm[i]; q += sv[i]; }
        sm[0] = s / (float)pc[1];
        sv[0] = max(q / (float)pc[1] - sm[0] * sm[0], 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(sv[0] + as_type<float>(pc[4]));
    for (int i = lid; i < pc[1]; i += 256) {
        float v = (x[base + i] - sm[0]) * inv * w[i] + b[i];
        y[base+i] = pc[6] ? v/(1.f+exp(-v)) : v;
    }
}

kernel void lngroup(device const float* x [[buffer(0)]],
 device const float* w [[buffer(1)]], device const float* b [[buffer(2)]],
 device float* y [[buffer(5)]], constant const int* pc [[buffer(8)]],
 threadgroup float* sm [[threadgroup(0)]], threadgroup float* sv [[threadgroup(1)]],
 uint3 group [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]]) {
 int lid=int(tid.x), lane=lid%32, part=lid/32, g=int(group.x)*32+lane;
 int base=g/pc[3]*pc[1]*pc[3]+g%pc[3];
 float s=0,q=0;
 if(g<pc[0])for(int d=part;d<pc[1];d+=8){float v=x[base+d*pc[3]];s+=v;q+=v*v;}
 sm[lid]=s;sv[lid]=q;threadgroup_barrier(mem_flags::mem_threadgroup);
 s=0;q=0;for(int j=0;j<8;++j){s+=sm[j*32+lane];q+=sv[j*32+lane];}
 float mu=s/float(pc[1]),inv=rsqrt(max(q/float(pc[1])-mu*mu,0.0f)+as_type<float>(pc[4]));
 if(g<pc[0])for(int d=part;d<pc[1];d+=8){float v=(x[base+d*pc[3]]-mu)*inv*w[d]+b[d]; y[base+d*pc[3]]=pc[6] ? v/(1.f+exp(-v)) : v;}
}

kernel void bnchannel(device const float* x [[buffer(0)]],
                      device const float* w [[buffer(1)]],
                      device const float* b [[buffer(2)]],
                      device float* rm [[buffer(3)]],
                      device float* rv [[buffer(4)]],
                      device float* y [[buffer(5)]],
                      constant const int* pc [[buffer(8)]],
                      threadgroup float* sm [[threadgroup(0)]], uint3 tpig [[thread_position_in_grid]], uint3 tpit [[thread_position_in_threadgroup]]) {
    const int c = (int)(tpig.y);
    if (c >= pc[1]) return;
    const int lid = (int)(tpit.x);
    const int m = pc[0], hw = pc[2] * pc[3];
    float mu, var;
    if (pc[6] != 0) {
        float ls = 0.0f;
        for (int i = lid; i < m; i += 256) {
            ls += x[((i / hw) * pc[1] + c) * hw + i % hw];
        }
        sm[lid] = ls;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0) {
            float s = 0.0f;
            for (int i = 0; i < 256; ++i) s += sm[i];
            sm[0] = s / (float)m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mu = sm[0];
        // All lanes must read the mean before the variance pass reuses sm.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lq = 0.0f;
        for (int i = lid; i < m; i += 256) {
            const float t = x[((i / hw) * pc[1] + c) * hw + i % hw] - mu;
            lq += t * t;
        }
        sm[lid] = lq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0) {
            float s = 0.0f;
            for (int i = 0; i < 256; ++i) s += sm[i];
            const float v = s / (float)m;
            const float momentum = as_type<float>(pc[5]);
            rm[c] = (1.0f - momentum) * rm[c] + momentum * mu;
            rv[c] = (1.0f - momentum) * rv[c] + momentum * v;
            sm[0] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        var = sm[0];
    } else {
        mu = rm[c]; var = rv[c];
    }
    const float inv = rsqrt(var + as_type<float>(pc[4]));
    for (int i = lid; i < m; i += 256) {
        const int off = ((i / hw) * pc[1] + c) * hw + i % hw;
        y[off] = (x[off] - mu) * inv * w[c] + b[c];
    }
}
)MSL";

// ---- MSL: CE + MSE(单 threadgroup 两遍) ----
const char* kMslLoss = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void cekernel(device const float* x [[buffer(0)]],
                     device const ulong* t [[buffer(2)]],
                     device float* y [[buffer(3)]],
                     constant const int* pc [[buffer(8)]],
                     threadgroup float* acc [[threadgroup(0)]], uint3 tpit [[thread_position_in_threadgroup]]) {
    const int lid = (int)(tpit.x);
    float l = 0.0f;
    for (int i = lid; i < pc[0]; i += 256) {
        const int base = i * pc[1];
        float m = x[base];
        for (int j = 1; j < pc[1]; ++j) m = max(m, x[base + j]);
        float s = 0.0f;
        for (int j = 0; j < pc[1]; ++j) s += exp(x[base + j] - m);
        l += m + log(s) - x[base + (int)t[i]];
    }
    acc[lid] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 256; ++i) s += acc[i];
        y[0] = s / (float)pc[0];
    }
}

kernel void msekernel(device const float* p [[buffer(0)]],
                      device const float* t [[buffer(1)]],
                      device float* y [[buffer(3)]],
                      constant const int* pc [[buffer(8)]],
                      threadgroup float* acc [[threadgroup(0)]], uint3 tpit [[thread_position_in_threadgroup]]) {
    const int lid = (int)(tpit.x);
    float l = 0.0f;
    for (int i = lid; i < pc[0]; i += 256) {
        const float d = p[i] - t[i];
        l += d * d;
    }
    acc[lid] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 256; ++i) s += acc[i];
        y[0] = s / (float)pc[0];
    }
}
)MSL";

// ---- MSL: conv2d fwd/dw/dx + 池化 4 路(max/avg × fwd/grad CAS) ----
// ConvPc.prec = 精度档(0=F32, 1=FP16, 2=BF16, 3=TF32): convtile 系装载点按 RN
// 量化输入, FP32 累加 —— 与 CUDA/Vulkan 对称(uniform 分支)。朴素核 convfwd/
// convdw 与 CUDA 直接卷积核同级, 不读精度档。
const char* kMslConv = R"MSL(
#include <metal_stdlib>
using namespace metal;

float q_f16(float v) {
    const uint x = as_type<uint>(v);
    const uint s = x & 0x80000000u, e = (x >> 23) & 0xFFu, m = x & 0x7FFFFFu;
    if (e < 113u) return as_type<float>(s);
    if (e > 142u) return e == 255u ? v : as_type<float>(s | 0x7F800000u);
    uint t = m >> 13;
    if (((m >> 12) & 1u) == 1u && ((m & 0xFFFu) != 0u || (t & 1u) == 1u)) ++t;
    const uint h = ((e - 112u) << 10) | t;
    if (h >= 0x7C00u) return as_type<float>(s | 0x7F800000u);
    return as_type<float>(s | (((h >> 10) + 112u) << 23) | ((h & 0x3FFu) << 13));
}
float q_bf16(float v) { uint x = as_type<uint>(v); x += 0x7FFFu + ((x >> 16) & 1u); return as_type<float>(x & 0xFFFF0000u); }
float q_tf32(float v) { uint x = as_type<uint>(v); x += 0x1FFFu + ((x >> 13) & 1u); return as_type<float>(x & 0xFFFFE000u); }
#define ZNN_Q(v) (P == 1 ? q_f16(v) : (P == 2 ? q_bf16(v) : (P == 3 ? q_tf32(v) : (v))))
using namespace metal;

#define CV pc[0],pc[1],pc[2],pc[3],pc[4],pc[5],pc[6],pc[7],pc[8], \
          pc[9],pc[10],pc[11],pc[12],pc[13],pc[14],pc[15],pc[16]

struct ConvPc { int n,c,h,w,o,kh,kw,ho,wo,sh,sw,ph,pw,dh,dw,g; int prec; int bias,act; };
// 卷积核内尾声: 偏置 + 激活(0 无 / 1 relu / 2 silu) —— conv2d 契约兑现
float conv_ep(float v,constant const ConvPc& pc,device const float* bias,int oc) {
    if(pc.bias)v+=bias[oc];
    if(pc.act==1)return v>0.f?v:0.f;
    if(pc.act==2)return v/(1.f+exp(-v));
    return v;
}

kernel void convfwd(device const float* x [[buffer(0)]],
                    device const float* wt [[buffer(1)]],
                    device float* y [[buffer(3)]],
                    constant const int* pcp [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const ConvPc pc = *(constant const ConvPc*)pcp;
    const int i = (int)(tpig.x);
    const int total = pc.n * pc.o * pc.ho * pc.wo;
    if (i >= total) return;
    const int wo = i % pc.wo;
    const int t0 = i / pc.wo;
    const int ho = t0 % pc.ho;
    const int t1 = t0 / pc.ho;
    const int oc = t1 % pc.o;
    const int n = t1 / pc.o;
    const int cg = pc.c / pc.g, og = pc.o / pc.g, grp = oc / og;
    float acc = 0.0f;
    for (int c = grp * cg; c < (grp + 1) * cg; ++c) {
        for (int ki = 0; ki < pc.kh; ++ki) {
            const int ii = ho * pc.sh + ki * pc.dh - pc.ph;
            if (ii < 0 || ii >= pc.h) continue;
            for (int kj = 0; kj < pc.kw; ++kj) {
                const int jj = wo * pc.sw + kj * pc.dw - pc.pw;
                if (jj < 0 || jj >= pc.w) continue;
                acc += x[((n * pc.c + c) * pc.h + ii) * pc.w + jj]
                     * wt[(((oc * cg) + (c - grp * cg)) * pc.kh + ki) * pc.kw + kj];
            }
        }
    }
    y[i] = acc;
}

// Implicit GEMM: reuse each weight/input tile across 32 output channels/pixels.
// No im2col activation buffer; groups and batches are separate z-grid slices.
// Eight output channels by 32 pixels: avoid idle channel lanes in narrow heads.
kernel void conv_columns(device const float* x [[buffer(0)]],device float* col [[buffer(1)]],
 constant const int* p [[buffer(8)]],uint tid [[thread_position_in_grid]]) {
 int C=p[0],H=p[1],W=p[2],KH=p[3],KW=p[4],Cg=p[5],WO=p[6],T=p[7];
 int K=Cg*KH*KW;
 if(tid>=uint(K*T))return;
 int k=int(tid)/T,pos=p[8]+int(tid)%T,rem=k%(KH*KW);
 int ih=(pos/WO)*p[9]-p[11]+(rem/KW)*p[13];
 int iw=(pos%WO)*p[10]-p[12]+(rem%KW)*p[14];
 int c=p[16]*Cg+k/(KH*KW),n=p[15];
 col[tid]=(ih>=0&&ih<H&&iw>=0&&iw<W)?x[((n*C+c)*H+ih)*W+iw]:0.f;
}

kernel void convtile_narrow(device const float* x [[buffer(0)]],device const float* wt [[buffer(1)]],
 device const float* bias [[buffer(2)]],device float* y [[buffer(3)]],
 constant const ConvPc& pc [[buffer(8)]],
 uint3 gid [[thread_position_in_grid]],uint3 tid [[thread_position_in_threadgroup]]) {
 int lr=int(tid.y),lc=int(tid.x),row=int(gid.y),col=int(gid.x)/16*32+lc;
 int batch=int(gid.z)/pc.g,grp=int(gid.z)%pc.g;
 const int P=pc.prec;
 int cg=pc.c/pc.g,og=pc.o/pc.g,S=pc.ho*pc.wo,K=cg*pc.kh*pc.kw;
 threadgroup float a[8][17],b[16][33];float acc0=0,acc1=0;
 for(int k=0;k<K;k+=16) {
   int ka=k+lc;a[lr][lc]=(row<og&&ka<K)?ZNN_Q(wt[(grp*og+row)*K+ka]):0.f;
   for(int kr=0;kr<2;++kr)for(int kc=0;kc<2;++kc) {
     int kb=k+lr+8*kr,cc=col+16*kc;float v=0;
     if(kb<K&&cc<S) {
       int ic=grp*cg+kb/(pc.kh*pc.kw),rem=kb%(pc.kh*pc.kw);
       int ih=(cc/pc.wo)*pc.sh-pc.ph+(rem/pc.kw)*pc.dh;
       int iw=(cc%pc.wo)*pc.sw-pc.pw+(rem%pc.kw)*pc.dw;
       if(ih>=0&&ih<pc.h&&iw>=0&&iw<pc.w)v=ZNN_Q(x[((batch*pc.c+ic)*pc.h+ih)*pc.w+iw]);
     }
     b[lr+kr*8][lc+kc*16]=v;
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(int j=0;j<16;++j){float av=a[lr][j];acc0+=av*b[j][lc];acc1+=av*b[j][lc+16];}
   threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 int base=(batch*pc.o+grp*og+row)*S+col;
 if(row<og&&col<S)y[base]=conv_ep(acc0,pc,bias,grp*og+row);
 if(row<og&&col+16<S)y[base+16]=conv_ep(acc1,pc,bias,grp*og+row);
}

// im2col+MPS GEMM 路由的散射回写: 紧凑瓦 [og,count] → y(行主, 步长 S),
// 偏置+激活并入 —— 该路由对 conv2d 契约的核内兑现(原为独立 epilogue 核)。
// p[0]=og·count p[1]=count p[2]=S p[3]=bias 基(=g·og) p[4]=有偏置 p[5]=激活码
kernel void conv_scatter(device const float* src [[buffer(0)]],device float* y [[buffer(1)]],
 device const float* bias [[buffer(2)]],constant const int* p [[buffer(8)]],
 uint i [[thread_position_in_grid]]) {
 if(i>=uint(p[0]))return;
 const int oc=int(i)/p[1],c=int(i)%p[1];
 float v=src[i]+(p[4]?bias[p[3]+oc]:0.f);
 if(p[5]==1)v=v>0.f?v:0.f;
 else if(p[5]==2)v=v/(1.f+exp(-v));
 y[uint(oc)*uint(p[2])+uint(c)]=v;
}

kernel void convtile(device const float* x [[buffer(0)]],
 device const float* wt [[buffer(1)]], device const float* bias [[buffer(2)]],
 device float* y [[buffer(3)]],
 constant const ConvPc& pc [[buffer(8)]],
 uint3 gid [[thread_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]]) {
 int lr=int(tid.y),lc=int(tid.x);
 const int P=pc.prec;
 int col=int(gid.x)/16*32+lc,row=int(gid.y)/16*32+lr;
 int batch=int(gid.z)/pc.g,grp=int(gid.z)%pc.g;
 int cg=pc.c/pc.g,og=pc.o/pc.g,spatial=pc.ho*pc.wo,K=cg*pc.kh*pc.kw;
 threadgroup float a[32][17],b[16][33];
 float acc00=0,acc01=0,acc10=0,acc11=0;
 for(int k=0;k<K;k+=16) {
   int ka=k+lc,kb=k+lr;
   for(int t=0;t<2;++t) {
     int rr=row+t*16,cc=col+t*16;
     a[lr+t*16][lc]=(rr<og && ka<K)?ZNN_Q(wt[(grp*og+rr)*K+ka]):0.f;
     float v=0;
     if(cc<spatial && kb<K) {
       int ic=grp*cg+kb/(pc.kh*pc.kw),rem=kb%(pc.kh*pc.kw);
       int ih=(cc/pc.wo)*pc.sh-pc.ph+(rem/pc.kw)*pc.dh;
       int iw=(cc%pc.wo)*pc.sw-pc.pw+(rem%pc.kw)*pc.dw;
       if(ih>=0 && ih<pc.h && iw>=0 && iw<pc.w)v=ZNN_Q(x[((batch*pc.c+ic)*pc.h+ih)*pc.w+iw]);
     }
     b[lr][lc+t*16]=v;
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(int t=0;t<16;++t) {
     float a0=a[lr][t],a1=a[lr+16][t],b0=b[t][lc],b1=b[t][lc+16];
     acc00+=a0*b0;acc01+=a0*b1;acc10+=a1*b0;acc11+=a1*b1;
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 int base=(batch*pc.o+grp*og+row)*spatial+col;
 if(row<og && col<spatial)y[base]=conv_ep(acc00,pc,bias,grp*og+row);
 if(row<og && col+16<spatial)y[base+16]=conv_ep(acc01,pc,bias,grp*og+row);
 if(row+16<og && col<spatial)y[base+16*spatial]=conv_ep(acc10,pc,bias,grp*og+16+row);
 if(row+16<og && col+16<spatial)y[base+16*spatial+16]=conv_ep(acc11,pc,bias,grp*og+16+row);
}
)MSL";

// ---- conv_tile2: VK/CUDA conv_tile 同构的 3×3 密集寄存器块内核 ----
// 独立源串: 分块变体经源级 #define 注入(host 按代价表选), 每变体一个小库。
// 32×8 线程组, 每线程 CT_TM×CT_TN 寄存器累加, 9 抽头编译期精确展开, 共享
// 双缓冲 CT_DEPTH 组寄存器轮转预取; 任意步幅/填充/分组, 膨胀恒 1(路由保证)。
// 累加次序: 通道外层/抽头内层 —— 与 convtile 相同口径的 F32 重排级差异。
const char* kMslConvTile = R"MSL(
#include <metal_stdlib>
using namespace metal;
float q_f16(float v) {
    const uint x = as_type<uint>(v);
    const uint s = x & 0x80000000u, e = (x >> 23) & 0xFFu, m = x & 0x7FFFFFu;
    if (e < 113u) return as_type<float>(s);
    if (e > 142u) return e == 255u ? v : as_type<float>(s | 0x7F800000u);
    uint t = m >> 13;
    if (((m >> 12) & 1u) == 1u && ((m & 0xFFFu) != 0u || (t & 1u) == 1u)) ++t;
    const uint h = ((e - 112u) << 10) | t;
    if (h >= 0x7C00u) return as_type<float>(s | 0x7F800000u);
    return as_type<float>(s | (((h >> 10) + 112u) << 23) | ((h & 0x3FFu) << 13));
}
float q_bf16(float v) { uint x = as_type<uint>(v); x += 0x7FFFu + ((x >> 16) & 1u); return as_type<float>(x & 0xFFFF0000u); }
float q_tf32(float v) { uint x = as_type<uint>(v); x += 0x1FFFu + ((x >> 13) & 1u); return as_type<float>(x & 0xFFFFE000u); }
struct ConvPc { int n,c,h,w,o,kh,kw,ho,wo,sh,sw,ph,pw,dh,dw,g; int prec; int bias,act; };
#define ZQ(v) (pc.prec == 1 ? q_f16(v) : (pc.prec == 2 ? q_bf16(v) : (pc.prec == 3 ? q_tf32(v) : (v))))
float tile2_ep(float v,constant const ConvPc& pc,device const float* bs,int oc) {
    if(pc.bias)v+=bs[oc];
    if(pc.act==1)return v>0.f?v:0.f;
    if(pc.act==2)return v/(1.f+exp(-v));
    return v;
}
#ifndef CT_TM
#define CT_TM 8
#endif
#ifndef CT_TN
#define CT_TN 4
#endif
#ifndef CT_DEPTH
#define CT_DEPTH 4
#endif
#define CT_TAPS 9
#define CT_BM (8*CT_TM)
#define CT_BN (32*CT_TN)
#define CT_NAS ((CT_BM*CT_TAPS+255)/256)
#define CT_NSLOT ((CT_BN*CT_TAPS+255)/256)
#define CT_SLOTS (CT_NAS+CT_NSLOT)

#define Z2_LOAD(LI, RL)                                                        \
    {                                                                          \
        const int li = min(LI, cg - 1);                                        \
        const int xb = plane + li * pc.h * pc.w;                               \
        const int wb = li * CT_TAPS;                                           \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NAS; ++k)                                       \
            RL[k] = (LI) < cg ? ZQ(wt[wb + arow[k]]) : 0.f;                    \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NSLOT; ++k) {                                   \
            const float r = ZQ(x[xb + xoff[k]]);                               \
            RL[CT_NAS + k] = xval[k] ? r : 0.f;                                \
        }                                                                      \
    }
#define Z2_STORE(RS, SB)                                                       \
    {                                                                          \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NAS; ++k) {                                     \
            const int e = min(tid + k * 256, CT_BM * CT_TAPS), oc = e % CT_BM; \
            threadgroup float* d = (threadgroup float*)&sAv[SB][e / CT_BM][oc >> 2] + (oc & 3); \
            *d = RS[k];                                                        \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int k = 0; k < CT_NSLOT; ++k) {                                   \
            const int e = min(tr + k * step, CT_TAPS);                         \
            threadgroup float* d = (threadgroup float*)&sBv[SB][e][pj >> 2] + (pj & 3); \
            *d = RS[CT_NAS + k];                                               \
        }                                                                      \
    }
#define Z2_MAC(Q, CB)                                                          \
    {                                                                          \
        _Pragma("unroll")                                                      \
        for (int t = 0; t < CT_TAPS; ++t) {                                    \
            float a[CT_TM], b[CT_TN];                                          \
            if (CT_TM % 4 == 0) {                                              \
                _Pragma("unroll")                                              \
                for (int u = 0; u < CT_TM / 4; ++u) {                          \
                    const float4 v = sAv[CB][t][CT_TM / 4 * lr + u];           \
                    a[4 * u] = v.x; a[4 * u + 1] = v.y;                        \
                    a[4 * u + 2] = v.z; a[4 * u + 3] = v.w;                    \
                }                                                              \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int u = 0; u < CT_TM; ++u)                                \
                    a[u] = sAv[CB][t][(CT_TM * lr + u) >> 2][CT_TM * lr + u & 3]; \
            }                                                                  \
            if (CT_TN % 4 == 0) {                                              \
                _Pragma("unroll")                                              \
                for (int u = 0; u < CT_TN / 4; ++u) {                          \
                    const float4 v = sBv[CB][t][CT_TN / 4 * lc + u];           \
                    b[4 * u] = v.x; b[4 * u + 1] = v.y;                        \
                    b[4 * u + 2] = v.z; b[4 * u + 3] = v.w;                    \
                }                                                              \
            } else {                                                           \
                _Pragma("unroll")                                              \
                for (int u = 0; u < CT_TN; ++u)                                \
                    b[u] = sBv[CB][t][(CT_TN * lc + u) >> 2][CT_TN * lc + u & 3]; \
            }                                                                  \
            _Pragma("unroll")                                                  \
            for (int u = 0; u < CT_TM; ++u)                                    \
                _Pragma("unroll")                                              \
                for (int v = 0; v < CT_TN; ++v)                                \
                    acc[u][v] += a[u] * b[v];                                  \
        }                                                                      \
    }
#define Z2_STEP(Q, CB, RS, LI, RL)                                             \
    {                                                                          \
        Z2_MAC(Q, CB)                                                          \
        Z2_STORE(RS, 1 - (CB))                                                 \
        Z2_LOAD(LI, RL)                                                        \
        threadgroup_barrier(mem_flags::mem_threadgroup);                      \
    }

kernel void conv_tile2(device const float* x [[buffer(0)]],
 device const float* wt [[buffer(1)]], device const float* bs [[buffer(2)]],
 device float* y [[buffer(3)]], constant const ConvPc& pc [[buffer(8)]],
 uint3 wg [[threadgroup_position_in_grid]], uint3 tp [[thread_position_in_threadgroup]]) {
 const int tid = int(tp.y) * 32 + int(tp.x);
 const int lr = int(tp.y), lc = int(tp.x);
 const int cg = pc.c / pc.g, og = pc.o / pc.g, spatial = pc.ho * pc.wo;
 const int bn = int(wg.z) / pc.g, grp = int(wg.z) % pc.g;
 const int oc0 = int(wg.y) * CT_BM, pos0 = int(wg.x) * CT_BN;
 const int pj = tid % CT_BN;
 const int tr = tid / CT_BN, step = 256 / CT_BN;
 const bool pos_ok = pos0 + pj < spatial;
 int base_row = 0, base_col = 0;
 if (pos_ok) {
   const int hpo = (pos0 + pj) / pc.wo, wpo = (pos0 + pj) - hpo * pc.wo;
   base_row = hpo * pc.sh - pc.ph;
   base_col = wpo * pc.sw - pc.pw;
 }
 const int plane = (bn * pc.c + grp * cg) * pc.h * pc.w;
 threadgroup float4 sAv[2][CT_TAPS + 1][CT_BM / 4];
 threadgroup float4 sBv[2][CT_TAPS + 1][CT_BN / 4];
 int arow[CT_NAS];
 _Pragma("unroll")
 for (int k = 0; k < CT_NAS; ++k) {
   const int e = tid + k * 256;
   int row = oc0 + e % CT_BM;
   row = row < og ? row : og - 1;
   arow[k] = e < CT_BM * CT_TAPS ? (grp * og + row) * (cg * CT_TAPS) + e / CT_BM : 0;
 }
 int xoff[CT_NSLOT];
 bool xval[CT_NSLOT];
 _Pragma("unroll")
 for (int k = 0; k < CT_NSLOT; ++k) {
   const int e = tr + k * step;
   const int ih = base_row + e / 3;
   const int iw = base_col + e % 3;
   xval[k] = e < CT_TAPS && pos_ok && ih >= 0 && ih < pc.h && iw >= 0 && iw < pc.w;
   xoff[k] = (ih < 0 ? 0 : (ih >= pc.h ? pc.h - 1 : ih)) * pc.w
           + (iw < 0 ? 0 : (iw >= pc.w ? pc.w - 1 : iw));
 }
 float acc[CT_TM][CT_TN];
 _Pragma("unroll")
 for (int i = 0; i < CT_TM; ++i)
   _Pragma("unroll")
   for (int j = 0; j < CT_TN; ++j) acc[i][j] = 0.f;
 float r0[CT_SLOTS], r1[CT_SLOTS], r2[CT_SLOTS], r3[CT_SLOTS];
 Z2_LOAD(0, r0)
 if (CT_DEPTH > 1) Z2_LOAD(1, r1)
 if (CT_DEPTH > 2) Z2_LOAD(2, r2)
 if (CT_DEPTH > 3) Z2_LOAD(3, r3)
 Z2_STORE(r0, 0)
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if (CT_DEPTH == 2) {
   for (int q = 0; q < cg; q += 2) {
     Z2_STEP(q, q & 1, r1, q + 2, r0)
     Z2_STEP(q + 1, (q + 1) & 1, r0, q + 3, r1)
   }
 } else {
   for (int q = 0; q < cg; q += 4) {
     Z2_STEP(q, q & 1, r1, q + 4, r0)
     Z2_STEP(q + 1, (q + 1) & 1, r2, q + 5, r1)
     Z2_STEP(q + 2, (q + 2) & 1, r3, q + 6, r2)
     Z2_STEP(q + 3, (q + 3) & 1, r0, q + 7, r3)
   }
 }
 const int orow = grp * og + oc0 + CT_TM * lr;
 _Pragma("unroll")
 for (int i = 0; i < CT_TM; ++i) {
   const int oc = orow + i;
   _Pragma("unroll")
   for (int j = 0; j < CT_TN; ++j) {
     const int p = pos0 + CT_TN * lc + j;
     if (oc < (grp + 1) * og && p < spatial)
       y[(bn * pc.o + oc) * spatial + p] = tile2_ep(acc[i][j], pc, bs, oc);
   }
 }
}
)MSL";

// ---- conv 反传内核(权值梯度 convdw / 输入梯度 convdx): 与前向分库编译 ----
const char* kMslConvGrad = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct ConvPc { int n,c,h,w,o,kh,kw,ho,wo,sh,sw,ph,pw,dh,dw,g; int prec; int bias,act; };

kernel void convdw(device const float* x [[buffer(0)]],
                   device const float* g [[buffer(2)]],
                   device float* dw [[buffer(3)]],
                   constant const int* pcp [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const ConvPc pc = *(constant const ConvPc*)pcp;
    const int i = (int)(tpig.x);
    const int total = pc.o * (pc.c / pc.g) * pc.kh * pc.kw;
    if (i >= total) return;
    const int kj = i % pc.kw;
    const int t0 = i / pc.kw;
    const int ki = t0 % pc.kh;
    const int t1 = t0 / pc.kh;
    const int cg = pc.c / pc.g, og = pc.o / pc.g;
    const int cg_in = t1 % cg, oc = t1 / cg, grp = oc / og;
    const int c = grp * cg + cg_in;
    float acc = 0.0f;
    for (int n = 0; n < pc.n; ++n) {
        for (int ho = 0; ho < pc.ho; ++ho) {
            const int ii = ho * pc.sh + ki * pc.dh - pc.ph;
            if (ii < 0 || ii >= pc.h) continue;
            for (int wo = 0; wo < pc.wo; ++wo) {
                const int jj = wo * pc.sw + kj * pc.dw - pc.pw;
                if (jj < 0 || jj >= pc.w) continue;
                acc += g[((n * pc.o + oc) * pc.ho + ho) * pc.wo + wo]
                     * x[((n * pc.c + c) * pc.h + ii) * pc.w + jj];
            }
        }
    }
    dw[i] = acc;
}

kernel void convdx(device const float* g [[buffer(2)]],
                   device const float* wt [[buffer(1)]],
                   device float* dx [[buffer(3)]],
                   constant const int* pcp [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const ConvPc pc = *(constant const ConvPc*)pcp;
    const int i = (int)(tpig.x);
    const int total = pc.n * pc.c * pc.h * pc.w;
    if (i >= total) return;
    const int j = i % pc.w;
    const int t0 = i / pc.w;
    const int ii = t0 % pc.h;
    const int t1 = t0 / pc.h;
    const int c = t1 % pc.c;
    const int n = t1 / pc.c;
    const int cg = pc.c / pc.g, og = pc.o / pc.g, grp = c / cg;
    float acc = 0.0f;
    for (int oc = grp * og; oc < (grp + 1) * og; ++oc) {
        for (int ki = 0; ki < pc.kh; ++ki) {
            const int ho_num = ii + pc.ph - ki * pc.dh;
            if (ho_num < 0 || ho_num % pc.sh != 0) continue;
            const int ho = ho_num / pc.sh;
            if (ho >= pc.ho) continue;
            for (int kj = 0; kj < pc.kw; ++kj) {
                const int wo_num = j + pc.pw - kj * pc.dw;
                if (wo_num < 0 || wo_num % pc.sw != 0) continue;
                const int wo = wo_num / pc.sw;
                if (wo >= pc.wo) continue;
                acc += g[((n * pc.o + oc) * pc.ho + ho) * pc.wo + wo]
                     * wt[(((oc * cg) + (c - grp * cg)) * pc.kh + ki) * pc.kw + kj];
            }
        }
    }
    dx[i] = acc;
}
)MSL";

const char* kMslPool = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void poolmax(device const float* x [[buffer(0)]],
                    device float* y [[buffer(2)]],
                    constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    const int wo = i % pc[4];
    const int t0 = i / pc[4];
    const int ho = t0 % pc[3];
    const int nchw = t0 / pc[3];
    const int base = nchw * pc[1] * pc[2];
    float m = -3.4e38f;
    for (int ki = 0; ki < pc[5]; ++ki) {
        const int ii = ho * pc[7] + ki - pc[9];
        if (ii < 0 || ii >= pc[1]) continue;
        for (int kj = 0; kj < pc[6]; ++kj) {
            const int jj = wo * pc[8] + kj - pc[10];
            if (jj < 0 || jj >= pc[2]) continue;
            m = max(m, x[base + ii * pc[2] + jj]);
        }
    }
    y[i] = m;
}

kernel void poolglobalavg(device const float* x [[buffer(0)]],
 device float* y [[buffer(2)]],constant const int* pc [[buffer(8)]],
 threadgroup float* sums [[threadgroup(0)]],uint3 group [[threadgroup_position_in_grid]],uint3 tid [[thread_position_in_threadgroup]]) {
 uint lane=tid.x,channel=group.x;int spatial=pc[1]*pc[2];float sum=0;
 for(int i=int(lane);i<spatial;i+=256)sum+=x[channel*spatial+i];
 sums[lane]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint s=128;s>0;s>>=1){if(lane<s)sums[lane]+=sums[lane+s];threadgroup_barrier(mem_flags::mem_threadgroup);}
 if(lane==0)y[channel]=sums[0]/float(spatial);
}

kernel void poolavg(device const float* x [[buffer(0)]],
                    device float* y [[buffer(2)]],
                    constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    const int wo = i % pc[4];
    const int t0 = i / pc[4];
    const int ho = t0 % pc[3];
    const int nchw = t0 / pc[3];
    const int base = nchw * pc[1] * pc[2];
    float acc = 0.0f;
    int cnt = 0;
    for (int ki = 0; ki < pc[5]; ++ki) {
        const int ii = ho * pc[7] + ki - pc[9];
        if (ii < 0 || ii >= pc[1]) continue;
        for (int kj = 0; kj < pc[6]; ++kj) {
            const int jj = wo * pc[8] + kj - pc[10];
            if (jj < 0 || jj >= pc[2]) continue;
            acc += x[base + ii * pc[2] + jj];
            ++cnt;
        }
    }
    y[i] = cnt > 0 ? acc / (float)cnt : 0.0f;
}

kernel void poolmaxgrad(device const float* g [[buffer(0)]],
                        device const float* x [[buffer(1)]],
                        device float* dx [[buffer(2)]],
                        device atomic_uint* dxu [[buffer(3)]],
                        constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    const int wo = i % pc[4];
    const int t0 = i / pc[4];
    const int ho = t0 % pc[3];
    const int nchw = t0 / pc[3];
    const float gv = g[i];
    int bmax = -1;
    float m = -3.4e38f;
    for (int ki = 0; ki < pc[5]; ++ki) {
        const int ii = ho * pc[7] + ki - pc[9];
        if (ii < 0 || ii >= pc[1]) continue;
        for (int kj = 0; kj < pc[6]; ++kj) {
            const int jj = wo * pc[8] + kj - pc[10];
            if (jj < 0 || jj >= pc[2]) continue;
            const float v = x[nchw * pc[1] * pc[2] + ii * pc[2] + jj];
            if (v > m) { m = v; bmax = ii * pc[2] + jj; }
        }
    }
    if (bmax < 0) return;
    const uint slot = (uint)(nchw * pc[1] * pc[2] + bmax);
    uint old = atomic_load_explicit(dxu + slot, memory_order_relaxed);
    for (;;) {
        const uint neu = as_type<uint>(as_type<float>(old) + gv);
        uint expected = old;
        if (atomic_compare_exchange_weak_explicit(dxu + slot, &expected, neu,
                memory_order_relaxed, memory_order_relaxed)) break;
        old = expected;
    }
    (void)dx;
}

kernel void poolavggrad(device const float* g [[buffer(0)]],
                        device float* dx [[buffer(2)]],
                        device atomic_uint* dxu [[buffer(3)]],
                        constant const int* pc [[buffer(8)]], uint3 tpig [[thread_position_in_grid]]) {
    const int i = (int)(tpig.x);
    if (i >= pc[0]) return;
    const int wo = i % pc[4];
    const int t0 = i / pc[4];
    const int ho = t0 % pc[3];
    const int nchw = t0 / pc[3];
    const float gv = g[i];
    int cnt = 0;
    for (int ki = 0; ki < pc[5]; ++ki) {
        const int ii = ho * pc[7] + ki - pc[9];
        if (ii < 0 || ii >= pc[1]) continue;
        for (int kj = 0; kj < pc[6]; ++kj) {
            const int jj = wo * pc[8] + kj - pc[10];
            if (jj < 0 || jj >= pc[2]) continue;
            ++cnt;
        }
    }
    if (cnt == 0) return;
    const float add = gv / (float)cnt;
    for (int ki = 0; ki < pc[5]; ++ki) {
        const int ii = ho * pc[7] + ki - pc[9];
        if (ii < 0 || ii >= pc[1]) continue;
        for (int kj = 0; kj < pc[6]; ++kj) {
            const int jj = wo * pc[8] + kj - pc[10];
            if (jj < 0 || jj >= pc[2]) continue;
            const uint slot = (uint)(nchw * pc[1] * pc[2] + ii * pc[2] + jj);
            uint old = atomic_load_explicit(dxu + slot, memory_order_relaxed);
            for (;;) {
                const uint neu = as_type<uint>(as_type<float>(old) + add);
                uint expected = old;
                if (atomic_compare_exchange_weak_explicit(dxu + slot, &expected, neu,
                        memory_order_relaxed, memory_order_relaxed)) break;
                old = expected;
            }
        }
    }
    (void)dx;
}
)MSL";

// ---- Metal 共享内存 d2d ----
void reshape_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                   const void*) {
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    if (x.is_contiguous() && y.is_contiguous()) {
        std::memcpy(mh(y), mh(x), (size_t)x.numel() * 4);
        return;
    }
    const int rank = (int)y.dim_count();
    long long ss[8], ds[8], sh[8];
    for (int d = 0; d < rank; ++d) {
        const int64_t sd = d + x.dim_count() - rank;
        ss[d] = sd >= 0 ? x.strides()[sd] : 0;
        ds[d] = y.strides()[d];
        sh[d] = y.size(d);
    }
    strided_copy_dispatch(x, y, rank, ss, ds, sh, y.numel());
}

void transpose_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                     const void* options) {
    struct TOptions { int64_t d0, d1; };
    const TOptions* o = static_cast<const TOptions*>(options);
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    const int64_t r = x.dim_count();
    const int64_t d0 = o->d0 < 0 ? o->d0 + r : o->d0;
    const int64_t d1 = o->d1 < 0 ? o->d1 + r : o->d1;
    long long ss[8], ds[8], sh[8];
    for (int64_t d = 0; d < r; ++d) {
        ss[d] = x.strides()[d];
        ds[d] = (d == d0) ? y.strides()[d1]
                          : (d == d1 ? y.strides()[d0] : y.strides()[d]);
        sh[d] = x.size(d);
    }
    strided_copy_dispatch(x, y, (int)r, ss, ds, sh, x.numel());
}

void permute_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                   const void* options) {
    struct POptions { int64_t order[8]; int64_t rank; };
    const POptions* o = static_cast<const POptions*>(options);
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    int64_t inv[8];
    for (int64_t k = 0; k < o->rank; ++k) inv[o->order[k]] = k;
    long long ss[8], ds[8], sh[8];
    for (int64_t d = 0; d < o->rank; ++d) {
        ss[d] = x.strides()[d];
        ds[d] = y.strides()[inv[d]];
        sh[d] = x.size(d);
    }
    strided_copy_dispatch(x, y, (int)o->rank, ss, ds, sh, x.numel());
}

void slice_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                 const void* options) {
    struct SOptions { int64_t dim; int64_t begin; int64_t end; };
    const SOptions* o = static_cast<const SOptions*>(options);
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    const int64_t dim = o->dim < 0 ? o->dim + x.dim_count() : o->dim;
    const int rank = (int)y.dim_count();
    long long ss[8], ds[8], sh[8];
    for (int d = 0; d < rank; ++d) {
        ss[d] = x.strides()[d];
        ds[d] = y.strides()[d];
        sh[d] = y.size(d);
    }
    // Metal 共享内存: mapped 指针可算术, 直接偏移源
    Tensor xs = x;   // 共享句柄的"伪偏移视图": 用步长表吸收偏移
    // begin*stride 并入 ss 不行(逐维) —— 用 copy_view_to 语义: 直接调
    // impl 层等价: 构造 dst 视图写 —— Metal 下最简: memcpy per 行组.
    // 退而求其次: 用 CPU 式遍历(mapped 可直接读写)
    float* xp = (float*)mh(x) + x.storage_offset()
                + o->begin * x.strides()[dim];
    float* yp = (float*)mh(y) + y.storage_offset();
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t e = 0; e < y.numel(); ++e) {
        int64_t so = 0, dof = 0;
        for (int64_t d = 0; d < rank; ++d) {
            so += idx[d] * ss[d];
            dof += idx[d] * ds[d];
        }
        yp[dof] = xp[so];
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++idx[d] < sh[d]) break;
            idx[d] = 0;
        }
    }
    (void)xs;
}

namespace {
// Continuous blocks use a linear GPU copy; arbitrary views use the shared stride kernel.
void join_copy(const Tensor& x, Tensor& y, int dim, int64_t offset, bool stack) {
    int rank=int(x.dim_count());
    if(x.is_contiguous()) {
        static id<MTLComputePipelineState> p=nil;
        if(!p)p=device::pipeline(R"MSL(
          #include <metal_stdlib>
          using namespace metal;
          kernel void joincopy(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
            constant ulong* pc [[buffer(8)]], uint i [[thread_position_in_grid]]) {
            if(i<pc[0])y[(ulong(i)/pc[1])*pc[2]+ulong(i)%pc[1]]=x[i];
          }
        )MSL","joincopy");
        uint64_t block=1;
        for(int d=dim+(stack?0:1);d<rank;++d)block*=x.size(d);
        if(!stack)block*=x.size(dim);
        if(!x.numel())return;
        uint64_t row=stack?block*y.size(dim):uint64_t(y.strides()[dim])*y.size(dim);
        uint64_t pc[3]={uint64_t(x.numel()),block,row};
        auto dst=mbuf(y);dst.off+=offset*y.strides()[dim]*sizeof(float);
        device::MBuf bufs[2]={mbuf(x),dst};
        device::dispatch_bufs(p,bufs,2,pc,sizeof(pc),MTLSizeMake(rup(pc[0],256),1,1),MTLSizeMake(256,1,1));
        return;
    }
    long long ss[8]{},ds[8]{},sh[8]{};
    for(int d=0;d<rank;++d){ss[d]=x.strides()[d];sh[d]=x.size(d);ds[d]=y.strides()[d+(stack && d>=dim)];}
    strided_copy_raw_mt(gpu_handle(x),x.storage_offset()*sizeof(float),gpu_handle(y),
        (y.storage_offset()+offset*y.strides()[dim])*sizeof(float),rank,ss,ds,sh,x.numel());
}
}
void cat_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,const void* options) {
    int dim=int(*static_cast<const int64_t*>(options));int64_t offset=0;
    for(size_t i=0;i<in.size();++i){join_copy(*in[i],*out[0],dim,offset,false);offset+=in[i]->size(dim);}
}
void stack_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,const void* options) {
    int dim=int(*static_cast<const int64_t*>(options));
    for(size_t i=0;i<in.size();++i)join_copy(*in[i],*out[0],dim,int64_t(i),true);
}

void arange_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*> out,
                  const void*) {
    float* p = (float*)mh(*out[0]);
    const int64_t n = out[0]->numel();
    for (int64_t i = 0; i < n; ++i) p[i] = (float)i;   // 共享内存直写
}

void randn_metal(KernelContext&, Span<const Tensor*>, Span<Tensor*> out,
                 const void* options) {
    const unsigned seed = *static_cast<const unsigned*>(options);
    const int64_t n = out[0]->numel();
    std::vector<float> host((size_t)n);
    std::mt19937 engine(seed ? seed : 42);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (int64_t i = 0; i < n; ++i) host[(size_t)i] = dist(engine);
    std::memcpy(mh(*out[0]), host.data(), (size_t)n * 4);
}

void embedding_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                     const void*) {
    const Tensor& w = *in[0];
    const Tensor& idx = *in[1];
    const int64_t D = w.size(1);
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslFill, "embedfwd");
    int pc[3] = {(int)(idx.numel() * D), (int)D, (int)(w.numel() / D)};
    const device::MBuf bufs[3] = {mbuf(w), mbuf(idx), mbuf(*out[0])};
    device::dispatch_bufs(p, bufs, 3, pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)pc[0], 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

void embedding_grad_metal(const Tensor& g, const Tensor& idx, Tensor& dw) {
    const int64_t D = dw.size(1);
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslFill, "embedgrad");
    int pc[3] = {(int)(idx.numel() * D), (int)D, 0};
    const device::MBuf bufs[4] = {mbuf(g), mbuf(idx), mbuf(dw), mbuf(dw)};
    device::dispatch_bufs(p, bufs, 4, pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)pc[0], 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

static void layer_norm_impl(Span<const Tensor*> in, Span<Tensor*> out,
                      const void* options, bool silu) {
    // options = LayerNormOptions{double eps; int64_t dim}
    struct LnOpts { double eps; int64_t dim; };
    const LnOpts* o = static_cast<const LnOpts*>(options);
    Tensor xc = in[0]->is_contiguous() ? *in[0] : in[0]->clone();
    const Tensor& x = xc;
    const int64_t rank = x.dim_count();
    const int64_t dim = o->dim < 0 ? rank - 1 : o->dim;
    if(!Runtime::grad_enabled() && rank==4 && dim==1 && in[1]->is_contiguous() && in[2]->is_contiguous()
        && device::graph_norm(mbuf(x),mbuf(*in[1]),mbuf(*in[2]),mbuf(*out[0]),
            int(x.size(0)),int(x.size(1)),int(x.size(2)),int(x.size(3)),float(o->eps),silu))return;
    if (dim == rank - 1) {
        const int64_t d = x.size(-1);
        const int64_t rows = x.numel() / d;
        static id<MTLComputePipelineState> p = nil;
        if (!p) p = device::pipeline(kMslNorm, "lnrow");
        struct { int32_t r, dm, h, w; float eps, mom; int32_t tr; } pc{
            (int32_t)rows, (int32_t)d, 0, 0, (float)o->eps, 0.f, silu ? 1 : 0};
        const device::MBuf bufs[6] = {mbuf(x), mbuf(*in[1]), mbuf(*in[2]),
                                      mbuf(x), mbuf(x), mbuf(*out[0])};
        device::dispatch_bufs_tg(p, bufs, 6, &pc, sizeof(pc),
                                 MTLSizeMake(256, (uint32_t)rows, 1),
                                 MTLSizeMake(256, 1, 1), 256 * 4, 256 * 4);
        return;
    }
    int64_t D = x.size(dim), inner = 1, groups = 1;
    for (int64_t d = 0; d < rank; ++d) {
        if (d < dim) groups *= x.size(d);
        else if (d > dim) inner *= x.size(d);
    }
    groups *= inner;               // 组数 = outer × inner(gi = o*inner + i)
    static id<MTLComputePipelineState> pg = nil;
    if (!pg) pg = device::pipeline(kMslNorm, "lngroup");
    struct { int32_t r, dm, h, w; float eps, mom; int32_t tr; } pc{
        (int32_t)groups, (int32_t)D, 0, (int32_t)inner, (float)o->eps, 0.f, silu ? 1 : 0};
    const device::MBuf bufs[6] = {mbuf(x), mbuf(*in[1]), mbuf(*in[2]),
                                  mbuf(x), mbuf(x), mbuf(*out[0])};
    device::dispatch_bufs_tg(pg, bufs, 6, &pc, sizeof(pc),
                             MTLSizeMake((uint32_t)((groups+31)/32)*256, 1, 1),
                             MTLSizeMake(256, 1, 1), 256 * 4, 256 * 4);
}

void layer_norm_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void* o) {
    layer_norm_impl(in,out,o,false);
}
void layer_norm_silu_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void* o) {
    layer_norm_impl(in,out,o,true);
}

void batch_norm2d_metal(KernelContext&, Span<const Tensor*> in,
                        Span<Tensor*> out, const void* options) {
    // options = BatchNormOptions{double eps, double momentum, bool training}
    // (此前 float[3] 强转读错训练标志 —— 见 CUDA 同款修复)
    const BatchNormOptions* o = static_cast<const BatchNormOptions*>(options);
    const Tensor& x = *in[0];
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslNorm, "bnchannel");
    struct { int32_t m, c, h, w; float eps, mom; int32_t tr; } pc{
        (int32_t)(x.size(0) * x.size(2) * x.size(3)), (int32_t)x.size(1),
        (int32_t)x.size(2), (int32_t)x.size(3),
        (float)o->eps, (float)o->momentum, o->training ? 1 : 0};
    const device::MBuf bufs[6] = {mbuf(x), mbuf(*in[1]), mbuf(*in[2]),
                                  mbuf(*in[3]), mbuf(*in[4]), mbuf(*out[0])};
    device::dispatch_bufs_tg(p, bufs, 6, &pc, sizeof(pc),
                             MTLSizeMake(256, (uint32_t)x.size(1), 1),
                             MTLSizeMake(256, 1, 1), 256 * 4, 0);
}

void cross_entropy_metal(KernelContext&, Span<const Tensor*> in,
                         Span<Tensor*> out, const void*) {
    const Tensor& x = *in[0];
    const Tensor& t = *in[1];
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslLoss, "cekernel");
    int pc[2] = {(int)x.size(0), (int)x.size(1)};
    const device::MBuf bufs[4] = {mbuf(x), mbuf(x), mbuf(t), mbuf(*out[0])};
    device::dispatch_bufs_tg(p, bufs, 4, pc, sizeof(pc),
                             MTLSizeMake(256, 1, 1), MTLSizeMake(256, 1, 1),
                             256 * 4, 0);
}

void mse_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
               const void*) {
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslLoss, "msekernel");
    int pc[2] = {(int)in[0]->numel(), 0};
    const device::MBuf bufs[4] = {mbuf(*in[0]), mbuf(*in[1]),
                                  mbuf(*in[1]), mbuf(*out[0])};
    device::dispatch_bufs_tg(p, bufs, 4, pc, sizeof(pc),
                             MTLSizeMake(256, 1, 1), MTLSizeMake(256, 1, 1),
                             256 * 4, 0);
}

namespace {
struct ConvPcM {
    int32_t n, c, h, w, o, kh, kw, ho, wo;
    int32_t sh, sw, ph, pw, dh, dwd, g;
    int32_t prec;      // 精度档(0=F32, 1=FP16, 2=BF16, 3=TF32), convtile 系内核读
    int32_t bias = 0, act = 0;   // 核内尾声(与着色器 ConvPc 同构)
};
ConvPcM conv_pcm(const Tensor& x, const Tensor& wt, const Tensor& y,
                 const Conv2dOptions& o, int32_t prec = 0, int has_bias = 0,
                 int act = 0) {
    ConvPcM pc{(int32_t)x.size(0), (int32_t)x.size(1), (int32_t)x.size(2),
                   (int32_t)x.size(3), (int32_t)wt.size(0), (int32_t)wt.size(2),
                   (int32_t)wt.size(3), (int32_t)y.size(2), (int32_t)y.size(3),
                   (int32_t)o.stride[0], (int32_t)o.stride[1],
                   (int32_t)o.pad[0], (int32_t)o.pad[1],
                   (int32_t)o.dilation[0], (int32_t)o.dilation[1],
                   (int32_t)o.groups, prec, has_bias, act};
    return pc;
}
} // namespace


// 纯卷积主体(2 入; 图模式/路由/回退), 供 conv2d_metal 尾声路径复用
// 返回 true = 偏置/激活已核内处理(convtile/图/散射路径), 包装层免尾声。
static bool conv2d_metal_plain(KernelContext& ctx, Span<const Tensor*> in, Span<Tensor*> out,
                  const void* options) {
    const Conv2dOptions* o = static_cast<const Conv2dOptions*>(options);
    const Tensor& x=*in[0]; const Tensor& w=*in[1];
    const Tensor* bias=in.size()>2?in[2]:nullptr;
    const int act=int(o->activation);
    if(!out[0]->numel())return true;
    const char* graphMode=std::getenv("ZNN_METAL_GRAPH");
    // 默认路由([M1] 实测): 小输入且 im2col 列不膨胀(K < 1536, 空间 ≤ 128²)走
    // im2col+MPS GEMM, 其余(大空间 / 深层大 K)走 MPSGraph —— im2col 物化 K×S,
    // K 大或空间大时带宽吃不消(unifp@640 实测 55.6 vs graph 38.4)。
    // 显式 "0" = 退出该路由(同二进制对照), 其余非空值 = 强制启用(原实验开关语义)。
    // 非 F32 档留在 convtile(量化路径) —— 两 MPS 路由不读精度档。
    const bool f32_only = precision_code(ctx.precision) == 0;
    const int64_t area = int64_t(x.size(2)) * int64_t(x.size(3));
    const int64_t k_len = int64_t(x.size(1) / o->groups) * int64_t(w.size(2)) * int64_t(w.size(3));
    const bool dense_mps = area <= 16384 && k_len < 1536;
    // 同帧引擎黏性([M2]: graph↔非graph 交错 ~1.2ms/帧, unet 纯 graph 5.49 vs
    // 混合 7.04): 本 pending 内已跑过 graph 后, dense 卷积改道 graph。
    // 实测 unet −22%(含 128² decoder 卷积), unifp +2.5%(80² dense 本就快于
    // graph, 无单调形状门能兼得) —— 取大舍小, ZNN_METAL_STICKY=0 退出。
    const char* sticky_env = std::getenv("ZNN_METAL_STICKY");
    const bool sticky = !sticky_env || std::strcmp(sticky_env, "0") != 0;
    const bool graph_default =
        !graphMode && f32_only && (!dense_mps || (sticky && device::graph_engine_active()));
    if((graphMode && std::strcmp(graphMode,"0")!=0) || graph_default) {
        if(!Runtime::grad_enabled() && x.is_contiguous() && w.is_contiguous()) {
            const auto p=conv_pcm(x,w,*out[0],*o);
            const device::GraphConvShape shape{p.n,p.c,p.h,p.w,p.o,p.kh,p.kw,p.ho,p.wo,
                p.sh,p.sw,p.ph,p.pw,p.dh,p.dwd,p.g};
            device::graph_conv(mbuf(x),mbuf(w),mbuf(*out[0]),shape,
                               graphMode && std::strcmp(graphMode,"chain")==0,
                               bias?mbuf(*bias):device::MBuf{},act);
            return true;   // 偏置+激活已入图; MPSGraph: F32 档或显式实验开关
        }
    }
    if(x.is_contiguous() && w.is_contiguous() && x.size(0)==1 && o->groups==1
       && w.size(2)==1 && w.size(3)==1 && o->stride[0]==1 && o->stride[1]==1
       && o->pad[0]==0 && o->pad[1]==0) {
        const int spatial=int(x.size(2)*x.size(3));
        gemm_run(w,x,*out[0],int(w.size(0)),spatial,int(x.size(1)),int(x.size(1)),spatial,0,
                 precision_code(ctx.precision));
        return false;   // gemm 无尾声: 包装层补(单核)
    }
    const char* mps=std::getenv("ZNN_METAL_MPS_CONV");
    const bool mps_default = !mps && f32_only && dense_mps;
    if(((mps && std::strcmp(mps,"0")!=0) || mps_default)
       && x.is_contiguous() && w.is_contiguous()
       && x.size(1)/o->groups>1) {
        const int cg=int(x.size(1)/o->groups),og=int(w.size(0)/o->groups);
        const int K=cg*int(w.size(2)*w.size(3)),S=int(out[0]->size(2)*out[0]->size(3));
        // At most 16 MiB per tile (or one K-vector for unusually large K).
        const int tile=std::min(S,std::max(1,std::min(2048,4194304/(K+og))));
        struct Workspace {void* p;~Workspace(){metal_backend::free(p);}} tmp{metal_backend::alloc(size_t(K+og)*tile*sizeof(float))};
        if(!tmp.p)throw std::runtime_error("znn MPS convolution: workspace allocation failed");
        static id<MTLComputePipelineState> columns=nil;
        if(!columns)columns=device::pipeline(kMslConv,"conv_columns");
        for(int n=0;n<x.size(0);++n)for(int g=0;g<o->groups;++g)for(int start=0;start<S;start+=tile) {
            const int count=std::min(tile,S-start);
            const int pc[17]={int(x.size(1)),int(x.size(2)),int(x.size(3)),int(w.size(2)),int(w.size(3)),cg,
                int(out[0]->size(3)),count,start,int(o->stride[0]),int(o->stride[1]),int(o->pad[0]),int(o->pad[1]),
                int(o->dilation[0]),int(o->dilation[1]),n,g};
            device::MBuf scratch{device::buf_of(tmp.p),0};
            const device::MBuf bufs[2]={mbuf(x),scratch};
            device::dispatch_bufs(columns,bufs,2,pc,sizeof(pc),MTLSizeMake(rup(K*count,256),1,1),MTLSizeMake(256,1,1));
            auto weights=mbuf(w),result=mbuf(*out[0]);
            weights.off+=uint64_t(g)*og*K*sizeof(float);
            result.off+=(uint64_t(n)*w.size(0)*S+uint64_t(g)*og*S+start)*sizeof(float);
            device::MBuf tile_result{scratch.buf,uint64_t(K)*tile*sizeof(float)};
            device::mps_gemm(weights,scratch,tile_result,og,count,K,K,count,count,false);
            // 散射回写 = 契约尾声核内兑现(原为 strided_copy + 独立 epilogue 两核)
            static id<MTLComputePipelineState> scatter=nil;
            if(!scatter)scatter=device::pipeline(kMslConv,"conv_scatter");
            const int sp[6]={og*count,count,S,int(g*og),bias?1:0,act};
            const device::MBuf sb[3]={device::MBuf{scratch.buf,tile_result.off},result,
                                      bias?mbuf(*bias):result};
            device::dispatch_bufs(scatter,sb,3,sp,sizeof(sp),
                MTLSizeMake(rup(og*count,256),1,1),MTLSizeMake(256,1,1));
        }
        return true;
    }
    // Depthwise/small groups retain direct convolution: channel tiling wastes lanes there.
    if(w.size(0)/o->groups>=8 && !std::getenv("ZNN_METAL_DIRECT_CONV")) {
        const int32_t prec = int32_t(precision_code(ctx.precision));
        // conv_tile2(寄存器块内核, 正确性已修: 共享分量标量写+权重组偏移):
        // M4 实测被每通道一 barrier 的节奏支配(1x1 最小占用仍 4× 慢于 convtile,
        // CUDA 同构 17.6TF/s 靠近零 barrier+深占用), 且其生态位(F32 大空间)已由
        // MPSGraph 以 2.8× 优势占据 —— 默认关, ZNN_METAL_TILE2=1/TMxTN 显式开启
        const char* t2env = std::getenv("ZNN_METAL_TILE2");
        const bool t2on = t2env && *t2env && std::strcmp(t2env, "0") != 0;
        if (t2on && w.size(2) == 3 && w.size(3) == 3
            && o->dilation[0] == 1 && o->dilation[1] == 1) {
            struct T2 { int tm, tn, depth, cost; };
            static const T2 t2[] = {{1, 1, 4, 100}, {1, 2, 4, 140}, {2, 1, 4, 134},
                                    {2, 2, 4, 190}, {2, 4, 4, 177}, {4, 2, 4, 175},
                                    {4, 4, 4, 226}, {4, 8, 2, 513}, {8, 4, 4, 333},
                                    {8, 8, 2, 932}};
            const int64_t og = w.size(0) / o->groups;
            const int64_t k_len = (x.size(1) / o->groups) * 9;
            const int64_t spatial = int64_t(out[0]->size(2)) * out[0]->size(3);
            int64_t best = -1;
            int pick = 8;
            for (int i = 0; i < 10; ++i) {
                const int64_t blocks = ((og + 8 * t2[i].tm - 1) / (8 * t2[i].tm))
                                     * ((spatial + 32 * t2[i].tn - 1) / (32 * t2[i].tn))
                                     * x.size(0);
                const int64_t cost = ((blocks + 63) / 64) * k_len * t2[i].cost;
                if (best < 0 || cost < best) { best = cost; pick = i; }
            }
            const char* forced = std::getenv("ZNN_METAL_TILE2");
            if (forced && *forced && std::strcmp(forced, "0") != 0) {
                int ftm = 0, ftn = 0;
                if (std::sscanf(forced, "%dx%d", &ftm, &ftn) == 2)
                    for (int i = 0; i < 10; ++i)
                        if (t2[i].tm == ftm && t2[i].tn == ftn) pick = i;
            }
            static id<MTLComputePipelineState> t2pipe[10] = {};
            if (!t2pipe[pick]) {
                char defs[96];
                std::snprintf(defs, sizeof defs,
                              "#define CT_TM %d\n#define CT_TN %d\n#define CT_DEPTH %d\n",
                              t2[pick].tm, t2[pick].tn, t2[pick].depth);
                const std::string src = std::string(defs) + kMslConvTile;
                t2pipe[pick] = device::pipeline(src.c_str(), "conv_tile2");
            }
            ConvPcM pc = conv_pcm(x, w, *out[0], *o, prec, bias ? 1 : 0, act);
            const device::MBuf bufs[4] = {mbuf(x), mbuf(w),
                                          bias ? mbuf(*bias) : mbuf(x), mbuf(*out[0])};
            const int bm = 8 * t2[pick].tm, bn = 32 * t2[pick].tn;
            device::dispatch_bufs(t2pipe[pick], bufs, 4, &pc, sizeof(pc),
                MTLSizeMake(rup(pc.ho * pc.wo, bn), rup(pc.o / pc.g, bm), pc.n * pc.g),
                MTLSizeMake(32, 8, 1));
            return true;
        }
        if(w.size(0)/o->groups==8 && !std::getenv("ZNN_METAL_NARROW_OFF")) {
            static id<MTLComputePipelineState> narrow=nil;
            if(!narrow)narrow=device::pipeline(kMslConv,"convtile_narrow");
            ConvPcM pc=conv_pcm(x,w,*out[0],*o,prec,bias?1:0,act);
            const device::MBuf bufs[4]={mbuf(x),mbuf(w),bias?mbuf(*bias):mbuf(x),mbuf(*out[0])};
            device::dispatch_bufs(narrow,bufs,4,&pc,sizeof(pc),
                MTLSizeMake(rup(pc.ho*pc.wo,32)/2,rup(pc.o/pc.g,8),pc.n*pc.g),MTLSizeMake(16,8,1));
            return true;
        }
        static id<MTLComputePipelineState> tile=nil;
        if(!tile)tile=device::pipeline(kMslConv,"convtile");
        ConvPcM pc=conv_pcm(x,w,*out[0],*o,prec,bias?1:0,act);
        const device::MBuf bufs[4]={mbuf(x),mbuf(w),bias?mbuf(*bias):mbuf(x),mbuf(*out[0])};
        device::dispatch_bufs(tile,bufs,4,&pc,sizeof(pc),
            MTLSizeMake(rup(pc.ho*pc.wo,32)/2,rup(pc.o/pc.g,32)/2,pc.n*pc.g),MTLSizeMake(16,16,1));
        return true;
    }
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslConv, "convfwd");
    ConvPcM pc = conv_pcm(*in[0], *in[1], *out[0], *o);
    const device::MBuf bufs[4] = {mbuf(*in[0]), mbuf(*in[1]),
                                  mbuf(*in[0]), mbuf(*out[0])};
    device::dispatch_bufs(p, bufs, 4, &pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)out[0]->numel(), 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
    return false;   // 朴素核无尾声: 包装层补
}

// conv2d 入口: 可选 bias(in[2], [O]) + 尾部激活(Conv2dOptions.activation)。
// 各路由对契约的核内兑现: convtile/图/散射路径直出;
// 1×1-gemm 与朴素核由包装层补一遍偏置+激活尾声(单核)。
void conv2d_metal(KernelContext& ctx, Span<const Tensor*> in, Span<Tensor*> out,
                  const void* options) {
    const Conv2dOptions* o = static_cast<const Conv2dOptions*>(options);
    const bool bias = in.size() > 2;
    const int act = int(o->activation);       // 0 none / 1 relu / 2 silu
    if (bias || act != 0) {
        if (conv2d_metal_plain(ctx, in, out, options)) return;
        if (!out[0]->numel()) return;
        static id<MTLComputePipelineState> epilogue = nil;
        if (!epilogue) epilogue = device::pipeline(R"MSL(
          #include <metal_stdlib>
          using namespace metal;
          kernel void conv_epilogue(device float* y [[buffer(0)]],device const float* b [[buffer(1)]],
            constant int* p [[buffer(8)]],uint i [[thread_position_in_grid]]) {
            if(i>=uint(p[0]))return;float v=y[i]+(p[3]?b[(i/p[2])%p[1]]:0.f);
            y[i]=p[4]==1?(v>0.f?v:0.f):p[4]==2?v/(1.f+exp(-v)):v;
          })MSL", "conv_epilogue");
        const int pc[5] = {int(out[0]->numel()), int(out[0]->size(1)),
                           int(out[0]->size(2) * out[0]->size(3)), bias ? 1 : 0, act};
        const device::MBuf bufs[2] = {mbuf(*out[0]), mbuf(bias ? *in[2] : *out[0])};
        device::dispatch_bufs(epilogue, bufs, 2, pc, sizeof(pc),
                              MTLSizeMake(rup(out[0]->numel(), 256), 1, 1),
                              MTLSizeMake(256, 1, 1));
        return;
    }
    conv2d_metal_plain(ctx, in, out, options);
}

void conv2d_grad_metal(const Tensor& x, const Tensor& w, const Tensor& g,
                       Tensor& dx, Tensor& dw, const void* options) {
    const Conv2dOptions* o = static_cast<const Conv2dOptions*>(options);
    ConvPcM pc = conv_pcm(x, w, g, *o);
    static id<MTLComputePipelineState> pdw = nil;
    if (!pdw) pdw = device::pipeline(kMslConvGrad, "convdw");
    const device::MBuf bufs_dw[4] = {mbuf(x), mbuf(w), mbuf(g), mbuf(dw)};
    device::dispatch_bufs(pdw, bufs_dw, 4, &pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)dw.numel(), 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
    static id<MTLComputePipelineState> pdx = nil;
    if (!pdx) pdx = device::pipeline(kMslConvGrad, "convdx");
    const device::MBuf bufs_dx[4] = {mbuf(x), mbuf(w), mbuf(g), mbuf(dx)};
    device::dispatch_bufs(pdx, bufs_dx, 4, &pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)dx.numel(), 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

namespace {
struct PoolPcM {
    int32_t total, h, w, ho, wo, kh, kw, sh, sw, ph, pw;
};
PoolPcM pool_pcm(const Tensor& x, const Tensor& y, const PoolCallOptions& o) {
    return PoolPcM{(int32_t)y.numel(), (int32_t)x.size(2), (int32_t)x.size(3),
                   (int32_t)y.size(2), (int32_t)y.size(3),
                   (int32_t)o.kernel[0], (int32_t)o.kernel[1],
                   (int32_t)o.pool.stride[0], (int32_t)o.pool.stride[1],
                   (int32_t)o.pool.pad[0], (int32_t)o.pool.pad[1]};
}
} // namespace

void max_pool2d_metal(KernelContext&, Span<const Tensor*> in,
                      Span<Tensor*> out, const void* options) {
    const PoolCallOptions* o = static_cast<const PoolCallOptions*>(options);
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslPool, "poolmax");
    PoolPcM pc = pool_pcm(*in[0], *out[0], *o);
    const device::MBuf bufs[4] = {mbuf(*in[0]), mbuf(*in[0]),
                                  mbuf(*out[0]), mbuf(*out[0])};
    device::dispatch_bufs(p, bufs, 4, &pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)out[0]->numel(), 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

void avg_pool2d_metal(KernelContext&, Span<const Tensor*> in,
                      Span<Tensor*> out, const void* options) {
    const PoolCallOptions* o = static_cast<const PoolCallOptions*>(options);
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslPool, "poolavg");
    PoolPcM pc = pool_pcm(*in[0], *out[0], *o);
    const device::MBuf bufs[4] = {mbuf(*in[0]), mbuf(*in[0]),
                                  mbuf(*out[0]), mbuf(*out[0])};
    if(pc.ho==1 && pc.wo==1 && pc.ph==0 && pc.pw==0 && pc.kh==pc.h && pc.kw==pc.w) {
        static id<MTLComputePipelineState> pg=nil;
        if(!pg)pg=device::pipeline(kMslPool,"poolglobalavg");
        device::dispatch_bufs_tg(pg,bufs,4,&pc,sizeof(pc),MTLSizeMake(uint32_t(pc.total)*256,1,1),MTLSizeMake(256,1,1),256*4,0);return;
    }
    device::dispatch_bufs(p, bufs, 4, &pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)out[0]->numel(), 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

void max_pool_grad_metal(const Tensor& x, const Tensor& g, Tensor& dx,
                         const void* options) {
    const PoolCallOptions* o = static_cast<const PoolCallOptions*>(options);
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslPool, "poolmaxgrad");
    PoolPcM pc = pool_pcm(x, g, *o);
    pc.total = (int32_t)g.numel();
    const device::MBuf bufs[4] = {mbuf(g), mbuf(x), mbuf(dx), mbuf(dx)};
    device::dispatch_bufs(p, bufs, 4, &pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)g.numel(), 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

void avg_pool_grad_metal(const Tensor& x, const Tensor& g, Tensor& dx,
                         const void* options) {
    const PoolCallOptions* o = static_cast<const PoolCallOptions*>(options);
    static id<MTLComputePipelineState> p = nil;
    if (!p) p = device::pipeline(kMslPool, "poolavggrad");
    PoolPcM pc = pool_pcm(x, g, *o);
    pc.total = (int32_t)g.numel();
    const device::MBuf bufs[4] = {mbuf(g), mbuf(g), mbuf(dx), mbuf(dx)};
    device::dispatch_bufs(p, bufs, 4, &pc, sizeof(pc),
                          MTLSizeMake(rup((uint32_t)g.numel(), 256), 1, 1),
                          MTLSizeMake(256, 1, 1));
}

void attention_metal(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                     const void* options) {
    const Tensor& q = *in[0];
    const Tensor& k = *in[1];
    const Tensor& v = *in[2];
    Tensor& y = *out[0];
    const int64_t B = q.size(0), H = q.size(1), L = q.size(2), D = q.size(3);
    const float scale = 1.f / std::sqrt((float)D);
    struct Options { bool causal; };
    const bool causal = options && static_cast<const Options*>(options)->causal;
    if (L <= 64 && q.is_contiguous() && k.is_contiguous()
        && v.is_contiguous() && y.is_contiguous()) {
        static id<MTLComputePipelineState> p = nil;
        if (!p) p = device::pipeline(kMslAttention, "attention_fused");
        struct Pc { int bh, L, D; float scale; int causal; } pc{
            (int)(B * H), (int)L, (int)D, scale, causal ? 1 : 0};
        const device::MBuf bufs[4] = {mbuf(q), mbuf(k), mbuf(v), mbuf(y)};
        device::dispatch_bufs(p, bufs, 4, &pc, sizeof(pc),
                              MTLSizeMake(rup((uint32_t)(B * H * L * D), 64), 1, 1),
                              MTLSizeMake(64, 1, 1));
        return;
    }
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            Tensor qh = q.slice(0, b, b + 1).slice(1, h, h + 1).reshape({L, D});
            Tensor kh = k.slice(0, b, b + 1).slice(1, h, h + 1).reshape({L, D});
            Tensor vh = v.slice(0, b, b + 1).slice(1, h, h + 1).reshape({L, D});
            Tensor p = Tensor::linear(qh, kh);
            Tensor sm = Activator::softmax(Tensor::mul(
                p, Tensor::full(Shape{}, scale, DType::F32, q.device())));
            Tensor o1 = Tensor::matmul(sm, vh).reshape({1, L, D});
            // 共享内存: 直接按步长写 y 的 (b,h) 头
            const float* op = (const float*)mh(o1);
            float* yp = (float*)mh(y) + (b * H + h) * L * D;
            std::memcpy(yp, op, (size_t)(L * D) * 4);
        }
    }
}

} // namespace metal_backend
} // namespace znn

#endif // __APPLE__ && ZNN_METAL
