// shared.cpp — 逐元素类算子的共用实现
#include "shared.hpp"
#include "op_dispatcher.hpp"
#include "backend_slots.hpp"
#include "cpu_parallel.hpp"
#include "cpu_layout.hpp"
#if defined(ZNN_VULKAN)
#include "backends/vulkan/vulkan_backend.hpp"
#endif
#include <Eigen/Dense>
#include <cstring>

namespace znn {

Shape broadcast_shapes(const Shape& a, const Shape& b) {
    const int64_t rank = a.rank > b.rank ? a.rank : b.rank;
    Shape out;
    out.rank = rank;
    for (int64_t d = -1; d >= -rank; --d) {               // 右对齐逐维
        const int64_t da = -d <= a.rank ? a[d] : 1;
        const int64_t db = -d <= b.rank ? b[d] : 1;
        if (da != db && da != 1 && db != 1) {
            throw std::runtime_error("znn: shapes not broadcastable");
        }
        out.dims[d + rank] = da > db ? da : db;
    }
    return out;
}

void infer_broadcast(Span<const TensorMeta*> inputs, const void*, ShapeList& outs) {
    outs.push_back(broadcast_shapes(*inputs[0]->shape, *inputs[1]->shape));
}

void infer_same(Span<const TensorMeta*> inputs, const void*, ShapeList& outs) {
    outs.push_back(*inputs[0]->shape);
}

namespace {

// 广播后的有效步长: 该维输入尺寸为 1 则步长 0
void effective_strides(const Tensor& t, const Shape& out_shape, int64_t (&es)[8]) {
    const int64_t pad = out_shape.rank - t.dim_count();
    for (int64_t d = 0; d < out_shape.rank; ++d) {
        if (d < pad || t.size(d - pad) == 1) {
            es[d] = 0;
        } else {
            es[d] = t.strides()[d - pad];
        }
    }
}

// 行主序推进输出多下标, 同时累加各输入偏移
struct Walker {
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool advance(const Shape& shape) {
        for (int64_t d = shape.rank - 1; d >= 0; --d) {
            if (++idx[d] < shape.dims[d]) return true;
            idx[d] = 0;
        }
        return false;
    }
};

// 广播二元快速路径: y 连续时以"外层里程计增量推进偏移 + 内层连续段"取代
// 逐元素的全秩索引乘加(6D 广播 mul 每元素 6 次乘加, Resize 线性分解实测 25ms)。
// 内层段只认 a/b 一侧连续、另一侧连续或广播为常量; 其余形态交还 Walker。
// 同形连续三方留给 dnnl/Eigen 既有快路, 这里只收广播/视图形态。
bool binary_broadcast_fast(const Tensor& a, const Tensor& b, const Tensor& y,
                           float (*fn)(float, float)) {
    if (!y.is_contiguous() || y.dim_count() == 0 || y.dim_count() > 8
        || y.dtype() != DType::F32 || a.dtype() != DType::F32 || b.dtype() != DType::F32)
        return false;
    if (a.is_contiguous() && b.is_contiguous() && a.shape() == b.shape()
        && a.shape() == y.shape())
        return false;
    const int64_t rank = y.dim_count();
    int64_t sa[8], sb[8], dims[8];
    effective_strides(a, y.shape(), sa);
    effective_strides(b, y.shape(), sb);
    for (int64_t d = 0; d < rank; ++d) dims[d] = y.size(d);
    const int64_t as = sa[rank - 1], bs = sb[rank - 1];
    const bool ac = as == 1, bc = bs == 1, ab = as == 0, bb = bs == 0;
    if (!(ac || ab) || !(bc || bb) || (ab && bb)) return false;
    const int64_t run = dims[rank - 1];
    const int64_t outer = y.numel() / (run ? run : 1);
    const float* ap = a.data<float>();
    const float* bp = b.data<float>();
    float* yp = y.data<float>();
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t oa = 0, ob = 0;
    for (int64_t i = 0; i < outer; ++i) {
        const float* ar = ap + oa;
        const float* br = bp + ob;
        float* yr = yp + i * run;
        if (ac && bc)      for (int64_t k = 0; k < run; ++k) yr[k] = fn(ar[k], br[k]);
        else if (ac) { const float v = br[0]; for (int64_t k = 0; k < run; ++k) yr[k] = fn(ar[k], v); }
        else         { const float v = ar[0]; for (int64_t k = 0; k < run; ++k) yr[k] = fn(v, br[k]); }
        for (int64_t d = rank - 2; d >= 0; --d) {
            oa += sa[d]; ob += sb[d]; ++idx[d];
            if (idx[d] < dims[d]) break;
            oa -= sa[d] * dims[d]; ob -= sb[d] * dims[d]; idx[d] = 0;
        }
    }
    return true;
}

} // namespace

void unary_kernel(Span<const Tensor*> in, Span<Tensor*> out, float (*fn)(float)) {
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    const float* xp = x.data<float>();
    float* yp = y.data<float>();
    int64_t es[8];
    effective_strides(x, y.shape(), es);
    Walker w;
    for (int64_t i = 0; i < y.numel(); ++i) {
        int64_t off = 0;
        for (int64_t d = 0; d < y.dim_count(); ++d) {
            off += w.idx[d] * es[d];
        }
        yp[i] = fn(xp[off]);
        w.advance(y.shape());
    }
}

// leaky_relu 的斜率是运行期值, 函数指针帮手装不下 —— 独立同构循环
void leaky_kernel(Span<const Tensor*> in, Span<Tensor*> out, float slope) {
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    const float* xp = x.data<float>();
    float* yp = y.data<float>();
    int64_t es[8];
    effective_strides(x, y.shape(), es);
    Walker w;
    for (int64_t i = 0; i < y.numel(); ++i) {
        int64_t off = 0;
        for (int64_t d = 0; d < y.dim_count(); ++d) off += w.idx[d] * es[d];
        yp[i] = xp[off] > 0.f ? xp[off] : slope * xp[off];
        w.advance(y.shape());
    }
}

// prelu: y = x>0 ? x : s_c·x。连续 NCHW 按通道分段走 Eigen SIMD;
// 非连续视图回退 Walker 逐元素(斜率经通道下标取)
void prelu_kernel(Span<const Tensor*> in, Span<Tensor*> out) {
    const Tensor& x = *in[0];
    const Tensor& s = *in[1];
    Tensor& y = *out[0];
    const float* sp = s.data<float>();
    if (x.is_contiguous() && y.is_contiguous()) {
        float* xp = x.data<float>();
        float* yp = y.data<float>();
        const int64_t c = x.size(1), hw = x.numel() / (x.size(0) * c);
        const int64_t segs = x.size(0) * c;
        // 分通道段并行(与 conv2d_eigen 同阈): 33 层×16M 元素的单线程会被
        // 原降级链的并行 elementwise 反超(x4v3 CPU 535→696ms 踩过)
        #pragma omp parallel for schedule(static) if (segs * hw > 65536)
        for (int64_t seg = 0; seg < segs; ++seg) {
            const float sc = sp[seg % c];
            Eigen::Map<Eigen::VectorXf> xm(xp + seg * hw, int(hw));
            Eigen::Map<Eigen::VectorXf> ym(yp + seg * hw, int(hw));
            ym = xm.unaryExpr([sc](float v) { return v > 0.f ? v : sc * v; });
        }
        return;
    }
    const float* xp = x.data<float>();
    float* yp = y.data<float>();
    const int64_t c = x.size(1), inner = x.numel() / (x.size(0) * x.size(1));
    int64_t es[8];
    effective_strides(x, y.shape(), es);
    Walker w;
    for (int64_t i = 0; i < y.numel(); ++i) {
        int64_t off = 0;
        for (int64_t d = 0; d < y.dim_count(); ++d) off += w.idx[d] * es[d];
        yp[i] = xp[off] > 0.f ? xp[off] : sp[(i / inner) % c] * xp[off];
        w.advance(y.shape());
    }
}

bool binary_broadcast_run(Span<const Tensor*> in, Span<Tensor*> out,
                          float (*fn)(float, float)) {
    return binary_broadcast_fast(*in[0], *in[1], *out[0], fn);
}

void binary_kernel(Span<const Tensor*> in, Span<Tensor*> out, float (*fn)(float, float)) {
    const Tensor& a = *in[0];
    const Tensor& b = *in[1];
    Tensor& y = *out[0];
    if (binary_broadcast_fast(a, b, y, fn)) return;
    const float* ap = a.data<float>();
    const float* bp = b.data<float>();
    float* yp = y.data<float>();
    int64_t ea[8], eb[8];
    effective_strides(a, y.shape(), ea);
    effective_strides(b, y.shape(), eb);
    Walker w;
    for (int64_t i = 0; i < y.numel(); ++i) {
        int64_t oa = 0, ob = 0;
        for (int64_t d = 0; d < y.dim_count(); ++d) {
            oa += w.idx[d] * ea[d];
            ob += w.idx[d] * eb[d];
        }
        yp[i] = fn(ap[oa], bp[ob]);
        w.advance(y.shape());
    }
}

void add_grad(BackwardContext& context) {
    const Tensor& g = *context.grad_outputs[0];
    *context.grad_inputs[0] = BackwardContext::reduce_to(g, context.saved_inputs[0]->shape());
    *context.grad_inputs[1] = BackwardContext::reduce_to(g, context.saved_inputs[1]->shape());
}

// 一元导数表 d(x, y)。CUDA 端(unary_bwd_k)有同表——设备代码无法引用
// 宿主函数, 改动须两侧同步
float unary_deriv(UnaryBwd fn, float x, float y, float slope) {
    switch (fn) {
    case UnaryBwd::Neg:     return -1.f;
    case UnaryBwd::Exp:     return y;
    case UnaryBwd::Log:     return 1.f / x;
    case UnaryBwd::Sqrt:    return 0.5f / y;
    case UnaryBwd::ReLU:    return x > 0.f ? 1.f : 0.f;
    case UnaryBwd::GELU: {
        const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
        const float t = std::tanh(inner);
        const float dt = (1.f - t * t) * 0.7978845608f * (1.f + 3.f * 0.044715f * x * x);
        return 0.5f * (1.f + t) + 0.5f * x * dt;
    }
    case UnaryBwd::Sigmoid: return y * (1.f - y);
    case UnaryBwd::Tanh:    return 1.f - y * y;
    case UnaryBwd::Silu: {
        const float sg = 1.f / (1.f + std::exp(-x));
        return sg + x * sg * (1.f - sg);
    }
    case UnaryBwd::Leaky: return x > 0.f ? 1.f : slope;
    }
    return 0.f;
}

static void unary_bwd_infer(Span<const TensorMeta*> in, const void*,
                            ShapeList& outs) {
    outs.push_back(*in[0]->shape);
}

static void unary_bwd_ref(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                          const void* options) {
    const UnaryBwdPc pc = *static_cast<const UnaryBwdPc*>(options);
    const Tensor& g = *in[0];
    const Tensor& x = *in[1];
    const Tensor& y = *in[2];
    Tensor& gi = *out[0];
    const float* gp = g.data<float>();
    const float* xp = x.data<float>();
    const float* yp = y.data<float>();
    float* ip = gi.data<float>();
    if (pc.fn == UnaryBwd::Prelu) {              // in[3] = 逐通道斜率
        const float* sp = in[3]->data<float>();
        const int64_t c = x.size(1), inner = x.numel() / (x.size(0) * c);
        for (int64_t i = 0; i < gi.numel(); ++i)
            ip[i] = gp[i] * (xp[i] > 0.f ? 1.f : sp[(i / inner) % c]);
        return;
    }
    for (int64_t i = 0; i < gi.numel(); ++i) {
        ip[i] = gp[i] * unary_deriv(pc.fn, xp[i], yp[i], pc.slope);
    }
}

const Operator g_unary_bwd_operator = {
    "unary_bwd",
    unary_bwd_infer,
    nullptr,                                   // 内部算子, 无二次反向
    unary_bwd_ref,
    {nullptr, ZNN_CUDA_K(unary_bwd_cuda), ZNN_METAL_K(unary_bwd_metal), ZNN_VULKAN_K(unary_bwd_vulkan)},
    sizeof(UnaryBwdPc),
};

// ---- 可微深拷贝(Tensor::clone 经派发器: 建图 + 全后端原生拷贝) ----
namespace {
void clone_run(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    impl::copy_view_to(*in[0], *out[0]);       // 内部按设备派发 strided copy
}
void clone_grad(BackwardContext& c) {
    *c.grad_inputs[0] = *c.grad_outputs[0];    // 恒等: 梯度原样回传(句柄共享)
}
} // namespace

// ref 与 run 必须是可区分的代码: MSVC /OPT:ICF 会把逐字节相同的函数折叠成
// 同一地址, 派发器以 kernel==ref 判定"需回退" —— 曾致 CUDA clone 每次都
// 误判降级绕 CPU。ref 用显式 CPU 双步长循环(天然与 run 不同)。
namespace {
void clone_ref(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
               const void*) {
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    const int64_t rank = x.dim_count();
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float* xp = x.data<float>();
    float* yp = y.data<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        int64_t so = 0;
        for (int64_t d = 0; d < rank; ++d) so += idx[d] * x.strides()[d];
        yp[i] = xp[so];
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++idx[d] < x.size(d)) break;
            idx[d] = 0;
        }
    }
}
}

const Operator g_clone_operator = {
    "clone",
    infer_same,
    clone_grad,
    clone_ref,
    {clone_run, clone_run, clone_run,
     ZNN_VULKAN_K(clone_vulkan)},
    0,
};

void unary_grad(BackwardContext& context, UnaryBwd fn, float slope) {
    // 经派发器原生执行(任意后端); 反向期间建图已全局关闭
    const Tensor* ins[3] = {context.grad_outputs[0], context.saved_inputs[0],
                            context.saved_outputs[0]};
    const UnaryBwdPc pc{fn, slope};
    *context.grad_inputs[0] = OpDispatcher::instance().run(
        &g_unary_bwd_operator, Span<const Tensor*>(ins, 3), &pc);
}

// ============================================================ Eigen 快速内核
// 连续 + 无广播 → Eigen::Map(SIMD 自动分发 AVX2/AVX-512/NEON/标量)
// 非连续或广播 → 内部回退朴素路径

namespace {
bool fast_binary_ok(const Tensor& a, const Tensor& b, const Tensor& y) {
    return a.is_contiguous() && b.is_contiguous() && y.is_contiguous()
        && a.shape() == b.shape() && a.shape() == y.shape();
}
bool fast_unary_ok(const Tensor& x, const Tensor& y) {
    return x.is_contiguous() && y.is_contiguous() && x.shape() == y.shape();
}
} // namespace

void unary_kernel_fast(Span<const Tensor*> in, Span<Tensor*> out, float (*fn)(float)) {
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    if (!fast_unary_ok(x, y)) {
        unary_kernel(in, out, fn);                       // 回退朴素
        return;
    }
    // 逐元素对布局不变: NHWC 打包输入直读直写并保持标志(与 onednn::eltwise
    // 的 packed 路径同语义), 免得无 dnnl/家族关闭时打断卷积链来回转置。
    const bool packed = CpuLayout::enabled() && CpuLayout::has(x);
    float* xp = packed ? CpuLayout::read(x) : x.data<float>();
    float* yp = packed ? CpuLayout::write(y) : y.data<float>();
    const int64_t n = y.numel();
    Eigen::Map<Eigen::VectorXf> xm(xp, n);
    Eigen::Map<Eigen::VectorXf> ym(yp, n);
    ym = xm.unaryExpr([fn](float v) { return fn(v); }); // Eigen SIMD
}

void binary_kernel_fast(Span<const Tensor*> in, Span<Tensor*> out, float (*fn)(float, float)) {
    const Tensor& a = *in[0];
    const Tensor& b = *in[1];
    Tensor& y = *out[0];
    if (!fast_binary_ok(a, b, y)) {
        binary_kernel(in, out, fn);                      // 回退朴素
        return;
    }
    const int64_t n = y.numel();
    Eigen::Map<Eigen::VectorXf> am(a.data<float>(), n);
    Eigen::Map<Eigen::VectorXf> bm(b.data<float>(), n);
    Eigen::Map<Eigen::VectorXf> ym(y.data<float>(), n);
    ym = am.binaryExpr(bm, [fn](float u, float v) { return fn(u, v); });
}

void sum_into(const Tensor& x, int64_t dim, bool keepdim, Tensor& out) {
    // 连续末维快速路径: 行主序内层连续累加(通用路径每元素做步长算术, 慢 20 倍)
    if (x.is_contiguous() && out.is_contiguous()
        && dim == x.dim_count() - 1 && x.dim_count() >= 1) {
        const int64_t rows = out.numel();
        const int64_t d = x.size(dim);
        const float* xp = x.data<float>();
        float* op = out.data<float>();
        for (int64_t r = 0; r < rows; ++r) {
            float acc = 0.f;
            const float* xr = xp + r * d;
            for (int64_t k = 0; k < d; ++k) {
                acc += xr[k];
            }
            op[r] = acc;
        }
        return;
    }
    // 连续首维快速路径: 内层连续累加(与末维路径同理)
    if (x.is_contiguous() && out.is_contiguous() && dim == 0) {
        const int64_t outer = x.size(0);
        const int64_t inner = out.numel();
        const float* xp2 = x.data<float>();
        float* op2 = out.data<float>();
        for (int64_t o = 0; o < outer; ++o) {
            const float* xr = xp2 + o * inner;
            for (int64_t k = 0; k < inner; ++k) {
                op2[k] += xr[k];
            }
        }
        return;
    }
    const float* xp = x.data<float>();
    float* op = out.data<float>();
    const int64_t* xs = x.strides();
    const int64_t* os = out.strides();
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t i = 0; i < x.numel(); ++i) {
        int64_t ro = 0, so = 0;               // so: 输入步长寻址(此前误用扁平 i,
        for (int64_t d = 0; d < x.dim_count(); ++d) {   // strided 视图读错元素)
            if (d != dim) {
                // keepdim 时输出仍含被规约维(长 1), 映射保持 d;
                // 此前恒按 d-1 映射 —— 3D 中间维 keepdim 一直算错(存量 bug)
                const int64_t rd = keepdim ? d : (d > dim ? d - 1 : d);
                ro += idx[d] * os[rd];
            }
            so += idx[d] * xs[d];
        }
        op[ro] += xp[so];
        for (int64_t d = x.dim_count() - 1; d >= 0; --d) {
            if (++idx[d] < x.size(d)) break;
            idx[d] = 0;
        }
    }
}

Tensor sum_along(const Tensor& x, int64_t dim, bool keepdim) {
    Shape out;
    for (int64_t d = 0; d < x.dim_count(); ++d) {
        if (d != dim) out.dims[out.rank++] = x.size(d);
    }
    Tensor r = Tensor::zeros(keepdim ? Shape{} : out, x.dtype(), x.device());
    if (keepdim) {
        Shape k;
        for (int64_t d = 0; d < x.dim_count(); ++d) {
            k.dims[k.rank++] = d == dim ? 1 : x.size(d);
        }
        r = Tensor::zeros(k, x.dtype(), x.device());
    }
    sum_into(x, dim, keepdim, r);
    return r;
}

bool sum_into_mt(const Tensor& x, int64_t dim, bool keepdim, Tensor& out, float scale) {
    // 并行连续归约: 输出按块切分, 块内"先清零 → 逐 reduce 步流式累加 → 缩放",
    // 每 reduce 步内层连续读(对 NCHW 通道归约即 probe 实测 10× 的访问序);
    // 不可用时返回 false(调用方回落 ref), scale=1 为 sum、1/n 为 mean。
    if (!x.is_contiguous() || !out.is_contiguous()) return false;
    if (dim < 0) dim += x.dim_count();
    if (dim < 0 || dim >= x.dim_count()) return false;
    int64_t outer = 1, R = x.size(dim), inner = 1;
    for (int64_t d = 0; d < dim; ++d) outer *= x.size(d);
    for (int64_t d = dim + 1; d < x.dim_count(); ++d) inner *= x.size(d);
    if (out.numel() != outer * inner) return false;   // 防御: 形状不符交 ref
    const float* xp = x.data<float>();
    float* op = out.data<float>();
    constexpr int64_t BS = 8192;                      // 输出块(元素)
    const int64_t bpO = (inner + BS - 1) / BS;
    const int64_t nblk = outer * bpO;
    const int at = cpu_workers(outer * inner * R, nblk);
    #pragma omp parallel for num_threads(at) schedule(static) if(at > 1)
    for (int64_t blk = 0; blk < nblk; ++blk) {
        const int64_t o = blk / bpO;
        const int64_t j0 = (blk - o * bpO) * BS;
        const int64_t jn = j0 + BS < inner ? j0 + BS : inner;
        float* yp = op + o * inner + j0;
        const int64_t w = jn - j0;
        for (int64_t i = 0; i < w; ++i) yp[i] = 0.f;
        const float* xb = xp + o * R * inner + j0;
        for (int64_t r = 0; r < R; ++r) {
            const float* xr = xb + r * inner;
            for (int64_t i = 0; i < w; ++i) yp[i] += xr[i];
        }
        if (scale != 1.f)
            for (int64_t i = 0; i < w; ++i) yp[i] *= scale;
    }
    return true;
}

void sum_grad_into(const Tensor& g, int64_t dim, bool keepdim,
                   const Shape& in_shape, Tensor& out) {
    // 原生: 广播维(g 尺寸 1)步长置 0; CPU 走通用宿主循环
    long long dims[8], eff[8];
    const int64_t* gs = g.strides();
    const int rank = (int)in_shape.rank;
    for (int d = 0; d < rank; ++d) {
        dims[d] = in_shape.dims[d];
        const int64_t gd = (d == dim && !keepdim) ? -1
                                : (keepdim ? d : (d > dim ? d - 1 : d));
        eff[d] = (gd < 0 || g.size(gd) == 1) ? 0 : gs[gd];
    }
    grad_bcast_dispatch(g, out, out.numel(), rank, dims, eff, 1.f);
}

// ---- 设备无关内核派发(GPU 原生 / CPU 宿主循环) ----
void grad_bcast_dispatch(const Tensor& g, Tensor& out, long long total, int rank,
                         const long long* dims, const long long* eff, float scale) {
    switch (g.device()) {
    case Device::CUDA:
        ZNN_CUDA_CALL(ZNN_CUDA_K(grad_bcast_cuda)(cuda_ptr_const(g), cuda_ptr(out),
                                                  total, rank, dims, eff, scale));
        return;
    case Device::Vulkan:
        ZNN_VULKAN_CALL(vulkan_backend::grad_bcast_vulkan(g, out, total, rank,
                                                          dims, eff, scale));
        return;
    case Device::Metal:
        ZNN_METAL_CALL(metal_backend::grad_bcast_metal(g, out, total, rank,
                                                       dims, eff, scale));
        return;
    default: break;
    }
    const float* gp = g.data<float>();
    float* op = out.data<float>();
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t i = 0; i < total; ++i) {
        int64_t go = 0;
        for (int64_t d = 0; d < rank; ++d) {
            go += idx[d] * eff[d];
        }
        op[i] = scale * gp[go];
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++idx[d] < dims[d]) break;
            idx[d] = 0;
        }
    }
}

void strided_copy_dispatch(const Tensor& src, Tensor& dst, int rank,
                           const long long* ss, const long long* ds,
                           const long long* sh, long long total) {
    switch (src.device()) {
    case Device::CUDA:
        ZNN_CUDA_CALL(ZNN_CUDA_K(strided_copy_cuda)(cuda_ptr_const(src),
                                                    cuda_ptr(dst), rank, ss, ds,
                                                    sh, total));
        return;
    case Device::Vulkan:
        ZNN_VULKAN_CALL(vulkan_backend::strided_copy_vulkan(src, dst, rank, ss,
                                                            ds, sh, total));
        return;
    case Device::Metal:
        ZNN_METAL_CALL(metal_backend::strided_copy_metal(src, dst, rank, ss, ds,
                                                         sh, total));
        return;
    default: break;
    }
    const float* sp = src.data<float>();
    float* dp = dst.data<float>();
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t i = 0; i < total; ++i) {
        int64_t so = 0, doff = 0;              // 双步长: dst 可为非连续视图(散射)
        for (int64_t d = 0; d < rank; ++d) {
            so += idx[d] * ss[d];
            doff += idx[d] * ds[d];
        }
        dp[doff] = sp[so];
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++idx[d] < sh[d]) break;
            idx[d] = 0;
        }
    }
}

void strided_copy_raw(Device dev, const void* src, int64_t soff, void* dst,
                      int64_t doff, int rank, const long long* ss,
                      const long long* ds, const long long* sh, long long total) {
    switch (dev) {
    case Device::CUDA:
        ZNN_CUDA_CALL(ZNN_CUDA_K(strided_copy_cuda)(
            static_cast<const float*>(src) + soff, static_cast<float*>(dst) + doff,
            rank, ss, ds, sh, total));
        return;
    case Device::Vulkan:
        ZNN_VULKAN_CALL(vulkan_backend::strided_copy_raw_vk(
            src, (uint64_t)soff * 4, dst, (uint64_t)doff * 4,
            rank, ss, ds, sh, total));
        return;
    case Device::Metal:
        ZNN_METAL_CALL(metal_backend::strided_copy_raw_mt(
            src, (uint64_t)soff * 4, dst, (uint64_t)doff * 4,
            rank, ss, ds, sh, total));
        return;
    default: break;
    }
    const float* sp = static_cast<const float*>(src) + soff;
    float* dp = static_cast<float*>(dst) + doff;
    int64_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t i = 0; i < total; ++i) {
        int64_t so = 0, doff2 = 0;
        for (int64_t d = 0; d < rank; ++d) {
            so += idx[d] * ss[d];
            doff2 += idx[d] * ds[d];
        }
        dp[doff2] = sp[so];
        for (int64_t d = rank - 1; d >= 0; --d) {
            if (++idx[d] < sh[d]) break;
            idx[d] = 0;
        }
    }
}

void infer_reduce(Span<const TensorMeta*> inputs, const void* options, ShapeList& outs) {
    const ReduceAttrs* a = static_cast<const ReduceAttrs*>(options);
    const Shape& s = *inputs[0]->shape;
    const int64_t dim = a->dim < 0 ? a->dim + s.rank : a->dim;
    Shape out;
    for (int64_t d = 0; d < s.rank; ++d) {
        if (a->keepdim) {
            out.dims[out.rank++] = d == dim ? 1 : s[d];
        } else if (d != dim) {
            out.dims[out.rank++] = s[d];
        }
    }
    outs.push_back(out);
}

} // namespace znn
