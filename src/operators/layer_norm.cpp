// layer_norm: 沿指定 dim 归一化 + 仿射(默认 -1 末维); 梯度按标准 LN 反传公式
// (全广播组合, 任意维通用; dim 参数服务 NCHW 通道维归一化 —— ConvNeXt 式用法,
//  免去消费者 transpose+clone 往返)
#include "shared.hpp"
#include "op_dispatcher.hpp"
#include "backend_slots.hpp"
#include <cmath>
#include <cstdlib>
#include <string>
#include "cpu_layout.hpp"
#include "cpu_parallel.hpp"
#include <Eigen/Dense>
#if defined(ZNN_CUDA)
#include "backends/cuda/cuda_backend.hpp"
#endif

namespace znn {

extern const Operator g_layer_norm_operator;

static void layer_norm_ref(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void* options);


struct LayerNormOptions {
    double eps;
    int64_t dim;                   // -1 = 末维(默认); 否则归一化轴
};

static void layer_norm_cpu_impl(KernelContext& c, Span<const Tensor*> in,
                           Span<Tensor*> out, const void* o, bool silu) {
    const LayerNormOptions* a = static_cast<const LayerNormOptions*>(o);
    const int64_t dim = a->dim < 0 ? in[0]->dim_count() - 1 : a->dim;
    const Tensor& x = *in[0];
    if(dim==1 && x.dim_count()==4 && CpuLayout::enabled() && CpuLayout::has(x)) {
        // NHWC: 归一化组 = 每像素 D 条连续通道。全 SIMD 三遍: μ → Σ(x−μ)²
        // (两遍统计免 E[x²]−μ² 的 FP32 相消, 行驻 L1 二读近乎免费) → 仿射+silu。
        const int64_t D=x.size(1), rows=x.numel()/D;
        const float* xp=CpuLayout::read(x);float* yp=CpuLayout::write(*out[0]);
        const Eigen::Map<const Eigen::ArrayXf> w(in[1]->data<float>(),D),b(in[2]->data<float>(),D);
        const float eps=float(a->eps);
        const int threads=cpu_workers(rows*D*3,rows);
        #pragma omp parallel for num_threads(threads) if(threads>1)
        for(int64_t r=0;r<rows;++r) {
            Eigen::Map<const Eigen::ArrayXf> row(xp+r*D,D);
            const float mean=row.mean();
            const float var=(row-mean).square().mean();
            Eigen::Map<Eigen::ArrayXf> dst(yp+r*D,D);
            dst=(row-mean)*(1.f/std::sqrt(var+eps))*w+b;
            if(silu)dst=dst/(1.f+(-dst).exp());
        }
        return;
    }
    int64_t inner=1, outer=1;
    for(int64_t d=0;d<x.dim_count();++d) {
        if(d<dim) outer*=x.size(d);
        if(d>dim) inner*=x.size(d);
    }
    if(inner>1 && x.is_contiguous() && in[1]->is_contiguous() && in[2]->is_contiguous()) {
        const int64_t D=x.size(dim), tiles=(inner+127)/128;
        const float* xp=x.data<float>(); const float* wp=in[1]->data<float>();
        const float* bp=in[2]->data<float>(); float* yp=out[0]->data<float>();
        // Adjacent spatial locations share cache lines; reduce channels across
        // a tile instead of striding through the entire tensor per pixel.
        // Same two-pass statistics as the NHWC path (μ then Σ(x−μ)² in FP32).
        const float eps=float(a->eps), inv_d=1.f/float(D);
        const int threads=cpu_workers(outer*inner*D*3,outer*tiles);
        #pragma omp parallel for num_threads(threads) if(threads>1)
        for(int64_t t=0;t<outer*tiles;++t) {
            const int64_t base=(t/tiles)*D*inner+(t%tiles)*128;
            const int n=static_cast<int>(std::min<int64_t>(128,inner-(t%tiles)*128));
            Eigen::Array<float,128,1> mean=Eigen::Array<float,128,1>::Zero();
            for(int64_t d=0;d<D;++d)
                mean.head(n)+=Eigen::Map<const Eigen::ArrayXf>(xp+base+d*inner,n);
            mean.head(n)*=inv_d;
            Eigen::Array<float,128,1> var=Eigen::Array<float,128,1>::Zero();
            for(int64_t d=0;d<D;++d)
                var.head(n)+=(Eigen::Map<const Eigen::ArrayXf>(xp+base+d*inner,n)-mean.head(n)).square();
            const Eigen::Array<float,128,1> inv=(var.head(n)*inv_d+eps).sqrt().inverse();
            for(int64_t d=0;d<D;++d) {
                Eigen::Map<const Eigen::ArrayXf> v(xp+base+d*inner,n);
                Eigen::Map<Eigen::ArrayXf> dst(yp+base+d*inner,n);
                dst=(v-mean.head(n))*inv.head(n)*wp[d]+bp[d];
                if(silu)dst=dst/(1.f+(-dst).exp());
            }
        }
        return;
    }
    if (!silu && dim == in[0]->dim_count() - 1
        && onednn::layer_norm(*in[0], *in[1], *in[2], *out[0], a->eps)) {
        return;
    }
    layer_norm_ref(c, in, out, o);           // 非末维: oneDNN 不适用, 走 ref
    if(silu) {
        Eigen::Map<Eigen::ArrayXf> dst(out[0]->data<float>(),out[0]->numel());
        dst=dst/(1.f+(-dst).exp());
    }
}

static void layer_norm_cpu(KernelContext& c,Span<const Tensor*> in,Span<Tensor*> out,const void* o) {
    layer_norm_cpu_impl(c,in,out,o,false);
}
static void layer_norm_silu_cpu(KernelContext& c,Span<const Tensor*> in,Span<Tensor*> out,const void* o) {
    // silu 融合进 LN 内核单并行区完成(两布局同路径)。原先 NHWC 输入走独立
    // dnnl eltwise 尾声 = 每节点多一个并行区+原语创建, 小图上区启动开销
    // 反超计算(实测 20 线程 0.3MB 层 0.8ms vs 融合后 ~0.1ms), 净负已删。
    layer_norm_cpu_impl(c,in,out,o,true);
}



static void layer_norm_infer(Span<const TensorMeta*> in, const void*,
                             ShapeList& outs) {
    outs.push_back(*in[0]->shape);
}

// 通用: x 看作 [outer, D, inner](contiguous), 归一化组 = 固定 (o,i) 扫 d
static void layer_norm_ref(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                           const void* options) {
    const LayerNormOptions* a = static_cast<const LayerNormOptions*>(options);
    const Tensor& x = *in[0];
    const Tensor& w = *in[1];
    const Tensor& b = *in[2];
    Tensor& y = *out[0];
    const int64_t rank = x.dim_count();
    const int64_t dim = a->dim < 0 ? rank - 1 : a->dim;
    const int64_t D = x.size(dim);
    int64_t outer = 1, inner = 1;
    for (int64_t d = 0; d < rank; ++d) {
        if (d < dim) outer *= x.size(d);
        else if (d > dim) inner *= x.size(d);
    }
    const float* xp = x.data<float>();
    const float* wp = w.data<float>();
    const float* bp = b.data<float>();
    float* yp = y.data<float>();
    const int64_t blk = D * inner;
    for (int64_t o = 0; o < outer; ++o)
        for (int64_t i = 0; i < inner; ++i) {
            const float* xr = xp + o * blk + i;
            float* yr = yp + o * blk + i;
            double mu = 0, ex2 = 0;
            for (int64_t d = 0; d < D; ++d) {
                const float v = xr[d * inner];
                mu += v; ex2 += double(v) * v;
            }
            mu /= D;
            const double var = ex2 / D - mu * mu;
            const float inv = 1.f / std::sqrt(std::max(var, 0.0) + a->eps);
            const float fmu = float(mu);
            for (int64_t d = 0; d < D; ++d)
                yr[d * inner] = (xr[d * inner] - fmu) * inv * wp[d] + bp[d];
        }
}

static void layer_norm_grad(BackwardContext& c) {
    // 全算子组合(自动走当前后端), 广播语义对任意 dim 通用:
    //   mu/mean(x,dim), inv=1/sqrt(var+eps), x̂=(x-μ)·inv
    //   dγ=Σ g·x̂, dβ=Σ g(除 dim 全约), dx=inv·(gγ - mean(gγ) - x̂·mean(gγ·x̂))
    const LayerNormOptions* a = static_cast<const LayerNormOptions*>(c.options);
    const Tensor& x = *c.saved_inputs[0];
    const Tensor& w = *c.saved_inputs[1];
    const Tensor& g = *c.grad_outputs[0];
    const int64_t rank = x.dim_count();
    const int64_t dim = a->dim < 0 ? rank - 1 : a->dim;
    const Device dev = x.device();

#if defined(ZNN_CUDA)
    // NAFNet's channel-wise LN is contiguous NCHW with dim=1.  The generic
    // rule below expands to ~15 small ops (mean/sub/mul/sum/reshape/...)
    // around each of the 24 LayerNorms; one fused pair avoids that chain.
    static const bool ln_fast = [] {
        const char* v = std::getenv("ZNN_LN_GRAD_FAST");
        return !v || std::string(v) != "0";
    }();
    if (ln_fast && dev == Device::CUDA && rank == 4 && dim == 1 &&
        x.dtype() == DType::F32 && x.is_contiguous() && g.is_contiguous() &&
        w.is_contiguous()) {
        const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
        Tensor dx = Tensor::empty(x.shape(), DType::F32, Device::CUDA);
        Tensor dg = Tensor::empty(Shape{C}, DType::F32, Device::CUDA);
        Tensor db = Tensor::empty(Shape{C}, DType::F32, Device::CUDA);
        Tensor stats = Tensor::empty(Shape{N * H * W * 2}, DType::F32, Device::CUDA);
        cuda_backend::layer_norm_bwd_cuda(x, w, g, dx, dg, db, stats, float(a->eps));
        *c.grad_inputs[0] = dx;
        *c.grad_inputs[1] = dg;
        *c.grad_inputs[2] = db;
        return;
    }
#endif

    Tensor mu = Tensor::mean(x, dim, true);                     // [..,1,..]
    Tensor xc = Tensor::sub(x, mu);
    Tensor var = Tensor::mean(Tensor::mul(xc, xc), dim, true);
    Tensor ones = Tensor::full(var.shape(), 1.0, DType::F32, dev);
    Tensor inv = Tensor::div(ones, Tensor::sqrt(Tensor::add(
        var, Tensor::full(var.shape(), a->eps, DType::F32, dev))));
    Tensor xh = Tensor::mul(xc, inv);

    Tensor dgamma = Tensor::mul(g, xh);                // Σ(除 dim 外全约, keepdim
    Tensor dbeta = g;                                  // 保形 → 索引不漂移) → [D]
    for (int64_t d = 0; d < rank; ++d) {
        if (d == dim) continue;
        dgamma = Tensor::sum(dgamma, d, true);
        dbeta = Tensor::sum(dbeta, d, true);
    }
    *c.grad_inputs[1] = dgamma.reshape(Shape{w.size(0)});
    *c.grad_inputs[2] = dbeta.reshape(Shape{w.size(0)});

    Shape ws;
    for (int64_t d = 0; d < rank; ++d) ws.dims[d] = d == dim ? w.size(0) : 1;
    ws.rank = rank;
    Tensor wb = w.reshape(ws);
    Tensor gg = Tensor::mul(g, wb);
    Tensor m2 = Tensor::mean(gg, dim, true);
    Tensor m1 = Tensor::mean(Tensor::mul(gg, xh), dim, true);
    Tensor inner_dx = Tensor::sub(Tensor::sub(gg, m2), Tensor::mul(xh, m1));
    *c.grad_inputs[0] = Tensor::mul(inner_dx, inv);
}

const Operator g_layer_norm_operator = {
    "layer_norm",
    layer_norm_infer,
    layer_norm_grad,
    layer_norm_ref,
    {layer_norm_cpu, ZNN_CUDA_K(layer_norm_cuda), ZNN_METAL_K(layer_norm_metal), ZNN_VULKAN_K(layer_norm_vulkan)},
    sizeof(LayerNormOptions),
};

Tensor layer_norm_apply(const Tensor& x, const Tensor& w, const Tensor& b,
                        double eps, int64_t dim) {
    const LayerNormOptions o{eps, dim};
    const Tensor* ins[3] = {&x, &w, &b};
    return OpDispatcher::instance().run(&g_layer_norm_operator,
                                        Span<const Tensor*>(ins, 3), &o);
}

Tensor layer_norm_silu_apply(const Tensor& x,const Tensor& w,const Tensor& b,double eps,int64_t dim) {
    // Composition preserves native GPU kernels and the existing autograd tape.
    // No-grad CPU/Metal F32 uses a fused kernel; training preserves the tape.
    if(Runtime::grad_enabled() || (x.device()!=Device::CPU && x.device()!=Device::Metal) || x.dtype()!=DType::F32
       || dynlib::onednn::family_off("ln_silu")
       || !x.is_contiguous() || !w.is_contiguous() || !b.is_contiguous())
        return Activator::silu(layer_norm_apply(x,w,b,eps,dim));
    static const Operator op={"layer_norm_silu",layer_norm_infer,nullptr,layer_norm_silu_cpu,
        {layer_norm_silu_cpu,nullptr,ZNN_METAL_K(layer_norm_silu_metal),nullptr},sizeof(LayerNormOptions)};
    const LayerNormOptions o{eps,dim};const Tensor* ins[]={&x,&w,&b};
    return OpDispatcher::instance().run(&op,{ins,3},&o);
}

// 公共静态入口(图执行器经此走原生算子; 与 A1 batch_norm 同一接线样式)
Tensor Tensor::layer_norm(const Tensor& x, const Tensor& w, const Tensor& b,
                          double eps, int64_t dim) {
    return layer_norm_apply(x, w, b, eps, dim);
}

Tensor Tensor::layer_norm_silu(const Tensor& x, const Tensor& w, const Tensor& b,
                               double eps, int64_t dim) {
    return layer_norm_silu_apply(x, w, b, eps, dim);
}

} // namespace znn
