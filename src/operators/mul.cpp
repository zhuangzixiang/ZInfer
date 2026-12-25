// mul: 逐元素二元运算(输入间自动广播)
#include "shared.hpp"
#include "op_dispatcher.hpp"
#include "backend_slots.hpp"
#if defined(ZNN_CUDA)
#include "backends/cuda/cuda_backend.hpp"
#endif
#include <Eigen/Dense>
#include <cstdlib>
#include <string>

namespace znn {

extern const Operator g_mul_operator;

static void mul_ref(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*);

static void mul_cpu(KernelContext& c, Span<const Tensor*> in, Span<Tensor*> out,
                        const void* o) {
    // NCHW channel/scalar broadcast: contiguous SIMD spans instead of per-element
    // multidimensional index calculation. NHWC is handled by CpuLayout upstream.
    for(int swap=0;swap<2;++swap) {
        const auto& x=*in[swap];const auto& b=*in[1-swap];auto& y=*out[0];
        if(!(x.shape()==y.shape()) || !x.is_contiguous() || !b.is_contiguous())continue;
        const bool scalar=b.numel()==1;
        const bool channel=x.dim_count()==4 && b.dim_count()==4 && b.size(1)==x.size(1)
            && (b.size(0)==1 || b.size(0)==x.size(0)) && b.size(2)==1 && b.size(3)==1;
        if(!scalar && !channel)continue;
        const float* xp=x.data<float>();const float* bp=b.data<float>();float* yp=y.data<float>();
        const int64_t span=scalar?4096:x.size(2)*x.size(3);
        if(!span)return;
        const int64_t chunks=(x.numel()+span-1)/span;
        #pragma omp parallel for if(x.numel()>4096)
        for(int64_t i=0;i<chunks;++i) {
            const int64_t off=i*span,len=std::min(span,x.numel()-off);
            const float scale=bp[scalar?0:(b.size(0)==1?i%x.size(1):i)];
            Eigen::Map<Eigen::ArrayXf>(yp+off,len)=Eigen::Map<const Eigen::ArrayXf>(xp+off,len)*scale;
        }
        return;
    }
    // 广播视图(如 Resize 线性分解的 6D 外积掩码)oneDNN binary 反而慢, 先走里程计快速路径
    if (binary_broadcast_run(in, out, [](float a, float b) { return a * b; })) return;
    if (!onednn::binary(in, out, (int)dnnl_binary_mul)) {
        mul_ref(c, in, out, o);
    }
}


static void mul_grad(BackwardContext& c) {
    const Tensor& g = *c.grad_outputs[0];
    const Tensor& a = *c.saved_inputs[0];
    const Tensor& b = *c.saved_inputs[1];
#if defined(ZNN_CUDA)
    static const bool fast_mul = [] {
        const char* v = std::getenv("ZNN_MUL_GRAD_FAST");
        return !v || std::string(v) != "0";
    }();
    if (fast_mul && g.device() == Device::CUDA && g.dim_count() == 4 &&
        g.is_contiguous() && a.is_contiguous() && b.is_contiguous()) {
        const int64_t N = g.size(0), C = g.size(1);
        auto is_chan = [&](const Tensor& x, bool& per_batch) {
            const Shape& s = x.shape();
            if (s.rank != 4 || s.dims[1] != C || s.dims[2] != 1 || s.dims[3] != 1)
                return false;
            if (s.dims[0] == 1) { per_batch = false; return true; }
            if (s.dims[0] == N) { per_batch = true; return true; }
            return false;
        };
        bool bpb = false;
        const bool b_chan = is_chan(b, bpb);
        const bool a_full = (a.shape() == g.shape());
        const bool a_chan = !b_chan && is_chan(a, bpb);
        const bool b_full = (b.shape() == g.shape());
        if ((a_full && b_chan) || (b_full && a_chan)) {
            const Tensor& full = a_full ? a : b;
            const Tensor& chan = a_full ? b : a;
            const bool per_batch = bpb;
            Tensor gfull = Tensor::empty(g.shape(), DType::F32, Device::CUDA);
            Tensor gchan = Tensor::empty(chan.shape(), DType::F32, Device::CUDA);
            cuda_backend::mul_grad_channel_cuda(
                cuda_ptr_const(g), cuda_ptr_const(full), cuda_ptr_const(chan),
                cuda_ptr(gfull), cuda_ptr(gchan),
                int(N), int(C), int(g.size(2)), int(g.size(3)), per_batch);
            if (a_full) {
                *c.grad_inputs[0] = std::move(gfull);
                *c.grad_inputs[1] = std::move(gchan);
            } else {
                *c.grad_inputs[0] = std::move(gchan);
                *c.grad_inputs[1] = std::move(gfull);
            }
            return;
        }
    }
#endif
    Tensor ga = Tensor::mul(g, b);
    Tensor gb = Tensor::mul(g, a);
    *c.grad_inputs[0] = BackwardContext::reduce_to(ga, a.shape());
    *c.grad_inputs[1] = BackwardContext::reduce_to(gb, b.shape());
}

static void mul_ref(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out, const void*) {
    binary_kernel_fast(in, out, [](float a, float b) { return a * b; });
}

const Operator g_mul_operator = {
    "mul",
    infer_broadcast,
    mul_grad,
    mul_ref,
    {mul_cpu, ZNN_CUDA_K(mul_cuda), ZNN_METAL_K(mul_metal), ZNN_VULKAN_K(mul_vulkan)},
};

Tensor Tensor::mul(const Tensor& a, const Tensor& b) {
    const Tensor* ins[2] = {&a, &b};
    return OpDispatcher::instance().run(&g_mul_operator, Span<const Tensor*>(ins, 2), nullptr);
}

} // namespace znn
