// leaky_relu: 泄漏整流(y = x>0 ? x : slope·x; Real-ESRGAN/DeblurGAN 系激活)
#include "shared.hpp"
#include "op_dispatcher.hpp"
#include "backend_slots.hpp"

namespace znn {

extern const Operator g_leaky_relu_operator;

struct LeakyOptions { float slope; };

static void leaky_relu_ref(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                           const void* o) {
    leaky_kernel(in, out, static_cast<const LeakyOptions*>(o)->slope);
}

static void leaky_relu_cpu(KernelContext& c, Span<const Tensor*> in, Span<Tensor*> out,
                           const void* o) {
    // oneDNN eltwise_relu 的 alpha 即负斜率 —— 同核零成本升格为 leaky
    if (!onednn::eltwise(in, out, (int)dnnl_eltwise_relu,
                         static_cast<const LeakyOptions*>(o)->slope, 0.f)) {
        leaky_relu_ref(c, in, out, o);   // 缺 DLL 回落(Eigen 快速路径)
    }
}

static void leaky_relu_grad(BackwardContext& c) {
    unary_grad(c, UnaryBwd::Leaky,
               static_cast<const LeakyOptions*>(c.options)->slope);
}

const Operator g_leaky_relu_operator = {
    "leaky_relu",
    infer_same,
    leaky_relu_grad,
    leaky_relu_ref,
    {leaky_relu_cpu, ZNN_CUDA_K(leaky_relu_cuda), ZNN_METAL_K(leaky_relu_metal),
     ZNN_VULKAN_K(leaky_relu_vulkan)},
    sizeof(LeakyOptions),
};

Tensor Activator::leaky_relu(const Tensor& x, float slope) {
    const Tensor* ins[1] = {&x};
    const LeakyOptions o{slope};
    return OpDispatcher::instance().run(&g_leaky_relu_operator,
                                        Span<const Tensor*>(ins, 1), &o);
}

} // namespace znn
