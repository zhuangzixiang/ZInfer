// prelu: 参数整流(y = x>0 ? x : s_c·x; x4v3/Real-ESRGAN 系 PReLU 的原生通道斜率)
#include "shared.hpp"
#include "op_dispatcher.hpp"
#include "backend_slots.hpp"

namespace znn {

extern const Operator g_prelu_operator;

// slope 元素数 = x 通道数(dim 1); (C,)/(C,1,1)/(1,C,1,1) 一律接受
static void prelu_infer(Span<const TensorMeta*> inputs, const void*, ShapeList& outs) {
    const Shape& xs = *inputs[0]->shape;
    const Shape& ss = *inputs[1]->shape;
    int64_t sn = 1;
    for (int64_t d = 0; d < ss.rank; ++d) sn *= ss.dims[d];
    if (xs.rank < 2 || ss.rank > 3 || sn != xs.dims[1]) {
        throw std::runtime_error("znn: prelu slope must match x channels");
    }
    outs.push_back(xs);
}

static void prelu_run(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                      const void*) {
    prelu_kernel(in, out);
}

// dx = g·(x>0 ? 1 : s_c) 走 unary_bwd 的 Prelu 通道(第 4 输入 = 斜率);
// ds_c = Σ_{N,H,W} g·min(x,0) —— 组合公共算子(relu/sub/mul/sum, 全后端原生
// 且归约定序确定), 无需自写规约内核
static void prelu_grad(BackwardContext& c) {
    const Tensor& x = *c.saved_inputs[0];
    const Tensor* dx_in[4] = {c.grad_outputs[0], &x, c.saved_outputs[0],
                              c.saved_inputs[1]};
    const UnaryBwdPc pc{UnaryBwd::Prelu, 0.f};
    *c.grad_inputs[0] = OpDispatcher::instance().run(
        &g_unary_bwd_operator, Span<const Tensor*>(dx_in, 4), &pc);
    Tensor neg = Tensor::sub(x, Activator::relu(x));    // = min(x, 0)
    Tensor ds = Tensor::mul(*c.grad_outputs[0], neg);
    // 跳过 dim 1(通道)从高维往低维收拢: 高维先收不影响低维下标, 终形 (C,)
    for (int64_t d = x.dim_count() - 1; d >= 0; --d)
        if (d != 1) ds = Tensor::sum(ds, d, false);
    *c.grad_inputs[1] = ds;
}

const Operator g_prelu_operator = {
    "prelu",
    prelu_infer,
    prelu_grad,
    prelu_run,
    {prelu_run, ZNN_CUDA_K(prelu_cuda), ZNN_METAL_K(prelu_metal),
     ZNN_VULKAN_K(prelu_vulkan)},
    0,
};

Tensor Activator::prelu(const Tensor& x, const Tensor& slope) {
    const Tensor* ins[2] = {&x, &slope};
    return OpDispatcher::instance().run(&g_prelu_operator,
                                        Span<const Tensor*>(ins, 2), nullptr);
}

} // namespace znn
