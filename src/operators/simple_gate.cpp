// simple_gate: NAFNet channel-split gate.
//   y = x[:, :C/2] * x[:, C/2:]
// Fused forward/backward avoids two materialized Slice outputs and two full
// slice-gradient buffers for every NAFBlock gate.
#include "shared.hpp"
#include "op_dispatcher.hpp"
#include "backend_slots.hpp"
#if defined(ZNN_CUDA)
#include "backends/cuda/cuda_backend.hpp"
#endif
#include <stdexcept>

namespace znn {

extern const Operator g_simple_gate_operator;

static void simple_gate_infer(Span<const TensorMeta*> in, const void*,
                              ShapeList& outs) {
    const Shape& s = *in[0]->shape;
    if (s.rank != 4 || s.dims[1] % 2 != 0)
        throw std::runtime_error("znn: simple_gate expects NCHW with even C");
    Shape o = s;
    o.dims[1] /= 2;
    outs.push_back(o);
}

static void simple_gate_cpu(KernelContext&, Span<const Tensor*> in,
                            Span<Tensor*> out, const void*) {
    const Tensor& x = *in[0];
    Tensor& y = *out[0];
    const int64_t N = x.size(0), C = x.size(1) / 2;
    const int64_t HW = x.size(2) * x.size(3);
    const float* xp = x.data<float>();
    float* yp = y.data<float>();
    for (int64_t n = 0; n < N; ++n)
        for (int64_t c = 0; c < C; ++c)
            for (int64_t p = 0; p < HW; ++p) {
                const int64_t a = ((n * 2 * C + c) * HW) + p;
                const int64_t b = ((n * 2 * C + C + c) * HW) + p;
                yp[(n * C + c) * HW + p] = xp[a] * xp[b];
            }
}

static void simple_gate_grad(BackwardContext& c) {
    const Tensor& g = *c.grad_outputs[0];
    const Tensor& x = *c.saved_inputs[0];
    Tensor& dx = *c.grad_inputs[0];
    const int64_t N = x.size(0), C = x.size(1) / 2;
    const int64_t HW = x.size(2) * x.size(3);
#if defined(ZNN_CUDA)
    if (x.device() == Device::CUDA) {
        cuda_backend::simple_gate_bwd_cuda(
            cuda_ptr_const(g), cuda_ptr_const(x), cuda_ptr(dx),
            int(N), int(x.size(1)), int(x.size(2)), int(x.size(3)));
        return;
    }
#endif
    const float* gp = g.data<float>();
    const float* xp = x.data<float>();
    float* dxp = dx.data<float>();
    for (int64_t n = 0; n < N; ++n)
        for (int64_t c = 0; c < C; ++c)
            for (int64_t p = 0; p < HW; ++p) {
                const int64_t gi = (n * C + c) * HW + p;
                const int64_t a = ((n * 2 * C + c) * HW) + p;
                const int64_t b = ((n * 2 * C + C + c) * HW) + p;
                dxp[a] = gp[gi] * xp[b];
                dxp[b] = gp[gi] * xp[a];
            }
}

const Operator g_simple_gate_operator = {
    "simple_gate",
    simple_gate_infer,
    simple_gate_grad,
    simple_gate_cpu,
    {simple_gate_cpu, ZNN_CUDA_K(simple_gate_cuda), nullptr, nullptr},
};

Tensor Tensor::simple_gate(const Tensor& x) {
    const Tensor* ins[1] = {&x};
    return OpDispatcher::instance().run(&g_simple_gate_operator,
                                        Span<const Tensor*>(ins, 1), nullptr);
}

} // namespace znn
