// conv2d: 2D 卷积(NCHW, v1 groups=1) 直接朴素实现;
// 梯度 dX/dW 按标准卷积反传公式直接累加
#include "shared.hpp"
#include "op_dispatcher.hpp"
#include "backend_slots.hpp"
#if defined(ZNN_CUDA)
#include "backends/cuda/cuda_backend.hpp"
#endif
#include <cmath>
#include <cstdlib>
#include <string>

namespace znn {

extern const Operator g_conv2d_operator;

static void conv2d_infer(Span<const TensorMeta*> in, const void* options,
                         ShapeList& outs) {
    const Conv2dOptions* o = static_cast<const Conv2dOptions*>(options);
    const Shape& x = *in[0]->shape;                       // {N,C,H,W}
    const Shape& w = *in[1]->shape;                       // {O,C/groups,KH,KW}
    if (x.rank != 4 || w.rank != 4 || x[1] != w[1] * o->groups || w[0] % o->groups != 0) {
        throw std::runtime_error("znn: conv2d expects NCHW x [O, C/groups, KH, KW]");
    }
    if (in.size() > 2 && (in[2]->shape->rank != 1 || in[2]->shape->dims[0] != w[0]))
        throw std::runtime_error("znn: conv2d bias expects [O]");
    const int64_t ho = (x[2] + 2 * o->pad[0] - o->dilation[0] * (w[2] - 1) - 1) / o->stride[0] + 1;
    const int64_t wo = (x[3] + 2 * o->pad[1] - o->dilation[1] * (w[3] - 1) - 1) / o->stride[1] + 1;
    outs.push_back(Shape{x[0], w[0], ho, wo});
}

// 尾部激活引用(各后端内核与之一致: 先加 bias 再激活)
static float conv_activate(float v, ConvActivation a) {
    switch (a) {
    case ConvActivation::Relu: return v > 0.f ? v : 0.f;
    case ConvActivation::Silu: return v / (1.f + std::exp(-v));
    default: return v;
    }
}

static void conv2d_ref(KernelContext& c, Span<const Tensor*> in, Span<Tensor*> out,
                       const void* options) {
    conv2d_naive(c, in, out, options);
}

void conv2d_naive(KernelContext&, Span<const Tensor*> in, Span<Tensor*> out,
                  const void* options) {
    const Conv2dOptions* o = static_cast<const Conv2dOptions*>(options);
    const Tensor& x = *in[0];
    const Tensor& w = *in[1];
    const Tensor& b = in.size() > 2 ? *in[2] : Tensor{};
    Tensor& y = *out[0];
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t O = w.size(0), KH = w.size(2), KW = w.size(3);
    const int64_t HO = y.size(2), WO = y.size(3);
    const float* xp = x.data<float>();
    const float* wp = w.data<float>();
    const float* bp = b ? b.data<float>() : nullptr;
    float* yp = y.data<float>();
    const int64_t* xs = x.strides();
    const int64_t G = o->groups;
    const int64_t Cg = C / G;
    const int64_t Og = O / G;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oc = 0; oc < O; ++oc) {
            const int64_t g = oc / Og;                      // 输出通道所属组
            const float bias = bp ? bp[oc] : 0.f;
            for (int64_t ho = 0; ho < HO; ++ho) {
                for (int64_t wo = 0; wo < WO; ++wo) {
                    float acc = 0.f;
                    for (int64_t c = g * Cg; c < (g + 1) * Cg; ++c) {
                        for (int64_t ki = 0; ki < KH; ++ki) {
                            const int64_t i = ho * o->stride[0] + ki * o->dilation[0] - o->pad[0];
                            if (i < 0 || i >= H) continue;
                            for (int64_t kj = 0; kj < KW; ++kj) {
                                const int64_t j = wo * o->stride[1] + kj * o->dilation[1] - o->pad[1];
                                if (j < 0 || j >= W) continue;
                                acc += xp[n * xs[0] + c * xs[1] + i * xs[2] + j * xs[3]]
                             * wp[(((int64_t)oc * Cg + (c - g * Cg)) * KH + ki) * KW + kj];
                    // 组内局部通道索引(c - g*Cg): 此前用全局 c, 分组时
                    // 权重越组读取(ZNN_FORCE_REF 下分组卷积一直算错, 存量 bug)
                            }
                        }
                    }
                    yp[((n * O + oc) * HO + ho) * WO + wo] = conv_activate(acc + bias, o->activation);
                }
            }
        }
    }
}

static void conv2d_grad(BackwardContext& c) {
    const Conv2dOptions* o = static_cast<const Conv2dOptions*>(c.options);
    const Tensor& x = *c.saved_inputs[0];
    const Tensor& w = *c.saved_inputs[1];
    const Tensor& g = *c.grad_outputs[0];
    Tensor& dx = *c.grad_inputs[0];
    Tensor& dw = *c.grad_inputs[1];
    // 可选 bias 梯度 = 对 {N,HO,WO} 全约。 训练时 bias 直接作为 conv 的
    // 第三输入(见 Tensor::conv2d), 所以这里必须也覆盖 bias; CUDA 走融合
    // reduction, 避免每次三个 sum kernel。
    if (c.saved_inputs.size() > 2 && c.grad_inputs.size() > 2 &&
        c.grad_inputs[2]) {
#if defined(ZNN_CUDA)
        if (g.device() == Device::CUDA) {
            // reshape [1,C,1,1] -> [C] must be a zero-copy view in backward;
            // otherwise every bias conv adds a materialized Reshape node.
            Tensor db = cuda_backend::reduce_bias_cuda(g);
            const bool was = Runtime::grad_enabled();
            Runtime::set_grad_enabled(false);
            *c.grad_inputs[2] = db.reshape(Shape{w.size(0)});
            Runtime::set_grad_enabled(was);
        } else
#endif
            *c.grad_inputs[2] = Tensor::sum(Tensor::sum(Tensor::sum(g, 0, true), 3, true), 2, true)
                                    .reshape(Shape{w.size(0)});
    }
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t O = w.size(0), KH = w.size(2), KW = w.size(3);
    const int64_t HO = g.size(2), WO = g.size(3);
    if (x.device() != Device::CPU) {             // 专用梯度内核(各后端原生)
        switch (x.device()) {
        case Device::CUDA:
            ZNN_CUDA_CALL(ZNN_CUDA_K(conv2d_grad_cuda)(
                cuda_ptr(x), cuda_ptr(w), cuda_ptr(g),
                cuda_ptr(dx), cuda_ptr(dw),
                (int)N, (int)C, (int)H, (int)W, (int)O, (int)KH, (int)KW,
                (int)HO, (int)WO, (int)o->stride[0], (int)o->stride[1],
                (int)o->pad[0], (int)o->pad[1], (int)o->dilation[0],
                (int)o->dilation[1], (int)o->groups));
            break;
        case Device::Vulkan:
            ZNN_VULKAN_CALL(vulkan_backend::conv2d_grad_vulkan(x, w, g, dx, dw,
                                                               c.options));
            break;
        case Device::Metal:
            ZNN_METAL_CALL(metal_backend::conv2d_grad_metal(x, w, g, dx, dw,
                                                            c.options));
            break;
        default: break;
        }
        return;
    }
    const float* xp = x.data<float>();
    const float* wp = w.data<float>();
    const float* gp = g.data<float>();
    float* dxp = dx.data<float>();
    float* dwp = dw.data<float>();
    const int64_t* xs = x.strides();
    const int64_t G2 = o->groups;
    const int64_t Cg2 = C / G2;
    const int64_t Og2 = O / G2;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oc = 0; oc < O; ++oc) {
            const int64_t g = oc / Og2;
            for (int64_t ho = 0; ho < HO; ++ho) {
                for (int64_t wo = 0; wo < WO; ++wo) {
                    const float dy = gp[((n * O + oc) * HO + ho) * WO + wo];
                    for (int64_t c = g * Cg2; c < (g + 1) * Cg2; ++c) {
                        for (int64_t ki = 0; ki < KH; ++ki) {
                            const int64_t i = ho * o->stride[0] + ki * o->dilation[0] - o->pad[0];
                            if (i < 0 || i >= H) continue;
                            for (int64_t kj = 0; kj < KW; ++kj) {
                                const int64_t j = wo * o->stride[1] + kj * o->dilation[1] - o->pad[1];
                                if (j < 0 || j >= W) continue;
                                const float xv = xp[n * xs[0] + c * xs[1] + i * xs[2] + j * xs[3]];
                                const int64_t lc = c - g * Cg2;
                                dwp[((oc * Cg2 + lc) * KH + ki) * KW + kj] += dy * xv;
                                dxp[((n * C + c) * H + i) * W + j] += dy * wp[((oc * Cg2 + lc) * KH + ki) * KW + kj];
                            }
                        }
                    }
                }
            }
        }
    }
}

KernelFunction conv2d_cpu_kernel();   // conv2d_eigen.cpp: im2col + Eigen GEMM

const Operator g_conv2d_operator = {
    "conv2d",
    conv2d_infer,
    conv2d_grad,
    conv2d_ref,
    {conv2d_cpu_kernel(), ZNN_CUDA_K(conv2d_cuda), ZNN_METAL_K(conv2d_metal), ZNN_VULKAN_K(conv2d_vulkan)},
    sizeof(Conv2dOptions),
};

Tensor Tensor::conv2d(const Tensor& x, const Tensor& w, const Conv2dOptions& options) {
    if (Runtime::grad_enabled() && options.activation != ConvActivation::None) {
        // 训练上下文组合执行, 保证激活反传正确(融合仅是推理通道)
        Conv2dOptions plain = options;
        plain.activation = ConvActivation::None;
        Tensor y = Tensor::conv2d(x, w, plain);
        return options.activation == ConvActivation::Relu ? Activator::relu(y)
                                                          : Activator::silu(y);
    }
    const Tensor* ins[2] = {&x, &w};
    return OpDispatcher::instance().run(&g_conv2d_operator,
                                        Span<const Tensor*>(ins, 2), &options);
}

// bias + 尾部激活重载: 推理上下文直发融合算子(内核内加偏置再激活, 全后端)。
// 训练上下文在无激活时直接把 bias 作为 conv 第三输入(Autograd 支持 bias
// 梯度, 省掉每层一个 Add 节点); 有激活时仍需退化以便激活反传。
Tensor Tensor::conv2d(const Tensor& x, const Tensor& w, const Tensor& b,
                      const Conv2dOptions& options) {
    static const bool fused_bias = [] {
        const char* v = std::getenv("ZNN_CONV_BIAS_FUSED");
        return !v || std::string(v) != "0";
    }();
    if (!Runtime::grad_enabled() ||
        (fused_bias && options.activation == ConvActivation::None)) {
        const Tensor* ins[3] = {&x, &w, &b};
        return OpDispatcher::instance().run(&g_conv2d_operator,
                                            Span<const Tensor*>(ins, 3), &options);
    }
    // 先裸卷积: 激活必须在加偏置之后且只做一次(2 输入重载在训练态自带激活)
    Conv2dOptions plain = options;
    plain.activation = ConvActivation::None;
    Tensor y = Tensor::conv2d(x, w, plain);
    y = Tensor::add(y, b.reshape({1, w.size(0), 1, 1}));
    switch (options.activation) {
    case ConvActivation::Relu: return Activator::relu(y);
    case ConvActivation::Silu: return Activator::silu(y);
    default: return y;
    }
}

} // namespace znn
