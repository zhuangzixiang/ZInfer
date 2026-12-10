// reshape: 训练态形状变换走本算子(材料化拷贝 + 梯度逆变换);
// 纯推理态 Tensor::reshape/view/flatten/squeeze/unsqueeze 直接返回零拷贝视图。
#include "backend_slots.hpp"
#include "op_dispatcher.hpp"
#include "shared.hpp"
#include <limits>
#include <stdexcept>

namespace znn
{

    extern const Operator g_reshape_operator;

    struct ReshapeOptions
    {
        Shape target;
    };

    static void reshape_infer(Span<const TensorMeta *> in, const void *options, ShapeList &outs)
    {
        const ReshapeOptions *o = static_cast<const ReshapeOptions *>(options);
        Shape target = o->target;
        if (target.rank < 0 || target.rank > 8)
        {
            throw std::runtime_error("znn: reshape: invalid rank");
        }
        int inferred = -1;
        int64_t product = 1, total = 1;
        for (int64_t i = 0; i < in[0]->shape->rank; ++i)
        {
            const int64_t dimension = in[0]->shape->dims[i];
            if (dimension <= 0 || total > std::numeric_limits<int64_t>::max() / dimension)
            {
                throw std::runtime_error("znn: reshape: invalid input shape");
            }
            total *= dimension;
        }
        for (int64_t i = 0; i < target.rank; ++i)
        {
            const int64_t dimension = target.dims[i];
            if (dimension == -1)
            {
                if (inferred >= 0)
                {
                    throw std::runtime_error("znn: reshape: at most one -1");
                }
                inferred = static_cast<int>(i);
            }
            else
            {
                if (dimension <= 0 || product > std::numeric_limits<int64_t>::max() / dimension)
                {
                    throw std::runtime_error("znn: reshape: invalid target shape");
                }
                product *= dimension;
            }
        }
        if (inferred >= 0)
        {
            if (total % product)
            {
                throw std::runtime_error("znn: reshape: size mismatch");
            }
            target.dims[inferred] = total / product;
        }
        else if (product != total)
        {
            throw std::runtime_error("znn: reshape: size mismatch");
        }
        outs.push_back(target);
    }

    static void reshape_ref(KernelContext &, Span<const Tensor *> in, Span<Tensor *> out, const void *)
    {
        // 紧凑化(逻辑行主序)后按目标形状视图, 句柄赋值共享存储
        struct RestoreGradMode
        {
            bool previous = Runtime::grad_enabled();
            ~RestoreGradMode()
            {
                Runtime::set_grad_enabled(previous);
            }
        } restore;
        Runtime::set_grad_enabled(false); // 防递归
        Tensor flat = in[0]->clone();
        *out[0] = flat.reshape(out[0]->shape());
    }

    static void reshape_grad(BackwardContext &c)
    {
        // 梯度逆变换 = 上游梯度变回输入形状(反向期间 reshape 为纯视图)
        *c.grad_inputs[0] = c.grad_outputs[0]->reshape(c.saved_inputs[0]->shape());
    }

    const Operator g_reshape_operator = {
        "reshape",
        reshape_infer,
        reshape_grad,
        reshape_ref,
        {nullptr, ZNN_CUDA_K(reshape_cuda), ZNN_METAL_K(reshape_metal), ZNN_VULKAN_K(reshape_vulkan)},
        sizeof(ReshapeOptions),
    };

    Tensor reshape_for_autograd(const Tensor &x, Shape target)
    {
        const ReshapeOptions o{target};
        const Tensor *ins[1] = {&x};
        return OpDispatcher::instance().run(&g_reshape_operator, Span<const Tensor *>(ins, 1), &o);
    }

} // namespace znn
