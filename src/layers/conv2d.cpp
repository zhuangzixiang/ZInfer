// Conv2d: 2D 卷积层(NCHW); kaiming 风格初始化; groups>1 时权重为
// [O, C/groups, KH, KW](conv2d 算子原生支持分组, 工厂此前漏建分组形状)
// 推理期偏置+激活经 Conv2dOptions.activation 融合进卷积内核(全后端);
// 训练期由 Tensor::conv2d 自动退化为组合形式保证反传。
#include "layers/layers.hpp"
#include "znn_internal.hpp"
#include "op_dispatcher.hpp"
#include "backends/onednn/onednn.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "backend_slots.hpp"

namespace znn {

// Only this private object can access the snapshot. params() always returns
// the original trainable tensors; callers cannot mutate the packed contents.
struct Conv2dLayer::InferenceState final : PreparedKernel {
    Tensor weight, bias;
    std::unique_ptr<onednn::PreparedConv2d> cpu_plan;
    InferenceState(const Tensor& w, const Tensor& b)
        : weight(w.detach().clone().detach()),
          bias(b ? b.detach().clone().detach() : Tensor{}) {}
    void migrate(Device device) {
        if(weight.device()!=device) {
            auto new_weight=weight.to_device(device);
            auto new_bias=bias ? bias.to_device(device) : Tensor{};
            cpu_plan.reset();
            weight=std::move(new_weight);bias=std::move(new_bias);
        }
    }
    bool execute(KernelContext& ctx, Span<const Tensor*> in,
                 Span<Tensor*> out, const void* options) override {
        if(ctx.device!=Device::CPU)return false; // Native GPU kernels share snapshot semantics.
        if(!cpu_plan)cpu_plan=std::make_unique<onednn::PreparedConv2d>();
        const Tensor* b = in.size() > 2 ? in[2] : nullptr;
        return onednn::conv2d(*in[0],*in[1],b,*out[0],
                             *static_cast<const Conv2dOptions*>(options),cpu_plan.get());
    }
};

Conv2dLayer::~Conv2dLayer() = default;
bool Conv2dLayer::prepare_inference(bool enabled) {
    if(enabled)inference_=std::make_unique<InferenceState>(w_,b_);
    else inference_.reset();
    return true;
}
void Conv2dLayer::train(bool mode) {
    if(mode)inference_.reset();
}

Conv2dLayer::Conv2dLayer(int64_t in_ch, int64_t out_ch, Shape kernel,
                         const Conv2dOptions& options, bool bias)
    : w_(Tensor::randn({out_ch, in_ch / options.groups, kernel[0], kernel[1]})),
      options_(options), has_bias_(bias) {
    const float fan_in = static_cast<float>(in_ch / options.groups
                                            * kernel[0] * kernel[1]);
    const float scale = 1.f / std::sqrt(fan_in);
    float* wp = w_.data<float>();
    for (int64_t i = 0; i < w_.numel(); ++i) wp[i] *= scale;
    if (has_bias_) {
        b_ = Tensor::zeros({1, out_ch, 1, 1});    // 4D 通道广播形态
        b_.requires_grad(true);
    }
    w_.requires_grad(true);
}

Tensor Conv2dLayer::forward(const Tensor& x) {return forward_impl(x,false);}
Tensor Conv2dLayer::forward_silu(const Tensor& x) {return forward_impl(x,true);}
Tensor Conv2dLayer::forward_impl(const Tensor& x,bool silu) {
    if(inference_) {
        if(Runtime::grad_enabled())
            throw std::runtime_error("znn: prepared convolution requires grad_enabled(false)");
        inference_->migrate(x.device());
        Conv2dOptions o = options_;
        o.activation = silu ? ConvActivation::Silu : ConvActivation::None;
        if(has_bias_) {
            // 快照偏置 [1,O,1,1] → 算子入参 [O]; 具名视图免临时生命周期陷阱
            Tensor bview = inference_->bias.reshape(Shape{w_.size(0)});
            const Tensor* inputs[]={&x,&inference_->weight,&bview};
            return OpDispatcher::instance().run(
                OpDispatcher::instance().find("conv2d"),{inputs,3},&o,inference_.get());
        }
        const Tensor* inputs[]={&x,&inference_->weight};
        return OpDispatcher::instance().run(
            OpDispatcher::instance().find("conv2d"),{inputs,2},&o,inference_.get());
    }
    migrate_to_device(w_, x.device());
    migrate_to_device(b_, x.device());
    Conv2dOptions o = options_;
    o.activation = silu ? ConvActivation::Silu : ConvActivation::None;
    if (!has_bias_) return Tensor::conv2d(x, w_, o);
    Tensor bview = b_.reshape(Shape{w_.size(0)});   // [1,O,1,1] → [O]
    return Tensor::conv2d(x, w_, bview, o);
}

std::vector<Tensor> Conv2dLayer::params() const {
    return has_bias_ ? std::vector<Tensor>{w_, b_} : std::vector<Tensor>{w_};
}

} // namespace znn
