// Conv2d: 2D 卷积层(NCHW); kaiming 风格初始化; groups>1 时权重为
// [O, C/groups, KH, KW](conv2d 算子原生支持分组, 工厂此前漏建分组形状)
#include "layers/layers.hpp"
#include "znn_internal.hpp"
#include "op_dispatcher.hpp"
#include "backends/onednn/onednn.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "operators/conv_fused_options.hpp"
#include "backend_slots.hpp"

namespace znn {

namespace {
void fused_infer(Span<const TensorMeta*> in,const void* opts,ShapeList& shapes) {
    OpDispatcher::instance().find("conv2d")->infer(in,&static_cast<const ConvFusedOptions*>(opts)->conv,shapes);
}
void fused_ref(KernelContext&,Span<const Tensor*> in,Span<Tensor*> out,const void* opts) {
    const auto& o=*static_cast<const ConvFusedOptions*>(opts);
    Tensor y=Tensor::conv2d(*in[0],*in[1],o.conv);
    if(o.bias)y=Tensor::add(y,*in[2]);
    *out[0]=o.silu?Activator::silu(y):y;
}
const Operator fused_conv={"conv2d_epilogue",fused_infer,nullptr,fused_ref,
    {nullptr,nullptr,ZNN_METAL_K(conv2d_fused_metal),nullptr},sizeof(ConvFusedOptions)};
bool use_fused_conv(const Tensor& x,bool bias,bool silu) {
    const char* flag=std::getenv("ZNN_METAL_FUSION");
    return x.device()==Device::Metal && !Runtime::grad_enabled() && (bias||silu)
        && flag && std::strcmp(flag,"0")!=0;
}
Tensor fused_apply(const Tensor& x,const Tensor& w,const Tensor& b,const Conv2dOptions& o,bool silu) {
    const Tensor* inputs[]={&x,&w,&b};const ConvFusedOptions options{o,bool(b),silu};
    return OpDispatcher::instance().run(&fused_conv,{inputs,b?3u:2u},&options);
}
}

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
        return onednn::conv2d(*in[0],*in[1],*out[0],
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
        if(use_fused_conv(x,has_bias_,silu))return fused_apply(x,inference_->weight,inference_->bias,options_,silu);
        const Tensor* inputs[]={&x,&inference_->weight};
        static const Operator* op=OpDispatcher::instance().find("conv2d");
        Tensor y=OpDispatcher::instance().run(op,{inputs,2},&options_,inference_.get());
        if(has_bias_)y=Tensor::add(y,inference_->bias);
        return silu?Activator::silu(y):y;
    }
    migrate_to_device(w_, x.device());
    migrate_to_device(b_, x.device());
    if(use_fused_conv(x,has_bias_,silu))return fused_apply(x,w_,b_,options_,silu);
    Tensor y = Tensor::conv2d(x, w_, options_);
    if(has_bias_)y=Tensor::add(y,b_);
    return silu?Activator::silu(y):y;    // b 按 [1,C,1,1] 广播
}

std::vector<Tensor> Conv2dLayer::params() const {
    return has_bias_ ? std::vector<Tensor>{w_, b_} : std::vector<Tensor>{w_};
}

} // namespace znn
