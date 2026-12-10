// ============================================================================
// optim.hpp — 优化器实现类声明 (一个优化器一文件; 仅库内使用)
// 优化器没有后端维度: 参数更新是逐元素数学, 经算子派发选择设备。
// ============================================================================
#pragma once
#include "znn.hpp"
#include <vector>

namespace znn {

class SgdImpl final : public Optimizer {
public:
    SgdImpl(std::vector<Tensor> params, const OptimParam& param);
    double learning_rate() const override { return param_.lr; }
    void update_learning_rate(double lr) override { param_.lr=lr; }
    void step() override;
    void clear() override;
    void export_state(std::vector<Tensor>&,int64_t&,OptimParam&,int&) const override;
    void import_state(const std::vector<Tensor>&,int64_t,const OptimParam&,int) override;
private:
    std::vector<Tensor> velocity_;   // momentum > 0 时启用
    OptimParam param_;
};

class AdamImpl : public Optimizer {
public:
    AdamImpl(std::vector<Tensor> params, const OptimParam& param);
    double learning_rate() const override { return param_.lr; }
    void update_learning_rate(double lr) override { param_.lr=lr; }
    void step() override;
    void clear() override;
    void export_state(std::vector<Tensor>&,int64_t&,OptimParam&,int&) const override;
    void import_state(const std::vector<Tensor>&,int64_t,const OptimParam&,int) override;
protected:
    int64_t step_count_ = 0;         // 偏差校正用
    bool decoupled_ = false;         // AdamW: 权重衰减不进入梯度
    // AdamW 复用动量逻辑, 仅 weight_decay 语义不同(解耦衰减)
    struct Moment {
        Tensor m;      // 一阶动量
        Tensor v;      // 二阶动量
    };
    std::vector<Moment>  moments_;
    OptimParam param_;
};

class AdamWImpl final : public AdamImpl {
public:
    AdamWImpl(std::vector<Tensor> params,const OptimParam& p):AdamImpl(std::move(params),p) { decoupled_=true; }
    void step() override;    // 与 Adam 仅解耦衰减语义不同
};

} // namespace znn
