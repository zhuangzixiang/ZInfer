// ============================================================================
// znn.hpp — ZInfer 接口定义 (v0.4 讨论稿)
// 与 znn_defines.hpp(结构定义)配对, 两者构成对外全部 API。
//
// ── 接口约定(全文适用, 只在此说明一次) ──────────────────────────────────
// [调用形态] 一切操作挂在类名下: Tensor/Activator/Loss/Runtime 的静态
//        方法, Layer/Optimizer 的虚接口 + create/destroy 工厂。
//        无全局自由函数。实例方法仅保留"本张量的形状/属性变换";
//        产生新张量的运算一律为静态方法。
// [命名法] 类型=名词; *Param=create() 构造参数体; *Options=运算选项;
//        统一 snake_case。
// [生命周期] Layer/Optimizer: create() 返回裸指针, 谁创建谁 destroy()。
//        自定义层直接继承 Layer 实现 forward 即可用, 无需注册。
//        Tensor 为引用计数句柄(含其 grad), 随最后一个引用自动释放。
// [设备] 创建默认 CPU; 跨设备搬运入口 to_device()。数据读取原语
//        (模板在库内显式实例化, v1: float/int64_t):
//          data<T>()  返回本张量所在设备的裸数据指针(含视图偏移),
//                     CPU 推理内部布局会在首次访问时转为公开行主序，随后
//                     返回稳定地址；CPU 张量=主机内存地址(主机可直读
//                     直写); GPU 张量=显存地址, 仅供设备侧代码与设备
//                     API(内核/cuBLAS/互操作)使用, 主机解引用=段错误
//                     (同 PyTorch data_ptr 与 DLPack 的约定);
//          item<T>()  任意设备合法, 同步读取单个数值。
//        主机批量读 GPU 数据 = to_device(CPU) 后再 data<T>()(显式搬运;
//        隐式同步是性能陷阱, 全库隐式同步仅 item 单值一处)。
// [求导] requires_grad(true) 的张量参与建图; 标量损失 backward() 后
//        各参数 grad() 就绪, 重复 backward() 梯度累加。训练中的验证/
//        推理段用 Runtime::set_grad_enabled(false) 全局暂停建图。
// [错误] 非法用法抛 std::runtime_error 派生异常(编译选项可关闭)。
// ============================================================================
#pragma once
#include "znn_defines.hpp"
#include <cstdint>
#include <initializer_list>
#include <vector>
#include <string>

namespace znn {

// ---------------------------------------------------------------- Runtime
// 运行时环境开关与查询

// 计算精度配置(仅影响 GEMM 类算子: matmul/linear/conv2d/attention; 各后端对称实现)
//   FP32: 纯 FP32(默认, 调试/对拍)
//   TF32: 输入尾数舍入到 10 位, 范围不变; CUDA 走 Tensor Core, 其余后端为
//         数值档(输入量化 + FP32 累加)
//   FP16: 输入按 RN 转半精度(尾数 10 位), 累加与存储仍 FP32; 推理可直接用,
//         训练必须配 GradScaler 防梯度下溢
//   BF16: 输入转 bfloat16(尾数 7 位), FP32 累加/输出
//   AUTO: 各后端自选最优 —— CUDA=TF32(Tensor Core), Vulkan/Metal=FP32
//         (量化档在无 Tensor Core 的路径上无收益, AUTO 不降精度)
enum class Precision : uint8_t { FP32 = 0, TF32, FP16, BF16, AUTO };

struct CpuMemoryStats {
    size_t budget_bytes=0, cached_bytes=0, live_bytes=0, peak_live_bytes=0;
    size_t allocation_count=0, reuse_count=0;
};
struct CpuPlanStats {
    size_t ordinary_hits=0, ordinary_misses=0, prepared_hits=0, prepared_misses=0;
    size_t packed_weight_bytes=0, weight_reorders=0, activation_reorders=0;
    size_t layout_materializations=0;
};

class ZNN_API Runtime {
public:
    static bool device_available(Device dev);   // 后端是否编入且可用(编译开关决定)
    static bool cpu_onednn_available();         // runtime dependency loaded; individual operators may still fall back
    // CPU 线程一口配置: 同时作用于 znn OMP 并行区 / Eigen GEMM / oneDNN 内部线程
    // (n<=0 忽略; 不调用则三者各自默认=硬件线程数)
    static void set_cpu_threads(int n);
    static void cuda_synchronize();             // 执行流同步(取结果前)
    static void set_grad_enabled(bool yes);     // false = 全局暂停建图(验证/推理段)
    static bool grad_enabled();
    static void set_precision(Precision p);     // GEMM 精度(仅 GPU 后端生效)
    static Precision precision();
    // CPU Tensor + oneDNN 临时缓冲共享池；预算仅约束空闲缓冲，不限制活跃张量。
    static void set_cpu_memory_budget(size_t bytes);
    static void trim_cpu_memory();
    static CpuMemoryStats cpu_memory_stats();
    static CpuPlanStats cpu_plan_stats();
};

// ---------------------------------------------------------------- Tensor

struct TensorTape;   // 内部: 归属张量的计算记录(见 autograd.hpp)

// 纹理像素格式: 同时描述目标张量的通道数/顺序、component type 与每通道位宽。
// 枚举值可继续按 ZNN DType 扩展。
enum class TextureFormat : std::uint8_t {
    RGB_U_8 = 0,    // 3 通道 RGB；unsigned 8-bit/通道；目标 DType::U8
    BGR_U_8 = 1,    // 3 通道 BGR；unsigned 8-bit/通道；目标 DType::U8
    RGBA_U_8 = 2,   // 4 通道 RGBA；unsigned 8-bit/通道；目标 DType::U8
    BGRA_U_8 = 3,   // 4 通道 BGRA；unsigned 8-bit/通道；目标 DType::U8
    RGB_I_32 = 4,   // 3 通道 RGB；signed 32-bit/通道；目标 DType::I32
    BGR_I_32 = 5,   // 3 通道 BGR；signed 32-bit/通道；目标 DType::I32
    RGBA_I_32 = 6,  // 4 通道 RGBA；signed 32-bit/通道；目标 DType::I32
    BGRA_I_32 = 7,  // 4 通道 BGRA；signed 32-bit/通道；目标 DType::I32
    RGB_F_32 = 8,   // 3 通道 RGB；float32/通道；目标 DType::F32
    BGR_F_32 = 9,   // 3 通道 BGR；float32/通道；目标 DType::F32
    RGBA_F_32 = 10, // 4 通道 RGBA；float32/通道；目标 DType::F32
    BGRA_F_32 = 11, // 4 通道 BGRA；float32/通道；目标 DType::F32
};

class ZNN_API Tensor {
public:
    // 拷贝 host 内存构造张量(拷贝完成即与源内存无关)
    static Tensor from_host(const void* data, Shape shape, DType dt = DType::F32, Device dev = Device::CPU);

    // 从平台 GPU 纹理构造张量(转换完成即与源纹理无关)。
    // 输出张量固定为 NCHW 连续布局 [1, C, H, W]：C 由 format 决定，
    // H/W 来自源纹理尺寸；不做缩放或 letterbox。
    // format 同时决定目标通道数/顺序、component type 与每通道位宽，目标 dtype
    // 为 U8/I32/F32。当前 dev 仅支持 CUDA(Windows D3D11 纹理)与
    // Metal(macOS CVPixelBuffer)；其他设备/纹理类型或不支持的源格式抛异常。
    static Tensor from_texture(const void* texture, TextureFormat format, Device dev);

    // ---- 创建(目标设备默认 CPU) ----
    static Tensor zeros(Shape shape, DType dt = DType::F32, Device dev = Device::CPU);
    static Tensor ones (Shape shape, DType dt = DType::F32, Device dev = Device::CPU);
    static Tensor empty(Shape shape, DType dt = DType::F32, Device dev = Device::CPU);
    static Tensor full (Shape shape, double value, DType dt = DType::F32, Device dev = Device::CPU);
    static Tensor arange(int64_t n, DType dt = DType::F32, Device dev = Device::CPU);
    static Tensor randn(Shape shape, unsigned seed = 0, DType dt = DType::F32, Device dev = Device::CPU);

    // ---- 逐元素(输入间自动广播) ----
    static Tensor add(const Tensor& a, const Tensor& b);
    static Tensor sub(const Tensor& a, const Tensor& b);
    static Tensor mul(const Tensor& a, const Tensor& b);
    static Tensor div(const Tensor& a, const Tensor& b);
    static Tensor neg(const Tensor& x);
    static Tensor exp(const Tensor& x);
    static Tensor log(const Tensor& x);
    static Tensor sqrt(const Tensor& x);

    // ---- 规约 ----
    static Tensor sum (const Tensor& x, int64_t dim, bool keepdim = false);
    static Tensor mean(const Tensor& x, int64_t dim, bool keepdim = false);

    // ---- 矩阵 ----
    static Tensor matmul(const Tensor& a, const Tensor& b);   // 2D 乘法, 高维按广播批处理
    static Tensor linear(const Tensor& x, const Tensor& w, const Tensor* b = nullptr);  // x @ w.T + b

    // ---- 拼接 ----
    static Tensor cat (const std::vector<Tensor>& ts, int64_t dim = 0);
    static Tensor cat (const Tensor& a, const Tensor& b, int64_t dim = 0);
    static Tensor stack(const std::vector<Tensor>& ts, int64_t dim = 0);

    // ---- 卷积/池化(NCHW; w 形状 [out, in/groups, kh, kw]; k = {kh, kw}) ----
    static Tensor conv2d    (const Tensor& x, const Tensor& w, const Conv2dOptions& o = {});
    static Tensor conv2d    (const Tensor& x, const Tensor& w, const Tensor& b, const Conv2dOptions& o = {});   // 融合偏置+尾部激活
    static Tensor max_pool2d(const Tensor& x, Shape k, const Pool2dOptions& o = {});
    static Tensor avg_pool2d(const Tensor& x, Shape k, const Pool2dOptions& o = {});
    static Tensor upsample2x_nearest(const Tensor& x);   // 最近邻 2×(NCHW)
    // 子像素重排(PixelShuffle, NCHW): (N,C·r²,H,W) → (N,C,H·r,W·r) 单遍直写,
    // 免 reshape+3×transpose 组合的三次全量空间材料化(SR 网络尾部热点)
    static Tensor pixel_shuffle(const Tensor& x, int64_t upscale);

    // ---- 检索 ----
    static Tensor embedding(const Tensor& weight, const Tensor& indices);   // indices: I64

    // ---- 注意力(q/k/v: [B,H,L,D] 同形; causal=true 屏蔽未来位) ----
    static Tensor attention(const Tensor& q, const Tensor& k,
                            const Tensor& v, bool causal = false);

    // ---- 批归一(推理态; x 4D NCHW, w/b/mean/var 为 [C]) ----
    static Tensor batch_norm(const Tensor& x, const Tensor& w, const Tensor& b,
                             const Tensor& mean, const Tensor& var, double eps);

    // ---- 层归一(沿 dim 归一化+仿射, w/b 为归一化维长度; dim=-1 末维) ----
    static Tensor layer_norm(const Tensor& x, const Tensor& w, const Tensor& b,
                             double eps, int64_t dim = -1);
    // 层归一+silu 融合变体(CPU/Metal 融合内核, 其余后端=silu(layer_norm) 组合)
    static Tensor layer_norm_silu(const Tensor& x, const Tensor& w, const Tensor& b,
                                  double eps, int64_t dim = -1);

    // NAFNet SimpleGate: x[:, :C/2] * x[:, C/2:] (NCHW, even C).
    static Tensor simple_gate(const Tensor& x);

    // 同设备同形同型原位拷入(不重分配; 图重放前更新输入地址的内容)
    void copy_from(const Tensor& src);

public:
    // ---- 元信息 ----
    const Shape& shape()     const;
    explicit operator bool() const;             // 句柄是否非空(判空用)
    int64_t      size(int64_t dim) const;    // 支持负索引, -1 = 最后一维
    const int64_t* strides() const;         // 各维步长(元素数), 数组随张量存活
    bool           is_contiguous() const;       // 行主序连续存储与否
    int64_t      numel()     const;          // 元素总数
    int64_t      dim_count() const;          // = shape().rank
    DType        dtype()     const;
    Device       device()    const;

    // ---- 句柄生命周期(实现于库内; 拷贝=共享存储并递增引用计数) ----
    Tensor();
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor();

    // ---- 视图(零拷贝, 与原张量共享存储) ----
    Tensor view    (Shape shape)      const;  // 要求存储连续
    Tensor reshape (Shape shape)      const;
    Tensor flatten (int64_t start_dim = 0, int64_t end_dim = -1) const;
    Tensor squeeze (int64_t dim = -1) const;  // -1 = 去掉所有长度 1 的维
    Tensor unsqueeze(int64_t dim)     const;
    Tensor slice   (int64_t dim, int64_t begin, int64_t end) const;
    Tensor transpose(int64_t d0, int64_t d1) const;
    Tensor permute (std::initializer_list<int64_t> dims) const;

    // ---- 设备/拷贝 ----
    Tensor to_device(Device dev) const;      // 跨设备同步拷贝; 同设备则共享返回
    Tensor to_dtype(DType dt) const;          // 显式存储类型转换, 保持设备
    Tensor clone() const;                    // 同设备深拷贝(存储独立, 仍参与建图)
    int64_t storage_offset() const;          // 视图元素级偏移(共享存储内)

    // ---- 数据读取 ----
    // 数据指针按需取型: 设备与请求类型匹配才返回非空, 否则 nullptr
    // (调用方判空, 常规约定)。CPU 用 data<float>()/data<int64_t>()(宿主
    // 缓冲, 含视图偏移); GPU 用对应标记类型取地址/句柄(调用者须明确
    // 知道自己要什么)。宿主读写 GPU 数据走 to_device/item。
    struct CudaDataPtr {};     // 类型标记: 请求 CUDA 显存地址
    struct MetalDataPtr {};    // 类型标记: 请求 Metal 缓冲句柄(MtlBuf*)
    struct VulkanDataPtr {};   // 类型标记: 请求 Vulkan 缓冲句柄(VkBuf*)
    template <class T> T* data() const;
    template <class T> T  item() const;   // 任意设备合法, 同步读取单值

    // ---- 自动求导 ----
    void   requires_grad(bool yes);           // 参数张量在训练前设置(显式传参, 避免与查询重载歧义)
    bool   requires_grad() const;
    Tensor& grad();                          // 首次访问惰性分配; 供读取与清零
    void   backward() const;                 // 本张量须为标量; 反向填充各 .grad()
    Tensor detach() const;                   // 共享存储但脱离计算图(冻结中间量)

private:
    struct Impl;               // 内部实体, 定义在 znn_internal.hpp
    Impl* impl_;               // 引用计数句柄, 生命周期由库管理
    friend struct TensorTape;  // 内部建图访问(见 autograd.hpp; 实现细节)
    friend struct CpuLayout;
};

// ---------------------------------------------------------------- Activator
// 命名静态方法: 调用处与论文同构, 编译期分发; 新激活 = 加一个方法。

class ZNN_API Activator {
public:
    static Tensor relu   (const Tensor& x);
    static Tensor gelu   (const Tensor& x);
    static Tensor sigmoid(const Tensor& x);
    static Tensor tanh   (const Tensor& x);
    static Tensor silu   (const Tensor& x);
    // 泄漏整流: y = x>0 ? x : slope·x(Real-ESRGAN/DeblurGAN 系激活)
    static Tensor leaky_relu(const Tensor& x, float slope = 0.01f);
    // 参数整流: leaky 的逐通道对称件, slope 元素数 = x 通道数(dim 1)
    static Tensor prelu(const Tensor& x, const Tensor& slope);
    static Tensor softmax(const Tensor& x, int64_t dim = -1);
};

// ---------------------------------------------------------------- Loss
// 损失函数返回标量张量。

class ZNN_API Loss {
public:
    // 交叉熵 = softmax + 负对数似然(分类标准损失); targets: I64 标签
    static Tensor cross_entropy(const Tensor& logits, const Tensor& targets);
    // 均方误差(回归标准损失)
    static Tensor mse          (const Tensor& pred,   const Tensor& target);
};

// ---------------------------------------------------------------- Layer
// 虚接口 + 工厂。自定义层: 继承 Layer 实现 forward 即可直接使用, 无需注册。

class ZNN_API Layer {
public:
    // 按类型构造, 必填项缺失/非法抛异常(不返回 nullptr)
    static Layer* create(LayerType type, const LayerParam& param);
    static void   destroy(Layer* layer);       // 允许传 nullptr

    virtual ~Layer() = default;

    virtual Tensor forward(const Tensor& x) = 0;
    // 等价于 silu(forward(x))，允许内置层融合；训练/所有设备语义相同。
    virtual Tensor forward_silu(const Tensor& x) { return Activator::silu(forward(x)); }
    virtual std::vector<Tensor> params() const = 0;   // 本层可训练权重(句柄共享, 供 Optimizer 更新)
    virtual void   train(bool mode = true) = 0;       // BN 统计更新/Dropout 生效与否

    // 显式推理准备；目前 Conv2d 支持，其余层返回 false、保持普通路径。
    // true: 独立复制当前参数，之后 params() 写入不影响快照；再次 true 刷新。
    // false 或 train(true): 释放快照/计划，恢复当前训练参数。
    // 准备后的 forward 要求 grad_enabled(false)，不支持并发使用同一层。
    virtual bool prepare_inference(bool enabled = true) { return false; }

protected:
    Layer() = default;                                 // 仅经 create / 继承构造
};

// ---------------------------------------------------------------- Optimizer

class ZNN_API Optimizer {
public:
    // 从一组 Layer 自动收集参数并构造(常规训练)
    static Optimizer* create(OptimType type, const std::vector<Layer*>& layers, const OptimParam& param);
    // 指定参数张量(自定义层 / 仅微调部分参数)
    static Optimizer* create(OptimType type, std::vector<Tensor> params, const OptimParam& param);
    static void destroy(Optimizer* opt);       // 允许传 nullptr

    virtual ~Optimizer() = default;

    virtual void step() = 0;      // 按 .grad() 更新参数
    virtual void clear() = 0;     // 全部参数梯度清零
    // Portable optimizer checkpoint (parameters themselves are saved separately).
    void save_state(const std::string& path) const;
    void load_state(const std::string& path);
    // 修改学习率不重置动量/步数；load_state 恢复保存值，显式覆盖应在加载后调用。
    void set_learning_rate(double lr);
    virtual double learning_rate() const;

    const std::vector<Tensor>& params() const { return params_; }  // 只读检视

protected:
    friend class GradScaler;    // unscale 需直接遍历并修改参数梯度
    Optimizer() = default;
    virtual void update_learning_rate(double lr);
    virtual void export_state(std::vector<Tensor>& tensors, int64_t& step,
                              OptimParam& param, int& kind) const;
    virtual void import_state(const std::vector<Tensor>& tensors, int64_t step,
                              const OptimParam& param, int kind);
    std::vector<Tensor> params_;  // 句柄共享(各实现共用, 见 optim.hpp)
};

// ---------------------------------------------------------------- GradScaler
// FP16 混合精度训练的动态损失缩放(PyTorch AMP 等价物)
// 动机: FP16 尾数 10 位, 反传梯度绝对值小(典型 1e-3~1e-6)时在
// GEMM 入口的 FP16 转换处下溢丢失 → loss 先乘 scale 放大梯度,
// 优化器步进前再除回; 梯度出现 inf/nan 时跳过该步并收缩 scale。
// 用法:
//   GradScaler scaler;
//   for (...) {
//       Tensor loss = scaler.scale(model_loss);   // 建图内 ×s
//       loss.backward();
//       if (scaler.unscale(*opt)) opt->step();    // false = 梯度含 inf/nan, 跳步
//       scaler.update();                          // 动态调整 s(成功渐增/失败减半)
//   }
class ZNN_API GradScaler {
public:
    explicit GradScaler(float init_scale = 65536.f, int growth_interval = 2000);

    Tensor scale(const Tensor& loss) const;   // 返回 loss × s(已建图)
    bool   unscale(Optimizer& opt);           // 各参数梯度 ×(1/s) 并查有限性
    void   update();                          // 依据上次 unscale 结果调整 s
    float  scale_factor() const { return scale_; }

private:
    float scale_;
    const int growth_interval_;
    int  good_steps_ = 0;
    bool last_finite_ = true;
};

} // namespace znn
