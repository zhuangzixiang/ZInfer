# 显式推理准备：权重快照与卷积执行计划

## 适用范围

`Layer::prepare_inference()` 是显式、可撤销的推理准备入口。目前只有内置 Conv2d 支持并返回 `true`；其他层默认返回 `false`，仍走普通执行路径。这不是完整模型冻结、计算图捕获或跨算子布局传播。

CPU/CUDA/Vulkan/Metal 使用同一份快照生命周期规则。当前只有 CPU oneDNN 实现了权重预打包；GPU 继续调用各自原生卷积。Metal 本轮没有可用实机，不宣称编译或运行验收通过。

## 最小使用方式

```cpp
// layer 已创建，且其 params() 已加载训练权重。
znn::Runtime::set_grad_enabled(false);
layer->train(false);
bool supported = layer->prepare_inference();
auto y = layer->forward(x);

// 修改原参数后，主动刷新；不刷新则继续使用旧快照。
layer->prepare_inference();

// 恢复普通推理：使用当前 params()，不保留快照。
layer->prepare_inference(false);

// 恢复训练：train(true) 同样释放快照和计划。
layer->train(true);
znn::Runtime::set_grad_enabled(true);
```

公共虚接口有扩展，DLL、头文件及使用方必须一起重新构建。不要用旧头文件编译的自定义 Layer 子类搭配新 DLL。

## 为什么不直接按权重地址缓存

`Tensor::data()` 允许写入；`params()` 返回共享存储的参数句柄，优化器也会原地更新。地址不变不代表内容不变，`requires_grad(false)` 也不代表不可修改。

准备时，卷积层将权重和偏置深拷贝到私有 `InferenceState`，脱离计算图。快照 Tensor 不对外返回，`params()` 仍返回原训练参数。于是：

| 操作 | 快照与计划的行为 |
|---|---|
| 外部修改 `params()` 或优化器更新原参数 | 已准备的推理仍使用旧快照 |
| 再次 `prepare_inference(true)` | 从当前参数创建新快照，释放旧计划 |
| `prepare_inference(false)` 或 `train(true)` | 释放快照和计划，恢复普通路径 |
| `train(false)` | 只切换模式，不隐式冻结或刷新参数 |
| 输入空间尺寸变化 | 复用本层最多 8 个形状计划，超出时按 LRU 释放最久未用计划 |
| 输入设备变化 | 迁移快照，释放 CPU 计划；迁回 CPU 时重新准备 |
| 准备后启用求导再 forward | 明确抛错，避免静默丢失参数梯度 |
| oneDNN 不可用、布局不支持、预打包关闭 | 使用相同快照走已有普通内核路径 |

同一层不支持并发调用。推理实例与训练实例应分开管理；刷新快照、迁移设备和 forward 之间也需要调用方串行化。

## 按调用顺序读源码

1. `include/znn.hpp`：`Layer::prepare_inference`，阅读公开契约。
2. `src/layers/conv2d.cpp`：`InferenceState` 只负责快照、设备迁移和后端计划所有权；`params()` 不泄漏快照。
3. `src/operator.hpp`：内部 `PreparedKernel` 接口，返回 `false` 即使用已有内核。它为以后其他算子的执行计划预留统一入口。
4. `src/op_dispatcher.cpp`：仍由派发器统一完成校验、视图处理、形状推导、输出分配与 profiling；准备路径没有另写一套形状公式。`ZNN_FORCE_REF` 仍优先使用参考路径。
5. `src/backends/onednn/onednn.cpp`：`PreparedConv2d` 复用已有 `ConvPlan`，只把权重内部缓冲改为常驻。首次重排，后续复用；输入和输出仍按需要重排。

没有全局的“当前快照”变量，也不通过裸指针识别可缓存权重。执行计划属于层实例，生命周期从对象所有权即可看清。

## 内存和收益边界

每层最多保留 8 个形状计划。所有预打包层共享进程级 64 MiB 的打包权重额度，按真实内部权重字节记账，销毁计划即归还额度；额度不足时使用普通权重重排。私有权重快照另占活跃内存。CPU Tensor 与 oneDNN 临时缓冲共用默认 256 MiB 空闲池，激活和 scratchpad 不按层永久保留。活跃张量与 oneDNN 自身 JIT 缓存不计入空闲池预算。

共享检测头在三种尺度、两种输入分辨率之间切换可命中已有计划；超过 8 种形状仍会发生合理淘汰。`Runtime::cpu_plan_stats()` 可核验计划命中/重建、打包权重字节与重排次数。

`ZNN_NO_ONEDNN=conv_prepack` 用于关闭预打包做对照，但快照语义仍然生效。真正恢复可变参数普通执行应调用 `prepare_inference(false)`。

CPU no-grad FP32 还会在兼容算子之间传播 NHWC 内部布局，视图/公开数据指针/不兼容算子处才材料化。该优化独立于权重预打包：普通推理同样生效。详见 [本轮实现与测量](OPTIMIZATION_PHASE5_20261026.md)。

## UniFP 的接入

`Module::prepare_inference()` 递归调用各层，返回支持准备的层数；其返回值不能解释成全部模型参数均已冻结。benchmark 使用 `UNIFP_PREPARE_CONV=1` 开启，也可以向 `scripts/bench_rgb.ps1` 传 `-PreparedConv`。默认仍为普通路径。

权重加载完成后再准备；改变权重后显式刷新。该接入只调用 ZNN 公共接口，没有在 UniFP 实现预打包或算子数值绕行。
