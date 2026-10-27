# 第四阶段：显式卷积快照与 CPU 权重预打包

## 结论

本批完成卷积层的独立权重快照和实例所有的 CPU 执行计划，约 200 行新增实现/测试即可建立明确的生命周期。CPU 首轮小幅改善，但复测有波动且内存增加，因此保持显式可选，不默认启用；不是完整计算图执行计划或跨算子布局优化的完成版。

学习与接口说明见 [推理准备](INFERENCE_PREPARATION.md)。UniFP 仅递归调用 ZNN 公共接口，预打包及正确性处理都位于 ZNN。

## 任务清单

| 状态 | 任务 | 结果 |
|---|---|---|
| 完成 | 提交推送第三阶段第一批 | ZNN `c004532`；ZModelKit/UniFP `066906e`；UniFP 本地 `8c3cacc` |
| 完成 | 显式准备与撤销接口 | `Layer::prepare_inference`，目前内置 Conv2d 支持；其他层返回 false |
| 完成 | 私有独立权重/偏置快照 | 外部参数更新不改变已有快照，显式刷新读取新参数；训练恢复销毁快照 |
| 完成 | 通用派发器准备入口 | 校验、形状推导、分配、视图处理和 profiling 仍由原派发器负责 |
| 完成 | CPU 权重预打包 | 每层保留最近一个形状计划，权重内部格式首次重排后复用，形状/设备变化释放旧计划 |
| 完成 | 三配置回归 | 默认、`conv_prepack` 关闭、oneDNN 卷积关闭各 567 项通过 |
| 完成 | 恢复训练正确性 | CPU/CUDA/Vulkan 的分组/深度卷积权重与偏置梯度对手工求和，不仅检查有限值 |
| 完成 | 实际模型数值验证 | 普通/准备模式，三个后端、四输出最大绝对差均为 0 |
| 完成 | UniFP 可选接入 | 76 个卷积层支持；benchmark 环境变量或脚本 `-PreparedConv` 开启，默认关闭 |
| 完成 | CPU 内存观测 | 本次普通/准备模式进程峰值工作集约 185.48/216.88 MiB，增加约 31.40 MiB |
| 未完成 | 全模型快照、跨算子布局、融合、图重放 | 本批只覆盖卷积快照和单算子计划 |
| 未完成 | GPU 专用预打包/常驻低精度 | GPU 共用快照语义，当前仍执行原生已有卷积 |
| 未完成 | Metal 实机 | 没有 Apple 硬件；不宣称已通过 |

输出独立保存在 `build/optimization_phase4/`：`tests*.log`、`ordinary_*`、`prepared_*`、`repeat_*`、`verbose_*`、`parity.json`、`manifest.json` 和脚本验收目录。权重 SHA256 保持 `A1D7F65280175D7F4DDECBD188E36E78A45385CF881D2E22CB6AF205B64D1BB2`。

## 首轮性能

CPU 内存 RGB24，1080×1273，stride=3240，640，FP32，8 CPU 线程，5 次预热+100 次测量。两个模式使用同一新 DLL，依次串行测试；不计加载和图像解码，包含 CPU 输出。测试期间不并发构建或跑回归。

| 后端 | 普通均值 ms | 准备均值 ms | 普通 P99 ms | 准备 P99 ms |
|---|---:|---:|---:|---:|
| CPU | 192.878 | 187.314 | 216.091 | 203.714 |
| CUDA | 11.684 | 11.610 | 14.415 | 13.960 |
| Vulkan | 25.874 | 25.599 | 28.317 | 27.650 |

CPU 首轮约改善 2.9%。GPU 没有新增 kernel 优化，这些小幅变化不能归因于加速。四输出原始张量对拍最大差为 0，见 `parity.json`。

## 重复测量不支持夸大收益

每次独立进程，5 次预热、60 次测量；第一/三轮先准备模式，第二轮先普通模式：

| 轮次 | 普通均值 ms | 准备均值 ms |
|---|---:|---:|
| 1 | 201.739 | 191.700 |
| 2 | 223.734 | 209.180 |
| 3 | 217.939 | 223.665 |

绝对耗时明显漂移，第三轮准备模式更慢；原因未确定。没有证据把本次结果描述为稳定 5% 或更大加速。保留所有样本，不用最好一次替代整体结论。

oneDNN verbose 的独立诊断运行包含 5 次预热+2 次测量：普通/准备模式的 reorder 执行次数分别为 1799/1373，总耗时约 283.68/274.73 ms。它确认部分重排被消除，但不是纯稳态每帧指标，也不能直接换算端到端收益。输入/输出激活重排仍然存在；多尺度共享卷积会使单形状计划反复重建。

## 复现

头文件/虚接口变化后需完整重建 ZNN 和消费者，当前 Windows CMake 增量构建曾遗漏头文件依赖，导致旧对象链接失败；本次已 clean-first 重建解决。后续独立修复构建依赖，不以保留旧对象作为兼容方案。

```powershell
# 在 VS x64 开发者环境、ZInfer 根目录运行
cmake --build build-dll --target znn ztestkit --clean-first
cmake --build ../UniFP/build --target unifp_bench unifp_train unifp_eval unifp_infer --clean-first

# 普通模式
../UniFP/scripts/bench_rgb.ps1 -Weights ../UniFP/runs/ftk/abs_12000.ufp `
  -Rgb build/perf_audit_20261026/input.rgb -Width 1080 -Height 1273 -Stride 3240 `
  -Output build/optimization_phase4/recheck_ordinary -Iterations 100 -Sizes 640

# 准备模式，输出目录必须是新目录
../UniFP/scripts/bench_rgb.ps1 -Weights ../UniFP/runs/ftk/abs_12000.ufp `
  -Rgb build/perf_audit_20261026/input.rgb -Width 1080 -Height 1273 -Stride 3240 `
  -Output build/optimization_phase4/recheck_prepared -Iterations 100 -Sizes 640 -PreparedConv
```

## 下一步

1. 以激活布局转换为主要目标，设计最小卷积→归一化/激活连续执行路径；保持公共 Tensor 的 NCHW 语义。
2. 在明确总预算后评估少量形状计划复用，避免共享检测头每个尺度都重新打包；不无上限缓存激活。
3. GPU 在相同显式生命周期基础上实现常驻低精度或图重放；当前不能通过打开 FP16 开关替代这项工作。

本轮未继续长训练，未重复完整数据集精度评估，未宣称修复 Vulkan 历史尾延迟；数据集和已有训练权重未修改。
