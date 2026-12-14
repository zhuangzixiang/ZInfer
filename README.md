# ZInfer
learn to fullfill my own infer framework

## 环境开关（ZNN_\*）

全部为开发/诊断用途，**运行时不设置任何开关即默认行为**；关闭时零开销（一次性解析并缓存）。
按分类列出（ZModelKit 仓库当前没有任何环境开关）。

### 测试 / 对拍（5 个，测试门禁依赖，不可删）

| 开关 | 用途 |
|---|---|
| `ZNN_FORCE_REF` | 强制所有算子走朴素参考内核（同二进制公平 A/B 的基准侧） |
| `ZNN_STRICT_NATIVE` | GPU 算子无原生内核而降级 CPU 时直接抛错（ztestkit 全原生铁律验证；ModelKit `tests/bench/gates.sh` 全量在用） |
| `ZNN_NO_ONEDNN` | 禁用 oneDNN：空串 = 全禁；逗号列表 = 按家族禁（ztestkit 的 oneDNN 路径断言也在用） |
| `ZNN_TEST_TMPDIR` | ztestkit 临时文件目录（save_state 等用例） |
| `ZNN_ONEDNN_LIBRARY` | 非 Windows 显式指定 dnnl 共享库路径（部署环境找不到默认名时） |

### 诊断（8 个，关闭时零开销，保留）

| 开关 | 用途 |
|---|---|
| `ZNN_VK_VALIDATE` | 启用 Vulkan 校验层（需本机装 SDK；缺层则静默无效） |
| `ZNN_VK_PROFILE` | 首帧归因：缓冲创建/映射、管线编译计时，退出打印汇总 |
| `ZNN_VK_TIMING_FILE` | 每次 flush 的 提交/等待/清理 计时 CSV（主机/GPU 分解口径） |
| `ZNN_VK_DIAGNOSTICS` | 着色器/管线创建的逐次结果打印 |
| `ZNN_ONEDNN_DIAGNOSTICS` | oneDNN 库加载/符号/引擎创建诊断（含实际加载路径） |
| `ZNN_TRACE_BW` | 反向传播轨迹打印（autograd 调试） |
| `ZNN_PROFILE_FILE` | 算子级计时 CSV（device;op;shapes 粒度；小模型有约 1.4× 开销） |
| `ZNN_METAL_PROFILE` | Metal 计时/MetalKit 上下文标记（配套逐提交 flush） |

### 优化对照（7 个，BENCH.md 各优化块的 A/B 开关；建议烧机一版后删除）

| 开关 | 用途 |
|---|---|
| `ZNN_VK_CONV_TILE` | 空间卷积分块核：`0` 强制朴素核；`TMxTN` 固定分块（BENCH [VK-2]） |
| `ZNN_VK_GEMM_TILE` | GEMM 分块核：`0` 强制通用核；`TMxTN` 固定分块（BENCH [VK-3]） |
| `ZNN_VK_SOFTMAX_T` | softmax 每行线程数：`1` 即旧算法（BENCH [VK-4]） |
| `ZNN_VK_SEG_US` | 分段提交调度：`<首段长>[,<段长上限>]` 微秒；`0` = 帧末一次提交（改前行为，BENCH [VK-5]） |
| `ZNN_NO_CONV_PREPACK` | 关闭推理期卷积权重预打包（BENCH [D1]） |
| `ZNN_CPU_DEPTHWISE_NATIVE` | ARM 强制走自研深度卷积核（默认按实测交叉点路由；x86 无效） |
| `ZNN_CPU_DEPTHWISE_TILE` / `ZNN_CPU_DEPTHWISE_OFF` | 深度卷积核的瓦片模式 / 整体关闭（同上，实验对照遗留） |

### 资源 / 调优旋钮（6 个，默认值已按实测设定，可内置）

| 开关 | 用途 | 默认 |
|---|---|---|
| `ZNN_CONV_PREPACK_MB` | 卷积权重预打包的内存预算（MB） | 128 |
| `ZNN_CPU_GRAIN` | OMP 并行粒度（元素数/粒度=任务数） | 32768 |
| `ZNN_VK_SLAB_MB` | Vulkan 大块内存子分配（slab）大小 | 关 |
| `ZNN_VK_CACHE` | 管线磁盘缓存路径；`0` 关闭 | 系统 temp 下按设备命名 |
| `ZNN_VK_LOCAL` | `0` 强制分配进系统内存（BAR 显存对照诊断） | 本地显存 |
| `ZNN_VK_EAGER` | 逐算子提交并等待（对拍/调试；等价关闭延迟提交） | 关 |

### Metal 路由 / 实验（8 个，仅 Mac 构建生效，同二进制 A/B 用）

| 开关 | 用途 |
|---|---|
| `ZNN_METAL_CONV` | 卷积路由策略：`auto`/`simd`/`simd_auto`/`hybrid`…（缺省按形状自动） |
| `ZNN_METAL_DIRECT_CONV` | 关闭通道瓦片路径，强制直接卷积（深度卷积/小组数） |
| `ZNN_METAL_NARROW_OFF` | 关闭窄输出（每组输出通道 = 8）专用核 |
| `ZNN_METAL_GRAPH` | MPSGraph 卷积：**默认按形状路由**(大空间/深层大 K)，`0` 退回自定义核（对照） |
| `ZNN_METAL_MPS` | GEMM 走 MPSMatrixKernel（实验， 默认关） |
| `ZNN_METAL_MPS_CONV` | im2col+MPS GEMM 卷积：**默认按形状路由**(小输入且 K<1536)，`0` 退回（对照） |
| `ZNN_METAL_POOL_MB` | Metal 缓冲池预算（MB，默认 256） |
| `ZNN_METAL_EAGER` | 逐算子 flush（对拍/调试） |
