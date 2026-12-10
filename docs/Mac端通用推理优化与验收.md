# Mac 端通用推理优化与验收

日期：2026-10-27。本批修改 ZNN，不修改 UniFP、权重或数据集。当前交付为待 Mac 实测的优化候选，不能把 Windows 回归通过当作 Metal 性能验收。

## 基线

实际 Mac 为 Apple M4（10 核 GPU）。上一轮 Metal 正确性通过：464 项框架检查，640/320 四路模型输出误差最大约 1.61e-5。

| 后端 | 640 平均毫秒 | 320 平均毫秒 | 限制 |
|---|---:|---:|---|
| Mac CPU | 1383.832 | 358.367 | 无 oneDNN、无 OpenMP；各仅测 1 帧，不是正式性能验收 |
| Mac Metal | 284.218 | 55.352 | 各 100 帧；640 最大 2045.026 毫秒 |
| Windows CPU | 69.396 | 18.243 | i5-14600KF、oneDNN、8 线程；历史正式验收 |

## 五项工作与状态

| 工作 | 本批实现 | 验证状态 |
|---|---|---|
| CPU 加速依赖 | Mac 默认启用可关闭的 OpenMP；脚本构建 oneDNN 3.13.4 动态库；显式指定库路径和加载诊断；正式测速拒绝 oneDNN 不可用 | Windows 构建通过；Mac 依赖构建、加速效果待验证 |
| 性能追踪 | 可选逐命令 GPU 时间、提交等待时间、申请/复用次数、池容量 CSV；内核标签；按内核汇总 | 脚本语法及汇总工具本机验证；GPU 时间需 Mac |
| 卷积和 GEMM | 通用隐式 GEMM 卷积 16×16 分块，无 im2col 大张量；覆盖批次、分组、步幅、膨胀和尾部；小分组保留直接卷积；矩阵乘法由 8×8 改为 16×16 分块 | 新增边界测试，CPU/CUDA/Vulkan 通过；Metal 数值及速度待验证 |
| 内存和同步 | 默认 256 MiB 总预算池；GPU 完成前隔离释放块；匹配容量复用；清零使用 GPU blit，非四字节长度保留安全路径；明确自动释放作用域 | 本机源码审查；默认/禁池及模型连续运行需 Mac |
| 融合与布局、低精度评估 | Metal 无梯度 F32 LayerNorm+仿射+SiLU 融合；末维和空间归一化均支持；训练保留组合求导。卷积直接生产 NCHW，避免引入布局转换或 im2col 中间量 | 融合两种轴新增测试；Metal 待验收。原生 FP16 常驻仍未实现，不能宣称五项全部性能验收完成 |

分块不保证所有形状更快，因此保留 ZNN 后端内部的直接卷积对照，不让 UniFP 承担选择或规避逻辑。当前参考开关只关闭分块卷积与缓冲池，仍使用新版 GEMM 和融合；它不是整个旧版二进制。

## Windows 优化在 Mac 的对应情况

| 已有优化 | Mac 接入方式 |
|---|---|
| CPU 全局临时内存池、256 MiB 总预算 | 已是平台通用 C++，无需重写 |
| oneDNN 权重预打包、计划缓存和多尺度复用 | 沿用共享实现；本批补齐 Mac 运行库，实际命中由日志确认 |
| CPU 内部 NHWC 布局贯通、边界材料化 | 沿用共享实现；在 Mac oneDNN 确实启用后测试，不保证 ARM 内核与 x86 性能相同 |
| CPU LayerNorm+SiLU SIMD 融合 | 沿用 Eigen 共享实现，Mac 启用线程支持；不复制 x86 指令 |
| 连续拼接、视图、RGB 输入、完整四路输出回读 | 原实现已可用于 Mac，验收保持同口径 |
| CUDA/Vulkan 原生内核、命令和内存模型 | 不能复制 API；本批在 Metal 实现对应的分块、融合、池化和批提交机制 |

## Mac 操作

将 `UniFP_Mac_optimization_20261027.zip` 放到 Downloads，然后运行：

```bash
cd "$HOME/Downloads/UniFP_Metal_acceptance_20261026_v2"
unzip -o "$HOME/Downloads/UniFP_Mac_optimization_20261027.zip" -d .
cd ZInfer
bash tools/regress_metal.sh \
  ../UniFP ../assets/abs_12000.ufp ../assets/input.rgb \
  1080 1273 3240
```

前提：已有 Xcode 命令行工具、CMake、Python 3、Homebrew。脚本缺少 libomp 时会通过 Homebrew 安装；oneDNN 从官方固定版本源码构建，安装在本次输出目录，不覆盖系统 oneDNN。需要联网。每次使用新目录，避免混用旧库。

默认 CPU、Metal 和 Metal 对照各预热 5 帧、测量 100 帧，包含完整 RGB 调用。初次 oneDNN 源码构建可能明显增加等待时间。所有输出保存在新的 `build/metal-regression-时间戳/`。

## 文件与判读

- `cpu_dependencies.log`：oneDNN 构建、安装及依赖。
- `ztestkit.log`：默认优化路径的完整测试，必须出现 dev=2 和 ALL GREEN。
- `ztestkit_reference.log`：禁用 Metal 池及分块卷积后的测试。
- `640/`、`320/` 中 `cpu.log`、`cpu.frames.csv`：CPU 100 帧；oneDNN 不可用则脚本失败。
- `metal.log`、`metal.frames.csv`：正常批提交的正式性能。
- `reference.log`：关闭缓冲池及分块卷积的同版对照。
- `parity.json`：CPU 与 Metal 对拍；`reference_parity.json`：Metal 两路径对拍。
- `kernels.csv`、`kernels.summary.json`：独立诊断进程的内核 GPU 时间及内存计数。
- `STATUS.txt`：最终状态或失败阶段。PASS 表示正确性与测试流程完成，不代表达到 30 FPS。

诊断模式会逐命令等待 GPU，从而改变并发及内存复用行为；统计包含进程初始化、预热和 3 帧测量。不可直接用该进程总耗时替代正式测速，也不可把其内存计数当作普通批提交的计数。

## 控制项

| 控制项 | 用途 |
|---|---|
| `ZNN_ONEDNN_LIBRARY` | 指定 Mac/Linux oneDNN 动态库文件 |
| `ZNN_ONEDNN_DIAGNOSTICS=1` | 输出动态库、符号和 CPU engine 初始化状态 |
| `ZNN_APPLE_OPENMP=OFF`（CMake） | 显式构建无线程回退对照，正式验收不使用 |
| `ZNN_METAL_POOL_MB` | 池总预算，默认 256，0 禁用，上限 4096 MiB；不限制活跃张量 |
| `ZNN_METAL_DIRECT_CONV=1` | 关闭新分块卷积，验证实现与收益 |
| `ZNN_METAL_PROFILE=文件路径` | 诊断模式，影响执行时序，正式测速禁用 |
| `METAL_TEST_ITERATIONS` | 正式测速帧数，默认 100 |
| `METAL_TEST_THREADS` | CPU 线程数，默认 8 |

池复用按命令完成序号判定，宁可暂不复用，也不让 CPU 写入 GPU 尚在读写的内存；仍沿用原后端的单队列执行模型，未新增多线程并发调用保证。

## 验证记录与未完成项

- [x] Windows 编译 znn、ztestkit。
- [x] CPU/CUDA/Vulkan 719 项检查通过，包括新增卷积边界和融合轴测试。
- [x] Shell 脚本语法检查、Git 空白检查。
- [ ] Mac Objective-C++ 与 Metal shader 编译、所有新路径数值回归。
- [ ] Mac oneDNN 真正启用及 CPU 线程利用率、计划命中验证。
- [ ] Mac 640/320 正式测速与对照；确认 640 长帧是否消失。
- [ ] 根据内核时间选择进一步卷积算法；当前不能承诺固定倍数收益。
- [ ] 原生 FP16 常驻：需统一张量/权重精度、算子支持及输出精度验收；本批保持 FP32，不用逐层转换冒充低精度优化。

下一步必须依据 Mac 回传数据继续判断：分块路径若变慢，应调整形状选择或算法；CPU 若 oneDNN 可用但仍慢，应检查实际原语实现、布局和并行度，不能只看 available 标志。优化工作尚未达到全后端性能验收闭环。


## 下一轮逐算子链路采集

新增 tools/profile_macos_chain.sh，在已验收目录上增量构建 ZNN，沿用已有 benchmark。使用前设置 METAL_CPU_DEPS_DIR 指向已经修复的 oneDNN 目录。

- CPU：640/320 × 1/4/8 线程 × 普通/预打包，正式各 100 帧，并与已验收四输出对拍。
- Metal：640/320 正式各 300 帧；另开诊断进程采集内核。
- 每种配置生成 benchmark.log、frames.csv、operators.csv、operators.csv.events.csv；CPU diagnostic.log 包含 oneDNN 原语实现与重排时间，Metal kernels.csv 关联调用序号、算子和输入形状。
- events 中 host_ms 含嵌套调用，不能直接全部相加；parent 字段用于去重。GPU 正式 host 时间不是纯 GPU 时间，诊断模式逐内核同步改变执行时序。
- 诊断包含初始化和 5 次预热，不直接除以 3 作为每帧时间。相同算子与形状可反复出现，必须按序号分析调用序列。
- 当前仍未细分所有 CPU 内存分配/析构、Metal 编码前的主机工作以及前后处理内部循环；逐算子归因后若残差显著，继续增加针对性计时。不能将未计入 GPU 内核时间的部分一概叫作调度开销。
- Windows 对齐目标暂以 CPU 69.396/18.243 ms、历史 CUDA 11.438/6.096 ms 为参考；需要统一版本、多图输入与统计口径再作正式跨机器验收。用户目标是 Mac CPU 达到或超过 Windows CPU、Metal 超过 Vulkan并达到 CUDA；这仍是待验证目标。


## 2026-10-27：逐算子热点优化实施记录

### 基线与本批改动

基线为 `build/mac-chain-20261027-153100`。正式 RGB 调用耗时如下，图像解码不计入：

| 后端 | 640 平均耗时 | 320 平均耗时 |
|---|---:|---:|
| CPU 8 线程、预打包 | 314.727 ms | 85.705 ms |
| Metal | 140.705 ms | 39.762 ms |

逐算子诊断另起进程，Metal 逐内核同步，不能将诊断耗时直接减去作为正式收益。

| 状态 | 优化项 | 实施内容 | 验收重点 |
|---|---|---|---|
| 已实现，待 Mac 验收 | Metal cat/stack | 连续输入使用 GPU 块复制；切片和转置走已有步长复制内核，移除主机逐元素拼接 | 所有轴、偏移、非连续视图及四输出对拍 |
| 已实现，Windows 回归通过 | CPU 通道缩放 | NCHW 通道/标量广播使用 Eigen 向量化及 OpenMP，避免逐元素通用多维索引 | 两种操作数顺序、批次广播、梯度 |
| 已实现，Windows 回归通过 | CPU NHWC 广播 | 连续通道块的加法/乘法向量化，保留普通布局第二输入的正确索引 | 布局贯通、融合及训练回归 |
| 已实现，待 Mac 构建验收 | ARM GEMM | oneDNN 构建启用其现有 ACCELERATE BLAS 选项，显式寻找 SDK 头文件并校验动态依赖 | 独立 exp 探针、框架回归、模型对拍、线程扫描 |
| 已实现，待 Mac 验收 | Metal GEMM/卷积 | 32×32 输出块、16×16 线程，每线程四个累加器，复用输入及权重；保留直接卷积对照 | 分组、批次、尾块、步长、膨胀、速度是否退化 |

Windows 当前 CPU/CUDA/Vulkan 共 809 项检查通过，日志 `build/mac_hotspots/tests.log`。Windows 无法编译和运行 Metal shader，本批尚无新的 Mac 速度结论。

Accelerate 是 oneDNN 源码提供的可选 BLAS 接入；其 os_blas.hpp 将外部 BLAS 描述为调试用途，不能仅凭构建成功当成上游生产保证。这里作为待验收性能路径，必须完成正确性与模型测试。可用 `ZNN_MAC_BLAS_VENDOR=NONE` 在另一依赖目录构建原有路径对照；不静默回退。即使 verbose 仍显示 gemm:ref，也可能已通过其 GEMM 接口调用外部 BLAS，应结合构建配置与动态依赖判断。Accelerate 内部线程与 OpenMP 不一定一一对应。

### Mac 一次执行顺序

将最新压缩包放入 Downloads，然后执行（保留已通过的目录作对照）：

```bash
cd "$HOME/Downloads/UniFP_Metal_acceptance_20261026_v2"
unzip -o "$HOME/Downloads/UniFP_Mac_optimization_20261027.zip" -d .
cd ZInfer
export METAL_CPU_DEPS_DIR="$PWD/build/metal-regression-20261027-133134/cpu-deps"
export ZNN_MAC_BLAS_VENDOR=ACCELERATE
unset ZNN_ONEDNN_LIBRARY
bash tools/build_macos_cpu.sh "$METAL_CPU_DEPS_DIR" && bash tools/probe_onednn_exp.sh "$METAL_CPU_DEPS_DIR" && bash tools/profile_macos_chain.sh "$PWD/build/metal-regression-20261027-145852"
```

注意：本次会重建已有依赖目录中的 oneDNN。已经修复的指数补丁会继续应用；数据集、权重不变。脚本用 `&&` 串接，构建或独立指数验证失败即停止。链路脚本也会在框架测试、模型对拍失败时停止。

回传新的 `build/mac-chain-时间戳`，以及依赖目录的 `blas-config.txt`、`installed.sha256`。比较 640/320 正式均值、P99、最大值与 CPU 线程扫描；再看逐算子热点是否转移。特别关注小输出通道卷积：较大 tile 可能增加无效线程，不能先验保证所有形状都加速。

### 尚未完成的验收与后续条件

- [x] 热点代码实现与跨 Windows 后端回归。
- [ ] M4 构建、Metal 数值回归和全部模型输出对拍。
- [ ] M4 640/320 新旧版本正式性能比较及逐节点归因。
- [ ] 如果分块内核存在形状退化，按实测调整形状选择。
- [ ] 达到用户要求的跨平台性能目标；当前没有证据说明已经达到。

本批未实现 SIMD-group 矩阵指令、MPS 卷积或 FP16 常驻，也未用诊断中的同步时间推断普通运行的调度收益。若当前改动后仍由卷积主导，应继续根据 M4 新数据选择下一种内核，而非宣称所有性能空间已解决。


### Accelerate 未生效：旧缓存覆盖兼容选项（已修复脚本）

现象：安装成功，`otool -L` 只列 libomp、libc++、libSystem；随后直接返回提示符，没有探针和链路结果。

原因：oneDNN 3.13.4 的 `cmake/options.cmake` 中 `onednn_option()` 仅在 ONEDNN_ 选项未定义时读取旧 DNNL_ 参数。复用此前构建目录时，缓存的 `ONEDNN_BLAS_VENDOR=NONE` 优先于新传入的 `DNNL_BLAS_VENDOR=ACCELERATE`，并将后者重新设为 NONE。上一版脚本末尾的依赖检查返回非零，`&&` 正确阻止后续验收，但没有说明退出原因。

修复：构建脚本所有 oneDNN 选项统一改为 ONEDNN_ 正式名称；编译前核验缓存中的 BLAS_VENDOR；安装后仍检查 Accelerate 动态依赖，失败时明确输出错误。新增 ERR 提示行号、命令及退出码。不需要删除构建目录，重新运行更新后的脚本即可覆盖旧选项并触发必要重编译。

本地使用上游真实 `onednn_option()` 做 CMake 脚本验证，已复现旧名称被 NONE 覆盖、确认正式名称可以切换为 ACCELERATE；Shell 语法通过。Mac 链接及性能仍待实机验证。配置阶段应看到 `ONEDNN_BLAS_VENDOR: ACCELERATE`，安装依赖中应出现 Accelerate framework。


### Accelerate 与新 Apple SDK 的 BF16 同名类型冲突

启用 Accelerate 后，`src/common/gemm.cpp` 的 BF16 GEMM 定义编译报 `bfloat16_t is ambiguous`。包含链是 `cpu/gemm/gemm.hpp` → `os_blas.hpp` → `Accelerate.h`，Apple Clang 的 `arm_bf16.h` 引入全局 `bfloat16_t`；oneDNN 同时定义 `dnnl::impl::bfloat16_t`。common/gemm.cpp 在全局使用 `using namespace dnnl::impl`，未限定的 BF16 名称因此有两个候选。这是依赖源码与 SDK 的兼容问题，尚未进入数值测试。

补丁脚本现将该文件普通 BF16 GEMM 和 threadpool BF16 GEMM 两个函数的 A/B 参数，共四处类型引用限定为 `dnnl::impl::bfloat16_t`。保持原有 oneDNN 类型、布局、函数符号与计算逻辑，不修改 Apple 头文件，不关闭 Accelerate。扫描包含 GEMM 且使用该全局 namespace directive 的源码，当前此类 BF16 冲突集中在该文件；不能据此保证完整 Mac 构建再无其他 SDK 兼容问题。

本地验证：补丁首次应用成功，重复执行无变化；先前 ASIMD/常量表修复仍保留。更新验收包后重新运行原构建、探针、链路命令即可，构建脚本会自动应用补丁，无需清空目录。完整 Apple SDK 编译仍需 Mac 实机验证。


## 第二轮热点优化：深度卷积、布局与线程策略

以 `mac-chain-20261027-164118` 为已验证性能基线。此轮尚无 M4 性能结果，不能宣称达到 CUDA 或实时目标。

### 代码实施

| 项目 | 实施 | 范围及限制 |
|---|---|---|
| CPU depthwise | NHWC 下按 32 通道累加、按空间位置并行，避免每通道小 GEMM 和 im2col；支持步长、膨胀、padding、批次、通道尾部 | ARM64 默认启用；训练及其他布局仍走原有路径；`ZNN_CPU_DEPTHWISE_OFF=1` 禁用 |
| CPU pooling | oneDNN 池化直接使用 NHWC 输入和输出描述符 | 避免卷积后的 NHWC→NCHW→NHWC 转换；逻辑张量仍是 NCHW |
| CPU LayerNorm | 保留双精度统计，按数据工作量选择 OpenMP team 大小 | 不通过降低统计精度换速度；处理嵌套并行，遵守调用者线程上限 |
| Metal 少通道卷积 | 8×32 输出 tile，16×8 线程，替代 8/10/16 输出通道下大量闲置通道线程 | 可用 `ZNN_METAL_NARROW_OFF=1` 对照旧 32×32 tile；其他形状沿用原有路径 |
| Metal 小矩阵 | M 或 N 小于 16 时用 16×16 单输出/线程 tile | 修复上一轮统一大 tile 导致的 small linear 利用率退化；收益待实测 |

CPU 池化布局改动在本地模型测试中使 activation_reorders 从历史 22 次/帧降为 11 次/帧；不能据此认定所有 materialization 已消除。自适应线程当前作用于新增深度卷积和 LayerNorm，并未接管 oneDNN 或 Accelerate 的线程池。

### Windows 验证与架构分派

CPU/CUDA/Vulkan 929 项检查通过；新增测试包含 7/33 通道 depthwise、两批次、7×7 核、stride=1/2、dilation=1/2 与独立手写参考，池化带 padding 的布局对拍，以及 8/10/16/34 输出通道的卷积边界测试。

Windows 640、8 线程、预打包的 30 帧探索测试中，关闭/开启新 depthwise 的完整调用均值分别为 77.562/92.127 ms。虽然短测不能作为最终性能验收，已足以否决在 x86 上无条件替换专用 oneDNN JIT。因此 x86 默认保留原卷积内核，`ZNN_CPU_DEPTHWISE_NATIVE=1` 仅供显式测试；ARM64 启用候选路径并等待 M4 验收。最终回归显式开启 native 与自适应粒度，确保新代码在 Windows 上仍接受数值测试。

### 线程策略

- `OMP_NUM_THREADS` 是应用设置的 OpenMP 上限，不在库内按输入分辨率全局修改。
- ARM64 的新增区域按默认 `ZNN_CPU_GRAIN=32768` 估计每线程工作量，任务少时减少线程；嵌套 OpenMP 区域只用一个 worker。x86 默认保持固定上限，避免改变既有策略。
- `ZNN_CPU_GRAIN=0` 为固定线程对照；本参数只影响已接入的区域，不代表所有算子。
- 复测使用 `OMP_DYNAMIC=FALSE`、`OMP_MAX_ACTIVE_LEVELS=1`，明确 OpenMP 策略。Accelerate 另有调度，不能把 OMP 上限解释成整个进程实际线程数。
- `VECLIB_MAXIMUM_THREADS=1` 只作为 Accelerate 单线程控制实验，系统实现是否遵守需要结合实测，不应先验认定线程过量就是根因。
- 320 暂以 4 线程普通路径、640 以 8 线程作为已有数据的候选；预打包默认不根据一次均值强行决定，需同时比较 P99。

### Mac 验证命令

覆盖最新包后，已有 oneDNN 不必重建（本轮未修改依赖补丁）。下面仍沿用包含 inputs.json 和可执行程序的验收目录；不要把仅含采样结果的 mac-chain 目录作为参数。

```bash
cd "$HOME/Downloads/UniFP_Metal_acceptance_20261026_v2"
unzip -o "$HOME/Downloads/UniFP_Mac_optimization_20261027.zip" -d .
cd ZInfer
export METAL_CPU_DEPS_DIR="$PWD/build/metal-regression-20261027-133134/cpu-deps"
unset ZNN_ONEDNN_LIBRARY VECLIB_MAXIMUM_THREADS
bash tools/profile_macos_chain.sh "$PWD/build/metal-regression-20261027-145852" && python3 tools/tune_macos_threads.py "$PWD/build/metal-regression-20261027-145852"
```

第一步增量构建 ZNN，更新 UniFP 旁的动态库，做框架及模型对拍、640/320 正式测试和诊断。第二步每配置独立进程，比较 4/8 OpenMP 上限 × 预打包开关 × Accelerate 默认/单线程控制 × 固定/自适应粒度，共 16 配置，每尺寸默认两轮，每轮反转顺序，每配置预热 5 帧、测量 50 帧，所有配置对拍；耗时可能数分钟。输出 `mac-threads-时间戳/线程策略结果.md` 与逐帧 CSV、每配置日志，按各轮均值中位数及最差 P99 比较，不自动写入全局配置。

回传新的 `mac-chain-*` 和 `mac-threads-*` 两个目录。Metal 卷积目前仍为标量 FMA 分块算法，本轮未接入 SIMD-group 矩阵指令/MPS；CUDA 所用优化库与其差异仍大。若新数据仍主要由卷积计算决定，后续应转向矩阵指令或适合的原生卷积实现。GPU 与 CPU 的速度差本身不能证明错误；需要分离算法效率、计算量和实际提交开销。


## 第三轮：回退选择修正与 MPS 原生矩阵候选

### 已完成的代码

1. CPU depthwise：默认仅在输出空间至少 16384 点、可使用至少两名 worker 时尝试 ARM64 native 路径；小图和单线程保留 oneDNN。此阈值来源于已测 80×80 与160×160的差异，是保守候选，不是所有芯片的理论最优。`ZNN_CPU_DEPTHWISE_NATIVE=1` 仍可强制实验，`ZNN_CPU_DEPTHWISE_OFF=1` 禁用。
2. Metal 窄卷积：8行 tile 仅用于每组8输出通道，16通道恢复32行原路径。不是在 UniFP 中针对特定层绕过，而是 ZNN 通用卷积内核调度。
3. CPU LayerNorm：NHWC 统计改为一次读入同时累计和与平方和，仍用 FP64，保留尾部处理；不降低统计精度，实测收益仍待 M4。
4. 原生 MPS GEMM：使用 `MPSMatrixMultiplication`，兼容右矩阵转置、行跨度和 buffer offset，内核按尺寸缓存、最多128项；直接包装已有 Metal buffer，沿用同一个 pending command buffer，不在每个调用后强制提交等待。`ZNN_METAL_MPS=1` 启用，默认仍为已验收的自写内核。
5. MPS 卷积候选：一般卷积在 GPU 上按空间块展开为矩阵，使用上述 MPS GEMM，再 GPU 拷贝到 NCHW 输出。支持 batch/groups/stride/dilation/padding；1×1沿用 GEMM 通路，depthwise保留专用路径。临时 workspace 按16MiB目标预算分块（若单个K向量已超预算，则至少一列），不构造整图 im2col，不长期保留每层激活。`ZNN_METAL_MPS_CONV=1` 开启，与 MPS GEMM 开关共同测试。
6. 对照工具：`compare_macos_native.py` 分别测试 tiled、MPS GEMM、MPS GEMM+一般卷积、推荐 CPU，先跑框架检查，再做640/320各1000帧默认测试、四输出对拍及独立诊断；检查 kernels.csv 中确实存在 mps_gemm / conv_columns，防止只设置开关却未执行。任一步失败即停止并保留日志。

这里的卷积候选是“GPU分块展开＋MPS矩阵乘法”，不是 `MPSCNNConvolution` 或 `MPSGraph` 原生卷积，也未实现 SIMD-group 自写矩阵内核。采用现有 NCHW buffer 可以先获得可比较的原生 GEMM 路径，避免同时引入整网图编译或 texture 布局。展开/拷贝有额外成本，必须比较整网正式时间，不能预设其一定更快。

API 依据：[MPSMatrixMultiplication](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication)、[MPSMatrix](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrix)。MPS 属于 Apple 系统框架，无需安装额外包。

### 线程配置落地与验证范围

`profile_macos_chain.sh` 现在固定 VECLIB_MAXIMUM_THREADS=1，640 使用 ZNN_CPU_GRAIN=32768，320 使用0；仍扫描1/4/8线程和预打包开关，并写出配置。因此与上一轮默认 BLAS 的对比同时含策略变化，需要根据线程复测结果判断。库不在每次模型调用中修改全局线程环境。

本地 CPU/CUDA/Vulkan 共986项检查通过，包含新增矩阵矩形尾部、输入切片、卷积空间超过2048的尾块、batch/group偏移，以及之前的归一化、深度卷积边界。测试时显式强制 native CPU 路径，避免调度阈值使新内核漏测。Windows 无法编译 Objective-C++ 或执行 MPS：新 MPS 接口、shader、整网数值与性能都待 Mac 验收。

一次 Windows 30帧探索对照波动很大（P99约161/162ms），不能用于判断归一化优化收益；正式结论等待 M4 长帧测试，不将该短测作加速证据。

### 一次验收命令

本轮不修改 oneDNN，无需重建依赖。更新包后运行：

```bash
cd "$HOME/Downloads/UniFP_Metal_acceptance_20261026_v2"
unzip -o "$HOME/Downloads/UniFP_Mac_optimization_20261027.zip" -d .
cd ZInfer
export METAL_CPU_DEPS_DIR="$PWD/build/metal-regression-20261027-133134/cpu-deps"
unset ZNN_ONEDNN_LIBRARY VECLIB_MAXIMUM_THREADS
bash tools/profile_macos_chain.sh "$PWD/build/metal-regression-20261027-145852" && python3 tools/compare_macos_native.py "$PWD/build/metal-regression-20261027-145852"
```

回传新的 `mac-chain-*` 与 `mac-native-*`。后者包含各模式独立框架测试、640/320每帧CSV、输出对拍、逐算子与内核诊断、性能对比CSV、库文件SHA256及状态。默认1000帧只是较长单图压力测试，不代表多图输入或长时间应用验收。可通过 NATIVE_TEST_ITERATIONS 增加帧数。

MPS 默认不自动转正；只有框架/模型全部通过、含转换成本的正式测速优于现有路径时，才根据形状选择是否启用。如果 MPS 分块展开仍慢，下一步才据其基线决定接入 MPSGraph 原生卷积或 SIMD-group 内核。当前不能宣称已达到 CUDA 水平。


## 第四轮：通用调度、SIMD-group隐式卷积、缓存与融合

本轮基线为 `mac-native-20261027-182745`，MPS GEMM 640约52ms。以下是代码实现与验收安排，不是已获得25～35ms的性能结论。

### 四项实施及边界

| 项目 | 实现 | 当前边界 |
|---|---|---|
| 通用形状调度 | 新增 ZNN_METAL_CONV=auto；每组输出通道≥64、K≥128、输出空间≥256的非depthwise卷积使用MPS候选，其余保留直接/隐式tile | 基于已有形状收益选定的保守候选，不是逐设备自动调优；没有层号或模型名特例 |
| SIMD-group隐式GEMM | ZNN_METAL_CONV=simd，FP32 SIMD-group矩阵乘加；每组128线程处理32×32输出，4个SIMD group，各维护4个8×8矩阵累加器 | Apple GPU family7+，必须32线程SIMD宽度；无支持时明确报错，测试不静默回退；非depthwise且输出通道≥8才进入 |
| 布局与计划缓存 | SIMD卷积直接读NCHW/OIHW、直接写NCHW，按需读取卷积窗口；线程组暂存6KiB，不创建全局im2col；形状计划LRU256、MPS内核/三份描述符LRU128、MSL library LRU64 | 这是统一NCHW buffer贯通，不是另建NHWC存储或整网图编译器；auto模式选择的旧MPS展开路径仍有转换成本 |
| 融合 | Conv2dLayer的推理forward可融合偏置；forward_silu可融合偏置+SiLU；SIMD路径在最终store中执行epilogue，其他路径复用唯一输出buffer执行一个合并epilogue | 不自动跨任意Tensor调用改写图；现有Conv→LayerNorm→SiLU仍使用已有LN+SiLU融合，未合并成卷积归一化单kernel |

`ZNN_METAL_CONV=simd_auto` 仅将上述较大形状切到SIMD候选，可用于后续缩小范围对照；simd是广覆盖实验，不能据其名字认为所有形状都会更快。现有MPS/普通内核保留作为对照。

缓存只保存形状、参数、算法选择、描述符及编译计划。缓存key包含stride/pad/dilation/groups等；MPS描述符key额外包含lda/ldb/ldc。每次执行重新绑定当前buffer与offset，不把调用者可变权重当作永远不变，也不让每层缓存整张激活。

融合开关为 `ZNN_METAL_FUSION=1`，只在Metal、关闭梯度时启用。消费者使用已有 `Layer::forward_silu()` 即可请求卷积+激活融合；普通 `forward()` 的偏置融合无需修改UniFP。本轮没有修改UniFP源码。打开训练模式仍走原有组合算子和反向规则；已准备的推理快照仍按原先规则迁移和失效。

注意：UniFP现有大量卷积后接的是归一化再激活，不是直接SiLU。因此本轮新融合在其整网上主要覆盖带偏置输出头，不能把全部312节点都当作可消除对象。融合后顶层节点数可能变化，分析不能继续硬编码每帧312节点。

### 验证证据

- [x] Windows构建znn/ztestkit。
- [x] CPU/CUDA/Vulkan共1058项检查通过：包括新增卷积偏置+SiLU、准备推理快照、恢复训练梯度、输入与权重非零offset、多尺度重复、同形状换权重不复用旧值。
- [x] SIMD共享tile索引在主机模拟对比独立标量卷积：覆盖batch/groups、步长、膨胀、padding、空间/通道尾部，最大差约6.86e-6。仅验证索引与分块数学，不等于MSL编译或设备数值通过。
- [x] Python语法、Shell语法与diff空白检查。
- [ ] Mac Objective-C++/MSL编译、SIMD全部框架测试、模型四输出对拍。
- [ ] 640/320正式1000帧，确认均值/P99/最大延迟、内存和初始化收益。

### 一次验收

更新同名最新压缩包后，oneDNN依赖无需重建：

```bash
cd "$HOME/Downloads/UniFP_Metal_acceptance_20261026_v2"
unzip -o "$HOME/Downloads/UniFP_Mac_optimization_20261027.zip" -d .
cd ZInfer
export METAL_CPU_DEPS_DIR="$PWD/build/metal-regression-20261027-133134/cpu-deps"
unset ZNN_ONEDNN_LIBRARY VECLIB_MAXIMUM_THREADS
bash tools/profile_macos_chain.sh "$PWD/build/metal-regression-20261027-145852" && python3 tools/compare_macos_native.py "$PWD/build/metal-regression-20261027-145852"
```

对照工具这次运行：MPS GEMM基线、shape_auto、simd、simd_fused、推荐CPU。每种配置先跑框架测试，再进行640/320正式1000帧和四输出对拍，再运行独立逐算子诊断。断言检查真实执行：shape_auto同时看到conv_columns和窄tile；SIMD看到conv_simd；融合看到conv2d_epilogue。失败时保留完整日志并停止。

回传新的mac-chain与mac-native目录。原始四输出保持不变，评分方式和对拍容差不放宽。只有相同精度的端到端实测通过后才决定默认启用哪些候选。仍不能承诺一定达到CUDA耗时。

## 2026-10-27：混合调度与少通道 SIMD 候选

上一轮 shape_auto 的正式 RGB 全链路均值为 640：47.736 ms、320：13.578 ms；强制 SIMD 反而为 56.689/15.614 ms。主要退化来自 1×1 卷积被改走 SIMD，以及 8 通道卷积使用 32 行输出 tile。这些数值是上一轮基线，不是本轮新结果。

本轮已实现以下独立对照，默认策略暂不变，避免将未实测的候选直接推广：

| 模式 | 路由及用途 |
| --- | --- |
| mps_gemm | 保留原始 MPS 点卷积对照 |
| shape_auto | 上轮最快策略，作为主要基线 |
| hybrid | 保留 1×1 快捷路径；每组输出通道≥64、K≥128、输出空间≥256 的卷积走 MPS；空间卷积在每组输出16/32通道、K≥16、空间≥256时走 SIMD；8通道保持原窄 tile |
| hybrid_narrow | 在 hybrid 基础上，将满足相同 K/空间条件的8通道空间卷积换成专用 SIMD |
| hybrid_narrow_fused | 在上一项基础上开启已有 bias/SiLU 融合，用于独立衡量融合收益 |
| cpu_recommended | CPU 对照，640使用8线程，320使用4线程 |

所有规则基于张量形状，不依赖 UniFP 层名或权重。1×1 快捷 GEMM 仍有原有的 batch=1、groups=1、stride=1、pad=0 条件；其他点卷积采用已有实现。旧 simd 强制模式仍可手动诊断，但不再作为性能候选。混合模式在不支持矩阵指令的设备上保留已有实现。

专用内核每组32线程，输出8×32，用四个8×8矩阵片段覆盖空间方向。共享存储2304字节；旧32×32内核为6144字节。保留分组、批次、填充、步长、膨胀、K尾部和空间尾部处理，支持已有 bias/SiLU 尾处理。更小 tile 会改变访存和占用率，因此不能仅凭计算量减少推断实际加速。

### 本地验证与验收边界

- Windows CMake 构建通过，CPU/CUDA/Vulkan 共1106项检查通过：`build/mac_hotspots/tests_hybrid.log`。
- 新增混合路由边界卷积用例，空间尺寸足够触发候选，覆盖分组、批次、步长、膨胀与尾部。
- 8行 tile 的主机索引模拟与独立卷积参考最大绝对误差6.86e-6以内。此验证不能代替 Metal 编译和执行。
- 当前机器不能编译或运行 Metal；本轮新增 Metal 内核、性能与模型数值验收仍待 M4 运行。
- 对照脚本逐模式运行框架测试、640/320各1000帧正式测试、完整模型输出比对、算子/内核诊断；检查 MPS、SIMD、窄 tile 实际执行，并拒绝混合模式的1×1卷积进入SIMD。
- 正式计时使用 CPU 内存中的 RGB，包含上传、模型执行、下载、后处理，不包含图片解码；诊断计时与正式计时分开。

### Mac 执行

将更新的 `UniFP_Mac_optimization_20261027.zip` 放到 Downloads 后运行，不需要重建 oneDNN：

```bash
cd "$HOME/Downloads/UniFP_Metal_acceptance_20261026_v2"
unzip -o "$HOME/Downloads/UniFP_Mac_optimization_20261027.zip" -d .
cd ZInfer
export METAL_CPU_DEPS_DIR="$PWD/build/metal-regression-20261027-133134/cpu-deps"
unset ZNN_ONEDNN_LIBRARY VECLIB_MAXIMUM_THREADS
bash tools/profile_macos_chain.sh "$PWD/build/metal-regression-20261027-145852" &&
python3 tools/compare_macos_native.py "$PWD/build/metal-regression-20261027-145852"
```

回传新生成的 mac-chain 和 mac-native 目录。只有框架测试及模型比对都通过，才能比较正式均值/P99；逐项比较 shape_auto→hybrid→hybrid_narrow→hybrid_narrow_fused，退化的候选不纳入最终默认策略。当前顺序运行仍可能受温度影响，接近的结果需复跑确认，不作毫秒级保证。

## 2026-10-27：原生卷积、相邻图组合与 CPU 空间 tile

### 提交与实施清单

- [x] 历史优化检查点提交：`5430bb1`，中文提交说明；只本地提交，未推送。
- [x] 新增真正的 MPSGraph convolution2D 路径，与现有 im2col+MPS GEMM 分开对照。
- [x] 新增相邻 Conv→LayerNorm / Conv→LayerNorm→SiLU 图内组合，不要求修改 UniFP 调用。
- [x] 图内部使用 NHWC；输入输出边界保持公开 NCHW 契约，转换成本计入完整调用。
- [x] CPU depthwise 新增4个相邻空间输出×8通道的固定 tile，复用权重包；旧路径保留做对照。
- [x] 新增中间结果、连续卷积、同步读回、视图和图链数值回归。
- [x] Windows CMake 构建通过；常规与强制 CPU tile 两组各1226项检查通过。
- [x] Python语法、Shell语法检查通过，更新验收包。
- [ ] M4 编译新增 Objective-C++ / MPSGraph 代码，并通过数值验收。
- [ ] M4 完成3轮交错性能复测，判定候选去留。当前不得宣称实现了新的毫秒数目标。

### 实现与语义

`ZNN_METAL_GRAPH=conv` 将连续F32推理卷积交给原生 MPSGraph。训练路径仍使用原有实现。图计划按批次、形状、分组、步长、填充、膨胀、偏移和归一化参数缓存，最多128项，不缓存权重数值；每次重新绑定当前GPU缓冲。偏移输入通过图切片处理，不回读CPU。

`ZNN_METAL_GRAPH=chain` 只暂存最近一个尚未编码的卷积；若随后通道轴 LayerNorm 接收该卷积的完整输出，则构建一个组合图。在其它GPU编码、CPU同步读回、输入上传之前，会先执行暂存卷积。保留卷积输出本身作为图输出，保证分支或调用者后续读取中间张量时语义正确。只识别相邻通道归一化，带额外操作、偏置加法隔开的序列不会被错误合并。

组合图在 NHWC 内完成卷积、通道均值/方差、带epsilon仿射归一化，以及可选SiLU。这个实现让系统编译器优化一个完整区间，但**不承诺它一定生成单个GPU kernel，也不等同于全网布局贯通或消除了所有中间张量**。原始卷积中间结果仍有一次输出写回成本，图边界仍可能发生转换。诊断中的 `mpsgraph_conv_norm` 表示组合图的一次编码，不是单kernel硬件计数。

命令缓冲使用 MPSCommandBuffer，沿用现有队列与缓冲生命周期管理。新图路径不额外逐卷积等待CPU；诊断模式仍按原有规则同步。缓存淘汰时保留在途图对象，直到其命令完成。延迟卷积可能在下一个算子的作用域内编码，因此图模式的 `operator_context` 是执行归属，不应解释为原始逐算子独立GPU时间。

`ZNN_CPU_DEPTHWISE_TILE=1` 在现有原生depthwise适用范围内使用新空间tile。默认仍保留既有实现及ARM尺寸/线程门槛；小尺寸不强制切换。测试可额外设置 `ZNN_CPU_DEPTHWISE_NATIVE=1`，用于验证边界与尾部，正式对照不强制此选项。640预期能覆盖高分辨率7×7热点，320若不满足原有门槛则不会因此获得加速。

相关API语义依据 Apple 文档：[MPSGraph](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraph)、[归一化](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraph/normalize(_:mean:variance:gamma:beta:epsilon:name:))。这里只沿通道轴归一化，不把LayerNorm替换成跨批次BatchNorm。

### 验收模式与产物

更新后的 `compare_macos_native.py` 对照：

| 模式 | 内容 |
| --- | --- |
| hybrid_narrow | 上轮已验证的混合调度基线 |
| graph_conv | 原生图卷积，完整计入边界转换 |
| graph_chain | 原生卷积＋相邻归一化/SiLU图内组合 |
| cpu_recommended | 既有CPU推荐策略 |
| cpu_depthwise_tile | CPU相同线程、相同预打包设置，新增空间tile |

先逐模式运行框架测试、1000帧完整调用、模型输出比对、诊断，作为第0轮。随后3轮轮换并反转模式顺序，每尺寸每模式仍1000帧。正式比较以交错复测为主，不能混用诊断逐核同步数据。`性能对比.csv` 新增repeat列；每轮的 `frames.csv` 保留全部阶段，`最长帧阶段.csv` 保存最长20帧。首轮模型一致性失败、框架失败或预期图路径未命中立即停止。

本轮仍是同一张CPU内存RGB重复运行，输入1080×1273、stride3240，FP32，不计图片解码。没有新增数据集或权重修改，没有自动启用候选默认策略。

### Mac 指令

覆盖下载包后使用原有命令，oneDNN无需重建：

```bash
cd "$HOME/Downloads/UniFP_Metal_acceptance_20261026_v2"
unzip -o "$HOME/Downloads/UniFP_Mac_optimization_20261027.zip" -d .
cd ZInfer
export METAL_CPU_DEPS_DIR="$PWD/build/metal-regression-20261027-133134/cpu-deps"
unset ZNN_ONEDNN_LIBRARY VECLIB_MAXIMUM_THREADS
export NATIVE_TEST_ITERATIONS=1000
export NATIVE_TEST_ROUNDS=3
bash tools/profile_macos_chain.sh "$PWD/build/metal-regression-20261027-145852" &&
python3 tools/compare_macos_native.py "$PWD/build/metal-regression-20261027-145852"
```

回传新的mac-chain/mac-native完整目录。新增MPSGraph代码尚未在当前Windows机器上编译，若Mac构建失败，直接回传build.log；不可用CPU回退或放宽数值阈值代替验收。

### MPSGraph ARC 编译修复

Mac 首次编译发现 placeholder lambda 的 `MPSGraphTensor*&` 参数被 ARC 推导为 `__autoreleasing`，不能绑定缓存对象的 `__strong` 字段。现显式声明为 `MPSGraphTensor* __strong&`，统一修复输入、权重、gamma、beta四个调用；同时移除重复的pragma once。

Windows上的Clang以Darwin Objective-C++ ARC目标进行独立最小语法检查：旧声明退出1并重现相同所有权错误，新声明退出0。记录在 `build/mac_hotspots/arc_reference_before.log` 与 `arc_reference_after.log`。这是所有权语法验证，不是完整Apple SDK/Metal构建验收。更新覆盖包后重复原Mac命令，无需重建oneDNN。
