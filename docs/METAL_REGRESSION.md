# macOS 一键构建与 Metal 回归

## 当前验证状态

2026-10-27 修复 v2 验收包依赖恢复错误：原 bundled config/version 实际是根目录转发头，误放入 `oneapi/dnnl/` 后自包含，导致 `DNNL_API` 未定义。现改为真正的 3.13.4 生成头；恢复脚本会修复已存在的损坏安装，不能再仅因文件存在而跳过。已在 Windows Clang 复现用户同一编译错误，并验证损坏安装修复、全新安装、重复恢复和版本/API 声明编译检查。此检查不代表 Metal 实机通过。

Mac 流程新增 `onednn_header_check.log`，在完整构建前使用实际 Apple Clang 检查恢复后的公共头。若此阶段失败，应查看该日志。

脚本入口：`tools/regress_metal.sh`。Windows 上已检查 Bash 语法，并用实际 UniFP 原始输出验证标准库版对拍工具；本机没有 Apple GPU，**尚未执行 macOS 编译、MSL 运行时编译或 Metal 回归，不应写成 Metal 已通过**。

这份脚本验证 ZNN 的 Metal 算子/梯度与 UniFP 的 Metal 推理。UniFP 当前正式训练和终评入口仍明确使用 CUDA；脚本会构建这些目标以检查源码兼容性，但不会把它们当作 Metal 训练/全验证集评估来执行。

## 准备

在 Mac 上准备 ZInfer 与 UniFP 当前源码、`abs_12000.ufp` 和一份 RGB24 原始输入。PNG/JPEG 不可直接作为 `.rgb` 输入；必须已经解码，包含指定行跨度。无需复制整个训练数据集。

需要 Xcode Command Line Tools（`xcode-select --install`）、CMake ≥3.20、Python 3 和可用的 Metal GPU。脚本缺依赖时停止，不自动安装系统软件。Eigen 与 oneDNN 类型头缺失时，调用仓库依赖脚本下载固定版本；不安装 oneDNN 运行库，不下载数据集。

## 一条命令

在 ZInfer 仓库目录执行，按实际 Mac 路径修改前三个参数：

```bash
bash tools/regress_metal.sh \
  ../UniFP \
  ../UniFP/runs/ftk/abs_12000.ufp \
  /absolute/path/input.rgb \
  1080 1273 3240
```

参数依次为 UniFP 目录、权重、RGB 文件、宽、高、每行字节数；最后可追加一个不存在的输出目录。默认写入 `ZInfer/build/metal-regression-时间/`，不覆盖旧结果，不写数据集或输入权重。

默认每个尺寸预热 5 帧、Metal 计时 100 帧；可临时设置：

```bash
METAL_TEST_ITERATIONS=300 METAL_BUILD_JOBS=8 bash tools/regress_metal.sh \
  ../UniFP ../UniFP/runs/ftk/abs_12000.ufp /absolute/path/input.rgb 1080 1273 3240
```

## 自动执行顺序与通过条件

1. 记录系统、GPU、编译器、Git 状态、输入哈希，检查 RGB 长度。
2. CMake Release 构建 ZNN 动态库与 ztestkit：Metal=ON，CUDA/Vulkan=OFF。
3. 开启 `ZNN_STRICT_NATIVE=1` 运行框架矩阵。必须实际出现 `dev=2`（Metal）并且全部通过；仅 CPU 通过、Metal 被跳过时脚本判失败。
4. 构建 UniFP 的 bench/infer/eval/train 四个目标，链接本次构建的 dylib。
5. 对 640、320 分别运行同权重、同 RGB 的 CPU 参考与 Metal 推理；记录完整调用、前处理、前向、输出处理、P99/max 和逐帧 CSV。不计解码、权重加载与预热。
6. 比较三个检测头及 mask logits 的四份原始 FP32 输出。逐元素要求 `abs(actual-reference) <= 0.002 + 0.002*abs(reference)`，非有限值/长度不匹配直接失败；JSON 中保留实际最大/平均误差。该容差是跨设备 FP32 回归门槛，不是精度达标门槛，也不得遇到失败就任意放宽。
7. 全部成功才生成 `STATUS.txt: PASS`；失败留下具体阶段和日志。

## 回传哪些结果

打包输出目录中的 `STATUS.txt`、`environment.txt`、`inputs.json`、`binaries.sha256`、构建日志、`ztestkit.log`，以及 `640/`、`320/` 下的 `.log/.csv/.json`。原始 `.f32` 可以保留在本地，只有数值失败时再提供。

失败定位：构建失败看 `build_znn.log`/`build_unifp.log`；MSL/算子失败看 `ztestkit.log`；完整网络失败看对应 `metal.log`；数值不一致看 `parity.json`。全部通过仍只证明这批设备/形状/输入的回归，不代替 LaPa/WIDER/P3M 的任务精度评估。
