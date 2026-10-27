# Metal 运行失败修复与复测

日期：2026-10-27。对应用户提供的 dev=2 失败日志。代码修复位于 ZNN Metal 后端，不在 UniFP 中绕过，也未修改数据集或权重。

## 已定位的问题

| 失败现象 | 源码根因与修复 | 验证边界 |
|---|---|---|
| sum、mean、大尺寸及尾部规约大量输出为零 | shader 每 256 个线程计算一个输出；主机误将输出数量作为总线程数。将 dispatchThreads 的网格改为输出数乘 256 | 新增 1、2、31、255、256、257、511、513 个输出的解析结果检查 |
| 非末维 softmax 大量输出为零 | 同样的线程数错误；另外最大值共享缓冲在所有线程读完前可能被求和阶段覆盖 | 修正网格并加入读取后的线程组屏障；既有随机输入测试和新增边界测试 |
| NHWC broadcast and upsample 组合失败 | upsample shader 要求输出绑定槽 2、常量槽 3，主机却使用槽 1、槽 8 | 改用匹配 ABI 的 dispatch；保留既有手写上采样参考及梯度测试 |
| pointwise batch/groups manual reference 失败 | 单批次、单组的 1×1 卷积 GEMM 将输出行跨度设为张量通道数，而实际应为空间元素数 | GEMM 输出行跨度改为逻辑矩阵列数 N；既有批次与分组组合测试 |
| linear_bias 直接抛异常并中止 | Metal 实现显式拒绝带偏置的 linear | GEMM 后调用原生 Metal 广播加法，直接写入输出，不回退 CPU |
| BatchNorm 潜在不稳定 | 同类共享内存复用竞争：均值尚未被所有线程读取，方差阶段可能已覆盖缓冲 | 补齐读取后的屏障；此项是主动审查发现，不是用户日志已证明的失败 |

`prepared_convolution` 和 `channel_norm_spatial_gradient` 的梯度计算依赖规约，因此存在连带失败的明确路径。但不能仅凭源码分析宣称这两项已通过；必须在 Mac 上重跑完整用例。上表中的 CPU 布局用例名称并不意味着 dev=2 在执行 oneDNN：它也对可用设备运行。

## 本机验证结果

- Windows 构建 znn、ztestkit 成功。
- 开启 `ZNN_STRICT_NATIVE=1`，CPU、CUDA、Vulkan 全套测试：`ZTESTKIT ALL GREEN (689 checks)`。
- 日志：`build/metal_runtime_fix/build.log`、`build/metal_runtime_fix/ztestkit.log`。
- Windows 无 Metal SDK 和 Metal GPU 运行环境，本次未验证 Objective-C++/MSL 编译和 Metal 数值结果。上述全绿不代表 Metal 验收完成。
- 此次错误位于 Metal 的调度、绑定、GEMM 参数及同步实现，未发现需要同步改写其他后端的同一实现错误；新增测试自动覆盖所有可用后端。

## Mac 覆盖与一键复测

补丁包 `UniFP_Metal_runtime_fix_20261027.zip` 按原交付包的 `ZInfer/` 目录组织，同时包含上次 oneDNN 头文件修复。只覆盖源码、测试及工具，不带权重、数据集、DLL 或编译缓存。

将补丁放入 Downloads，然后执行：

```bash
cd "$HOME/Downloads/UniFP_Metal_acceptance_20261026_v2"
unzip -o "$HOME/Downloads/UniFP_Metal_runtime_fix_20261027.zip" -d .
cd ZInfer
bash tools/regress_metal.sh \
  ../UniFP ../assets/abs_12000.ufp ../assets/input.rgb \
  1080 1273 3240
```

脚本使用新的带时间戳构建目录，避免旧库干扰；先执行完整框架回归，确认实际包含 dev=2 且全部通过，再对 CPU 内存 RGB 输入执行 UniFP 的 640/320 四路原始输出对拍及测速。不含 PNG/JPEG 解码。

## 验收与失败反馈

1. 编译成功且 ztestkit.log 中有 dev=2，用例全部通过；不接受仅 CPU 通过或 Metal 被跳过。
2. UniFP 四路输出对拍及脚本最终状态成功后，才记录 640/320 Metal 耗时。
3. 如仍失败，保留本次整个 `build/metal-regression-时间戳/` 目录，重点查看 STATUS.txt、build_znn.log、ztestkit.log 及已生成的模型对拍日志。不要通过放宽误差或跳过失败测试完成验收。
4. 先确认规约用例通过，再分析仍失败的卷积或归一化梯度；如有残留问题，继续修复 ZNN 对应算子，而非修改 UniFP 调用规避。
