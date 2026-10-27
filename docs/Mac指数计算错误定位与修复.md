# Mac 指数计算错误定位与修复

## 实测证据

2026-10-27，用户回传 `build/math-diagnosis-20261027-135052/`。

| 配置 | 结果 |
|---|---|
| 默认配置 | 21 项失败，500 项检查 |
| 仅关闭 oneDNN eltwise/softmax | 499 项检查全部通过 |
| 仅关闭 Metal 缓冲池 | 同样 21 项失败 |
| 同时关闭上述路径与缓冲池 | 499 项检查全部通过 |

两种检查总数不同，不能理解为自动跳过一个失败断言；测试中存在依赖实现/配置的检查数量差异。独立数学参考已明确 CPU 错误：exp(3.9000001) 应为 49.4024538，实际为 61.9946136；SiLU(-1.70000005) 应为 -0.262590947，实际为 -0.330675751。Metal 独立数学参考未报错。上述对照不证明所有未来输入都正确，但排除了把这些失败直接归因于 Metal 缓冲池的解释。

详细 oneDNN 日志确认错误的激活与末维 Softmax 使用 `jit:asimd`，其他维度部分使用 `ref:any`。CPU 融合路径与 Metal 都曾被错误 CPU 组合结果误判失败。故不能放宽跨后端误差阈值。

## 源码根因

从官方 v3.13.4 源码核查：

`src/cpu/aarch64/injectors/jit_uni_eltwise_injector.hpp` 将成员 `vmm_tmp` 初始化为寄存器 0。`.cpp` 的 `assign_regs()` 分配了 `z_tmp`、`vmm_aux0` 等寄存器，但没有赋值给成员 `vmm_tmp`。

ASIMD 特化 `exp_compute_vector_fwd()` 却使用 `const auto &t_tmp = vmm_tmp;` 加载常数、计算指数与多项式。这会使用未纳入该临时寄存器分配/保存协议的 0 号寄存器，有机会覆盖活跃数据。

修复为 `const auto &t_tmp = z_tmp;`，使用分配器已经分配和保存的常量/临时寄存器。不修改公式、不禁用 JIT、不在 UniFP 中绕过。该错误位于 oneDNN 的 AArch64 ASIMD 实现，x86 CPU、CUDA、Vulkan、Metal 不共享这段机器码生成器，无需复制这个补丁。

## 交付与验证

- `tools/patch_onednn_asimd.py` 只修改指定函数中的一处引用，校验分配函数符合预期，支持重复执行；源码不符合预期则停止。
- `tools/build_macos_cpu.sh` 在配置/增量构建之前自动应用补丁。
- 补丁已对下载的官方 v3.13.4 源码成功应用，重复执行不再次改写；修复后该源码文件 SHA256：`50e36be18462ab183c6d089a6ac91bbc98808600d126949557ed4bd87298094f`。
- 本机无法执行 AArch64 JIT。修复后 Mac 原生数值结果尚待验证，不把源码修复视为实机通过。

## Mac 复测

覆盖最新优化包，复用故障依赖目录：

```bash
unzip -o "$HOME/Downloads/UniFP_Mac_optimization_20261027.zip" -d ..
export METAL_CPU_DEPS_DIR="$PWD/build/metal-regression-20261027-133134/cpu-deps"
unset ZNN_NO_ONEDNN ZNN_METAL_POOL_MB ZNN_METAL_DIRECT_CONV
bash tools/regress_metal.sh \
  ../UniFP ../assets/abs_12000.ufp ../assets/input.rgb \
  1080 1273 3240
```

依赖目录依据回传 environment.txt 中的实际加载路径确定。保留所有旧日志与旧验收目录。构建系统只重编受影响的依赖源文件并重新链接，然后在新的验收目录构建 ZNN 并执行检查。

验收要求：启用 oneDNN 和 Metal 优化的默认配置全部通过，包括独立数学参考，再执行 640/320 四输出对拍、100 帧性能与逐内核诊断。若仍失败，应保留详细日志继续定位，不设置禁用开关作为正式结果。

## 后续复测更正

用户复测仍有完全相同的 21 项失败和数值。上一节的寄存器改动尚未证明解决了实际错误，不能再将其描述为已确认的完整根因。下一步核验补丁、编译、安装与实际 dladdr 加载路径的证据链；若确认新库已加载，则继续审查指数实现。动态库诊断现已输出实际加载路径，依赖构建保存 installed.sha256。

## JIT 机器码确定常量表偏移错误（2026-10-27 14:47 回传）

独立程序确认实际加载了新库，单线程、不链接 ZNN 时仍失败。对回传 `dnnl_dump_cpu_jit_uni_kernel.0.bin` 反汇编：常量表基址为 0x640；实际 Exp c0 加载相对偏移 0x170，而正确 c0 位于 0x150。后续 c1…c4 因此同样错移 32 字节。

| 系数 | 实际加载偏移 | 实际值 | 正确偏移 | 正确值 |
|---|---|---|---|---|
| c0 | 0x170 | 0.166683957 | 0x150 | 0.008247390 |
| c1 | 0x180 | 0.499991268 | 0x160 | 0.041899767 |
| c2 | 0x190 | 0.999999404 | 0x170 | 0.166683957 |
| c3 | 0x1a0 | 0.693147421（其他常量） | 0x180 | 0.499991268 |
| c4 | 0x1b0 | 0.241386205（其他常量） | 0x190 | 0.999999404 |

`jit_uni_eltwise_injector.hpp` 中 `table_off()` 和 `table_val()` 都使用 `entry_map_.find(key)`，但 entry_map_ 是 std::multimap。find 只保证找到等价键，不能把它当成该键的第一项来做下标位移；应使用 lower_bound(key)，并断言返回键确实相等。这个改动修复 AArch64 共享的常量表读取逻辑，不仅限于 Exp。

按机器码实际常量与 F32 运算顺序在本地重算，全部 16 个旧结果均复现；将系数首地址修正后，全部 16 个结果满足独立参考容差。例如：

- exp(3.9000001)：旧路径 61.994613647，修正后模拟 49.402454376，数学参考 49.402453817。
- exp(-1)：旧路径 0.483141184，修正后模拟 0.367879450，数学参考 0.367879441。
- exp(0.2)：旧路径 1.084856510，修正后模拟 1.221402645，数学参考 1.221402762。

证据文件：`build/onednn-exp-probe-20261027-144745/dnnl_dump_cpu_jit_uni_kernel.0.asm` 与 `constant_offset_reproduction.json`。模拟验证不是 Mac 原生执行验收。

已扩展 `patch_onednn_asimd.py`，自动修复两个查表入口，保留上一轮寄存器修正。重复应用检查通过。上一轮寄存器修正并未解释实测偏差；本次常量表偏移才有完整数值证据。

复测先运行 `bash tools/build_macos_cpu.sh "$METAL_CPU_DEPS_DIR"`，再运行 `bash tools/probe_onednn_exp.sh "$METAL_CPU_DEPS_DIR"`，确认 16 项全绿后运行完整 regress_metal.sh。Mac 上修正后的 JIT 与性能仍待验证。
