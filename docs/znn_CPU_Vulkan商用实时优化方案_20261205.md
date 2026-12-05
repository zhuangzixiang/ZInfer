# znn CPU/Vulkan 商用实时优化方案(对标 MNN/TNN/libtorch)

日期: 2026-12-05 · 依据: zbench/ztestkit/modelkit 实测 + MNN/TNN/libtorch 公开资料检索

## 0. 结论摘要

| 后端 | 现状(UniFP@640 / @320) | 商用实时目标 | 差距 | 主攻 |
|---|---|---|---|---|
| CUDA | 16.8ms / 6.6ms(60/150fps) | ✅ 已达标 | — | 维持 |
| Vulkan | 323ms / 15.3ms(桌面 4070); Redmi @320 600ms | @640 ≤120ms, Android @320 ≤250ms(30fps) | 2.7× / 2.4× | 内核质量(GEMM tiling/fp16) |
| CPU | 2.8s / 1.14s(14600KF); Redmi @320 2.6s | 桌面 @320 ≤150ms, Android ≤400ms(10fps 可用档) | 7-8× / 6.5× | oneDNN 覆盖+线程+融合 |

CPU 有效算力仅 ~2.4 GF/s(UniFP 6.6 GFLOPs ÷ 2.8s),而 oneDNN 级同硬件可达 100-200 GF/s——
**缺口 50-80×, 说明问题不在算法而在工程覆盖**(布局/线程/融合三大件缺失)。
VK 侧 zbench 峰值 824 GF/s vs CUDA 21.2 TF/s(1/26),且 @320 纯计算缩放 4× 计算量对应 4.5× 耗时,
印证 [36] 轮结论: 延迟提交后瓶颈已转移到内核本身。

## 1. znn 现状排查清单(实测锚点)

- **CPU**
  - LN(dim=1) 回落朴素 strided 逐元素实现(cache 杀手, UniFP ~60 点位全命中);[35] 轮已在任意 dim 修正确性, 性能未跟进
  - dnnl 线程策略未绑定: znn CUDA 构建关掉自身 OMP 后, DLL 消费场景 oneDNN 实际线程数未验证(疑似单线程)
  - 无 conv+激活融合: conv 输出回写 → 独立 elementwise 重读重写(带宽 ×2)
  - 无图级: znn 是 eager 单算子派发; modelkit GraphProvider 已有 values 生命周期释放, 但无内存池/常量折叠
  - elementwise(avgpool/softmax/上下采样)无 TensorIterator 式向量化统一路径
- **Vulkan**
  - GEMM: 64×64 双缓冲+寄存器分块版仅在任务 ≥50 GFLOP 时启用; conv-GEMM 的小矩阵吃 naive 32×32 版
  - 每派发后全量 SSBO 写→读屏障(按需化未做)
  - fp16: eager 下逐算子转换无收益([35] 结论); 但**存储/内核内部 fp16 从未做过**——这是 mobile GPU 的 2× 吞吐+半带宽杠杆
  - 权重每次重新绑定描述符(池已 16384, 但重配开销仍在); tile 尺寸走 push constant 非编译期特化

## 2. 对标框架手段分解 → znn 缺什么

| 手段 | MNN | TNN | libtorch/ExecuTorch | znn 现状 |
|---|---|---|---|---|
| 布局体系 | NC4HW4 全家桶(几何计算层把布局变换显式化为图节点) | packed layout + 融合标志 | TensorIterator(NCHW 向量化) + oneDNN blocked memory | 无(裸 NCHW) |
| 卷积算法 | Winograd(业界首个转置卷积 Winograd)+ Strassen | Winograd + im2col+GEMM 分档 | oneDNN(MKL-DNN) direct/Winograd 自动选择 | oneDNN 直连(仅 conv 本体) |
| 算子融合 | 图优化三段式(形状/权重不变量预处理+常量折叠) | conv+bn+relu 标志位融合 | NNC/inductor(CPU 侧 oneDNN post-op) | 无 |
| INT8 | KL 校准工具链 + arm82 dotprod | INT8 全链 | FBGEMM/qnnpack | 无(仅 fp16 存储, [T2] ZMK-GRAPH-2) |
| 线程 | 调度器 tile 划分 | 同 | parallel_for + 线程池 | oneDNN 内部线程(未验证绑定) |
| 移动 GPU | Metal/OpenCL/Vulkan | Metal/Vulkan compute | Vulkan 1.1 GLSL compute + **FP16** | Vulkan compute, 纯 fp32 |

检索要点(2026-12):
- MNN 活跃(2.x 持续投入 ARM CPU 10-20% 年度提升, [官方 releases](https://mnn-docs.readthedocs.io/en/2.1.2/intro/releases.html)、[MNN 2.0 详解](https://zhuanlan.zhihu.com/p/1548602495)、[CPU 性能优化年度小结](https://developer.aliyun.com/article/792404));
  Winograd/Strassen/NC4HW4 是其 CPU 性能三支柱([解读](https://news.qq.com/rain/a/20200327A0BE3800))
- TNN 处于低维护状态(社区共识, 血缘近 ncnn, [对比](https://developer.aliyun.com/article/851607))——**对标价值在历史设计文档, 不在生态**;
  其 conv+bn+relu 融合与 packed layout 思路已被 MNN 覆盖
- libtorch 系移动 GPU 现代路径 = ExecuTorch Vulkan(GLSL compute, FP32/FP16, 动态形状,
  [Arm 博客](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/scaling-on-device-ai-across-different-arm-backends-with-executorch));
  **mobile GPU FP16 = 2× 吞吐 + 半带宽**是 Khronos 官方指导([vulkan.org 移动优化教程](https://docs.vulkan.org/tutorial/latest/Advanced_Vulkan_Compute/12_Mobile_and_Embedded_Compute/03_mobile_optimization.html))

## 3. CPU 路线(按投入产出排序)

### C1 线程与 LN 快路径(1-2 天, 预期整体 1.5-2×)
1. oneDNN 线程绑定: `dnnl_set_primitive_attributes`/环境审计, DLL 场景显式传线程数(cpu 后端注册表加 threads 配置, 对齐 modelkit InferSessionConfig.cpu_threads 语义)
2. LN(dim=1) 快路径: NHWC 视图 + oneDNN layer_norm, 或直接 blocked kernel(通道连续化后一次遍历); 消除 60 点位 ×2 transpose 拷贝的 strided 逐元素版本
3. avgpool/maxpool/softmax 向量化(AVX2/AVX-512, NCHW 行内连续段)

### C2 conv+激活融合(oneDNN post-op, 3-5 天, 预期再 1.3-1.6×)
oneDNN conv 原生支持 `append_post_ops(eltwise)` 与 `append_sum`(残差): conv+SiLU、conv+add(RepViT 的 pw2 残差、
UniFP 全部 CNA 块)一次内核完成。注册表方案: `conv2d` 的 options 增 fusion 字段(ffmpeg 式 flag), 由调用方/图构建器标注。
权重重排(oneDNN blocked memory)在首次执行时缓存——消除每层重排([35] 轮"跳过 oneDNN 无效重排"的延伸)。

### C3 图级内存与常量折叠(1 周, 预期再 1.1-1.3×)
modelkit GraphProvider 层面即可做(不动 znn 核心): 拓扑序活跃分析 + 内存池(释放逻辑已有)、BN/常量子图折叠、
shape 推断前置。znn 侧保持单算子语义——**与 ffmpeg 的 per-filter 动态初始化哲学一致: 优化放编排层**。

### C4 Winograd 3×3(后置, oneDNN 覆盖不足时)
oneDNN 已自动选择 direct/Winograd; 若 profile 显示 3×3 conv 仍占大头再手写(MNN 验证过的最大单项,
对 UniFP 的 k7/k5 MetaBlock 收益递减)。

### C5 INT8(商用上市后置)
需要校准工具链+逐层选择, 2-4 周工程; fp32 优化到位前不动。

**CPU 预期合计**: @640 2.8s → C1 后 ~1.5s → C2 后 ~1.0s → C3 后 ~0.8s; @320 → 180-250ms(桌面)。
Android big.LITTLE 按同比例: @320 2.6s → 550-750ms(10fps 可用档达成); @640 CPU 实时物理不可达维持原判。

## 4. Vulkan 路线(按投入产出排序)

### V1 GEMM 大核化全量化(3-5 天, 预期 2-3×)
- 移除 ≥50 GFLOP 启用门槛: 64×64 双缓冲+寄存器分块成为默认, naive 32×32 仅作 fallback
- conv-GEMM 小矩阵(K≪M,N)专用 32×64 tile 变体; push constant 尺寸改编译期常量特化(2-4 个 pipeline 变体 + cache)
- 屏障按需化: 无读写交叠的相邻派发合并屏障

### V2 卷积专用路径(3-5 天)
- depthwise separable 专用 kernel(UniFP MetaBlock 主力, 现在 K=1 的 GEMM 化路径浪费);
  MNN/ncnn 的 channel-unroll 方案
- 1×1 conv → GEMM 直连(免 im2col); im2col 缓冲复用与预生成(静态 shape)

### V3 fp16 存储+内核(1 周, 预期再 1.5-2×)
权重+激活 fp16(storage buffer), 累加 fp32(RelaxedPrecision):
mobile GPU 2× 吞吐+半带宽(Khronos 官方指导, ExecuTorch Vulkan 同款选择),
桌面 RDNA/Ampere 同受益。与 [T2] 的盘上 fp16 正好衔接: 解码后不再升 fp32 而是保持 fp16 入 VK。
精度护栏: ztestkit 全绿 + 三模型 err 基线对比(fp16 内核误差 ~1e-3 级, 与盘上 fp16 同档)。

### V4 cooperative matrix(后置, 设备探测)
VK_KHR_cooperative_matrix(tensor core)用于 GEMM 大核; Adreno 7xx/Mali 新代支持。
V1 落地后若仍差 2×+ 再评估。

**VK 预期合计**: @640 323ms → V1 后 120-180ms → +V3 后 80-120ms(接近 30fps);
Android @320 600ms → 250-350ms; Redmi 上 yolov8n@128 74ms → 30-40ms。

## 5. 验证与守门

- 每项独立 A/B: 同二进制 `ZNN_FORCE_REF` 基线, zbench 记录 BENCH.md(fair 对比规则不变)
- ztestkit 全绿(321 用例, 任意 dim LN 回归在内); modelkit 三模型 × 三后端 err 基线
- Android 真机: build-android + Redmi 实测(cpu/vulkan), adb 流程已固化
- 商用判据: VK @640 ≤120ms / @320 ≤40ms(桌面); Android @320 ≤250ms; CPU 桌面 @320 ≤250ms

## 6. 实施顺序与理由

1. **C1**(配置+小改, 立即全后端受益) → 2. **V1**(VK 差距最大项, 纯内核工作无 API 变更)
→ 3. **C2**(oneDNN post-op, UniFP 推理主路径) → 4. **V3**(fp16, 与盘上 fp16 闭环)
→ 5. C3/V2 并行 → 6. C4/C5/V4 按需。
每步可独立验收, 不动公共 API; 融合以 conv2d options flag 进入注册表, 无旁路派发。
