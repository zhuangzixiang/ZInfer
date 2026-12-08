# znn CPU/Vulkan 商用实时优化方案(对标 MNN/TNN/libtorch)

> **[12-07 勘误]** 两处锚点已过时,详见 [znn_CPU_VK优化项详细设计_20261207.md](znn_CPU_VK优化项详细设计_20261207.md):
> ① CPU 5.3s@640 系 dnnl.dll 未部署所致,部署后 1.10s;② VK@640 实测已 32.9ms(= CUDA 的 1/2,桌面达标),
> 剩余差距集中在 Android 移动端。本文的框架分析与对标结论仍有效。

日期: 2026-12-05(12-06 修订目标与差距量化) · 依据: zbench/ztestkit/modelkit 实测 + MNN/TNN/libtorch 公开资料

## 0. 同机锚点与差距总表(14600KF + RTX 4070 Laptop, UniFP)

| 引擎/后端 | @640 | @320 | 相对同机最优 | 备注 |
|---|---|---|---|---|
| znn CUDA | 16.8ms | 6.6ms | 1× | cuBLAS 21.2 TF/s |
| **libtorch CPU(8 线程)** | **0.17–0.25s** | ~50–90ms | 10–15× of CUDA | **同机实测**(export 导出时 torch 前向), oneDNN+MKL+向量化 |
| znn CPU 现状 | 2.8s | 1.14s | **12–16× 慢于 torch** | 有效 ~2.4 GF/s |
| znn VK 现状 | 323ms | 15.3ms | 1/19 of CUDA | 4070 利用率 ~5% |
| 成熟 VK 同类(ncnn/MNN vk 桌面) | — | — | 通常 CUDA 的 1/3–1/2 | 即 33–56ms@640 才算"发挥 GPU" |

**结论**: CPU 差距不是"硬件不行"——同一颗 CPU 上 torch 快 12–16×;MNN/ncnn 桌面级通常落在 torch 的
0.5–1.5×。VK 差距也不是"Vulkan 不行"——成熟实现能到 CUDA 的 1/3–1/2,znn 现在 1/19。
两边都是**实现覆盖问题**,修订后的目标即对齐这两个锚点。

| 后端 | 现状 | 本方案目标 | 对标位置 |
|---|---|---|---|
| CPU | @640 2.8s / @320 1.14s | **@640 0.4–0.6s / @320 0.10–0.15s**(C1–C3) | torch 的 2–3×;C4/布局改造后 1–1.5× |
| Vulkan | @640 323ms;Android@320 600ms | **@640 60–100ms(V1–V3)/ 35–60ms(+V4)** | CUDA 的 1/6→1/3–1/2(常规 VK 水平) |
| Android(Redmi) | cpu@320 2.6s / vk@320 600ms | cpu 350–500ms(2–3fps) / **vk 150–250ms(4–6.7fps)** | 移动近期线;30fps 仅 yolo@128(30–40ms)可达,unifp@320 远期 40–80ms(12–25fps) |
| CUDA | 16.8ms@640 | 维持 | 已商用实时 |

## 1. znn 现状排查清单(实测锚点)

- **CPU**
  - LN(dim=1) 回落朴素 strided 逐元素实现(cache 杀手, UniFP ~60 点位全命中);[35] 轮修的是任意 dim **正确性**,性能分派不存在
  - dnnl 线程策略未绑定: znn CUDA 构建关掉自身 OMP 后, DLL 消费场景 oneDNN 实际线程数未验证(疑似单线程 → 仅此一项就可能差 4–8×)
  - 无 conv+激活融合: conv 输出回写 → 独立 elementwise 重读重写(带宽 ×2)
  - 无图级: znn 是 eager 单算子派发; modelkit GraphProvider 已有 values 生命周期释放, 但无内存池/常量折叠
  - elementwise(avgpool/softmax/上下采样)无 TensorIterator 式向量化统一路径(torch 同图 200ms 的主力就是这类通用向量化)
- **Vulkan**
  - GEMM: 64×64 双缓冲+寄存器分块版仅在任务 ≥50 GFLOP 时启用; conv-GEMM 的小矩阵吃 naive 32×32 版 → 算术强度极低,带宽受限,"跑在 GPU 上但像 CPU"
  - 每派发后全量 SSBO 写→读屏障(按需化未做)
  - fp16 内核从未做过(注意: 桌面 GeForce fp16 算力 = fp32,收益在带宽;**移动 GPU 才是 2× 算力**;桌面真正的大杠杆是 V4 tensor core)
  - 权重每层重绑描述符; tile 尺寸走 push constant 非编译期特化

## 2. 对标框架手段分解 → znn 缺什么

| 手段 | MNN | TNN | libtorch/ExecuTorch | znn 现状 |
|---|---|---|---|---|
| 布局体系 | NC4HW4 全家桶(几何计算层把布局变换显式化为图节点) | packed layout + 融合标志 | TensorIterator(NCHW 向量化) + oneDNN blocked memory | 无(裸 NCHW) |
| 卷积算法 | Winograd(业界首个转置卷积 Winograd)+ Strassen | Winograd + im2col+GEMM 分档 | oneDNN direct/Winograd 自动选择 | oneDNN 直连(仅 conv 本体) |
| 算子融合 | 图优化三段式(形状/权重不变量预处理+常量折叠) | conv+bn+relu 标志位融合 | NNC/inductor(CPU 侧 oneDNN post-op) | 无 |
| INT8 | KL 校准工具链 + arm82 dotprod | INT8 全链 | FBGEMM/qnnpack | 无(仅盘上 fp16) |
| 线程 | 调度器 tile 划分 | 同 | parallel_for + 线程池 | oneDNN 内部线程(未验证绑定) |
| 移动 GPU | Metal/OpenCL/Vulkan | Metal/Vulkan compute | Vulkan 1.1 GLSL compute + **FP16** | Vulkan compute, 纯 fp32 |

检索要点(2026-12): MNN 活跃(2.x 持续投入 ARM CPU 10-20% 年度提升,[releases](https://mnn-docs.readthedocs.io/en/2.1.2/intro/releases.html)、[MNN 2.0 详解](https://zhuanlan.zhihu.com/p/1548602495)、[CPU 性能优化年度小结](https://developer.aliyun.com/article/792404));Winograd/Strassen/NC4HW4 是其 CPU 三支柱([解读](https://news.qq.com/rain/a/20200327A0BE3800))。TNN 低维护(社区共识,血缘近 ncnn,[对比](https://developer.aliyun.com/article/851607)),对标价值仅在历史设计。libtorch 系移动 GPU 现代路径 = ExecuTorch Vulkan(GLSL compute,FP32/FP16,动态形状,[Arm 博客](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/scaling-on-device-ai-across-different-arm-backends-with-executorch));移动 GPU FP16 = 2× 吞吐+半带宽是 Khronos 官方指导([移动优化教程](https://docs.vulkan.org/tutorial/latest/Advanced_Vulkan_Compute/12_Mobile_and_Embedded_Compute/03_mobile_optimization.html))。

## 3. CPU 路线(目标: 同机 torch 的 2–3× 内,C4 后 1–1.5×)

### C0 阶段级 profile(半天, 先量再改)
用 UNIFP_STAGE 分段图(stem/s1/c3/c4/c5/attn4/l5/p4/p3/b4/p5)在三后端逐段计时,
把 2.8s 拆到算子类(conv/LN/elementwise/attention/上下采样),后续每项优化对着这张表收账。

### C1 线程与 LN 快路径(1–2 天, 预期 2–4×)
1. **oneDNN 线程绑定**: 审计 dnnl 线程实际数(DLL 场景),`dnnl_set_max_threads`/构建配置显式化;
   InferSessionConfig.cpu_threads 落到 dnnl + znn 自研内核的 parallel-for 线程池,防超订
2. **LN(dim=1) 快路径**: NHWC 视图走 oneDNN layer_norm,或通道重排后单遍向量化内核——
   机制 = LN 注册表加"按 (dim,布局) 分派"的第二条内核(与 conv 选 oneDNN 同一套选择机制,正确性护栏 ztestkit 任意 dim 用例)
3. avgpool/maxpool/softmax 向量化(AVX2/512, 行内连续段)

### C2 conv+激活融合(oneDNN post-op, 3–5 天, 预期再 1.3–1.6×)
oneDNN conv 原生 `append_post_ops(eltwise)` + `append_sum`(残差): conv+SiLU、conv+add(RepViT pw2 残差)
一次内核完成。机制 = **conv2d options 增 fuse 标志**(ffmpeg 式 flag): 默认独立算子,图构建器模式匹配后标注,
`ZNN_FORCE_REF` 可强制独立——同一注册表入口,无旁路派发。权重 blocked-memory 重排首执行缓存。

### C3 图级内存与常量折叠(1 周, 预期再 1.1–1.3×)
只动 modelkit GraphProvider 编排层(一个文件 ~300 行): 拓扑活跃分析 + arena 内存池;znn 核心 0 改动,
算子代码不变。常量折叠导出期已做一半(BN/残差折叠),运行期补 shape 类。

### C4 布局改造与 Winograd(后置, 通往 torch 级 1–1.5×)
oneDNN blocked(NCdhw16c 类)布局端到端贯通消除反复重排;3×3 conv 若 profile 仍占大头再手写 Winograd。
### C5 INT8(商用上市后置): 校准工具链 2–4 周,fp32 路线达标前不动。

**CPU 预期合计**: @640 2.8s → C1 0.9–1.4s → C2 0.6–0.9s → C3 0.4–0.6s(torch 的 2–3×);
@320 **100–150ms(7–10fps)**;Android @320 350–500ms(2–3fps 可用档);@640 CPU 实时维持"不可达"原判。

## 4. Vulkan 路线(目标: 从 CUDA 的 1/19 → 1/6–1/4 → 1/3–1/2)

### V1 GEMM 大核化全量化(3–5 天, @640 323→120–180ms)
- 移除 ≥50 GFLOP 门槛: 64×64 双缓冲+寄存器分块为默认;naive 32×32 仅 fallback
- conv-GEMM 小矩阵(K≪M,N)专用 32×64 tile 变体;tile 尺寸编译期特化(2–4 pipeline 变体+cache)
- 屏障按需化: 无读写交叠的相邻派发合并屏障
- 这一步的本质: 把算术强度提上去,让 GPU 不再"带宽受限跑成 CPU"

### V2 卷积专用路径(3–5 天, 再 1.2–1.4×)
- depthwise separable 专用 kernel(MetaBlock 主力);1×1 conv → GEMM 直连(免 im2col);im2col 缓冲复用

### V3 fp16 存储+内核(1 周;移动 1.5–2×, 桌面带宽收益 ~1.2–1.4×)
权重+激活 fp16、累加 fp32。**移动 GPU 2× 吞吐+半带宽(Khronos 指导);桌面 GeForce fp16 算力=fp32,
收益以带宽为主**。与盘上 fp16(ZMK-GRAPH-2)衔接: 解码后直接 fp16 入 VK。精度护栏: ztestkit 全绿+三模型 err 基线。

### V4 cooperative matrix / tensor core(通往 1/3–1/2 CUDA 的关键, 桌面)
VK_KHR_cooperative_matrix 用于 GEMM 大核(4070 tensor core fp16 算力 ≈ fp32 的 4–8×),
设备探测+回退。**桌面 VK 要"发挥 GPU",这是必经之路**;Adreno 7xx/Mali 新代同样受益。

**VK 预期合计**: @640 323ms → V1 120–180 → +V2 90–140 → +V3 60–100 → **+V4 35–60ms(CUDA 1/3–1/2,常规 VK 水平)**;
Android @320 600 → 150–250ms(yolov8n@128 74→30–40ms)。

## 5. 验证与守门

- 每项独立 A/B: 同二进制 `ZNN_FORCE_REF` 基线, zbench 记录 BENCH.md
- ztestkit 全绿(321 用例);modelkit 三模型 × 三后端 err 基线;Android 真机(Redmi, r26d 构建链已固化)
- 商用判据(12-08 勘误 fps 换算): 桌面 VK @640 ≤35ms(≈30fps)/@320 ≤20ms;Android unifp@320 近期 ≤250ms(≥4fps)、远期 40–80ms(12–25fps),yolo@128 ≤40ms(≥25fps);CPU 桌面 @320 ≤150ms、Android ≤500ms(2–3fps 可用档)

## 6. 实施顺序

**C0(profile)** → **C1**(线程+LN, 全后端受益)→ **V1**(VK 差距最大项)→ **C2**(post-op 融合)→ **V3**(fp16, 移动优先)
→ **V4**(tensor core, 桌面通往常规 VK 水平)→ C3/V2 并行 → C4/C5 按需。
每步可独立验收,不动公共 API;融合以 conv2d options flag 进入注册表,无旁路派发。
