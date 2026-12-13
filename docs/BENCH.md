# 性能基准记录 (BENCH)

环境: Windows x64, MSVC 19.29 (VS2019), Release 构建。基准工具:
`tests/bench.cpp`（`znn_bench`）。对照方式: 同一二进制, `ZNN_FORCE_REF=1`
强制朴素参考内核 vs 默认(快速内核槽位), 排除编译优化差异的公平对比。

范围: 本文只记录 znn 内核/后端/部署数据。图级改动（推理图折叠、会话、布局激活）
与三模型端到端基线在 `ZModelKit/docs/performance.md`，此处只留指针。

## 2026-10-15 · Eigen 引入前后的内核级对比

| 基准 | 朴素 ref | Eigen 内核(kernels[CPU]) | 加速比 |
|---|---:|---:|---:|
| matmul 128×128×128 | 0.74 ms (5.7 GF/s) | 0.11 ms (39.7 GF/s) | **7.0×** |
| matmul 512×512×512 | 57.2 ms (4.7 GF/s) | 6.1 ms (44.3 GF/s) | **9.4×** |
| matmul 1024×1024×1024 | 1185.6 ms (1.8 GF/s) | 45.7 ms (47.0 GF/s) | **25.9×** |
| conv2d 8×16×32×32 × 32×3×3(pad 1) | 288.9 ms (0.26 GF/s) | 5.2 ms (14.5 GF/s) | **55.4×** |
| MLP 784-256-10 训练步(B=64, fwd+bwd+step) | 38.4 ms (36.0 s/epoch) | 15.1 ms (**14.2 s/epoch**) | 2.5× |
| MLP 784-256-10 推理步(B=64) | 10.1 ms | 5.0 ms | 2.0× |

## MNIST 端到端(5 epochs 全流程含加载与逐 epoch 评估)

| 版本 | 5 epoch 总耗时 | 最终测试集准确率 |
|---|---:|---:|
| 朴素内核(Debug) | ~12 min | 97.19% |
| Eigen 内核(Release) | **152 s** | 97.09% |

准确率差异 0.1% 来自 GEMM 浮点求和顺序不同, 属正常数值噪声;
两条路径均满足 >97% 验收标准。

## 数值一致性验证

- matmul Eigen vs ref: 17×23 随机矩阵, 最大绝对差 < 1e-3 ✓
- conv2d Eigen vs ref: 3×4×9×9 随机输入, 最大绝对差 < 1e-3 ✓
- 全部 40+ 单元/梯度/有限差分/收敛测试两路径均通过 ✓

## 2026-10-16 · OpenMP 多线程 GEMM(在 Eigen 基础上)

| 基准 | 单线程 Eigen | OpenMP 多线程 | 提升 |
|---|---:|---:|---:|
| matmul 512³ | 6.1 ms (44.3 GF/s) | 1.45 ms (**184.7 GF/s**) | 4.2× |
| matmul 1024³ | 45.7 ms (47.0 GF/s) | 11.0 ms (**195.4 GF/s**) | 4.2× |
| conv2d 8×16×32×32 | 5.2 ms | 4.0 ms | 1.3× |
| MNIST 5 epoch | 152 s | 249 s* | — |

\* MNIST 全程反而变慢: MLP 的 GEMM 较小(64×784×256 等), OpenMP 线程
同步开销超过收益, 且逐元素/规约仍是单线程。教训: 小矩阵场景线程池
需要任务粒度控制(v1.1 记录; 大矩阵基准 4.2× 是真实收益)。
准确率 97.29%(数值噪声范围内, >97% ✓)。

## 2026-10-16 · GPU cuBLAS GEMM: 四算子统一 + TF32 真实收益(勘误)

环境: RTX 4070 Ti SUPER(Ada, sm_89) / CUDA 13.4。
内核级数据: 独立探针(纯 cuBLAS 循环, 预分配, 10 次迭代)——
app 级基准含每次调用的输出张量 cudaMalloc/cudaFree(~64MB @4096³
≈ +5.9ms/次), 会稀释 GEMM 真实吞吐, 故以探针数据为准。

**matmul 4096³ 内核级(勘误前条目撤销)**:

| 路径 | TF/s |
|---|---:|
| cublasSgemm 纯 FP32 | 32.2(卡 FP32 峰值的 ~73%) |
| sgemm + SetMathMode(TF32) | 41.1 |
| **cublasGemmEx FAST_TF32(现行)** | **42.4** |

**TF32 真实收益 = 1.32×(32.2 → 42.4)**, 非此前记录的 1.93×。
此前数字是双重假象: (1) 提交 2562ff6 的 typedef 多传了 C/D 三参数,
gemmEx 从未真正执行, 当时测到的是陈旧二进制里 sgemm+残留
SetMathMode 的效果; (2) app 级基准含分配开销。两处均已修正。

**GEMM 类四算子(app 级, 数据常驻, 含分配开销)**:

| 算子 | 朴素内核 | cuBLAS 后 | 加速比 |
|---|---:|---:|---:|
| linear 4096×2048×2048+bias | 0.34 TF/s | 16.13 TF/s | **48×** |
| conv2d 8×16×32×32→32×3×3 | 0.83 TF/s | 0.17 TF/s* | — |
| attention 4×8×256×64 | 0.70 TF/s | 0.70 TF/s* | — |

\* conv2d/attention 小负载下计算仅 ~50µs, 每次调用的 scratch
im2col/P 张量分配(cudaMalloc+cudaFree 含隐式同步)占主导——
**GPU 缓存分配器是下一个必须项**(机制变更, 待用户审核)。

数值正确性: linear/conv2d/attention 新增 CUDA↔CPU 对拍测试
(L=48/D=40 非方阵锁死回归); 顺带发现并修复 CPU attention_ref
存量 bug(gemm 辅助 at 标志只转置 A, L≠D 时 K 按 [D,L] 误读,
L==D 时两种布局巧合相同故从未暴露)。

## 2026-10-16 · GPU 异步分配器: cudaMallocAsync 消除分配开销

改动: cuda_device.cu 中 alloc/free 改为 cudaMallocAsync/cudaFreeAsync
(默认流, 流有序免隐式同步), available() 一次设置默认池释放阈值上限
(空闲块留池复用)。约 15 行, 零新增全局状态。

**端到端 gpu_bench 对比(改前 → 改后, 同一基准)**:

| 基准 | 改前 | 改后 | 提升 |
|---|---:|---:|---:|
| matmul 1024³ TF32 | 5.88 TF/s | 21.90 TF/s | 3.7× |
| matmul 2048³ TF32 | 13.11 TF/s | 24.97 TF/s | 1.9× |
| matmul 4096³ TF32 | 18.80 TF/s | 24.74 TF/s | 1.3× |
| matmul 4096³ FP32 | 15.99 TF/s | 20.13 TF/s | 1.3× |
| linear 4096×2048×2048+bias | 16.13 TF/s | **31.58 TF/s** | 2.0× |
| conv2d 8×16×32×32→32×3×3 | 0.447 ms | **0.051 ms** | 8.8× |
| attention 4×8×256×64 | 0.770 ms | **0.270 ms** | 2.9× |

- 端到端 TF32/FP32 比恢复到 ~1.3×, 与内核级探针(42.4/32.2)一致,
  证实此前差距确为分配稀释;
- 4096³ 端到端(24.7)仍低于纯内核(42.4): 余量为基准间时钟状态
  与 d2h 同步拷贝, 非分配问题;
- conv2d 首次超过旧朴素内核(0.091ms); attention 端到端 2.9×。

## 2026-10-16 · GPU FP16 混合精度(计算转半精度, 存储/累加仍 FP32)

`Runtime::set_precision(FP16)`: gemm 原语入口把 A/B 转 FP16 scratch
(带步长转换内核, 列切片/权重布局均覆盖), cublasGemmEx(16F, 16F, 32F,
COMPUTE_32F); 输出仍写 FP32。训练配 GradScaler(动态损失缩放)防下溢。

| matmul(端到端) | FP32 | TF32 | FP16 |
|---|---:|---:|---:|
| 1024³ | 16.5 | 20.5 | 23.8 TF/s |
| 2048³ | 18.7 | 24.7 | 28.6 TF/s |
| 4096³ | 19.8 | 24.8 | **30.9 TF/s** |

FP16/TF32 = 1.25×(端到端含 2 个转换内核的读写与 scratch 分配;
纯 GEMM 内核收益更高)。FP16 数值: matmul/linear 对拍 2% 相对容差通过;
GPU FP16+GradScaler 训练 60 步: 损耗下降, 有限性达标。

## 2026-10-16 · oneDNN 探针(委托决策数据, 未实施)

环境: oneDNN v3.13.4 源码构建(CPU-only, OpenMP/VCOMP140),
i5-14600KF; 探针含数值抽查(c[0]/y[0] 与手算一致)。
GitHub 现行版本不再发 Windows 预编译包(仅 v1.7/2021 太旧),
pip 的 onednn 轮子是空壳(仅文档)——部署需源码构建或随包分发 DLL。

| 负载 | znn 现状(Eigen+OMP) | oneDNN | 加速比 |
|---|---:|---:|---:|
| matmul 512³ | 184.7 GF/s | 494.3 GF/s | **2.7×** |
| matmul 1024³ | 195.4 GF/s | 753.5 GF/s | **3.9×** |
| matmul 2048³ | — | 902.3 GF/s | — |
| conv2d 8×16×32×32→32×3×3 | 17.7 GF/s | 357.0 GF/s | **20×** |

实施路径(已批准方向): dynlib 加载 dnnl.dll(缺失回落 Eigen) +
matmul/linear 走 dnnl_sgemm(一期) + conv2d 走 primitive API(二期)。

## 2026-10-18 · oneDNN 全算子委托实施(dnnl.dll 动态加载, 缺失回落 Eigen/ref)

覆盖: 13 逐元素(add/sub/mul/div/neg/exp/log/sqrt/relu/gelu/sigmoid/
tanh/silu)+ softmax(任意维)+ sum/mean(≥1M 元素, 小规约 ref 更快)+
matmul/linear(dnnl_sgemm)+ conv2d + max/avg_pool + layer_norm +
batch_norm(推理)。ZNN_NO_ONEDNN="family,..." 可按族禁用(A/B 排查)。
引擎/流一次性缓存(小算子高频调用的开销大头)。

| 基准 | Eigen(禁用 oneDNN) | oneDNN | 加速比 |
|---|---:|---:|---:|
| matmul 128³ | 96 GF/s(OMP) | 72-97 GF/s | ~1×(小矩阵无益) |
| matmul 512³ | 185 GF/s | **403 GF/s** | 2.2× |
| matmul 1024³ | 195 GF/s | **686 GF/s** | 3.5× |
| conv2d 8×16×32×32 | 5.2 ms | **0.97 ms** | 5.4× |
| MLP 训练步(B=64) | 13.2-14.8 ms | **8.5 ms** | 1.55× |
| MLP 推理步 | 5.0-6.1 ms | **0.11 ms** | 45× |
| MNIST 5 epoch | 83 s | **42 s** | 2.0×(97.33%) |

排查记录(性能诊断方法论): 首版 MLP 训练反而慢 3.6× —— 逐层分段计时
(fwd/bwd/step)+ 逐算子微基准(µs 级)+ 按族禁用二分定位:
1. linear_eigen.cpp 存在两个同名实现, oneDNN 钩子接在未注册的死代码上
   (带 bias 的 Eigen 复合表达式路径 25ms/次 —— 合并后 83µs, 300×)
2. dnnl_sgemm 是行主序约定(文档明示, 异于 cuBLAS 列主序), 转置标志
   位置曾放错; NT 场景 trans_b='T'
3. 卷积原语第二参数是 DNNL_ARG_WEIGHTS(非 SRC_1), 传错则 query_md
   返回空 → 静默回落(表面"慢", 实为没走 oneDNN)
4. sum_into 通用路径每元素做步长算术(慢 20×) —— 补连续首/末维快速路径
   (受益于所有后端的 CPU 回落)
5. 小规约(<1M 元素)oneDNN 线程划分不合算 → 回落 ref

## 2026-10-19 · Vulkan 计算后端(RTX 4070 Ti SUPER 实测)

环境: Vulkan 1.4.341 驱动 / 本机 NVIDIA GPU / 手写 GLSL 着色器。
双内核按规模分发(同 cuBLAS): ≤~50 GFLOP 用 32×32 分块(占用优先),
大矩阵用 64×64 分块+双缓冲预取(B 装载摊销翻倍)。双内存类型:
≥64MB 分配走 BAR 显存(GPU 直读 VRAM), 小分配走系统内存
(实测更快: CPU 写缓存 + L2 吸收读; 池按类型分桶, 256MB 上限)。

| matmul | 峰值 | 稳态(多轮冷却均值) | CPU oneDNN |
|---|---:|---:|---:|
| 512³ | 348 GF/s | ~300(受 ~0.6ms/次固定开销限制) | ~200 |
| 1024³ | 612 GF/s | ~575 | 686 |
| 2048³ | **1365 GF/s** | ~1320(**CPU 的 1.9×**) | 686 |
| 4096³ | **1451 GF/s**(冷机) | ~600(热节流; 旧 32×32 内核仅 487 崩塌值) | — |

- 逐元素 16K 元素对拍 0 误差(13 算子共用一着色器);
  sum/mean/softmax 对拍通过; 18 算子原生, 其余透明回落 CPU
- 512³ 固定开销构成: 命令缓冲分配+submit+waitIdle(全同步往返,
  同步 Tensor API 的架构代价, 与 CUDA 路径的同步拷贝同性质)
- 4096³ 热节流说明: 桌面卡与 Windows 合成器共享, 持续负载降频;
  冷机首跑 1451 证明内核本身达到 1.45 TF/s

## 已知瓶颈(后续优化目标)

1. ~~GPU 反向路径存量缺口~~ **已解决(2026-12-10 核实)**: avg/max_pool、embedding 已有
   CUDA/Vulkan/Metal 原生梯度; mean/sum/permute 走 `grad_bcast_dispatch`/`sum_grad_into`
   全后端原生; attention/BN/LN/upsample2x/cat/stack/slice/reshape 的梯度用 Tensor 算子组合。
   证据: `ZNN_STRICT_NATIVE=1` 的 CUDA+VK 构建 ztestkit **1718 checks ALL GREEN**
   (Mac CPU+Metal 1150 ALL GREEN)。
2. h2d/d2h 仍用同步 cudaMemcpy(小张量无所谓, 流水线场景需
   异步拷贝 + pinned memory);
3. conv2d im2col 有一次显式拷贝, 可用 stride-map 直接 GEMM 消除;
4. autograd 节点为裸 new, 未引入节点池(DESIGN §13.3 规划项)。

---

## 三后端全算子吞吐表(2026-10-21, Vulkan 构建; CUDA/Metal 各自构建跑同表)

| 算子 | 形状 | CPU | Vulkan | CUDA | Metal |
|---|---|---|---|---|---|
| matmul | 128³ | 32 GF/s | **60 GF/s** | — | — |
| matmul | 512³ | 151 GF/s | **372 GF/s** | — | — |
| matmul | 1024³ | 122 GF/s | **824 GF/s** | — | — |
| linear | 256×512×256 | 95 GF/s | **352 GF/s** | — | — |
| conv2d | 4×3×32×32→16 | 0.44 ms | **0.08 ms (5.6×)** | — | — |
| attention | 1×4×128×64 | 2.14 ms | 1.95 ms | — | — |
| add(bw) | 4M elems | 8.7 GB/s | **14.1 GB/s** | — | — |
| softmax | 256×1024 | 0.97 ms | 1.38 ms | — | — |
| embedding | 8×128 | ~0 ms | 0.05 ms | — | — |
| layer_norm | 64×512 | **0.03 ms** | 0.10 ms | — | — |

**观察**: Vulkan matmul 512³+ 达 CPU 2.5-6.7×(oneDNN CPU vs 直接着色器 GPU);
conv2d 5.6×(直接内核 vs im2col+GEMM CPU); 逐元素受同步往返限制(3.6ms
固定开销); softmax/LN 小形状受每派发 0.6ms 提交开销主导; embedding/
LN 小于 0.1ms 属可接受. Metal 端由用户 Mac 构建后跑同 zbench 补全.

### Metal 补全(Mac mini AppleClang 21 / arm64, 用户实跑 2026-10-21)

| 算子 | 形状 | CPU(M1) | Vulkan(4070TiS) | Metal(M1) | Metal/CPU |
|---|---|---|---|---|---|
| matmul | 128³ | 38 GF/s | 60 GF/s | 19 GF/s | 0.5× |
| matmul | 512³ | 74 GF/s | 372 GF/s | 158 GF/s | **2.1×** |
| matmul | 1024³ | 97 GF/s | 824 GF/s | 276 GF/s | **2.8×** |
| linear | 256×512×256 | 95 GF/s | 352 GF/s | 139 GF/s | 1.5× |
| conv2d | 4×3×32×32→16 | 0.25 ms | 0.08 ms | 0.26 ms | ~1× |
| attention | 1×4×128×64 | 2.6 ms | 2.0 ms | 3.5 ms | 0.7× |
| add(bw) | 4M elems | 17.6 GB/s | 14.1 GB/s | **43.0 GB/s** | **2.4×** |
| softmax | 256×1024 | 0.43 ms | 1.38 ms | 0.52 ms | ~1× |
| embedding | 8×128 | ~0 ms | 0.05 ms | 0.18 ms | — |
| layer_norm | 64×512 | 0.04 ms | 0.10 ms | 0.37 ms | 慢 |

**Metal 观察**:
- 大 GEMM(512³+)充分发挥 M1 GPU: 276 GF/s = CPU 2.8×(统一内存带宽优势)
- 逐元素带宽 43 GB/s 遥遥领先(共享内存零拷贝, vs Vulkan 14 GB/s 跨 PCIe)
- 小形状(LN 0.37ms / embedding 0.18ms)受每内核 dispatchThreads+waitUntil
  同步往返主导(M1 ~0.1ms/次, 积小成多)
- conv2d/attention 与 CPU 持平(直接法内核, 未做分块/寄存器优化)
- CPU 侧 matmul 74-97 GF/s 为 oneDNN 无 OpenMP 构建下的单线程性能

---

## 三后端全量对比表(2026-10-21 最终版, 含用户 perf 更新后的代码)

| 算子 | 形状 | CPU | Vulkan(4070TiS) | CUDA(4070TiS) | Metal(M1) |
|---|---|---|---|---|---|
| matmul | 128³ | 40 GF/s | 59 GF/s | **428 GF/s** | 19 GF/s |
| matmul | 512³ | 196 GF/s | 369 GF/s | **8441 GF/s** | 158 GF/s |
| matmul | 1024³ | 178 GF/s | 849 GF/s | **21158 GF/s** | 276 GF/s |
| linear | 256×512×256 | 161 GF/s | 349 GF/s | **2969 GF/s** | 139 GF/s |
| conv2d | 4×3×32×32→16 | 0.49 ms | 0.06 ms | **0.03 ms** | 0.26 ms |
| attention | 1×4×128×64 | 0.80 ms | 1.93 ms | **0.12 ms** | 3.51 ms |
| add(bw) | 4M elems | 9.5 GB/s | 14.1 GB/s | **1281 GB/s** | 43.0 GB/s |
| softmax | 256×1024 | 0.94 ms | 1.29 ms | **0.015 ms** | 0.52 ms |
| embedding | 8×128 | ~0 ms | 0.05 ms | **0.015 ms** | 0.18 ms |
| layer_norm | 64×512 | 0.03 ms | 0.056 ms | **0.016 ms** | 0.37 ms |

### 后端特征总结

**CUDA(4070 Ti SUPER 16GB)**: 全算子碾压级优势——matmul 1024³ 21.2 TF/s
= Vulkan 25× = CPU 119×; 逐元素带宽 1281 GB/s(显存直访); 小算子
0.015ms 级(kernel launch 开销下限). **训练首选**.

**Vulkan(同卡)**: 逐元素带宽 14 GB/s —— 跨 PCIe 瓶颈(HOST_VISIBLE
系统内存映射, 非显存直址); matmul 849 GF/s = CUDA 的 1/25(朴素
32×32 分块 vs cuBLAS 高度调优). **跨平台推理可用**.

**Metal(M1)**: 逐元素 43 GB/s 统一内存带宽最强(零拷贝); 大 GEMM
276 GF/s = M1 CPU 2.8×(GPU 均衡架构); 小算子受 ~0.1ms/次同步往返.
**Mac 端推理首选**.

**CPU(oneDNN)**: matmul 178-196 GF/s; 逐元素 9.5 GB/s(单线程 Eigen).
**兜底基线**.

## Vulkan 内存放置开关(ZNN_VK_LOCAL, 2026-10-26)

| 负载 | 默认(sysRAM<64MB) | ZNN_VK_LOCAL=1(全 BAR) |
|---|---|---|
| UniFP CNN @320(多小算子) | 71.7 ms | **19.5 ms(3.7×, 51fps)** |
| UniFP CNN @640 | 336.9 ms | **64.2 ms(5.2×)** |
| matmul 512³(流式 GEMM) | **1.50 ms** | 33.4 ms(回退 22×) |
| matmul 1024³ | **11.5 ms** | 13.9 ms |

结论:放置最优解按访问模式分化(CNN 逐算子往返 vs GEMM 流式),默认
维持原策略;CNN/推理类负载设 ZNN_VK_LOCAL=1。ztestkit 339 两种放置均绿。

## [C0] 算子级 profile(2026-12-08, ZNN_PROFILE_FILE, unifp@640 图, 13 次前向累计)

| 后端 | 前向均值 | 占比前五(host 侧) |
|---|---|---|
| CPU(dnnl 在位) | ~780ms | **mean 87.8%** · conv2d 4.9% · attention 2.4% · silu 0.9% · add 0.9% |
| Vulkan | ~40ms(稳态) | mul 16.5% · add 15.8% · mean 15.2% · conv2d 9.9% · div 8.0%(host 提交口径) |
| CUDA | ~17ms | conv2d 83.3% · linear 3.4% · mean 3.1% · silu 2.7% · add 1.9% |

**结论(C 系列优先级据此修订)**:
1. CPU 瓶颈不是 conv 而是 **mean(dim=1) 通道归约**(LN 复合组件, 1652 次调用占 87.8%)——
   C 系列第一优先改为 mean/reduce CPU 内核(oneDNN reduce 布局适配或 tiled 归并), conv_fused 降级其后;
2. CUDA 分布符合预期(conv 主导), 无异常;
3. VK 为 host 提交口径(延迟提交模式含 flush 等待), 设备侧归因需 GPU timeline, 表内仅作相对参考。
profile 修复: CSV key 分隔符 ','→';'(原与列分隔冲突)。

## [C1.0] dnnl 成对部署(2026-12-08)

机制: `third_party/onednn/bin/dnnl.dll`(预编译,不锁版本)→ `zbuild_dll.bat` 成对拷贝进 build-dll;
缺库时一次性 stderr WARN(终结静默降级)。同会话同二进制 A/B(unifp@640 CPU):

| 状态 | 前向 | 加速 |
|---|---|---|
| 缺 dnnl(Eigen 回退 + WARN) | 4.06–4.19s | 1× |
| 成对部署(oneDNN 生效) | **0.69–0.73s** | **5.9×** |

部署态全后端: unifp@640 cpu 0.69s / cuda 16.6ms / vk 34.6ms;yolo@128 cpu 9.1ms / cuda 4.7ms / vk 6.9ms。

## [C1.1] OMP 回归 CUDA 构建(2026-12-08)

`CMakeLists` 去除 `NOT ZNN_CUDA` 门控(DLL 形态)。结果: **稳定性通过**(连续 3 次 CPU 前向零崩溃,
历史 0xC0000409 系静态库场景不复现);**性能 ±0**(689–726ms → 705–760ms, 微降 ~3%):
C0 已证 mean 占 87.8% 而 mean 走 ref 无 omp 区;小算子(silu/add/mul)region 在 x64 grain=0
默认下全线程启动, 线程开销>计算 —— 该回归由 C1.2(x64 默认 grain + 线程统一)收口。
OMP 保留开启: 后续 mean/LN/Eigen 内核线程化依赖它。

## [C1.2] 线程统一(2026-12-08)

新增公共 API `Runtime::set_cpu_threads(n)`: 一口配置 znn OMP 区(与 dnnl.dll 共享 vcomp140,
一处生效两端)+ Eigen GEMM;ZNN_CPU_GRAIN 默认粒度统一 32768 元素/worker(原 x64=0 恒满线程)。
实测: **±0**(762–818ms 波动内)—— C0 已证 mean 占 87.8% 且走单线程 ref,
线程项在其修复(C2')前为二阶量。API 已导出(dumpbin 验证), modelkit cpu_threads 可直接接入。

## [C2'] mean/reduce CPU 修复(2026-12-08, C0 改写后的第一优先)

根因: onednn::reduce 的 <1M 元素回落门对 strided 通道归约(NCHW dim=1)误杀 —— ref 跨步访存
是灾难路径(unifp 全部 mean 调用 460K–920K 全部落 ref, 占 CPU 87.8%)。
修法: 回落门仅保留给末维连续归约(ref 顺访缓存本就快); mean 尾缩放改原地单遍(免临时张量+回拷)。

| 指标 | 修前 | 修后 |
|---|---|---|
| unifp@640 CPU 前向 | 705–818ms | **165–190ms(4.3×)** |
| err(4 输出) | ~1e-5 | 1.1e-5/3.4e-5(不变) |
| mean 占比(profile) | 87.8% | 30.3% |

修后全后端: unifp@640 cpu ~175ms / cuda 17.9ms / vk 34–38ms;yolo@128 cpu ~11ms / cuda 5.0ms / vk 7.3ms。
**新榜首: attention 48.9%**(CPU 侧组合 Eigen matmul)—— 下一刀; mean 余量 30.3%(疑 per-call pd 创建,
pd 缓存候选)。

## [C0'] 三模型 CPU 占位复测（12-08）

该条目是 ZModelKit 图级占位数据（图执行器/折叠后的算子构成），已迁移至
`ZModelKit/docs/performance.md` §8 [C0']。本文只保留 znn 内核/后端数据。

## [A1] znn 侧: `Tensor::batch_norm` 公共静态（2026-12-08）

图执行器的 batchnorm 节点原为 5 个逐元素算子组合（sub/div/sqrt/mul/add），
改为单一算子后，znn 侧补 `Tensor::batch_norm(x,w,b,mean,var,eps)` 公共静态
（算子 SB2 起全后端原生）。图执行器接线与三模型收益属 ZModelKit，
见 `ZModelKit/docs/performance.md` §8 [A1]。

## [A2] attention CPU: oneDNN sgemm + 行并行 softmax(2026-12-08)

诊断链: 裸探针 [1,4,1600,64] 86ms;分段计时证实 GEMM 仅 12.5ms、**串行 softmax 行循环 54ms**;
线程扩展性 1.46× 复核。修法: 两次 dense 乘法优先 onednn::gemm(dnnl_sgemm 行主序,
库缺失回落 Eigen), scale 并入 softmax 首遍, 行间 omp 并行(cpu_workers)。

| 指标 | 修前 | 修后 |
|---|---|---|
| 裸 attention [1,4,1600,64] | 86.1ms | **13.8–16.3ms(6×)** |
| unifp 图内 attention([1,4,400,64]×2/前向) | 16.8ms/前向 | **0.8ms/前向(21×)** |
| unifp@640 CPU 端到端 | 165–190ms | 170–187ms(Δ~10ms, 噪声带内) |

err 1.1–4.3e-5 不变。端到端未随动的原因(诚实记录): 图内 attention 形状 L=400 本就只 ~17ms,
占比被 profile 通胀高估; 当前 CPU 墙上真实大头 = **mean(127 次/前向 × ~1ms/次)** → A3。

## [A3] mean/sum CPU: 原生并行规约替换 oneDNN reduction(2026-12-08)

原设计(pd 缓存)先行证伪: 缓存命中后端到端无变化(193–213ms, 噪声带)—— oneDNN pd 创建
本就走内建原语缓存, 非真开销。裸探针定位真凶: oneDNN reduction 对 strided 通道归约
([1,96,160,160] dim=1)2.91ms vs 手写 OMP 块内流式累加 0.287ms(**10×**), 逐位一致(err=0)。
修法: shared.cpp 新增 `sum_into_mt`(输出按块切分, 块内"清零→逐 reduce 步连续流读→缩放",
scale 折叠 mean), mean/sum CPU 槽改走原生; oneDNN reduce 委托+dynlib reduction_pd 符号
一并删除(无死注册)。

| 指标 | 修前 | 修后 |
|---|---|---|
| 裸 mean [1,96,160,160] dim=1 | 2.91ms | **0.078ms(37×)** |
| unifp@640 CPU 端到端 | 170–187ms | **124–160ms(median ~140, 1.3×)** |
| mean 段(profile, ÷14 前向) | ~107ms/前向(45.9% 含通胀) | **~24.5ms/前向(17.2%)** |
| err(4 输出) | 1.24e-5…4.3e-5 | 逐位不变 |
| 消费 | — | oneDNN reduction 路径删除(探针证实对通道归约慢 10×) |

修后全后端复测: unifp@640 cpu 124–160 / cuda 17.0–18.1 / vk 32.6–42.4ms;
yolo@128 cpu 5.8–6.5 / cuda 2.4 / vk 4.9–5.1ms; unet@128 cpu 10.1–11.8 / cuda 1.3 / vk 6.5–8.3ms
(GPU 路径不受影响, 无回归)。回归: ztestkit STRICT cpu 584 + vk 1146 ALL GREEN, znn_test 通过。
勘误(初版此行除错了前向数, 实际 1+3+10=14 次): profile 口径 op 主机时间 234→142ms/前向 ≈ 全墙;
图走查本身 ~5ms。783 算子调用/前向, 修后构成: conv2d 46ms(86 次)/mean 24.5(118)/attention 17(2)/
elementwise 家族 45.7ms(sub 10.7+silu 9.3+add 7.9+sqrt 7.8+mul 5.9+div 3.9+sigmoid 0.2, 525 次)/
其余 ~9。下一候选: elementwise 融合(最大块)与 conv blocked layout(A4)。

## [S1] conv+BN 推理折叠（12-08）

加载期图变换，属 ZModelKit 推理副本（`CloneForInference`），已迁移至
`ZModelKit/docs/performance.md` §8 [S1]。

## [S2] znn 侧: `Tensor::layer_norm` / `layer_norm_silu` 公共静态（2026-12-08）

图级 LN 复合折叠（11 节点→1，937→约 400 节点）属 ZModelKit 推理副本，
已迁移至 `ZModelKit/docs/performance.md` §8 [S2]。znn 为此把内部 layernorm
apply 暴露为公共静态（`Tensor::layer_norm` / `layer_norm_silu`）；GPU 收益
主要来自图节点数减少，CPU 来自单遍融合内核。

## [S3] znn 侧: CUDA 图捕获/重放基建（2026-12-08）

znn: CUDA 后端全量迁到单一非阻塞执行流（50 个 launch 位/分配/拷贝/cuBLAS 绑定），
`Runtime::cuda_graph_begin/end/replay/cuda_synchronize` + `Tensor::copy_from` 公共 API；
捕获期分配=图内存节点（地址跨重放稳定，free() 自动豁免）。

附带修复两个真 bug：(a) `available()` 每次分配重跑 cudaSetDevice/cudaFree/pool 属性
→ 捕获作废，改静态缓存；(b) `memset0_cuda` 留在遗留默认流 → 与非阻塞流竞态
（yolo BN 折叠的 zeros 触发，err 9~14 且逐次不同；修复后三跑逐位一致）。

推理会话侧的接入（暖机 2 轮后捕获、重放=暂存拷贝+整图提交、失败永久回落）
属 ZModelKit，实测收益持平，见 `ZModelKit/docs/performance.md` §8 [S3]。

## [S4] A4 打通（12-08）

纯 ZModelKit 改动（推理会话进入即 `set_grad_enabled(false)`，激活 CPU 的
NHWC/blocked 布局直传），已迁移至 `ZModelKit/docs/performance.md` §8 [S4]。

## [P1] CPU 线程纪律调查(负结果, 2026-12-09)

工具: probe_profile(折叠图逐节点计时, 与 InferSession 同口径)。现状 unifp@640
按 op: conv2d 35.9(33.8%)/LN 家族 38.7(36.5%)/attention 18.4(17.4%)。
线程扫描(同进程, OMP_NUM_THREADS, znn+dnnl 共享 vcomp140):

| threads | 1 | 2 | **4** | 8 | 20(默认) |
|---|---|---|---|---|---|
| unifp@640 节点总耗 ms | 202.5 | 110.6 | **68.3** | 74.2 | 97.3 |
| conv2d | 133.5 | 73.3 | 44.4 | 44.2 | 30.8 |
| layernorm_silu | 28.9 | 15.2 | **10.0** | 15.4 | 32.7 |
| attention | 8.4 | 5.5 | **3.6** | 3.8 | 18.6 |

端到端 benchmark 复核: t4 中位 70.5 vs 默认 99.7ms(err 不变)。unet 相反
(conv 占 90%): t4=11.1/t8=9.8/t20=9.9 —— **不存在全局最优线程数**。

两个失败尝试(均实测后回退/不采纳): (a) 小 GEMM 前后 omp_set_num_threads
钳制到 4(ICV 调用线程私有): attention 18.4→12.5 但 silu 3.1→7.6/sigmoid
0.28→4.7(vcomp 队伍收缩后的唤醒风暴落在后续 eltwise 区), 总 106.4→115.7
净负, 已回退(同二进制关 gemm 家族即恢复 3.6/~0.3, 因果确证); (b) ZNN_CPU_GRAIN
调大只压 znn 小区线程: LN 反而 52.9 —— 20 线程 conv 区的 spin-wait 会踩掉
任何随后的小区, 子集队伍救不了。OMP_WAIT_POLICY=passive t16=80.8 部分缓解
(env 属部署侧)。

结论: vcomp 上混合大小内核负载无进程内安全的线程纪律; 小区受害的根治
靠内核侧(P2 LN 重写/P3 attention 批量化削小区数量)。部署指南:
小算子密集图(unifp 类)推荐 Runtime::set_cpu_threads(4)(或 OMP_NUM_THREADS=4),
conv 密集图(yolo/unet 类)保持默认; 现有公共 API 已覆盖, znn 代码零改动。

## [P2] LN dim=1 内核重写 + silu 单区融合(2026-12-09)

裸分解(probe_ln): 旧内核即使单线程也距内存界 ~10×(FP64 4-lane 逐行 + 动态
Eigen); 更大头是 NHWC 输入的 silu 走**独立 dnnl eltwise 尾声** —— 每节点两个
并行区 + 原语创建, t20 下 0.3MB 小层 0.8ms(其中计算 <0.1ms)。
修法: (a) 两分支内核重写为全 SIMD 两遍统计(μ → Σ(x−μ)², 免 FP32 相消;
行驻 L1 二读近免费) + 一遍仿射; (b) silu 直接融进 LN 内核(两布局同路径),
删除 NHWC 的独立 eltwise 尾声路径; (c) grain 调粗(262144)实测反而劣化
(融合后单区可线程化, 14 线程又变快) → 保持 32768 不动。

| 指标(同日多轮, 机器热态波动 ±20%) | 旧 | 新 | 加速 |
|---|---|---|---|
| unifp@640 LN_silu 段(probe) | 32.7–35.3ms | **21.4–24.8ms** | **~1.45×** |
| layernorm 段(13 次) | 3.4–4.3ms | 3.0–3.4ms | ~1.2× |
| 裸 [96,160,160] plain silu 变体 | 0.95ms(含尾声区) | 0.62ms | ~1.5× |

端到端 unifp@640 当时段 106–130ms(机器慢态, 与早间 97–108 不可比; 段级
A/B 为准)。err: unifp 1.2e-5×3 + 4.9e-5(out3 由 3.5e-5 微移, FP32 两遍
统计与 FP64 单遍的正常差异, 同量级); yolo 3.1e-5/unet 1.4e-5 逐位不变。
净代码 **-17 行**(20+/37-, 1 文件)。回归: ztestkit STRICT CPU 584 ALL GREEN。

## [P3] attention CPU 头并行重构(区数 12→3, 2026-12-09)

诊断链: attention 图内 t20 = 9.3ms/次, 但同结构孤立复刻仅 2.3ms(probe_att,
A/B 数值一致 err 7.8e-8)——差值全是并行区干扰。原结构每 attention =
8 个满线程 sgemm 区 + 4 个 softmax 区 = 12 个小区; dnnl.dll 的批量
dnnl_matmul 经反汇编确认 v1 兼容 7 参签名(含 bias 槽)后仍对 3D 批量/
转置步长 md 返回 unimplemented, 该路不通。
修法: 头并行 —— S/O 各一个外层区(num_threads=cpu_workers(·,BH), 每头
一线程, 嵌套 sgemm 因 vcomp nested=off 单线程执行), softmax 单区扫全部
B·H·L 行且**与 S/O 同队伍大小**(免中途扩缩队); 单头(B·H≤1)保留满线程
sgemm 旧形态。数学逐头不变, 仅调度重排。

| 指标 | 旧(逐头串行) | 新(头并行) | 加速 |
|---|---|---|---|
| unifp@640 attention 段(probe, 2 次/前向) | 18.4–18.9ms | **7.6–8.9ms** | **~2.4×** |
| 孤立复刻 [1,4,400,64](probe_att) | 2.28ms | 2.80ms | 干净环境微负(嵌套单线程 GEMM) |

端到端 unifp@640 同热态带 112–130→**87–97ms**(Δ 与 attention -11ms 及
干扰消减相符); yolo/unet 无 attention 不受影响。err: unifp
1.2e-5/1.1e-5/1.2e-5/4.1e-5(同量级)。回归: ztestkit STRICT CPU 584
ALL GREEN(含 attention 用例)。净代码 +6 行(1 文件)。

## [P4] unary 回落路径 NHWC 直传(2026-12-09)

勘误先行: 早间诊断"unary 打断 NHWC 链"不完整 —— relu/silu/sigmoid 等
主路径走 onednn::eltwise, 其 packed 分支(md NHWC 步长 + CpuLayout::read/write)
**本来就保持链**。早间"unet NHWC 净负 1.18×"为热态伪象: 当前二进制复测
同进程 unet ON 12.0(min 9.3) vs OFF 14.9(min 13.9) —— NHWC 净**正** 1.24×。
真正的缺口只剩回落路径: 无 dnnl.dll/家族关闭时 unary_kernel_fast 走
data<float>() 会材料化转置并回 plain。修法: 与 eltwise 同语义, packed 输入
经 CpuLayout::read/write 直传(逐元素布局不变式)。

| 指标 | 值 |
|---|---|
| 回落强制(ZNN_NO_ONEDNN=eltwise) unet@128 | 中位 ~12.3ms ≈ 主路径(此前链断会更差), err **逐位一致** 1.396e-5 |
| 默认路径三模型 | unet 9.0–11.6/yolo 4.4–5.6/unifp 94–104(热态带内, err 全部不变) |

回归: ztestkit STRICT CPU 584 ALL GREEN。净代码 +5 行(1 文件)。
unet 剩余差距定位: conv2d 占 90%(11.8ms/31), 布局工作已到头, 对齐 VK
(6.3–7.1ms)需小图 conv 内核侧投入(另立项)。

## [D1] 推理期卷积权重预打包(2026-12-10)

诊断: 图执行器走裸 `Tensor::conv2d`, 未使用 `PreparedConv2d`, 于是每个卷积在前向时都会
重新 reorder 权重。plan stats 实测(每次前向): unet@128 31 次, yolo@128 63 次, unifp@640 86 次,
`packed_bytes` 恒为 0(从未常驻)。

修法: `conv_layout` 的计划缓存 key 增加权重身份(数据指针 + numel + 32 点采样指纹, 防地址复用
读到陈旧打包权重); 仅当 `!Runtime::grad_enabled()`(推理)时调用已有的
`ConvPlan::prepare_weights()` 常驻打包权重。预算 `ZNN_CONV_PREPACK_MB`(默认 128MB),
`ZNN_NO_CONV_PREPACK=1` 关闭; 训练路径行为不变(权重会变, 仍每次重排)。

| 模型 CPU(Windows 14600KF) | 修前 | 修后 | 加速 | 常驻增量 |
|---|---:|---:|---:|---:|
| unet_smp@128 | 8.30 ms | **6.07 ms** | **1.37×** | 58.5 MB |
| yolov8n@128 | 4.31 ms | **3.07 ms** | **1.40×** | 12.6 MB |
| unifp@640 | 96.6 ms | **83.3 ms** | 1.16× | ~20 MB |

err 逐位不变(1.396e-5 / 3.123e-5 / 4.137e-5); 训练 4 步 loss 与修前逐位一致(resume_error=0)。
Mac M4 CPU(oneDNN): yolo 8.07→7.55 / unet 10.0→9.13 / unifp 64.1→66.9(噪声带内)。

## [VK-1] 首帧归因、管线缓存与可选 slab(2026-12-11)

首帧成本实测(Win/4070, unifp@640, 单进程 10 次前向):

| 项 | 首帧 run0 | steady run1+ |
|---|---:|---:|
| Run 墙钟 | 260–290 ms | 22–26 ms |
| CPU 侧录制(311 个顶层算子) | **228 ms** | 1.3 ms |
| 675 次缓冲分配 | create 0.5ms / **alloc 202–245ms** / bind 0.1ms / map 0.0ms | 池命中，≈0 |
| 13 条 pipeline | 冷 13.5ms → 热 4.0ms(磁盘缓存有效) | — |
| flush 内 submit / wait | 0.2ms / 35ms | 0.03 / 18.7ms |

归因: 录制期释放的缓冲进入隔离区(`g_quarantine`)，要等 flush 才能回池 → **首帧每个算子都在新建缓冲**。

尝试与结论:
1. **帧内提前排空**(隔离数达阈值就 flush 回池)：首帧 260→85ms，但下一帧 +165ms（池被用空，第二帧补齐），
   **两帧总量守恒** → 无效优化，代码已删除。
2. **可选 slab 子分配**(`ZNN_VK_SLAB_MB`，默认 0=关；按内存类型切大块 + `vkBindBufferMemory(offset)`)：
   首帧 unifp 274→249(1.1×，需 17×64MB≈1.1GB)、unet 79→49(1.6×)、yolo 117→27(4.4×)；
   ztestkit STRICT(slab=64) 1718 ALL GREEN，稳态不变。收益模型差异大、内存代价高 → 默认关闭。
3. **管线磁盘缓存**：`ZNN_VK_CACHE`，实测 13 条 pipeline 13.5→4.0ms（约省 10ms），保留。

结论: 首帧分配是"必须做的工作"，只能转移不能消除；长驻服务摊销≈0，只有一次性进程/移动冷启动值得开 slab。

## [P1–P4] 总验收: 交错双二进制 A/B(2026-12-11)

方法: worktree 构建 P2 前旧 DLL(b81db23 + 同期未提交 optim 等文件, 与新侧
共享)对照 e90c847 新 DLL, 同热窗交错各 2 轮(消机器热漂移), 仅文件名互换。

| 模型 | 旧(中位×2 / min×2) | 新(中位×2 / min×2) | 结论 |
|---|---|---|---|
| unifp@640 | 110.4, 104.7 / 105.9, 96.6 | **103.8, 93.7 / 95.9, 84.8** | **~1.09×(中位) / 1.12×(min), 两轮一致** |
| unet@128 | 7.80, 8.63 / 7.51, 7.63 | 11.8(尖刺), 8.93 / 7.69, 7.50 | **持平**(min 平价; 图内无 LN/attention) |
| yolov8n@128 | 6.16, 4.97 / 5.08, 4.72 | 4.82, 4.66 / 4.53, 4.50 | 带内持平偏正 |

段级(同日稳定带): LN 家族 38.7→~25ms(1.5×), attention 18.5→7.6(2.4×),
合计 -22ms 与端到端 min 差(-10~12ms)方向一致(剩余被 conv 热漂移吸收)。
err 全程同量级(unifp 1.2e-5×3+4.1e-5, yolo/unet 逐位不变)。
ztestkit 终态: CPU 590 + VK 1154 **ALL GREEN**(注: optimizer_resume 在本
工具沙箱内从工作区运行会因 %TEMP% 写策略误报, 从 TEMP 目录运行全绿,
非产品缺陷)。

## [S5] conv 尾部偏置+激活融合: 全后端对称算子 + modelkit 折叠(2026-12-12)

机制: `Conv2dOptions.activation`(None/Relu/Silu) + `conv2d` 可选第三输入
偏置 [O](内核内先加偏置再激活)。oneDNN 经 post_ops 进内核; CUDA gemm 路径
单遍尾声内核, 直接内核/分组路径内联; VK shader 尾部分支; Metal simd 路径
内联 + 尾声内核; ref/naive 同语义。训练上下文自动退化为 conv→add→激活组合
保证反传。modelkit `FoldConvActivation`(推理副本): conv 单消费者直连
silu/relu → 激活码写入 integers[7], 删除激活节点(yolo 163→106, unet 76→57;
unifp 的 conv 后是通道维 LN 链, 折成 layernorm_silu, 无可折对象)。
删除 Metal 专属 ConvFusedOptions 桥(架构债, [12-03] 遗留)。

`ConvPlan::run` 参数表按需拼装: 固定槽位时 scratch 且无 bias 的组合会向
执行器递入空句柄的 BIAS 项(现只在 has_bias 时追加)。

交错双二进制 A/B(S5 前 DLL vs S5 DLL, 各 5 轮取中位; **每帧末尾强制设备
排空 —— 与 InferSession 端到端同口径**, 旧臂数值与历史官方表逐项对齐)。
两轮有效测量: 轮 A=S5 后首测, 轮 B=全量重编 DLL 复测(见 [S5.1]):

| 模型 | cpu | vulkan | cuda |
|---|---|---|---|
| yolov8n@128 | 5.0→2.5 / 5.3→2.9 (**1.84–1.99×**) | 4.8→4.2 (**1.15–1.17×**) | 2.3→1.7 (**1.35–1.36×**) |
| unet@128 | 7.9→5.1 / 8.2→5.4 (**1.52–1.53×**) | 6.4–6.8→6.0–6.2 (**1.06–1.10×**) | 1.23→1.04–1.08 (**1.15–1.18×**) |
| unifp@640 | 93–105→79–95 (**1.11–1.18×**) | 21.5–22.1→21.2–23.7 (min 1.00, 带内持平) | 6.8→6.8 (持平) |

(初版本表 VK 列绝对值虚高 ~3-10×: 探针逐节点释放设备缓冲触发隐式同步
且延迟派发未排空; 修正协议后作废, 以本表为准。)

unifp 收益全部来自偏置融合(86 conv 全部 3 输入, 旧探针每 conv 多一次
广播 add); 激活折叠为零。err: yolo/unet/unifp × cpu/vk/cuda 全部
1e-5 量级(6.2e-6~4.1e-5), 与基线带一致。
ztestkit 终态(见 [S5.1] 修复后): CPU 静态版 6/6 轮 ALL GREEN(608 检查);
DLL 版 CPU+CUDA+VK 全设备 3/3 轮 ALL GREEN(1772 检查)。

## [S5.1] S5 同日回归修复与勘误(2026-12-12)

**(1) 训练上下文双重激活(S5 引入, 已修)**: 三输入重载的 grad 分支先调了
带激活的 2 输入重载, 再加偏置、再激活 → `silu(silu(conv)+b)`(实测与
`conv+bias+act` 相差 0.82~0.98, 梯度同样错)。影响面: `Conv2dLayer::forward_silu`
及带激活的三输入调用的训练态; 推理路径与 modelkit 训练图不受影响(训练图
不带 integers[7], 激活码恒为 None)。原用例没抓到, 因为梯度对拍是空校验:
`on(dev,x)` 的句柄拷贝共享同一个 `.grad()`, 比的是自己; 且零偏置下
"先偏置后激活"的次序无从区分。现改为叶子各自 clone + 非零偏置 + 训练态
输出对拍, 算子级用例补 x/w/b 梯度。变异验证: 把 bug 放回去, 新用例在
CPU/CUDA/VK 各报 10 项(共 30 FAIL); 修复后全绿。

**(2) 撤回"存量堆破坏缺陷"结论 —— 实为 build-dll 增量构建链接了陈旧目标
文件**。上一版此处写的"a1ea16c 干净构建即可复现 / ConvPlan 空偏置项致
oneDNN 堆破坏"两条均作废, 事实是:
- 本机代码页 936 下 `cl /showIncludes` 输出 **GBK** 字节, CMake 写进
  rules.ninja 的前缀是 **UTF-8**, ninja 按字节比对永不命中 ——
  `ninja -t deps` 显示全部目标文件 `#deps 0`。该构建树自建立起就感知不到
  头文件变化。
- Conv2dOptions 增 8 字节后, 71 个目标文件里 58 个仍是 12-08 的旧布局:
  `layer_factory.cpp.obj` 按旧尺寸分配, `conv2d.cpp.obj` 按新尺寸构造,
  恰溢出 8 字节(gdb 现场: 越界处是 pad/stride/dilation 内容 + 1 字节)。
- 链接关系明确后的对照(各 10 次): 旧头+旧 DLL 10/10 绿; S5 头+缝合 DLL
  10/10 崩; S5 真静态 10/10 绿; **S5 头+全量重编 DLL 10/10 绿**。此前
  "HEAD 可复现"的对照混入了头文件与 DLL 错配(所谓"静态"工具实际链的是
  当前目录的 DLL 导入库), 不成立。
- `tools/zbuild_dll.bat` 加护栏: 头文件比上次构建新即先 clean(robocopy
  `/L /XO`, 退出码与区域设置无关), 构建成功后同步镜像。仅 .cpp 变更时仍
  是增量构建。
- 复盘: [S5] 轮 A 的 A/B 数据出自缝合 DLL, 但图推理路径当时已逐模型逐
  后端对拍(err 1e-5 带), 且轮 B 全量重编后复测一致, 数据有效。

## [VK-2] Vulkan 空间卷积 implicit GEMM 分块内核(2026-12-13)

**归因更正**: 原计划的 ②"unifp VK LN 着色器"与 ③"yolo slice+cat 融合"依据
不足。逐内核 GPU 时间(时间戳查询, 末帧)显示 LN 只占 unifp 的 3.1%、yolo
无 LN, 真凶是**朴素 conv 内核**(一线程一输出, 每输出重读全部输入):

| 模型 | 墙钟 | 内核合计 | 朴素 conv | gemm | 其余 |
|---|---:|---:|---:|---:|---|
| yolov8n@128 | 4.49 ms | 3.44 ms | 2.36 (68.6%) | 0.72 (21.0%) | — |
| unet@128 | 6.11 ms | 5.52 ms | 5.40 (97.7%) | 0 | — |
| unifp@640 | 21.6 ms | 18.2 ms | 9.89 (54.6%) | 5.36 (29.6%) | softmax 6.6%, LN 3.1% |

**机制**: `shaders/conv_tile.comp` —— M=每组输出通道, N=空间位置, K=每组
输入通道×抽头; 不做全局 im2col, 每个 K 步经双缓冲共享块喂给寄存器块乘加。
线程块 32×8, 每线程 TM×TN 累加块; TM/TN/抽头数为特化常量, host 按
`ceil(工作组数/64) × K × cost[分块]` 选块(代价表由 29 形状 × 10 分块逐个
固定实测后最小二乘拟合, 选块总遗憾 0.3%)。累加次序与朴素核相同(通道外层、
抽头内层), 偏置+激活在尾部内联。步幅/填充/膨胀/分组/批量任意; 抽头 >128
或深度卷积(每组输入通道 =1, 无复用)仍走朴素核。仅 VK 后端内部换核, 算子
语义与其余后端不变。`ZNN_VK_CONV_TILE=0|TMxTN` 为同二进制对照开关。

调参过程中确立的三条 NVIDIA Vulkan JIT 事实(均靠 A/B 实测, 非推测):
1. **glslang 不认 GLSL 的 `#pragma unroll`**(LoopMerge control=0), 大循环体
   是否展开全凭驱动 —— 寄存器预取环若靠循环展开保持下标为常量, 在 VK 上
   退化成动态下标(比 nvcc 同构版慢 1.3–1.75×)。改为 DEPTH 组寄存器手写轮转。
2. **glslang 对聚合参数(数组/结构体)在调用点整体拷进拷出**; 流水各段写成
   宏内联进 main 而非函数。(实测这一条对指令数只影响 ±3%, 真正的开销在
   第 3 条, 但消除拷贝后结构更确定。)
3. **JIT 不做带副作用的 if-转换**: 条件存储/装载编成带收敛栅的分支。仅去掉
   装载段一个冗余守卫, 1x1 分块的静态指令数 1256→1080; 把稳态循环做成零分支
   (越界步钳制到末步重读 + 权重置 0; 越界槽写共享块废弃行)后, 29 形状总时间
   2106→1702 µs, 而静态指令数只再降 3%(1080→1048) —— 代价在分支气泡而非条数。

诊断工具: `ncu` 因 `ERR_NVGPUCTRPERM`(需管理员/面板放开性能计数器)不可用;
改用 nvcc 同构版(`cuobjdump -sass`)定结构, 再用
`VK_KHR_pipeline_executable_properties` 的寄存器数/Binary Size(=静态指令
数×16)作 VK 侧快速反馈。内部表示(PTX/SASS)驱动不提供(n=0);
`VK_KHR_pipeline_binary` 导出二进制时驱动崩溃, 均放弃。

**逐形状内核时间**(convbench, 29 个热点形状, 同形状 24 次派发取均值):

| 形状 (C, H×W → O) | 朴素核 | 分块核 (TMxTN) | 加速 |
|---|---:|---:|---:|
| 144, 80×80 → 144 | 1683 µs | 186 (4x4) | 9.0× |
| 224, 40×40 → 224 | 1109 | 140 (8x4) | 7.9× |
| 96, 80×80 → 96 | 766 | 106 (8x4) | 7.2× |
| 16, 640×640 → 8 | 709 | 220 (2x4) | 3.2× |
| 32, 320×320 → 16 | 704 | 127 (2x4) | 5.5× |
| 64, 160×160 → 32 | 684 | 97 (4x4) | 7.1× |
| 768, 8×8 → 256 | 551 | 142 (1x1) | 3.9× |
| 512, 4×4 → 512 | 364 | 95 (1x1) | 3.8× |
| 384, 16×16 → 128 | 282 | 97 (2x1) | 2.9× |
| 128, 64×64 → 32 | 248 | 47 (4x2) | 5.3× |
| 192, 32×32 → 64 | 204 | 67 (4x2) | 3.0× |
| 256, 8×8 → 256 | 185 | 49 (1x1) | 3.8× |
| 256, 4×4 → 80 | 183 | 48 (1x1) | 3.8× |
| 128, 16×16 → 128 | 96 | 34 (2x1) | 2.8× |
| 128, 8×8 → 80 | 93 | 25 (1x1) | 3.7× |
| 3, 128×128 → 64 (7×7, s2) | 53 | 18 (4x4) | 2.9× |
| 16, 128×128 → 2 | 15 | 12 (2x4) | 1.25× |
| 16, 32×32 → 16 | 14 | 6 (1x1) | 2.3× |
| **合计(29 形状)** | **8593** | **1704** | **5.04×** |

29 个形状无一慢于朴素核。深层小空间形状(512,4×4→512 等)只有 ~64 个工作组、
每 SM 8 个 warp, 1x1 分块每次乘加要 2 次共享内存读 —— 受延迟/共享带宽限制,
是剩余的卷积大头(unet 的 88%), 需要 split-K 才能再进。

**改后归因**(同口径逐内核):

| 模型 | 墙钟 | 内核合计 | conv_tile | 朴素 conv | 其余大头 |
|---|---:|---:|---:|---:|---|
| yolov8n@128 | 2.69 ms | 1.71 ms | 0.635 (37.1%) | 0 | **gemm 0.826 (48.3%)**, copy 0.136 |
| unet@128 | 2.14 ms | 1.60 ms | 1.405 (88.1%) | 0.117 | copy/common <0.06 |
| unifp@640 | 13.7 ms | 10.1 ms | 1.457 (14.4%) | 0.391 | **gemm 5.39 (53.3%)**, softmax 1.20, norm 0.56 |

(剩余朴素 conv: unet 是带步幅的 1×1 卷积, unifp 是深度卷积。)

**端到端交错双 DLL A/B**(HEAD 24d3efa 的 DLL vs 本块 DLL, 同一探针, 5 轮
交错取中位, 每帧强制设备排空):

| 模型 | cpu | vulkan | cuda |
|---|---|---|---|
| yolov8n@128 | 2.49→2.75 (噪声, 见下) | 4.21→**2.51 (1.68×)** | 1.78→1.73 (1.03×) |
| unet@128 | 5.09→5.05 (1.01×) | 5.97→**2.07 (2.88×)** | 1.07→1.05 (1.02×) |
| unifp@640 | 78.3→77.8 (1.01×) | 25.2→**14.2 (1.78×)** | 6.80→6.77 (1.00×) |

- 同二进制对照(VK, 新 DLL 内 `ZNN_VK_CONV_TILE=0` vs 默认): yolo 4.27→2.52
  (1.69×), unet 6.03→2.06 (2.93×), unifp 24.8→13.8 (1.80×) —— 与双 DLL 一致。
- cpu/cuda 代码未改。yolo cpu 首轮中位 0.91×(min 1.03×)经 12 轮交错 ×
  (5 预热+15 次)复测为 2.445 vs 2.41 ms, 属短跑噪声; unet cpu 同法 6.71 vs 6.47。
- VK 与 CUDA 的差距: unet 5.6×→2.0×, yolo 2.4×→1.45×, unifp 3.7×→2.1×。

**精度**: 累加次序与朴素核一致 —— 三模型 VK 输出对参考值的 max_err 与朴素核
逐项相同(yolo 2.38e-5/2.41e-5/2.00e-5, unet 2.00e-5, unifp 1.24e-5/9.5e-6/
1.24e-5/2.89e-5)。convbench 32 形状 × 10 分块 × {推理, 训练上下文} 全过
(容差 2e-4·(1+|ref|), 全部组合的最差 4.6e-5 @ ref 61, 相对 7.5e-7)。
**ztestkit**(干净 DLL, CPU+CUDA+VK): ALL GREEN 1802 检查; 新增
`convolution_large_kernel`(5×5/7×7/1×17/7×3 分段路径 + 13×13 回落)。

**负结果/未采用**: 双区制代价模型(单块/SM 与多块共驻两套代价)拟合残差更小
但选块遗憾更差(1.0–2.9% vs 0.3%); CUDA 同构版的预取深度 8/4/2 规则在 VK 上
保留, 但 4x8/8x8 分块几乎不会被选中; 2x4 分块的大空间形状(16,640×640→8)
仍比 nvcc 版慢 ~20%(工作组多、步数少, 序言占比高), 未深究。

## [VK-3] Vulkan GEMM 分块内核(2026-12-13)

**归因**: VK-2 之后, gemm 是 yolo/unifp 在 VK 上最大的内核 —— yolov8n@128 内核
1.71 ms 中 0.826 ms (48.3%), unifp@640 内核 10.1 ms 中 5.39 ms (53.3%); unet 不含
gemm。原核是 32×32 / 64×64 分块的通用核(交叉点 ~50 GFLOP)。

**机制**: `shaders/gemm_tile.comp` —— y[M,N] = a[M,K] × op(b)(b 为 [K,N], 或行主序
[N,K] 即 linear 的 w^T)。线程块 32×8, 每线程 TM×TN 寄存器累加块, 工作组算 (8·TM) 行 ×
(32·TN) 列; K 每步 8 个, a/b 块经双缓冲共享块喂给寄存器块乘加, DEPTH 组寄存器手写轮转
预取。沿 k 的累加次序与逐元素定义一致 —— 与原核**逐位相同**(gemmbench 28 形状 ×
17 种配置; K=1..66 × 5 形状 × 两种 b 排布 × 8 分块共 5280 例)。16 个分块 {1,2,4,8}²
按实测拟合的时间模型选:

    时间 ≈ 波数 ceil(工作组数 / 66) × (固定开销 + 每步耗时 × K 步数)

每步耗时(16 个)与固定开销由 68 个形状 × 16 分块逐个固定实测后最小二乘拟合。行距是
4 的倍数时结果整行按 vec4 写回。slab 子分配的子缓冲偏移提到至少 16B 对齐(缓冲基址
一律可按 vec4 访问)。仅 VK 后端内部换核, 算子语义与其余后端不变。
`ZNN_VK_GEMM_TILE=0|TMxTN` 为同二进制对照开关。

内核在本块内迭代了两处(独立计时器消融定位, 见"负结果"的工具说明):
1. **逐元素写回是少步数形状的主瓶颈**: 96×25600×24 (8x8) 去掉写回 73.6→15.2 µs,
   改 vec4 写回后 21.2 µs; 48 步的形状也有 9%(192×1600×384 8x4: 25.2→22.9)。
2. **不为多出的步白做乘加**: 主循环按 DEPTH 步整轮展开, K 步数不是 DEPTH 倍数时
   多出的步照样乘加和装载(1 步的形状做 8 次乘加)。改为守卫尾部(只做还存在的步)
   + 序言不预读不存在的步: 1×409600×8 (1 步) 31.2→19.6 µs, 96×25600×48 (6 步)
   23.3→20.0 µs。

**逐形状内核时间**(gemmbench, 同形状多次派发取均值; 58 个形状取自三个模型的 GEMM 调用):

| 形状 (M×N×K, tb) | 原核 | 新核 (分块) | 加速 |
|---|---:|---:|---:|
| 1×409600×8, 0 | 368.1 µs | 21.3 (1x4) | 17.3× |
| 48×25600×96, 0 | 147.9 | 21.6 (8x4) | 6.8× |
| 192×1600×384, 0 | 106.4 | 21.9 (8x4) | 4.9× |
| 256×400×512, 0 | 93.4 | 18.1 (4x2) | 5.2× |
| 512×512×512, 0 | 92.9 | 20.8 (4x4) | 4.5× |
| 256×16×512, 0 | 92.9 | 11.3 (1x1) | 8.2× |
| 1×128×512, 1 | 85.0 | 11.0 (1x1) | 7.7× |
| 96×25600×48, 0 | 77.0 | 21.2 (4x4) | 3.6× |
| 2×6400×48, 0 | 25.6 | 4.0 (1x4) | 6.4× |
| 1×96×24, 1 | 7.1 | 2.8 (1x1) | 2.5× |
| **合计(58 个形状)** | **2753** | **513** | **5.37×** |

58 个形状相对原核无一变慢(最差 2.32×)。

**分块选择标定**(同一内核; 按扫描矩阵里所选分块的时间求和, 排除运行间漂移):

| 选块表 | 58 个形状合计 | 距逐形状最优 |
|---|---:|---:|
| 块开始时的解析表(未标定) | 618.0 µs | 28.7% |
| 线性模型: 固定项 × 波数 + 每步耗时 × 步数 × max(1, 工作组数/66) | 499.8 | 4.1% |
| **每波模型(采用)**: (固定项 + 每步耗时 × 步数) × 波数 | **483.9** | **0.8%** |

线性模型低估不满一波的工作组(实测它们占一整波)。端到端上标定只值 unifp 的 2%
(同内核旧表→新表, 交错 7 轮: 9.35→9.16 ms), yolo/unet 在噪声内。

**端到端交错双 DLL A/B**(干净 DLL: HEAD 8134d58 vs 本块, 5 轮交错取中位, 每帧强制
设备排空):

| 模型 | cpu | vulkan | cuda |
|---|---|---|---|
| yolov8n@128 | 2.92→2.62 (噪声) | 2.52→**1.89 (1.33×)** | 1.69→1.74 (噪声) |
| unet@128 | 5.06→4.89 (1.03×) | 2.03→2.05 (0.99×) | 1.24→1.03 (噪声) |
| unifp@640 | 80.93→79.50 (1.02×) | 15.98→**9.50 (1.68×)** | 6.84→6.80 (1.01×) |

- 同二进制对照(VK, 本块 DLL 内 `ZNN_VK_GEMM_TILE=0` vs 默认): yolo 2.54→1.91
  (1.33×), unet 2.02→2.05, unifp 15.95→8.86 (1.80×)。
- unifp 的 Vulkan 基线本身在 12.6–16.0 ms 之间跳动(同一 DLL 不同轮次); 探针 DLL
  的另一轮 A/B 为 13.10→9.20 (1.42×)。**保守按 1.4× 报**。
- cpu/cuda 代码未改, 差异属短跑噪声(当天 CPU 计时漂移偏大, 见文末"分环节")。

**改后归因**(同口径逐内核):

| 模型 | 内核合计 | gemm | 其余大头 |
|---|---:|---:|---|
| yolov8n@128 | 1.71→1.03 ms | 0.826→0.132 | conv_tile 0.640, copy 0.141 |
| unet@128 | 1.60→1.59 ms | 0 | conv_tile 1.402 (88%) |
| unifp@640 | 10.1→5.80 ms | 5.39→1.07 | conv_tile 1.46, softmax 1.20, 逐元素 0.73, norm 0.58 |

VK 与 CUDA 的差距: yolo 1.45×→1.09×, unet 2.0×(未变), unifp 2.1×→1.4×。

**精度**: 三模型 VK 输出对参考值的 max_err 与 HEAD 逐项相同(yolo 2.384e-5/2.408e-5/
2.003e-5, unet 1.997e-5, unifp 1.240e-5/9.537e-6/1.240e-5/2.885e-5)。
**ztestkit**(干净 DLL, zbuild_dll 头文件护栏触发全量重建, CPU+CUDA+VK): ALL GREEN
1982 checks; 新增 `gemm_step_boundaries`(K=1..73 的步边界 × N 为/不是 4 的倍数 ×
matmul/linear)。

**负结果/未采用**(独立计时器 = 单次派发的 Vulkan 计算定时器, 各变体交错取最小):
- warp 间错开读/乘次序: 比 ping-pong 慢 5–25%。乘加预读(深度 2/3/4): 无增益
  (CUDA 微基准上的 10–23% 不迁移到 VK JIT)。vec4 槽装载: 大分块快 11–22% 但小分块
  慢 19–23%。逐步装载守卫: 少步数形状 +8–26%、中等形状 −1–8%, 相抵。
- 尾部的另一种写法(预取 1 步 + 紧凑循环): 步数是预取深度整倍数的形状慢 7–13%。
  无条件装载(把取零挪进尾部乘加): 无增益。
- 守卫尾部让驱动多分配寄存器(8x2 80→107, 8x8 128→189, 每 SM 驻留数下降), 代码
  体积近翻倍; 8x8 因此比"只换写回"的中间版本慢 9–21%, 扫描里只剩 4096³ tb=1 一个
  形状以它为最优。
- 与"只换写回"的中间版本逐行比对(各取最优分块): 58 个模型形状 48 个更快、5 个持平、
  5 个慢 2–6%(都是 3–5 µs 的小形状, 0.1–0.2 µs)。10 个大形状里 4096³ tb=1 慢 21%
  (专用显存下持平, 主机可见 BAR 显存下复现, 原因未查明), 但仍是 HEAD 原核的 2×;
  另两个 tb=1 大形状在扫描里偏慢, 单独复测是最终版更快。

本块确立的 NVIDIA Vulkan JIT 事实(接 [VK-2] 的三条):
4. **代码体积直接进热循环**: 热循环里内联一条从不执行的慢路径分支, 步耗时翻倍
   (8x8 1.20 vs 0.70 µs)。慢路径必须放在热循环之外。
5. 乘加段受共享内存→寄存器的带宽限制: 每步耗时 ≈ 乘加发射 + 片段寄存器开销, 效率
   上限 TM·TN/(TM·TN+TM+TN)(8x8 80%, 4x4 67%); 小分块则是共享内存延迟限制。
6. 独立计时器(专用显存)与 DLL(主机可见 BAR 显存)的结论可以不同, 回到 DLL 的内存
   类型复测才算数。

**三后端分环节归因**(本块之后的下一步依据):

CPU(探针的节点级计时, 同步执行):

| 模型 | 前向 | 占比 |
|---|---:|---|
| yolov8n@128 | 2.85 ms | conv2d 83%、add 6%、cat 6%、maxpool 3% |
| unet@128 | 6.08 ms | conv2d 91%、relu 3% |
| unifp@640 | 95 ms | conv2d 47–51%、LN+silu 22–23%、attention 8%、cat 4–5% |

CUDA(Nsight Systems 逐内核; "前向"取未挂 profiler 的值):

| 模型 | GPU 忙 | 前向 | 忙碌时间分布 | 内核外空隙 |
|---|---:|---:|---|---:|
| yolov8n@128 | 0.78 ms | 1.74 | conv 0.64 (82%: cuBLAS sgemm 0.43、im2col 0.10、bias+激活 0.11)、布局拷贝 0.10 | 0.96 (55%) |
| unet@128 | 0.86 | 1.03 | conv 0.76 (89%) | 0.17 (17%) |
| unifp@640 | 5.87 | 6.80 | conv 2.61 (44%)、输出回读 0.70 (12%)、linear 等 gemm 0.67 (11%)、attention 0.56 (10%)、逐元素 0.52 (9%)、LN 0.52 (9%) | 0.93 (14%) |

CUDA 的卷积走 im2col + cuBLAS sgemm(不是 cuDNN): unifp 的 im2col 占 0.94 ms, 另有
一个落到 SIMT cutlass 内核的 sgemm(0.44–0.63 ms)。

Vulkan(时间戳逐内核):

| 模型 | GPU 忙 | 前向 | 忙碌时间分布 | 内核外空隙 |
|---|---:|---:|---|---:|
| yolov8n@128 | 1.03 ms | 1.89 | conv_tile 0.64 (62%)、copy 0.14 (14%)、gemm 0.13 (13%) | 0.86 (46%) |
| unet@128 | 1.59 | 2.05 | conv_tile 1.40 (88%) | 0.46 (22%) |
| unifp@640 | 5.80 | 9.50 | conv_tile 1.46 (25%)、softmax 1.20 (21%)、gemm 1.07 (18%)、逐元素 0.73 (13%)、norm 0.58 (10%) | 3.7 (39%) |

VK 的 softmax 是逐头派发 8 次 × 150 µs, CUDA 是 2 次 × 238 µs。当天 CPU 绝对值漂移
大(同一 DLL: unet 5.05→7.4 ms, unifp 78→97 ms), 占比稳定, 原因未查明。
