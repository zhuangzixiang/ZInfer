# UniFP 受控微调与完整验证

## 待办及证据

- [x] CPU 最终性能验收：见 [第五阶段报告](OPTIMIZATION_PHASE5_20261026.md)。
- [x] 保留原权重及哈希；产物写入 `build/controlled_finetune_20261026/`，数据集只读。
- [x] 修复终评 mask IoU：原公式统计预测与 GT 相等像素比例，实际为像素准确率；改为前景交集/并集，双方为空时为 1。训练子集 `eval_seg_iou` 原公式正确。
- [x] 修复 LaPa 眼距索引：97/104 混入嘴部点，改为 66/79 两眼外角；本地编号图见 `landmark_indices.png`。原 0.0856 不再称为眼距 NME，需重算。
- [x] 终评固定 FP32；只加载验证元数据；读图失败/图与 mask 尺寸不一致不再静默跳过；参数错误及缺 PPM 数据明确失败。
- [x] 原权重完整验证，日志 `baseline.log`、结构化结果 `baseline.json`。
- [x] 启动 500 步 CUDA FP32 受控微调；记录配置、优化器、确定性采样位置，旧权重不覆盖。
- [x] 第一段 500 步完成（479.9 秒），完整验证全部任务改善；恢复三文件检查点继续训练。
- [x] 汇总第一段结论与已验收检查点（见下）；更长续训仍在运行，尚不能标为完成。
- [ ] 后续最多 4×500 步，每段完整验证与自动退化检查；状态写入 continuation.status.json。

## 原权重完整基线

权重 `UniFP/runs/ftk/abs_12000.ufp`，SHA256 `A1D7F65280175D7F4DDECBD188E36E78A45385CF881D2E22CB6AF205B64D1BB2`。

| 任务 | 全量范围 | 指标 |
|---|---|---:|
| 人脸框 | WIDER val 3226 张，GT 最小边≥10px | AP50 0.4168 |
| 大/中/小脸 | ≥64 / 32–64 / 10–32px | AP50 0.7100 / 0.6452 / 0.1567 |
| 关键点 | LaPa val 2000 张，匹配 1999 | 正确 66/79 眼距 NME 0.0722 |
| 分割 | P3M val_P 500 张 | 前景 IoU 0.8883 |
| 分割 | PPM-100 全部 100 张 | 前景 IoU 0.8239 |
| 人像框 | P3M，513 个 mask 连通域弱标注框 | AP50 0.9515 |

WIDER 是项目自定义 AP50，不能与官方 Easy/Medium/Hard 指标直接比较。NME 只统计匹配人脸，须同时报告匹配数。人像框为独立检测头，但此处 GT 来源为 mask 连通域，不能证明多人重叠场景的独立人物检测质量。

历史终评 0.9606 等“mask IoU”及“分割达标”结论撤回。分段训练曾重复采样和重置优化器，名义步数不能证明完整数据覆盖，也不能把所有精度不足归因为训练时间。

## 受控方案

第一段 500 步，batch=2 检测+1 分割，640，AdamW lr=1e-4、wd=0.025，关键点权重沿用 ×4，种子 1234。初始权重无历史优化器状态，因此是 warm start，不冒充精确续训。采样从批次 2000 开始以避开之前反复训练的首段；这不是已证实的历史总步数。新保存的 `.ufp/.optim/.state` 三文件必须一起保留，后续严格恢复。

第一段结束后用同一终评程序跑全部四个验证集。优先观察 AP50/NME，并检查 IoU、人像框 AP、匹配数有无明显退化。500 步是方向检查，不代表完整 epoch；若改善则进一步小段续训，若明显退化则保留原权重并检查学习率/采样/监督，不盲目延长。

在 ZInfer 下执行的第一段命令：

```powershell
$env:OMP_NUM_THREADS='8'
$env:ZNN_STRICT_NATIVE='1'
& ../UniFP/build/unifp_train.exe ../UniFP/data build/controlled_finetune_20261026/trial_500 500 2 1 ../UniFP/runs/ftk/abs_12000.ufp 0 4 2000
& ../UniFP/build/unifp_eval.exe build/controlled_finetune_20261026/trial_500/step_500.ufp ../UniFP/data all
```

训练目录必须为新目录，不可直接重跑覆盖。`eval_every=0` 只关闭训练内子集评估；段后单独执行的是完整验证。

归一化索引交叉核验：[PIPNet LaPa 测试定义](https://github.com/jhb86253817/PIPNet/blob/master/lib/test.py)指定 66/79；[MMPose LaPa 定义](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/lapa.py)中的镜像配对也支持 66↔79，而 97↔99、104↔105 并非一对眼角。本地真实标注绘制再次确认。

## 第一段结果与续训结论

| 指标 | 原权重 | +500 步 | 变化 |
|---|---:|---:|---:|
| WIDER AP50 | 0.4168 | 0.4398 | +0.0230 |
| 大 / 中 / 小脸 AP50 | 0.7100 / 0.6452 / 0.1567 | 0.7470 / 0.6680 / 0.2004 | 三档均改善 |
| LaPa NME（66/79） | 0.0722 | 0.0669 | -0.0053 |
| LaPa 匹配数 | 1999/2000 | 1999/2000 | 持平 |
| P3M 前景 IoU | 0.8883 | 0.9002 | +0.0119 |
| PPM 前景 IoU | 0.8239 | 0.8457 | +0.0218 |
| 人像框 AP50 | 0.9515 | 0.9673 | +0.0158 |

结论：第一段训练正常，继续有实际依据；检测、关键点和分割均有改善，但仍不能宣称达到最终产品精度。500 步日志全部有限，11 次健康采样分割梯度均非零。此处改善是完整验证集的观测，不是统计显著性检验，也不是最终测试集成绩。

已验收检查点：`build/controlled_finetune_20261026/trial_500/step_500.ufp`，保留同名 `.optim/.state`。权重 SHA256 `8038F2AD55865D2C2D1489F1B8D4386B7F5ED1F4BA62FC79183CD4C265629A05`，采样 global batch=2500。当前后续段已实际恢复此优化器与采样位置。

后续采用有上限的 4 段，每段 500 步，不是无限训练。`continue.py` 逐段运行训练、完整验证、结果解析；失败或明显退化停止。相对上一份接受权重：人脸 AP50 下降超过 0.01、NME 增加超过 0.003、任一分割 IoU 下降超过 0.005、人像框 AP50 下降超过 0.01、关键点匹配减少超过 5 张，判退化；若无 AP/NME/IoU 的明确改善也停止继续。阈值是本次工程保护条件，不代表统计置信区间。每段候选均保留，`continuation/accepted.json` 指向最近接受的权重，不覆盖原权重，也不把尚未验证的模型推广。

状态与证据：

- `continuation.status.json`：当前阶段、监督进程和训练/验证进程 PID。
- `continuation/train_001.log`、`eval_001.log`：各段训练与全验证日志。
- `continuation/result_001.json`：指标、退化判断、权重哈希。
- `baseline.log` 保留发现 NME 索引错误前的记录；其 NME 已由 `baseline_lapa_corrected.log` 替代。`baseline.json` 使用修正结果，并单独保留 legacy_wrong_nme，禁止混用。
- `manifest.json` 保留训练及两版评估程序哈希；原始权重仍未修改。

可以在 ZInfer 目录查看状态：

```powershell
Get-Content build/controlled_finetune_20261026/continuation.status.json
Get-Content build/controlled_finetune_20261026/continuation/train_001.log -Tail 15
```

CPU 性能测试在训练启动前已经完成；上述训练和评估期间未追加 CPU 性能结论。
