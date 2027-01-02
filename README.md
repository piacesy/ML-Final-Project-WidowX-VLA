# 仿真示范在视觉语言动作模型微调中的作用

**基于 WidowX 的 π₀ 与 OpenVLA 对比研究**

机器学习课程期末项目 · A 类实验研究

[阅读中文报告（PDF，8 页）](report/report.pdf) · [下载 P3 权重](https://huggingface.co/funny-ice/ML-Final-Project-WidowX-VLA-Pi0-P3) · [复现实验](REPRODUCE.md) · [逐回合结果](report/evidence/main/episodes.csv) · [六段录像](report/videos) · [LaTeX 源码](report/main.tex)

我们在 SimplerEnv 的四项 WidowX 任务上，用同一批 120 个初态配对评测 π₀ 和 OpenVLA。小规模微调时，两种模型按相同顺序读取 12.8 万个 BridgeData V2 采样起点，分别成功 17 次和 19 次。两者仅在 3 个初态下共同成功。

在更大的训练预算下，π₀ 和 OpenVLA 从各自的公开权重微调 1,513 步，分别成功 26 次和 3 次。以这两份权重为起点，在相同的续训预算下，用仿真成功示范替换约五分之一的真实样本，平均成功率分别提高 **8.33 和 17.50 个百分点**。两者均在胡萝卜放盘上获益最多。我们进一步分析了抓取与放置的表现，以及在不同阶段失败的轨迹对训练和验证的影响。

<p align="center"><img src="report/figures/net_success.png" width="670" alt="混合训练相对纯真实续训净增加的成功数，按四项任务分别统计"></p>

## 下载课程 Final 权重

[P3 第 500 步的完整推理文件](https://huggingface.co/funny-ice/ML-Final-Project-WidowX-VLA-Pi0-P3/tree/07a7284a68472dfab120df7c6326d2f094c56ff2)已发布到 Hugging Face。包含 [model.safetensors（6.48 GB）](https://huggingface.co/funny-ice/ML-Final-Project-WidowX-VLA-Pi0-P3/resolve/07a7284a68472dfab120df7c6326d2f094c56ff2/model.safetensors?download=true)、模型配置和 Bridge 统计量。无需下载 P1。仅复核已记录的结果可以跳过下载。

```bash
python final_pj/scripts/download_p3.py
```

下载需要 `huggingface_hub`，脚本固定发布版本并按[原实验清单](report/evidence/main/P3.json)校验四个文件。已有相同目录时只执行校验。新评测需要单独准备分词器和仿真环境，详见[加载与评测步骤](REPRODUCE.md)。

## 在本地复核结果

在仓库根目录运行以下命令。Python 3.10 或更高版本的标准库即可，无需模型权重、GPU 或网络。请保留 Python 的断言检查。

```bash
python report/verify.py
python final_pj/stage2/matched_eval_queue.py --check
```

第一条命令核对 **3,588 条模型执行记录**、12.8 万个共享训练起点和 6 段录像。第二条命令读取初态并列出配对评测任务。实验一至三共用 1,200 局四任务评测。另有选题阶段的 80 局记录单独存档，不计入四任务得分。实验四包括 1,560 局配对评测和 748 局分层验证。同一摆位可以被不同权重和训练种子复用。

## 实验一 · 小规模微调下的模型对比

P4 和 F4 分别从公开权重 P0 和 O0 出发，以全局批量 256 微调 500 步，按[相同顺序](report/evidence/main/bridge_starts.csv)读取 128,000 个 Bridge 起点，关闭随机增强。F4 在茄子放篮上多成功 12 次，P4 在胡萝卜放盘与方块堆叠上各多成功 5 次。

π₀ 预测四步连续动作，使用机器人状态。OpenVLA 预测一步的七个动作词元。真实轨迹首帧保留在 OpenVLA 的输入序列中，训练时屏蔽该行损失。仿真首帧有实际控制命令，保留监督。两者有效监督量不同，详见[分片统计](report/evidence/main/P4_F4_labels.csv)和[训练记录](report/evidence/main/training.csv)。 训练 500 步分别耗费 2.03 和 29.12 个 GPU 小时，单步推理往返耗时中位数分别为 270 和 226 毫秒。

## 实验二 · 真实数据微调与混合续训

我们从 P0 和 O0 分别微调 1,513 步得到 P1 和 F1。每步采样 1,024 个 Bridge 起点，启用随机裁剪和颜色增强。P1 在胡萝卜放盘、方块堆叠上分别成功 4 次和 3 次，F1 在这两项任务上均未成功。

教师 P1 经过 1,332 次采集得到 400 条成功轨迹，每任务 80 条训练、20 条验证。P2 和 P3 都从 P1 开始，F2 和 F3 都从 F1 开始。各组续训 500 步，全局批量 256。混合组各使用 102,450 个真实起点和 25,550 个仿真起点。

| 同一模型内的对照 | 纯真实续训 | 混合续训 | 新增成功 | 失去成功 | 净变化 |
|---|---:|---:|---:|---:|---:|
| π₀ · P2 → P3 | 23/120 | 33/120 | 22 | 12 | +8.33 个百分点 |
| OpenVLA · F2 → F3 | 3/120 | 24/120 | 22 | 1 | +17.50 个百分点 |

课程主比较预先指定 P0 为 Base、P3 第 500 步为 Final，成功率由 7.50% 升至 27.50%。这 20 个百分点包含首阶段 Bridge 微调的影响。上表单独衡量更换续训数据后的变化。

## 实验三 · 四项任务中的抓取与放置表现

每项 30 个固定摆位，按末步的环境原生成功标志计分。表中四个任务列为成功局数，平均成功率按任务等权计算。各模型的完整得分见[评测汇总](report/evidence/main/scores.csv)。

| 模型 | 训练设置 | 勺子放毛巾 | 茄子入篮 | 胡萝卜放盘 | 方块堆叠 | 平均成功率 |
|---|---|---:|---:|---:|---:|---:|
| P0 | π₀ 公开权重 | 4 | 1 | 0 | 4 | 7.50% |
| O0 | OpenVLA 公开权重 | 5 | 8 | 2 | 0 | 12.50% |
| P4 | P0 + 小规模微调 | 3 | 4 | 5 | 5 | 14.17% |
| F4 | O0 + 小规模微调 | 3 | 16 | 0 | 0 | 15.83% |
| P1 | P0 + Bridge 微调 1,513 步 | 9 | 10 | 4 | 3 | 21.67% |
| F1 | O0 + Bridge 微调 1,513 步 | 0 | 3 | 0 | 0 | 2.50% |
| P2 | P1 + 纯真实 | 7 | 11 | 4 | 1 | 19.17% |
| **P3** | **P1 + 混合** | **10** | **10** | **12** | **1** | **27.50%** |
| F2 | F1 + 纯真实 | 2 | 1 | 0 | 0 | 2.50% |
| F3 | F1 + 混合 | 3 | 8 | 11 | 2 | 20.00% |

[初态清单](report/evidence/main/stage2_states.json) · [成功数与推理用时](report/evidence/main/task_results.csv) · [协议和权重校验值](report/evidence/main/protocol.json)

## 实验四 · 失败阶段对训练与验证的影响

在 E1R、E2、E3 的 128,000 个训练起点中，三组共用 124,820 个，另 3,180 个位置分别使用成功轨迹（E1R）、从未抓住的轨迹（E2）或抓稳后失败的轨迹（E3）。在胡萝卜放盘和方块堆叠两项任务中，每个模型复测 60 个摆位，跨三个训练种子的成功次数分别为 **31/180、29/180、29/180**。E2 与 E3 共同成功 21 次，另外各有 8 次仅该组成功。按种子 42、43、44 计算，E3 相对 E2 的成功率差分别为 0、+5、−5 个百分点。

在胡萝卜放盘与方块堆叠的 244 个验证初态上，我们按教师策略的失败阶段划分场景，并对两项任务的成功率取等权平均。在教师从未抓住目标的场景中，纯真实续训（P2）领先 **9.84 个百分点**。在教师抓稳后失败的场景中，混合续训（P3）领先 **2.88 个百分点**，优势来自胡萝卜放盘。两组得分使用相同的 P2 和 P3 权重。

E1R、E2 和 E3 在三个训练种子下共执行了 270 局堆叠，其中 105 局曾满足成功条件，末步仅剩 6 局。回放另外 99 局，最后一次失去成功状态时，方块水平偏移均超出了容差。

[分层验证](report/evidence/supplement/validation_strata.csv) · [跨种子对照](report/evidence/supplement/across_seeds.csv) · [方块事件](report/evidence/supplement/cube_events.csv) · [统计汇总](report/evidence/summary.json)

## 案例录像

| 任务与摆位 | 失败 | 成功 |
|---|---|---|
| 茄子入篮 · 0000 | [V1 · P4，茄子留在水槽](report/videos/P4_1_formal_0000.mp4) | [V2 · F4，进入左侧篮子](report/videos/F4_1_formal_0000.mp4) |
| 胡萝卜放盘 · 0002 | [V3 · F2，末步仍握住胡萝卜](report/videos/F2_2_formal_0002.mp4) | [V4 · F3，胡萝卜落在盘上](report/videos/F3_2_formal_0002.mp4) |
| 勺子放毛巾 · 0000 | — | [V5 · P3，勺子落在毛巾上](report/videos/P3_0_formal_0000.mp4) |
| 方块堆叠 · 0001 | [V6 · P3，仍抓着绿色方块](report/videos/P3_3_formal_0001.mp4) | — |

## 数据和代码来源

- [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) 由 Walke 等人发布，适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[示例图像](report/figures/bridge.png)经缩放至 224 × 224。训练起点表是从公开训练集导出的索引。
- 模型来自 [LeRobot π₀](https://huggingface.co/lerobot/pi0_old) 和 [OpenVLA](https://huggingface.co/openvla/openvla-7b)。训练与评测使用 [INT-ACT](https://github.com/ai4ce/INT-ACT)、[OpenVLA](https://github.com/openvla/openvla)、[SimplerEnv](https://github.com/simpler-env/SimplerEnv) 及其依赖。固定版本见[安装脚本](final_pj/scripts/setup.sh)和[来源清单](report/evidence/main/sources.json)。
- 中文报告使用 CVPR 2027 作者模板。文末说明了大语言模型的辅助范围，参考文献见 [main.bib](report/main.bib)。

本仓库提供匿名报告、实验代码、配置、数据索引、结果和选取的录像。P3 通过 Hugging Face 单独分发。完整 Bridge 数据、仿真训练轨迹和其他实验的微调权重未随仓库发布。[P3 文件清单](report/evidence/main/P3.json)提供校验值。
