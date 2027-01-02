# 复核结果与复现实验

以下命令均从仓库根目录运行。先选定目标。如果只需检查报告数字，完成第一节即可。下载数据、训练和仿真会使用大量存储与计算资源。

## 1. 在 CPU 上核对已完成的实验

```bash
python report/verify.py
python final_pj/stage2/matched_eval_queue.py --check
```

要求 Python ≥ 3.10，使用默认的断言设置。第一条命令重算成绩、配对得失和分层统计，与 [summary.json](report/evidence/summary.json) 对比，并校验六个 MP4。第二条命令检查两套初态清单、任务数量和开发样例。实验一至三的 1,200 局四任务评测不包含三个开发样例及选题阶段的 80 局记录。

| 要检查的问题 | 对应的公开记录 |
|---|---|
| 两个模型是否看到了相同初态 | [初始位置和姿态](report/evidence/main/stage2_states.json)、[逐局种子、重置和首帧摘要](report/evidence/main/episodes.csv) |
| P4 与 F4 的输入顺序是否相同 | [分片号、轨迹序号、时间步](report/evidence/main/bridge_starts.csv)可还原完整索引，校验程序按原顺序计算 SHA-256 |
| 混合训练实际使用了多少仿真数据 | [P3 各进程统计](report/evidence/main/stage2_P3_runtime.json)、[OpenVLA 监督检查](report/evidence/main/F1_F2_F3_check.json) |
| 成功率、损失、延迟如何计算 | [实验一至三的损失和学习率](report/evidence/main/training.csv)、[推理调用耗时](report/evidence/main/rpc_times.csv)、[各任务计分](report/evidence/main/task_results.csv) |
| 失败阶段和占比如何控制 | [训练轨迹索引](report/evidence/supplement/train.json)、[匹配三元组](report/evidence/supplement/triples.json)、[抓稳时刻](report/evidence/supplement/cuts.json)、[监督量与采样清单摘要](report/evidence/supplement/training_exposure.csv) |
| 实验四的跨种子比较 | [逐回合结果](report/evidence/supplement/paired_episodes.csv)、[训练损失](report/evidence/supplement/training_losses.csv)、[分层复测](report/evidence/supplement/validation_episodes.csv) |

有 NumPy 1.26.4、SciPy 1.15.3 时还能在 CPU 上重建实验四的全部 13 份采样计划。此检查不读取模型或图像。安装了 PyTorch 的环境还可检查 OpenVLA 的损失分母和梯度。

```bash
python final_pj/stage2/verify_plans.py
python final_pj/stage2/check_openvla_masked_loss.py
```

公开版移除了历史代码库的内部提交标识，并更新了 [states_v2.json](final_pj/stage2/manifests/states_v2.json) 自身的校验值。[历史协议](report/evidence/main/protocol.json)保留计分时的文件摘要，便于核查每条历史记录。`verify.py` 直接比较摆位、种子和任务字段，避免把公开版文件与历史版文件混用。新实验会为本次代码和模型生成独立记录。

### 编译报告

```bash
bash report/build.sh
```

使用 XeLaTeX、BibTeX、xeCJK 和常用 TeX Live 宏包。中文字体首选 Noto CJK，也支持 Fandol。图表已随仓库提供。编译生成 [report.pdf](report/report.pdf)，图 5 的编号可打开六段仿真录像。排版使用 CVPR 2027 作者模板，`course_fullname.bst` 是删除联系信息并改名的参考文献样式副本。若需重绘统计图和视频图带，可在装有 NumPy、Matplotlib、OpenCV 和 Noto Sans CJK SC 字体的环境中运行 `python report/draw.py`。

## 2. 准备训练与评测环境

完整流程在 Linux 和四张约 48 GiB 显存的 GPU 上运行。单卡显存应按实际配置核验，实验四的训练入口会等待前四张卡各有至少 46,000 MiB 可用。仿真需要可用的 NVIDIA 驱动和 Vulkan 图形支持。驱动、ICD 和动态库路径由运行环境提供。下列命令会在当前仓库下新建三个隔离环境，并从公开上游拉取固定版本。

```bash
bash final_pj/scripts/setup.sh
source final_pj/scripts/env.sh
```

预先安装 Git、curl、Bash、uv 和编译依赖。每次进入新终端均需重新执行 `source final_pj/scripts/env.sh`。脚本默认直连下载，清除当前 shell 的代理变量。需要授权的模型请先按发布方要求获得访问权限并在本机完成登录。请勿将访问令牌写入仓库。

| 环境变量 | 用途 | 主要依赖 |
|---|---|---|
| `TRAIN_PY` | π₀ 训练、RLDS 导出和预处理 | [训练依赖](final_pj/requirements/train.txt)，PyTorch 2.6、Transformers 4.48 |
| `SIM_PY` | SimplerEnv 评测与采集 | [仿真依赖](final_pj/requirements/sim.txt)，SAPIEN 2.2.2 |
| `OPENVLA_PY` | OpenVLA 训练与推理服务 | [OpenVLA 依赖](final_pj/requirements/openvla.txt)，PyTorch 2.2、Transformers 4.40 |

安装脚本固定 INT-ACT、LeRobot、SimplerEnv、ManiSkill2_real2sim 和 OpenVLA 源码版本，并应用 [INT-ACT 补丁](final_pj/patches/intact.patch)及 [LeRobot 补丁](final_pj/patches/lerobot.patch)。每个环境使用 uv 管理的 Python 3.10.12。建议在全新克隆中安装，避免旧配置和数据干扰。

### 直接评测课程 Final（P3）

[Hugging Face 模型页](https://huggingface.co/funny-ice/ML-Final-Project-WidowX-VLA-Pi0-P3)提供 [P3 权重及配套文件](https://huggingface.co/funny-ice/ML-Final-Project-WidowX-VLA-Pi0-P3/tree/07a7284a68472dfab120df7c6326d2f094c56ff2)。在完成上面的环境安装后，执行以下命令即可单独评测 P3。无需下载 Bridge 训练集、原始 π₀ 权重或 P1。PaliGemma 分词器需要按 Google 发布页的访问要求单独取得。

```bash
source final_pj/scripts/env.sh
"$TRAIN_PY" final_pj/scripts/download_p3.py
"$TRAIN_PY" final_pj/submission/b_class/download_assets.py tokenizer
"$SIM_PY" final_pj/stage2/matched_eval_queue.py --suite smoke --models P3 \
  --gpus 0 --output final_pj/results/smoke_P3 --run
"$SIM_PY" final_pj/stage2/matched_eval_queue.py --suite stage2 --models P3 \
  --gpus 0 --output final_pj/results/p3_eval --run
```

第一个评测命令只运行一个开发摆位。第二个命令覆盖 120 个四任务正式摆位。第 5 节给出与 P0 的配对评测方法。若需从头训练 P3，请选择另一份全新的工作目录，避免与下载目录冲突。

| 推理文件 | 用途 |
|---|---|
| [model.safetensors](https://huggingface.co/funny-ice/ML-Final-Project-WidowX-VLA-Pi0-P3/resolve/07a7284a68472dfab120df7c6326d2f094c56ff2/model.safetensors?download=true) | 6,476,228,128 字节的 P3 推理权重 |
| `config.json` | 训练 P3 时的模型配置与学习率参数 |
| `model.json` | 评测使用的共用模型模板 |
| `bridge_statistics.json` | Bridge 状态和动作的归一化统计量 |

[下载脚本](final_pj/scripts/download_p3.py)使用固定版本 `07a7284a68472dfab120df7c6326d2f094c56ff2`，将文件保存到 `checkpoints/course-a-pi0-stage2-P3`，对比[权重清单](report/evidence/main/P3.json)中的字节数与 SHA-256。已有目录只读校验。若下载中断，重新运行同一命令可继续使用临时目录。离线核查已有下载可执行 `python final_pj/scripts/download_p3.py --check-only`。请保留项目的 INT-ACT 与 LeRobot 补丁，确保策略按训练时的结构加载。

### 从头训练所需的预训练权重和 Bridge

```bash
"$TRAIN_PY" final_pj/submission/b_class/download_assets.py base
"$TRAIN_PY" final_pj/submission/b_class/download_assets.py tokenizer
"$TRAIN_PY" final_pj/stage2/download_openvla.py
"$TRAIN_PY" final_pj/submission/b_class/download_assets.py data
bash final_pj/submission/b_class/prepare_data.sh
```

[π₀ 发布权重](https://huggingface.co/lerobot/pi0_old/tree/8f50aacbe079a026391616cf22453de528f2a873)和 [OpenVLA 发布权重](https://huggingface.co/openvla/openvla-7b/tree/47a0ec7fc4ec123775a391911046cf33cf9ed83f)分别记作 P0 与 O0。π₀ 还需 [PaliGemma 分词器](https://huggingface.co/google/paligemma-3b-pt-224)。BridgeData V2 按发布方的轨迹级 train/val 划分，将图像转换为 224 × 224 的 JPEG。记录见[数据统计](report/evidence/main/dataset_counts.json)。

## 3. 训练教师并生成仿真示范

```bash
"$TRAIN_PY" final_pj/stage2/pi0_runs.py
"$TRAIN_PY" final_pj/stage2/pi0_runs.py P1 --run
```

第一条命令只从模板生成本机配置。第二条命令以 DDP 训练 P1，全局批量 1,024，共 1,513 步。每次成功训练后，入口在 `checkpoints` 下为选定步数创建相对符号链接。完整日志和断点写在 `final_pj/results/pi0`。本地已有同名输出时，入口会停止，避免覆盖。

下列循环按任务依次采集。每项在训练和验证分区分别收满 80 和 20 条成功轨迹后停止。每次规划四步并依次执行，原始控制命令随轨迹保存。中断后可对同一清单与权重再次执行。

```bash
for i in 0 1 2 3; do
  "$SIM_PY" final_pj/stage2/rollout.py --gpu 0 --task-index "$i" \
    --partition collection --target 100 --hours 0 --output data/widowx_teacher_stage2_v2
done
CUDA_VISIBLE_DEVICES='' "$TRAIN_PY" final_pj/stage2/convert_to_rlds.py \
  --input data/widowx_teacher_stage2_v2 --output data/widowx_stage2_v2_rlds
CUDA_VISIBLE_DEVICES='' "$TRAIN_PY" final_pj/stage2/export_shared_bridge.py
```

转换前先检查四份 `summary_*.json` 中的成功数量和异常数。实验二的混合续训只使用成功仿真示范，实验四按抓取阶段对照成功和失败轨迹。最后一步用固定种子 20261113 导出 P4、F4 共享的 128,000 个 Bridge 起点。运行 `check_openvla_masked_loss.py` 时若发现导出的索引，程序还会要求其与原始索引逐字节一致。

## 4. 实验一至三的模型训练

```bash
"$TRAIN_PY" final_pj/stage2/pi0_runs.py P2 P3 P4 --run
CUDA_VISIBLE_DEVICES='' "$TRAIN_PY" final_pj/stage2/prepare_openvla_full_data.py
CUDA_VISIBLE_DEVICES='' "$OPENVLA_PY" final_pj/stage2/check_openvla_masked_loss.py
CUDA_VISIBLE_DEVICES='' "$OPENVLA_PY" final_pj/stage2/check_openvla_full_data.py
bash final_pj/scripts/run_openvla_full_queue.sh
```

- P2 和 P3 分别从 P1 出发，P4 从 P0 出发。P2、P3、P4 均更新 500 步，批量 256。模型定义见 [configs](final_pj/stage2/configs)，数据和训练模板见 [templates](final_pj/stage2/templates)。
- OpenVLA 入口先测试断点恢复，再依次执行 F4、F1、F2、F3 的全参数 FSDP 训练。F1 的前 100 步每卡批量 4、累积 64 次，随后改成每卡 16、累积 16 次，保持全局批量 1,024。F2、F3 都读取 F1 的最终模型。每次恢复时核对输入、配置和样本位置。
- 实验二中 P3 采用随机混合，四任务实际用量为 6,402、6,426、6,353、6,369。F3 的固定配额对应这次观测。若重新训练的 P3 计数发生变化，需要按新运行的来源计数重新设计对照。P1 与 F1 的样本数量和抽取规则相应，P1 的完整流式样本序列没有保存。

## 5. 配对评测

```bash
"$SIM_PY" final_pj/stage2/matched_eval_queue.py --suite smoke --models P0 O0 \
  --gpus 0 --output final_pj/results/smoke --run
"$SIM_PY" final_pj/stage2/matched_eval_queue.py --suite stage2 --models P0 P3 \
  --gpus 0 1 2 3 --output final_pj/results/paired_P0_P3 --run
"$SIM_PY" final_pj/stage2/matched_eval_queue.py --suite all --run
```

以上是三个可分别运行的例子。完整评测需要十组权重，默认输出 `final_pj/results/stage2/openvla_full_matched_eval_v1`。每个输出目录锁定模型、GPU 分配、脚本和初态摘要。使用不同设置时请另选输出目录。

每次推理只执行第一步，5 Hz 控制，茄子任务 120 步，其余 60 步。只看末步原生成功条件，策略超时和异常计失败。四任务评测逐局设置模型种子。选题阶段存档的评测按固定顺序连续执行 20 局，仅在模型启动时设置种子，两份清单分别计分。每组均保存视频、逐回合信息、成功率和推理耗时。

## 6. 实验四的训练与分层验证

完整重训需要历史 P1、P2、P3 和教师的原始轨迹数组。P3 可从 Hugging Face 下载。原始数组和 P1、P2 等其他微调权重未随仓库分发。下列流程对历史数据规模、三元组数量和事件复放做严格检查，重新采集的示范可能无法满足这些条件。仅复核原实验时请使用第一节的 `verify_plans.py`。

```bash
"$TRAIN_PY" final_pj/stage2/pi0_runs.py --register
CUDA_VISIBLE_DEVICES='' "$TRAIN_PY" final_pj/stage2/failure_plans.py
"$SIM_PY" final_pj/stage2/failure_replay.py
CUDA_VISIBLE_DEVICES='' "$TRAIN_PY" final_pj/stage2/failure_plans.py --prefix
CUDA_VISIBLE_DEVICES='' "$TRAIN_PY" final_pj/stage2/failure_check.py E1R E2 E3 M50 E4 D10 D50
"$SIM_PY" final_pj/stage2/failure_queue.py --check
"$SIM_PY" final_pj/stage2/failure_queue.py
CUDA_VISIBLE_DEVICES='' "$TRAIN_PY" final_pj/stage2/prepare_widowx_replicates.py
bash final_pj/stage2/run_widowx_replicates.sh --freeze
bash final_pj/stage2/run_widowx_replicates.sh --check
bash final_pj/stage2/run_widowx_replicates.sh --run
```

种子 42 包括七组，种子 43 和 44 各复核 E1R、E2、E3。每组从共同的 P1 独立训练 500 步，并在 120 个相同摆位复测。E2 与 E3 固定 3,180 个替换位置并改变失败阶段，M50 将两类失败各取一半，D10 和 D50 将替换量调至 1,272 和 6,360。E4 只使用首次抓稳前可容纳完整四步动作的片段。验证集重加权是对固定模型重新计分，不能解读为改变训练占比的效果。

## 结果的使用范围

原始训练、模型推理和仿真依赖具体软件与硬件环境。公开代码保留了训练设置和核心评测逻辑，对路径、启动入口、断点选择和记录管理作了可移植性调整。离线检查能核对已有证据与采样设计，重新训练可能受浮点运算、流式读取、硬件及教师策略变化影响。不要将一次固定摆位上的结果外推为实机表现。
