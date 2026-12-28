# 工作二实验运行手册

[定稿方法与实验协议](METHOD.md)给出公式、主表和消融表。本仓库的统一入口是 `scripts/tsc_experiment.py`，用于训练、评测、组建实验套件和汇总结果。

## 环境

在联网准备机获取上游源码、数据、构建依赖、目标平台的 Python wheels 和完整 Qwen3.5-0.8B 权重。离线开发机可直接接收这些文件。模型、环境和实验输出均在仓库之外保存。

```bash
python scripts/bootstrap.py --only CityFlow LLMTSCS CoLLMLight --build-deps
python -m pip install -r requirements-experiments.txt
python scripts/build_cityflow.py
export TSC_MODEL=/data/models/Qwen3.5-0.8B
```

离线安装时使用目标 Python ABI、Linux 架构和 CUDA 版本对应的 wheelhouse，安装命令为 `python -m pip install --no-index --find-links /path/to/wheelhouse -r requirements-experiments.txt`。先准备与驱动兼容的 PyTorch，再编译 CityFlow。编译产物必须与训练环境使用同一个 Python。可设置 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`。Qwen3.5 的文本模型加载、token 保留和 LoRA 更新共用同一入口。

## 中文策略观测

策略读取当前相位、相位持续时间和切相清空成本。四个候选相位逐方向列出进口排队、近中远三段行驶车辆、平均和最长连续停车时间，以及实际接收车道的排队、容量加权和最高占用率。另提供一跳邻居的当前相位及总排队，路网边界显式标出。三段位置由当前车辆距离估算，接收容量按 7.5 米有效车间距近似。回复采用一句简短中文理由和唯一的 `<signal>NTST</signal>` 相位标签。LLM 方法共用此模板，CoLight 从同一观测构造张量。经验 COMA 聚类仍使用相位级的 16 维特征。[Traffic-R1 附录 A.1](https://aclanthology.org/2026.acl-long.995.pdf) · [LLMLight](https://arxiv.org/abs/2312.16044v5) · [CoLLMLight](https://openreview.net/forum?id=KeJqoEVOeY)

## 冒烟与预实验

CityFlow 和 NumPy 可用后，先用脚本策略检查 CPU 采集、分支与预算。该模式没有模型前向和梯度。

```bash
python scripts/tsc_experiment.py train --scripted \
  --config configs/credit_smoke.json --set branch_workers=2 \
  --output outputs/work2-cpu-smoke
```

首次用 GPU 时先沿用 smoke 配置，并用 `--set model="$TSC_MODEL" --set local_files_only=true` 指定权重。然后用正式参数做单种子 8 窗口预实验。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/tsc_experiment.py train \
  --config configs/credit_main.json --set model="$TSC_MODEL" \
  --set local_files_only=true --set rounds=8 --set max_responses=6144 \
  --output outputs/work2-pilot
```

在 `training.jsonl` 核对合法回复率、有效交通优势比例、快照复跑次数、留一与均匀基线的信用均值、簇锐度和回退率、RMS 裁剪率，以及生成、更新和分支耗时。失配时采集器会报错。`rollouts.jsonl` 保存实际回复 token、相位、候选分支回报和训练优势。`clusters.json` 保存冻结的标准化器和质心。分析生成长度与可执行相位时应同时查看非法输出率。

## 论文 SFT 初始化

按论文第三章，先由基座自生成回复并通过 CityFlow 评分，筛选后训练一份共享 LoRA。以下命令在配置了 CUDA 和 BF16 的服务器上执行，使用同一份本地模型和同一个 Python 环境。每次首次运行使用空输出目录。

### 仅生成数据

```bash
export TSC_MODEL=/data/models/Qwen3.5-0.8B
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 python scripts/tsc_experiment.py sft-data \
  --config configs/credit_main.json --set model="$TSC_MODEL" \
  --set local_files_only=true --max-samples 512 --output outputs/sft-data
```

执行到这里即可检查数据，不会更新参数。只使用 Synthetic8000 前 2700 秒。每一步都从决策前快照分支，固定其余路口当步的 MaxPressure 动作，目标路口执行候选相位，随后全网由 MaxPressure 续跑。主轨迹始终执行 MaxPressure。SFT 按整个前瞻时域的全网负排队累计值打分，取未折扣和。GRPO 沿用原来的折扣配置。

论文未指定的采样细节采用以下默认值。

- 预热后遍历能容纳完整前瞻的决策时刻，跳过无车路口。正式配置最多 81 个时刻，每个路口状态用同一在线提示独立采样 4 条回复。可用 `--steps` 和 `--candidates` 调整。只保留有中文说明、唯一合法末尾相位标签且未截断的回复。
- 复用同一快照下四个相位的仿真得分，每个状态只从模型实际生成的合法回复中取最高分，平局用固定种子抽取。相位得分不能验证文字理由是否正确。
- 按路口和输出相位分组，组内优先保留相对该状态四相位平均回报提升大的样本，逐轮从各非空组取一条。默认最多保留 512 条，样本不足时不重复填充。这个上限控制落盘条数，生成尝试数另计。
- `selected.jsonl.gz` 保存提示、原回复、精确 token、相位及评分。`summary.json` 含实际条数、分组覆盖、字节数和校验摘要。需要全量候选时另加 `--save-candidates`。正式采样要求覆盖全部路口和全部四类相位，不要求每个路口都有四相位。失败时查看 `sampling.json`，调整采样参数后换空目录重跑。

### 在服务器上训练与对照

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/tsc_experiment.py sft \
  --data-run outputs/sft-data --epochs 1 --learning-rate 2e-5 --output outputs/sft
python scripts/tsc_experiment.py suite --model "$TSC_MODEL" \
  --sft-run outputs/sft --output outputs/work2-sft
```

第一条读取采样时保存的配置与 token，按完整回复 token 的交叉熵更新 LoRA，提示不计损失。默认训练 1 轮，学习率 `2e-5`，其余优化设置复用采样配置。数据生成、SFT 训练耗时与回复数单独报告，不占每组后续 GRPO 的 30,720 条回复预算。两个前置阶段可独立重用，阶段内部无断点。脚本测试数据无法用于训练。

第二条只写计划。正式执行时在第二条后加 `--execute --gpus 0` 或指定多卡。默认规格共 87 个作业，包含未微调基座和纯 SFT 的独立评测。各 GRPO 组加载同一份可训练 LoRA，KL 仍参考禁用 LoRA 的初始基座。CoLight、规则策略和未微调基座保持不变。计划和训练配置固定 SFT 路径及权重摘要，续跑时保留原目录。

单独启动 GRPO 可用以下命令。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/tsc_experiment.py train \
  --config configs/credit_main.json --set model="$TSC_MODEL" --set local_files_only=true \
  --sft-run outputs/sft --output outputs/full-from-sft
```

## 正式实验与等墙钟对照

```bash
python scripts/tsc_experiment.py suite --model "$TSC_MODEL" \
  --output outputs/work2-main
python scripts/tsc_experiment.py suite --model "$TSC_MODEL" \
  --output outputs/work2-main --execute --gpus 0 1 2 3 4 5 6 7
```

第一条命令只生成 `plan.json` 与实验配置。正式套件固定使用训练种子 0，共 7 个等回复预算的 LLM 作业、1 个 CPU CoLight 风格 DQN 作业和 1 个等墙钟 Trajectory-GRPO 作业。每个留出场景仍用环境种子 0、1 评测。每个 LLM 作业独占一张 GPU。正式配置为 `K=4, T=12, H=4, gamma=0.95`，40 个完整窗口共 30,720 条训练回复。训练和分支截止于 2700 秒，末 900 秒供合成留出验证。测试在济南 1、济南 3 和杭州 1 上运行完整 3600 秒。

CoLight 基线使用与 LLM 相同的结构化相位、车道和方向对齐邻居观测，以共享图注意力 Double DQN 在同一训练时段学习。它按与 LLM 主轨迹相同的 1,920 次环境控制步训练，模型跨路网共享且无需改变输出维数。该实现是协议对齐的 CoLight 风格对照。固定相序与 MaxPressure 使用仓库已有的上游适配器。

完整方法为等墙钟基线提供时间上限。时间包含校准、模拟、收集和参数更新，单独记录含验证的端到端时间。同一时钟协议下，等墙钟作业使用在上限内完成的最后一个更新。若某个完整窗口超时，回退该窗口的模型参数并记录超出的实际时间。比较时尽量使用同型 GPU 和相同 CPU 配额。跨卡共享 CPU 资源不足时，等墙钟实验可用 `--gpus 0` 串行运行。

默认多进程分支在各自 CityFlow 引擎中用原生内存快照复用实际联合分支。上游原生 Archive 含有引擎对象引用，工作进程用真实联合动作同步至采集快照，再在本引擎内恢复分支。工作进程缓存已经同步的前缀，日志分别报告标准分支仿真量与同步、复跑开销。每个切片的实际首步奖励会被交叉校验。使用 `branch_workers=1` 时直接在采集引擎内评分，省去跨进程同步。

## 中断与恢复

每个成功且未超预算的完整窗口都会在验证前写入滚动断点。学习作业使用 `checkpoints/latest.pt`，脚本策略使用 `checkpoints/latest.json`。临时文件写完后原子替换，只保留最近一次。最终评测仍读取 `summary.json` 指向的最终权重。

在原输出目录续跑单个作业时，默认读取其中的 `config.json`。脚本策略续跑需要同时传入 `--scripted`。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/tsc_experiment.py train --resume --output outputs/work2-pilot
python scripts/tsc_experiment.py suite --resume --execute --output outputs/work2-main --gpus 0 1 2 3 4 5 6 7
```

* 保持训练配置、模型、CityFlow 构建与数据一致。恢复会检查配置、引擎与数据摘要，在新引擎中重放当前 episode 已部署的动作，并比对完整策略观测。没有持久化跨进程失效的原生仿真指针。
* 断点包含训练权重、优化器、随机数状态、预算及日志位置。GRPO 还保存样本打乱状态和适用的冻结簇，CoLight 保存在线网络、目标网络与经验回放。未提交的窗口从头重做，恢复时截去两份 JSONL 中未提交的尾部。验证中断会先补跑该次验证，已完成的验证直接复用。
* 单独训练至少需要一次成功提交，已完成作业拒绝重复恢复。套件恢复读取原 `plan.json`，跳过已完成作业，重试失败及受阻作业。尚无断点的未完成作业会将原目录移到套件下的 `.interrupted/` 后从头运行。运行中的任务不会被接管。
* 训练预算按已提交窗口继续累计，保存断点、验证、停机和恢复时的主进程前缀重放不计入训练时限。`resume_replay_sim_seconds` 单独记录恢复重放量。`total_wall_seconds` 跨进程累计到上次断点的耗时与本次运行时间，未提交部分的耗时无法追溯。恢复训练如需做精确成本比较，另行标注中断情况。

## 汇总与可选诊断

```bash
python scripts/tsc_experiment.py report --root outputs/work2-main \
  --output outputs/work2-report
python scripts/tsc_experiment.py diagnose --config configs/credit_main.json \
  --set model="$TSC_MODEL" --set local_files_only=true \
  --training-run outputs/work2-main/train/full-s0 --output outputs/work2-diagnostic
```

汇总包含逐场景 ATT、AWT、AQL、剩余车辆、配对 ATT 与相对 AQL 差值、训练成本和验证 ATT 曲线。可选诊断从验证时段抽取 12 个可评分的非空状态，比较 MaxPressure 与冻结 LLM 贪心续跑的信用符号和相位选择。`audit` 可复算闭环指标，`animate` 可按路网方向生成多策略的拥堵 GIF。详细参数由 `python scripts/tsc_experiment.py --help` 提供。

### 车辆记录与配对检查

```bash
python scripts/tsc_experiment.py audit --run outputs/work2-main/evaluation/full-s0-hangzhou1-e0
```

验证先用 MaxPressure 推进至训练截止时刻，按当时各路口进口车道上的实际车辆 ID 重建记录。持续到验证段的车辆从切分时刻重新计时。验证只统计后续时段。

| 字段 | 含义 |
|---|---|
| `ATT` | 保留上游公开口径，按路口和车辆读取单条到离记录。重复进出可能把中间离开的时段也计入 |
| `inlet_ATT` | 独立按秒统计每辆车在所有受控进口车道上的累计时长，再对进入过进口的车辆取均值。剔除 shadow，按评测终点截尾，终点新进入者时长为 0。该值不代表完整起终点行程 |
| `ATT_minus_inlet` | 上游 ATT 减去独立统计的进口时长均值，单位为秒 |
| `inlet_vehicles`、`observed_vehicles` | 进入受控进口的车辆数、评测时段引擎出现过的车辆数（含等待入网车辆） |
| `completed_vehicles`、`remaining_vehicles_including_waiting` | 评测中出现且在终点已离开引擎的车辆数、终点仍在引擎内的车辆数 |

`inlet_visits.json` 逐次记录路口、车辆、进入时间和离开时间，离开时间为空表示终点仍在场。`audit` 从这些片段独立复算并核对逐秒计数，同时复算上游指标。两种定义间的车辆时长差异数见 `vehicles_with_different_durations`。缺少新明细的历史作业仅支持旧指标复算。

正式汇总请把含 `plan.json` 的套件目录传给 `--root`。程序检查计划内全部评测组合，拒绝重复、缺失、额外作业及同场景种子、时段或统计口径不一致的结果。没有计划时，只能核实已有方法之间的种子覆盖。规则策略和未微调基座按场景与环境种子复用到各参考训练种子，训练方法额外匹配训练种子。差值方向为当前方法减去参考方法，先平均环境种子，再平均训练种子。`summary.csv` 分别给出相对 trajectory 和 full 的两种时长差值、配对训练种子数、环境种子数和配对总数。

## 实现口径

下游占用以受控接收车道车辆数除以车道存储量近似，存储量按 7.5 米有效车间距计算，边界接收填零。留一经验基线按定稿排除样本自身动作。批内样本来自关联的交通轨迹，严格无偏性仍取决于条件独立等额外假设。实验日志支持检验信用漂移与规则续跑误差。
