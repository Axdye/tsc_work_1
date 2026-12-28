# 工作二核心代码索引

从 [统一入口](../scripts/tsc_experiment.py) 选择命令。正式参数见 [credit_main.json](../configs/credit_main.json)，短程检查用 [credit_smoke.json](../configs/credit_smoke.json)，作业组合由 [credit_suite.json](../configs/credit_suite.json) 定义。

## 训练与评测

| 环节 | 实现 | 主要职责 |
|---|---|---|
| 配置与运行 | [common.py](../tsc_experiments/common.py)、[runner.py](../tsc_experiments/runner.py) | 配置校验、训练窗口、验证切分、闭环评测和运行清单 |
| 交通环境 | [environment.py](../tsc_experiments/environment.py)、[upstream.py](../tsc_experiments/upstream.py) | 路网与相位观测、快照恢复、LLMLight 规则控制器和上游指标 |
| 论文监督微调 | [sft.py](../tsc_experiments/sft.py) | 自生成、物理分支评分、路口和相位均衡、回复交叉熵与共享权重校验 |
| 策略与更新 | [policy.py](../tsc_experiments/policy.py)、[trainer.py](../tsc_experiments/trainer.py) | 模型加载、相位解析、LoRA 和 GRPO 更新 |
| 信用分配 | [credit.py](../tsc_experiments/credit.py)、[branches.py](../tsc_experiments/branches.py) | 采集联合动作、反事实分支评分、经验基线和训练优势 |
| 学习基线 | [colight.py](../tsc_experiments/colight.py) | 与主实验观测和训练时段对齐的 CoLight 风格 Double DQN |
| 恢复 | [checkpoints.py](../tsc_experiments/checkpoints.py)、[suite.py](../tsc_experiments/suite.py) | 训练窗口断点、实验计划、作业调度与重试 |
| 指标与诊断 | [inlet.py](../tsc_experiments/inlet.py)、[visualization.py](../tsc_experiments/visualization.py)、[diagnostics.py](../tsc_experiments/diagnostics.py) | 逐次进出记录、ATT 复算、配对汇总、可视化和续跑策略对比 |

默认套件生成 9 个训练作业和 72 个评测作业。指定 `--sft-run` 后另有 6 个纯 SFT 评测作业，数据生成和 SFT 训练在套件前各运行一次。训练覆盖 Full、Trajectory、RTG、Joint、CF-only、Uniform、H1、CoLight 和等墙钟 Trajectory。评测另含 FixedTime、MaxPressure 与未微调基座。它们共同构成当前论文的对照与消融。

## 依赖与验证

[bootstrap.py](../scripts/bootstrap.py) 按 [sources.lock.json](../sources.lock.json) 准备上游源码。CityFlow 提供仿真引擎，LLMTSCS 提供环境、规则控制器和真实场景，CoLLMLight 提供合成训练场景。`--build-deps` 额外准备 pybind11 和 rapidjson，供 [build_cityflow.py](../scripts/build_cityflow.py) 编译。

已有的源码目录会直接复用。缺少目录时优先读取 `vendor/<名称>.tar.gz`，缺少归档时才下载指定提交。离线环境需要提前备齐这些目录或归档。

按 [运行手册](CREDIT_EXPERIMENTS.md) 准备好环境后，在仓库根目录运行包含真实引擎检查的 [测试](../tests/)。

```bash
TSC_TEST_CITYFLOW=1 python -m unittest discover -s tests -v
```

旧版多仓库复现、独立 CPU 基线和诊断入口已移出项目。当前命令分别使用 `evaluate` 做评测、`audit` 复算指标、`diagnose` 检查反事实信用、`report` 汇总套件。
