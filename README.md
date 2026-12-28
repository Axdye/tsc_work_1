# TSC · 多路口时空反事实 GRPO

所有路口共享一个 Qwen3.5-0.8B + LoRA 策略。训练将真实轨迹优势与固定时域的反事实信用结合，正式配置用 MaxPressure 续跑分支。部署时由策略直接选择相位。

[方法与实验协议](docs/METHOD.md) · [核心代码索引](docs/CODE_INDEX.md) · [运行、断点恢复与指标说明](docs/CREDIT_EXPERIMENTS.md)

## 快速开始

在项目根目录使用同一个 Python 环境安装依赖、编译 CityFlow 和运行实验。编译需要 CMake 和 C++ 编译器。GPU 环境先按驱动版本安装兼容的 PyTorch。

```bash
python scripts/bootstrap.py --build-deps
python -m pip install -r requirements-experiments.txt
python scripts/build_cityflow.py
python scripts/tsc_experiment.py --help
```

用 MaxPressure 跑一次 360 秒短评测并独立复算指标，无需模型权重。

```bash
python scripts/tsc_experiment.py evaluate --policy maxpressure \
  --dataset jinan2 --seed 0 --config configs/credit_smoke.json \
  --output outputs/jinan2-smoke
python scripts/tsc_experiment.py audit --run outputs/jinan2-smoke
```

## 论文 SFT 分支

服务器按 [SFT 数据生成、训练和评测步骤](docs/CREDIT_EXPERIMENTS.md#论文-sft-初始化) 执行。先用 `sft-data` 从训练路网采集并筛选最多 512 条自生成回复，再用 `sft` 单独训练 LoRA。给 `suite` 传入 `--sft-run` 后，套件会添加纯 SFT 对照，所有 GRPO 组从同一份 LoRA 开始。下方不带该选项的命令保留原始基座初始化。

## 正式实验

```bash
export TSC_MODEL=/data/models/Qwen3.5-0.8B
python scripts/tsc_experiment.py suite --model "$TSC_MODEL" --output outputs/work2-main
```

上面的命令仅生成计划和配置。准备好权重和算力后，追加 `--execute --gpus 0` 可在单卡上执行。全部作业完成后运行 `python scripts/tsc_experiment.py report --root outputs/work2-main --output outputs/work2-report`。

当前实验只使用 [三份配置](configs/) 和 [统一入口](scripts/tsc_experiment.py)。`docs/` 内的早期调研、草稿和 `figures/` 内的历史示意图保留作论文资料，旧命令和参数不适用于当前实现。
