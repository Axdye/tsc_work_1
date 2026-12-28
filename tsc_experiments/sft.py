"""Thesis warm start: self-generate, score in CityFlow, balance and fit LoRA."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
import gzip
import json
import math
from pathlib import Path
import random
import re
import tempfile
import time

from .branches import score_slice, step_reward
from .common import PHASES, atomic_json, empty_dir, read_json, sha, write_json
from .environment import cluster_features, prompt
from .policy import LLMPolicy, Response, ScriptedPolicy, parse_action


def valid_reply(row):
    # Require an explanation and one terminal tag. Never invent missing text.
    return (
        not row.truncated
        and row.action is not None
        and parse_action(row.text) == row.action
        and row.text.lower().count("<signal") == 1
        and row.text.lower().count("</signal") == 1
        and row.text.rstrip().lower().endswith("</signal>")
        and bool(re.search(r"[\u4e00-\u9fff]", row.text.split("<")[0]))
    )


def collect(env, policy, config, candidates, steps, log, rng):
    """Compare only replies to the same prompt. The deployed path remains MaxPressure."""
    horizon = config["horizon"]
    for _ in range(config["warmup_steps"]):
        env.step(env.rule_actions())
    winners = []
    for _ in range(steps):
        if env.remaining_steps < horizon:
            raise ValueError("SFT lookahead crosses the training cutoff")
        background = env.rule_actions()
        states = [
            (i, prompt(o))
            for i, o in enumerate(env.observations())
            if sum(cluster_features(o)[:8]) > 0
        ]
        if not states:
            env.step(background)
            continue
        rows = policy.sample([p for _, p in states for _ in range(candidates)])
        # One native snapshot, common background and one score per distinct phase.
        # The thesis specifies cumulative (undiscounted) negative network queue.
        scores, expected = score_slice(env, background, horizon, 1.0)
        for j, (i, messages) in enumerate(states):
            group = rows[j * candidates : (j + 1) * candidates]
            valid = [k for k, row in enumerate(group) if valid_reply(row)]
            values = scores[i]
            best = None
            if valid:
                high = max(values[group[k].action] for k in valid)
                best = rng.choice([k for k in valid if values[group[k].action] == high])
            info = dict(
                time=env.time,
                intersection=env.names[i],
                background=background,
                returns=values,
                winner=best,
            )
            if log is not None:
                write_line(
                    log,
                    dict(
                        **info,
                        messages=messages,
                        candidates=[
                            dict(
                                text=r.text,
                                action=r.action,
                                truncated=r.truncated,
                                score=values[r.action] if k in valid else None,
                            )
                            for k, r in enumerate(group)
                        ],
                    ),
                )
            if best is not None:
                selected = group[best]
                selected.reward = values[selected.action]
                selected.metadata = dict(**info, phase=PHASES[selected.action])
                winners.append(selected)
        if step_reward(env.step(background)) != expected:
            raise RuntimeError("SFT branch replay changed the deployed step")
    return winners


def balance(rows, limit, rng):
    """Take the best remaining sample per nonempty group in each pass."""
    if limit < 1:
        raise ValueError("Sample cap must be positive")
    groups = defaultdict(list)
    for row in rows:
        groups[row.metadata["intersection"], row.action].append(row)
    kept = []
    for group in groups.values():
        rng.shuffle(group)
        # Avoid preferentially retaining light traffic across different snapshots.
        group.sort(key=lambda r: r.reward - sum(r.metadata["returns"]) / 4)
    active = list(groups.values())
    while active and len(kept) < limit:
        rng.shuffle(active)
        for group in active[: limit - len(kept)]:
            kept.append(group.pop())
        active = [group for group in active if group]
    return kept


def fit(policy, rows, config, epochs, learning_rate):
    """Token-mean cross entropy over original completions, including stop tokens."""
    import torch

    params = [p for p in policy.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.0)
    batch_size = config["gradient_accumulation_steps"] * config["micro_batch_size"]
    rng = random.Random(config["seed"])
    order = list(rows)
    metrics = []
    policy.model.train()
    for epoch in range(epochs):
        rng.shuffle(order)
        total_loss, tokens, updates = 0.0, 0, 0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            size = sum(len(r.completion_ids) for r in batch)
            optimizer.zero_grad(set_to_none=True)
            for row in batch:
                # Same causal shift and response-only mask as GRPO.
                loss = -policy.token_logps(row).sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite SFT loss")
                (loss / size).backward()
                total_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(
                params, config["max_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            tokens += size
            updates += 1
        metrics.append(
            dict(
                epoch=epoch + 1,
                loss=total_loss / tokens,
                supervised_tokens=tokens,
                optimizer_steps=updates,
            )
        )
    policy.model.eval()
    return metrics


def adapter_hashes(path):
    return {
        name: sha(Path(path) / name)
        for name in ("adapter_config.json", "adapter_model.safetensors")
    }


def initialization(run, config):
    """Pin one completed, compatible SFT run for all subsequent policies."""
    run = Path(run).resolve()
    summary = read_json(run / "summary.json")
    if (
        summary.get("kind") != "sft"
        or summary["scripted"]
        or not summary["final_adapter"]
    ):
        raise ValueError("Expected a completed learned SFT run")
    source = read_json(run / "config.json")
    for key in (
        "model",
        "train_dataset",
        "action_interval",
        "clearance",
        "lora_rank",
        "lora_target_modules",
    ):
        if source[key] != config[key]:
            raise ValueError(f"Incompatible SFT configuration: {key}")
    if source["train_seconds"] > config["train_seconds"]:
        raise ValueError("SFT training cutoff exceeds the downstream training cutoff")
    path = run / "adapter"
    if adapter_hashes(path) != summary["adapter_sha256"]:
        raise ValueError("SFT adapter has changed since training")
    return {"run": str(run), "adapter_sha256": summary["adapter_sha256"]}


def checked_adapter(init, config):
    if initialization(init["run"], config) != init:
        raise ValueError("SFT weights differ from the original experiment plan")
    return str(Path(init["run"]) / "adapter")


class ScriptedSFT(ScriptedPolicy):
    """Format-only CPU fixture, never eligible for training or evaluation."""

    def sample(self, prompts):
        rows = super().sample(prompts)
        for row in rows:
            row.text = "脚本测试样本。\n" + row.text
        return rows


def write_line(handle, value):
    handle.write(
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def generate_data(
    config,
    output,
    *,
    candidates=4,
    max_samples=512,
    steps=None,
    save_candidates=False,
    scripted=False,
):
    from .runner import manifest, training_environment

    started = time.perf_counter()
    if config["train_dataset"] != "synthetic8000" or config["train_seconds"] > 2700:
        raise ValueError("SFT is restricted to the first 2700 s of synthetic8000")
    if config.get("sft_init") or config["method"] == "colight":
        raise ValueError("SFT starts from the base language model")
    available = (
        config["train_seconds"] // config["action_interval"]
        - config["warmup_steps"]
        - config["horizon"]
        + 1
    )
    steps = available if steps is None else steps
    if (
        not 1 <= steps <= available
        or candidates < 2
        or max_samples < (1 if scripted else 16)
    ):
        raise ValueError("Invalid SFT sampling horizon, candidate count or sample cap")
    out = empty_dir(output)
    options = dict(
        steps=steps,
        candidates=candidates,
        max_samples=max_samples,
        save_candidates=save_candidates,
        score_gamma=1.0,
    )
    write_json(out / "config.json", config)
    seed = config["seed"]
    rng = random.Random(seed)
    if scripted:
        policy = ScriptedSFT(seed)
    else:
        import torch

        torch.manual_seed(seed)
        policy = LLMPolicy(config)
    # CityFlow copies the full traffic inputs. Keep their provenance only.
    with tempfile.TemporaryDirectory(dir=out) as work:
        env = training_environment(config, Path(work), seed, "engine")
        write_json(
            out / "manifest.json",
            {
                **manifest(
                    config, "scripted plumbing check" if scripted else "sft-data"
                ),
                **env.provenance,
                "sft": options,
            },
        )
        with (
            gzip.open(out / "candidates.jsonl.gz", "wt", encoding="utf-8")
            if save_candidates
            else nullcontext()
        ) as log:
            winners = collect(env, policy, config, candidates, steps, log, rng)
    selected = balance(winners, max_samples, rng)
    counts = Counter((r.metadata["intersection"], r.action) for r in selected)
    coverage = {
        name: {p: counts[name, a] for a, p in enumerate(PHASES)} for name in env.names
    }
    data = out / "selected.jsonl.gz"
    with gzip.open(data, "wt", encoding="utf-8", compresslevel=6) as handle:
        for row in selected:
            write_line(
                handle,
                dict(
                    messages=row.messages,
                    prompt_ids=row.prompt_ids,
                    completion_ids=row.completion_ids,
                    text=row.text,
                    action=row.action,
                    reward=row.reward,
                    metadata=row.metadata,
                ),
            )
    stats = dict(
        kind="sft-data",
        scripted=scripted,
        generated=policy.calls,
        generated_tokens=policy.generated_tokens,
        winners=len(winners),
        selected=len(selected),
        coverage=coverage,
        sim_seconds=env.sim_seconds,
        data_bytes=data.stat().st_size,
        data_sha256=sha(data),
        config_sha256=sha(out / "config.json"),
        collection_wall_seconds=time.perf_counter() - started,
    )
    if not selected or (
        not scripted
        and (
            any(not sum(group.values()) for group in coverage.values())
            or len({r.action for r in selected}) != len(PHASES)
        )
    ):
        write_json(out / "sampling.json", stats)
        raise ValueError(
            "Insufficient SFT coverage; inspect sampling.json and increase sampling or cap"
        )
    atomic_json(out / "summary.json", stats)
    return stats


def load_data(run):
    run = Path(run)
    stats = read_json(run / "summary.json")
    if stats.get("kind") != "sft-data" or stats["scripted"]:
        raise ValueError(
            "SFT training requires real base-model data, not a scripted check"
        )
    data = run / "selected.jsonl.gz"
    config = run / "config.json"
    if sha(data) != stats["data_sha256"] or sha(config) != stats["config_sha256"]:
        raise ValueError("SFT dataset or generation configuration changed")
    with gzip.open(data, "rt", encoding="utf-8") as f:
        rows = [Response(**json.loads(line)) for line in f]
    if (
        not rows
        or len(rows) != stats["selected"]
        or any(
            not valid_reply(r) or not r.prompt_ids or not r.completion_ids for r in rows
        )
    ):
        raise ValueError("Incomplete SFT dataset")
    return read_json(config), rows, stats


def train_sft(data_run, output, *, epochs=1, learning_rate=2e-5):
    from .runner import manifest

    if epochs < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Invalid SFT optimizer settings")
    started = time.perf_counter()
    config, rows, stats = load_data(data_run)
    import torch

    out = empty_dir(output)
    write_json(out / "config.json", config)
    write_json(
        out / "manifest.json",
        {
            **manifest(config, "sft"),
            "data_run": str(Path(data_run).resolve()),
            "sampling": stats,
            "sft": dict(epochs=epochs, learning_rate=learning_rate),
        },
    )
    torch.manual_seed(config["seed"])
    policy = LLMPolicy(config, trainable=True)
    history = fit(policy, rows, config, epochs, learning_rate)
    adapter = out / "adapter"
    policy.save(adapter)
    summary = dict(
        kind="sft",
        scripted=False,
        selected=len(rows),
        epochs=history,
        data_sha256=stats["data_sha256"],
        final_adapter=str(adapter),
        adapter_sha256=adapter_hashes(adapter),
        total_wall_seconds=time.perf_counter() - started,
    )
    atomic_json(out / "summary.json", summary)
    return summary
