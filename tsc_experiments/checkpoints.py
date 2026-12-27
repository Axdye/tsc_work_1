"""Commit a full training window before validation. Replay only the deployed prefix."""

import json
import os
from pathlib import Path
import random

from .common import read_json, write_json


LOG_NAMES = ("training.jsonl", "rollouts.jsonl")


def checkpoint_path(out, scripted=False):
    return Path(out) / "checkpoints" / ("latest.json" if scripted else "latest.pt")


def save_window(out, config, env, prefix, metrics, *, scripted=False, **training):
    # Byte offsets are for the completed rollouts and the *previous* training
    # row. The current row is finalized only after validation has succeeded.
    offsets = {}
    for name in LOG_NAMES:
        path = out / name
        offsets[name] = path.stat().st_size if path.exists() else 0
    rng = env.np.random.get_state()
    state = dict(
        version=1,
        config=config,
        scripted=scripted,
        metrics=metrics,
        offsets=offsets,
        prefix=prefix,
        observations=env.observations(),
        provenance=env.provenance,
        python_rng=random.getstate(),
        numpy_rng=(rng[0], rng[1].tolist(), *rng[2:]),
        **training,
    )
    path = checkpoint_path(out, scripted)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    if scripted:
        write_json(tmp, state)
    else:
        import torch

        state["torch_rng"] = torch.get_rng_state()
        if config["method"] != "colight":
            state["cuda_rng"] = torch.cuda.get_rng_state()
        torch.save(state, tmp)
    os.replace(tmp, path)


def load_window(out, config, scripted):
    path = checkpoint_path(out, scripted)
    if not path.is_file():
        raise FileNotFoundError(f"No committed training window at {path}")
    if scripted:
        state = read_json(path)
    else:
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["version"] != 1
        or state["scripted"] != scripted
        or state["config"] != config
        or read_json(out / "config.json") != config
    ):
        raise ValueError("Resume requires the original training configuration and mode")
    if set(state["offsets"]) != set(LOG_NAMES) or any(
        type(size) is not int or size < 0 for size in state["offsets"].values()
    ):
        raise ValueError("Invalid checkpoint log offsets")
    return state


def python_state(saved):
    # JSON round-trips the MT19937 tuple as a list.
    version, values, gaussian = saved
    return version, tuple(values), gaussian


def restore_window(out, env, state):
    for key in (
        "engine_sha256",
        "roadnet_sha256",
        "flow_sha256",
        "engine_seed",
        "upstream_env_sha256",
    ):
        if env.provenance[key] != state["provenance"][key]:
            raise ValueError(f"Resume environment changed: {key}")
    for actions in state["prefix"]:
        env.step(actions)
    # Normalize tuples in scripted JSON snapshots.
    if env.time != state["metrics"]["episode_time"] or json.dumps(
        env.observations(), sort_keys=True
    ) != json.dumps(state["observations"], sort_keys=True):
        raise RuntimeError("Restored CityFlow prefix does not reproduce the checkpoint")
    random.setstate(python_state(state["python_rng"]))
    env.np.random.set_state(tuple(state["numpy_rng"]))
    if not state["scripted"]:
        import torch

        torch.set_rng_state(state["torch_rng"])
        if "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"])
    for name, size in state["offsets"].items():
        path = out / name
        if path.is_symlink():
            raise RuntimeError(f"Refusing to truncate a symlink: {path}")
        if size and (not path.is_file() or path.stat().st_size < size):
            raise RuntimeError(f"Missing committed log data: {path}")
    for name, size in state["offsets"].items():
        path = out / name
        if path.exists() and path.stat().st_size > size:
            with path.open("r+b") as stream:
                stream.truncate(size)
    return state["metrics"]
