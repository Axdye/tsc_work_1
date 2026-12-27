"""Read only the LLMLight environment, rule agents and original metric statements."""

import ast
import importlib
import json
import math
import sys
import types

from .common import ROOT


UPSTREAM = ROOT / "vendor/LLMTSCS"


def literal_config(name):
    tree = ast.parse((UPSTREAM / "utils/config.py").read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
    )
    return ast.literal_eval(node.value)


def load_upstream(np):
    # Namespace packages let relative imports work without the broad model registry.
    prefix = "_cpu_llmlight"
    for suffix, path in [
        ("", UPSTREAM),
        (".utils", UPSTREAM / "utils"),
        (".models", UPSTREAM / "models"),
    ]:
        module = types.ModuleType(prefix + suffix)
        module.__path__ = [str(path)]
        sys.modules[module.__name__] = module
    helper_path = UPSTREAM / "utils/my_utils.py"
    helper = types.ModuleType(prefix + ".utils.my_utils")
    helper.__dict__.update(np=np, json=json)
    tree = ast.parse(helper_path.read_text())
    functions = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"load_json", "calculate_road_length"}
    ]
    if len(functions) != 2:
        raise RuntimeError("Upstream helper interface changed")
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(helper_path), "exec"),
        helper.__dict__,
    )
    sys.modules[helper.__name__] = helper
    environment = importlib.import_module(prefix + ".utils.cityflow_env")
    agents = {
        "fixedtime": importlib.import_module(
            prefix + ".models.fixedtime_agent"
        ).FixedtimeAgent,
        "maxpressure": importlib.import_module(
            prefix + ".models.maxpressure_agent"
        ).MaxPressureAgent,
    }
    # Reuse the exact final metric block from OneLine.train, including its censoring.
    metric_path = UPSTREAM / "utils/oneline.py"
    tree = ast.parse(metric_path.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OneLine"
    )
    train = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "train"
    )

    def assigns(node, name):
        return isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        )

    start = next(
        i for i, n in enumerate(train.body) if assigns(n, "vehicle_travel_times")
    )
    end = next(i for i, n in enumerate(train.body) if assigns(n, "results"))
    metric_code = compile(
        ast.Module(body=train.body[start : end + 1], type_ignores=[]),
        str(metric_path),
        "exec",
    )
    return environment, agents, metric_code


def upstream_metrics(metric_code, np, env, horizon, queues, waits, total_reward):
    namespace = {
        "np": np,
        "self": types.SimpleNamespace(
            env=env, dic_traffic_env_conf={"RUN_COUNTS": horizon}
        ),
        "queue_length_episode": queues,
        "waiting_time_episode": waits,
        "total_reward": total_reward,
    }
    exec(metric_code, namespace)
    result = namespace["results"]
    metrics = {
        "ATT": float(result["test_avg_travel_time_over"]),
        "AWT": float(result["test_avg_waiting_time_over"]),
        "AQL": float(result["test_avg_queue_len_over"]),
    }
    if not all(math.isfinite(v) for v in metrics.values()):
        raise RuntimeError(f"Nonfinite metrics: {metrics}")
    return metrics
