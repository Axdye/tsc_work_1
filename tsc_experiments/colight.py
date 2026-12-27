"""Shared CoLight-style DQN under the same observation and signal protocol."""

from collections import deque
import math
from pathlib import Path
import random
import time

import torch
from torch import nn

from .branches import step_reward
from .common import DIRECTIONS, PHASES, PHASE_APPROACHES, append_json, atomic_json
from .checkpoints import save_window, restore_window


LOCAL_FEATURES = len(PHASES) + 4 + 10 * sum(map(len, PHASE_APPROACHES))
NEIGHBOR_FEATURES = 1 + len(PHASES)


def phase_flags(phase):
    return [float(phase == p) for p in PHASES]


def movement_features(approach):
    downstream = approach["downstream"]
    queue, occupancy, peak = downstream if downstream is not None else (0, 0, 0)
    counts = [approach["queued"], *approach["approaching"], *approach["wait_seconds"], queue]
    return [*map(math.log1p, counts), occupancy, peak, float(downstream is not None)]


def state(env):
    local, neighbors = [], []
    for o in env.observations():
        features = phase_flags(o["current_phase"])
        features.extend([
            o["time_seconds"] / 3600,
            math.log1p(o["phase_age_seconds"]),
            o["decision_interval_seconds"] / 60,
            o["clearance_seconds"] / 60,
        ])
        for phase in PHASES:
            for approach in o["phase_observations"][phase]["approaches"]:
                features.extend(movement_features(approach))
        local.append(features)
        neighbors.append([
            [math.log1p(n["queued"]), *phase_flags(n["current_phase"])]
            if n is not None else [-1, *phase_flags(None)]
            for n in o["neighbors_ENWS"]
        ])
    return torch.tensor(local, dtype=torch.float32), torch.tensor(neighbors, dtype=torch.float32)


class CoLight(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(LOCAL_FEATURES, 64), nn.ReLU())
        self.direction = nn.Parameter(torch.zeros(1 + len(DIRECTIONS), 64))
        self.messages = nn.Linear(NEIGHBOR_FEATURES, 64)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.q = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, local, neighbors):
        local = self.local(local)
        # One self token and one message per observed, direction-aligned neighbor.
        messages = torch.cat((local.unsqueeze(1), self.messages(neighbors.clamp_min(0))), dim=1)
        missing = neighbors[:, :, 0] < 0
        mask = torch.cat((torch.zeros_like(missing[:, :1]), missing), dim=1)
        context, _ = self.attention(local.unsqueeze(1), messages + self.direction,
                                    messages + self.direction, key_padding_mask=mask,
                                    need_weights=False)
        return self.q(torch.cat((local, context.squeeze(1)), 1))

    def actions(self, env):
        with torch.no_grad():
            return self(*state(env)).argmax(1).tolist()

    @classmethod
    def load(cls, checkpoint):
        policy = cls()
        policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return policy.eval()


def train_colight(config, out, make_env, validate, saved=None):
    run_start = time.perf_counter()
    torch.manual_seed(config["seed"])
    rng = random.Random(config["seed"])
    policy, target = CoLight(), CoLight()
    target.load_state_dict(policy.state_dict())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.001)
    replay = deque(maxlen=4096)
    steps_per_round = config["collect_steps"] * config["group_size"]
    total_steps = config["rounds"] * steps_per_round
    env, episode = None, -1
    elapsed, sim_seconds, updates = 0.0, 0, 0
    completed, prefix, recovery_sim = 0, [], 0
    prior_wall = 0.0

    def finish_window(metrics):
        number = metrics["round"]
        if number % config["eval_every"] == 0 or number == config["rounds"]:
            metrics.update(validate(policy, number, metrics["sim_seconds"], metrics["wall_seconds"]))
        append_json(out / "training.jsonl", metrics)

    if saved:
        policy.load_state_dict(saved["policy"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.setstate(saved["exploration_rng"])
        replay.extend(saved["replay"])
        episode, prefix = saved["metrics"]["episode"], saved["prefix"]
        env = make_env(episode)
        metrics = restore_window(out, env, saved)
        recovery_sim = saved["recovery_sim"] + env.sim_seconds
        prior_wall = saved["total_wall"]
        completed, updates = metrics["round"], metrics["optimizer_steps"]
        elapsed, sim_seconds = metrics["wall_seconds"], metrics["sim_seconds"]
        observation = state(env)
        finish_window(metrics)
        saved = None

    for round_number in range(completed + 1, config["rounds"] + 1):
        started = time.perf_counter()
        for step_number in range(steps_per_round):
            if env is None or not env.remaining_steps:
                episode += 1
                env = make_env(episode)
                prefix = []
                for _ in range(config["warmup_steps"]):
                    prefix.append(env.rule_actions())
                    env.step(prefix[-1])
                    sim_seconds += env.interval
                observation = state(env)
            progress = ((round_number - 1) * steps_per_round + step_number) / total_steps
            epsilon = 1.0 - 0.95 * min(1.0, 2 * progress)
            with torch.no_grad():
                greedy = policy(*observation).argmax(1).tolist()
            actions = [rng.randrange(4) if rng.random() < epsilon else a for a in greedy]
            prefix.append(actions)
            reward = step_reward(env.step(actions)) / len(env.names)
            sim_seconds += env.interval
            next_observation = state(env)
            replay.append((observation, actions, reward, next_observation, bool(env.remaining_steps)))
            observation = next_observation
            if len(replay) < 32:
                continue
            samples = rng.sample(list(replay), 32)
            local, neighbors = (torch.cat([s[0][i] for s in samples]) for i in range(2))
            next_local, next_neighbors = (torch.cat([s[3][i] for s in samples]) for i in range(2))
            chosen = torch.tensor([a for s in samples for a in s[1]]).unsqueeze(1)
            y = torch.tensor([s[2] for s in samples]).repeat_interleave(len(env.names))
            done_mask = torch.tensor([s[4] for s in samples]).repeat_interleave(len(env.names))
            with torch.no_grad():
                next_action = policy(next_local, next_neighbors).argmax(1, keepdim=True)
                y += config["gamma"] * done_mask * target(next_local, next_neighbors).gather(1, next_action).squeeze(1)
            q = policy(local, neighbors).gather(1, chosen).squeeze(1)
            loss = nn.functional.smooth_l1_loss(q, y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 5)
            optimizer.step()
            updates += 1
            if updates % 64 == 0:
                target.load_state_dict(policy.state_dict())
        elapsed += time.perf_counter() - started
        metrics = {
            "round": round_number, "wall_seconds": elapsed,
            "episode": episode, "episode_time": env.time,
            "sim_seconds": sim_seconds, "optimizer_steps": updates,
            "training_llm_calls": 0, "training_generated_tokens": 0,
        }
        save_window(
            out, config, env, prefix, metrics, policy=policy.state_dict(),
            target=target.state_dict(), optimizer=optimizer.state_dict(),
            replay=list(replay), exploration_rng=rng.getstate(), recovery_sim=recovery_sim,
            total_wall=prior_wall + time.perf_counter() - run_start,
        )
        finish_window(metrics)
    checkpoint = Path(out) / "checkpoints" / "final" / "colight.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), checkpoint)
    summary = {"stop_reason": "round_limit", "final_adapter": str(checkpoint),
               "rounds": config["rounds"], "optimizer_steps": updates,
               "total_wall_seconds": prior_wall + time.perf_counter() - run_start,
               "resume_replay_sim_seconds": recovery_sim,
               "sim_seconds": sim_seconds, "wall_seconds": elapsed}
    atomic_json(out / "summary.json", summary)
    return summary
