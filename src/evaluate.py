"""
Evaluate all three policies on highway-v0 and print a final summary.

Usage:
    python evaluate.py              # renders all episodes
    python evaluate.py --no-render  # headless, faster
    python evaluate.py --episodes 5 --no-render
"""

import argparse
import json
import random
from pathlib import Path

import gymnasium
import highway_env  # noqa: F401
import numpy as np
import torch

from dqn_agent import DQNAgent
from your_baseline import baseline_policy, LANES

OUTPUT = Path(__file__).parent.parent / "output"

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--episodes",  type=int,  default=10)
parser.add_argument("--no-render", action="store_true")
args = parser.parse_args()

N_EP   = args.episodes
RENDER = not args.no_render
SEEDS  = [ep * 17 for ep in range(1, N_EP + 1)]  # same seeds for all policies

# ── Helpers ───────────────────────────────────────────────────────────────────
def make_env(obs_vehicles=5):
    config = {
        "action":      {"type": "DiscreteMetaAction"},
        "lanes_count": LANES,
        "ego_spacing": 1.5,
    }
    if obs_vehicles != 5:
        config["observation"] = {"type": "Kinematics", "vehicles_count": obs_vehicles}
    return gymnasium.make(
        "highway-v0",
        config=config,
        render_mode="human" if RENDER else None,
    )


def run_dqn(agent, env, seeds):
    metrics = []
    for ep, seed in enumerate(seeds, 1):
        state, _ = env.reset(seed=seed)
        state     = state.reshape(-1)
        done = truncated = False
        ep_steps = ep_return = 0

        while not (done or truncated):
            action               = agent.greedy_action(state)
            state, reward, done, truncated, _ = env.step(action)
            state                = state.reshape(-1)
            ep_steps  += 1
            ep_return += reward

        crash = bool(done)
        metrics.append({"episode": ep, "steps": ep_steps, "return": ep_return, "crash": crash})
        print(f"  Ep {ep:2d} | Steps: {ep_steps:3d} | Return: {ep_return:.3f} | Crash: {crash}")
    return metrics


def run_baseline(env, seeds):
    metrics = []
    for ep, seed in enumerate(seeds, 1):
        obs, _    = env.reset(seed=seed)
        done = truncated = False
        ep_steps = ep_return = 0
        lane       = 1
        overtaking = False

        while not (done or truncated):
            action, lane, overtaking = baseline_policy(obs, lane, overtaking)
            obs, reward, done, truncated, _ = env.step(action)
            ep_steps  += 1
            ep_return += reward

        crash = bool(done)
        metrics.append({"episode": ep, "steps": ep_steps, "return": ep_return, "crash": crash})
        print(f"  Ep {ep:2d} | Steps: {ep_steps:3d} | Return: {ep_return:.3f} | Crash: {crash}")
    return metrics


def summarise(metrics):
    return (
        np.mean([m["return"] for m in metrics]),
        np.mean([m["crash"]  for m in metrics]),
        np.mean([m["steps"]  for m in metrics]),
    )


# ── Baseline ──────────────────────────────────────────────────────────────────
print(f"\n{'─'*54}\nBaseline (heuristic state machine)\n{'─'*54}")
env = make_env()
baseline_metrics = run_baseline(env, SEEDS)
env.close()
with open(OUTPUT / "metrics_baseline.json", "w") as f:
    json.dump(baseline_metrics, f, indent=2)

# ── DQN Base ──────────────────────────────────────────────────────────────────
print(f"\n{'─'*54}\nDQN Base  (V=5, TD(0), default reward)\n{'─'*54}")
env        = make_env(obs_vehicles=5)
agent_base = DQNAgent(obs_dim=5 * 5, n_actions=5)
agent_base.load(OUTPUT / "model.pth")
base_metrics = run_dqn(agent_base, env, SEEDS)
env.close()
with open(OUTPUT / "metrics_eval.json", "w") as f:
    json.dump(base_metrics, f, indent=2)

# ── DQN Bonus ─────────────────────────────────────────────────────────────────
print(f"\n{'─'*54}\nDQN Bonus (V=10, n-step=5, reward shaping)\n{'─'*54}")
env         = make_env(obs_vehicles=10)
agent_bonus = DQNAgent(obs_dim=10 * 5, n_actions=5)
agent_bonus.load(OUTPUT / "model_bonus.pth")
bonus_metrics = run_dqn(agent_bonus, env, SEEDS)
env.close()
with open(OUTPUT / "metrics_eval_bonus.json", "w") as f:
    json.dump(bonus_metrics, f, indent=2)

# ── Final Summary ─────────────────────────────────────────────────────────────
br, bc, bs = summarise(baseline_metrics)
dr, dc, ds = summarise(base_metrics)
xr, xc, xs = summarise(bonus_metrics)

print(f"\n{'═'*54}")
print(f"{'Policy':<26} {'Avg Return':>10} {'Crash':>7} {'Avg Steps':>9}")
print(f"{'─'*54}")
print(f"{'Baseline':<26} {br:>10.3f} {bc:>7.1%} {bs:>9.1f}")
print(f"{'DQN Base':<26} {dr:>10.3f} {dc:>7.1%} {ds:>9.1f}")
print(f"{'DQN Bonus':<26} {xr:>10.3f} {xc:>7.1%} {xs:>9.1f}")
print(f"{'═'*54}")
