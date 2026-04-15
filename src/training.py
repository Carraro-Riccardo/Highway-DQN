import json
import random
from pathlib import Path

import gymnasium
import highway_env  # noqa: F401
import numpy as np
import torch

from dqn_agent import DQNAgent

OUTPUT = Path(__file__).parent.parent / "output"
OUTPUT.mkdir(exist_ok=True)

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(0)
random.seed(0)
torch.manual_seed(0)

# ── Environment ───────────────────────────────────────────────────────────────
MAX_STEPS = int(3e4)
env_name  = "highway-fast-v0"

env = gymnasium.make(
    env_name,
    config={
        "action": {"type": "DiscreteMetaAction"},
        "duration": 40,
        "vehicles_count": 50,
        "right_lane_reward": 0.7,
        "high_speed_reward": 0.4,
        "collision_reward":  -1,
        # Bonus: observe 10 vehicles instead of 5 — agent sees further
        # ahead and can plan lane changes before it's too late.
        "observation": {"type": "Kinematics", "vehicles_count": 10},
    },
)

# ── Agent initialisation ──────────────────────────────────────────────────────
OBS_DIM   = 10 * 5   # 10 vehicles × 5 features
N_ACTIONS = 5

agent = DQNAgent(
    obs_dim       = OBS_DIM,
    n_actions     = N_ACTIONS,
    lr            = 1e-3,
    gamma         = 0.99,
    epsilon_start = 1.0,
    epsilon_end   = 0.05,
    epsilon_decay = 15_000,
    buffer_size   = 20_000,
    batch_size    = 64,
    target_update = 500,
    n_steps       = 5,   # n-step returns: propagate reward credit 5 steps back
)

# ── Training loop ─────────────────────────────────────────────────────────────
state, _ = env.reset()
state    = state.reshape(-1)
done, truncated = False, False

episode        = 1
episode_steps  = 0
episode_return = 0.0

training_metrics = []   # list of per-episode dicts

for t in range(MAX_STEPS):
    episode_steps += 1

    # Select action (epsilon-greedy)
    action = agent.select_action(state)

    next_state, reward, done, truncated, _ = env.step(action)
    next_state = next_state.reshape(-1)

    # Store transition and update the Q-network
    agent.store(state, action, reward, next_state, float(done))
    agent.learn()

    state           = next_state
    episode_return += reward

    if done or truncated:
        print(
            f"BONUS: Total T: {t+1:5d} | Episode: {episode:4d} | "
            f"Steps: {episode_steps:3d} | Return: {episode_return:.3f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )

        training_metrics.append(
            {
                "timestep": t + 1,
                "episode":  episode,
                "steps":    episode_steps,
                "return":   episode_return,
                "epsilon":  agent.epsilon,
                "crash":    bool(done),
            }
        )

        # Checkpoint every 50 episodes and at the very end
        if episode % 50 == 0 or t + 1 >= MAX_STEPS:
            agent.save(OUTPUT / "model_bonus.pth")

        state, _ = env.reset()
        state    = state.reshape(-1)
        episode       += 1
        episode_steps  = 0
        episode_return = 0.0

env.close()

# ── Final save ────────────────────────────────────────────────────────────────
agent.save(OUTPUT / "model_bonus.pth")

with open(OUTPUT / "metrics_train_bonus.json", "w") as f:
    json.dump(training_metrics, f, indent=2)

avg_return = np.mean([m["return"] for m in training_metrics[-20:]])
crash_rate = np.mean([m["crash"]  for m in training_metrics[-20:]])
print(f"\nTraining done — last-20-ep avg return: {avg_return:.3f} | crash rate: {crash_rate:.1%}")
print("Model saved to model_bonus.pth")
