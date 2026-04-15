# Autonomous Highway Driving with DQN

Reinforcement Learning course project — Università degli Studi di Padova.

A Deep Q-Network agent trained to navigate dense highway traffic, compared against a hand-crafted heuristic baseline. Includes a bonus configuration with reward shaping, extended observation, and n-step returns.

<img src="https://raw.githubusercontent.com/eleurent/highway-env/gh-media/docs/media/highway_fast_dqn.gif"/>

---

## Results

| Policy | Avg Return | Crash Rate | Avg Steps |
|---|---|---|---|
| Heuristic baseline | 18.2 | 50% | 24.7 |
| DQN base | 28.0 | 0% | 40.0 |
| DQN bonus | 29.1 | 0% | 40.0 |

Evaluated on `highway-v0` (3 lanes, 10 episodes, fixed seeds).

---

## Environment

[HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) — `highway-fast-v0` for training, `highway-v0` for evaluation.

**Observation**: `V × 5` matrix — presence flag + `[Δx, Δy, Δvx, Δvy]` normalised to `[-1, 1]` for each of the `V` nearest vehicles. Row 0 is the ego vehicle in absolute coordinates.

**Actions** (DiscreteMetaAction): `LaneLeft`, `Idle`, `LaneRight`, `Faster`, `Slower`. Each action is committed over multiple simulation steps.

**Reward**:
```
r = αs · clip((v − 20) / 10, 0, 1) + αr · (lane / lane_max) − αc · 1[crash]
```
With `normalize_reward=True` (default), this is mapped to `[0, 1]`, giving a theoretical maximum of 40 per episode (40 steps).

---

## Repository structure

```
.
├── training.py          # DQN training loop (base configuration)
├── dqn_agent.py         # DQNAgent: Q-network, replay buffer, n-step buffer
├── evaluate.py          # Evaluates all three policies and prints a summary
├── your_baseline.py     # Heuristic baseline (state machine)
├── manual_control.py    # Keyboard control for manual play
├── model.pth            # Trained base model
├── model_bonus.pth      # Trained bonus model
├── metrics_*.json       # Per-episode metrics (training and evaluation)
└── plots/
    ├── plot_training.py        # Generates training curve PDFs
    ├── curve_base.pdf          # Training curve — DQN base
    └── curve_base_bonus.pdf    # Training curves — base vs bonus comparison
```

The `bonus` branch contains the extended training configuration (see below).

---

## Heuristic baseline

A two-state deterministic policy (`your_baseline.py`):

- **Normal**: stay in the rightmost lane at full speed. If blocked ahead and the left lane is clear, move left and switch to Overtaking.
- **Overtaking**: accelerate past the obstacle. As soon as the right lane is clear, return to Normal.

Proximity thresholds are evaluated on the normalised observation (`DANGER_X=0.35`, `LANE_W=0.12`). The policy achieves a 50% crash rate because vehicles outside the observation window can enter the ego lane during a committed lane change — a scenario fixed thresholds cannot anticipate.

---

## DQN base

Two-hidden-layer MLP (`128-128`), trained for 30k steps on `highway-fast-v0`.

| Hyperparameter | Value |
|---|---|
| Learning rate | 1e-3 |
| Discount γ | 0.99 |
| ε start / end | 1.0 / 0.05 |
| ε decay (steps) | 15 000 |
| Replay buffer | 20 000 |
| Batch size | 64 |
| Target update interval | 500 |
| n-step returns | 1 (TD(0)) |
| Observation vehicles V | 5 |

The agent learns implicitly to hold position when the observation suggests danger — not through explicit safety rules, but because trajectories leading to crashes accumulate lower Q-values through repeated Bellman backups.

---

## Bonus configuration (`bonus` branch)

Three targeted modifications, each addressing a specific limitation of the base setup:

**1. Reward shaping** — raises `right_lane_reward` from `0.1` to `0.7`, making lane position the dominant signal (exceeds the maximum speed bonus of `0.4`). Without this, an agent at top speed in any lane receives nearly the same reward regardless of position.

**2. Extended observation** — increases `V` from 5 to 10 vehicles (`obs_dim: 25 → 50`). Gives the agent earlier warning of fast-approaching vehicles outside the base observation window, reducing dangerous surprises during committed lane changes.

**3. N-step returns (n=5)** — replaces TD(0) with 5-step returns:
```
G_t^(5) = Σ γ^k r_{t+k}  (k=0..4)  +  γ^5 · max Q(s_{t+5})
```
The first five reward terms are actual observations rather than network predictions, reducing bootstrap bias early in training and propagating the credit for a successful overtake to the initial LaneLeft action in a single update.

---

## Usage

**Install dependencies**
```bash
pip install gymnasium highway-env torch numpy matplotlib
```

**Train**
```bash
# base
python training.py

# bonus (from the bonus branch)
git checkout bonus
python training.py
```

**Evaluate all three policies**
```bash
python evaluate.py              # with rendering
python evaluate.py --no-render  # headless
python evaluate.py --episodes 5 --no-render
```

**Plot training curves**
```bash
cd plots
python plot_training.py --metrics ../metrics_train.json --labels "DQN (base)"
python plot_training.py \
    --metrics ../metrics_train.json ../metrics_train_bonus.json \
    --labels "DQN (base)" "DQN (bonus)"
```