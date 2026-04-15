"""
Heuristic / Baseline policy — Rightmost Lane + Overtake strategy
-----------------------------------------------------------------
Observation: (5, 5) array — [presence, x, y, vx, vy] normalised
  Row 0 = ego (always at x=0, y=0 in the relative frame)
  Δx > 0 → vehicle ahead,  Δy < 0 → vehicle to the right (HighwayEnv convention)

Actions: 0=LANE_LEFT  1=IDLE  2=LANE_RIGHT  3=FASTER  4=SLOWER

Strategy (state machine with lane tracking):
  Stay in the RIGHTMOST lane at full speed.
  When blocked, move LEFT to overtake, then return RIGHT as soon as safe.

  NORMAL:
    • if not in rightmost lane and right is safe → LANE_RIGHT (drift back)
    • if road ahead is clear                    → FASTER
    • if blocked and left lane is safe          → LANE_LEFT → OVERTAKING
    • if blocked and left unsafe                → SLOWER

  OVERTAKING:
    • if right lane is clear (obstacle passed)  → LANE_RIGHT → NORMAL
    • if ahead is clear                         → FASTER (get past quickly)
    • if also blocked ahead                     → SLOWER
"""

import json
from pathlib import Path
import gymnasium
import highway_env  # noqa: F401
import numpy as np

OUTPUT = Path(__file__).parent.parent / "output"

np.random.seed(0)

# ── Geometry (normalised observation space) ───────────────────────────────────
# HighwayEnv normalises y over ~[-30, 30] m; one lane ≈ 4 m ≈ 0.13 norm units.
LANE_W      = 0.12   # lateral half-width of "same lane" band
LANE_OFFSET = 0.15   # centre of adjacent lane in normalised Δy
DANGER_X    = 0.35   # distance ahead below which a vehicle is an obstacle
SAFE_FRONT  = 0.25   # min clearance ahead in target lane before merging
SAFE_REAR   = 0.20   # min clearance behind in target lane before merging

LANES       = 3      # must match environment config lanes_count
RIGHT_LANE  = LANES - 1   # index of the rightmost lane (0 = leftmost)

LANE_LEFT  = 0
IDLE       = 1
LANE_RIGHT = 2
FASTER     = 3
SLOWER     = 4


def _blocked_ahead(others: np.ndarray, lane_dy: float = 0.0) -> bool:
    """True if a vehicle is dangerously close ahead in the lane at dy offset."""
    for v in others:
        if v[0] < 0.5:
            continue
        if abs(v[2] - lane_dy) < LANE_W and 0.0 < v[1] < DANGER_X:
            return True
    return False


def _lane_safe(others: np.ndarray, dy: float) -> bool:
    """True if the lane at dy has enough clearance to merge into."""
    for v in others:
        if v[0] < 0.5:
            continue
        if abs(v[2] - dy) < LANE_W:
            if -SAFE_REAR < v[1] < SAFE_FRONT:
                return False
    return True


def baseline_policy(obs: np.ndarray, lane: int, overtaking: bool) -> tuple[int, int, bool]:
    """
    Returns (action, new_lane, new_overtaking).

    lane      : current lane index (0 = leftmost, LANES-1 = rightmost)
    overtaking: True while executing a left-overtake manoeuvre
    """
    others = obs[1:]

    # ── OVERTAKING: passed the obstacle? try to return right ─────────────────
    if overtaking:
        right_dy = -LANE_OFFSET   # right is negative Δy in HighwayEnv
        if lane < RIGHT_LANE and _lane_safe(others, right_dy) and not _blocked_ahead(others, right_dy):
            return LANE_RIGHT, lane + 1, False
        if _blocked_ahead(others, 0.0):
            return SLOWER, lane, True
        return FASTER, lane, True

    # ── NORMAL: drift back to rightmost lane ─────────────────────────────────
    right_dy = -LANE_OFFSET
    if lane < RIGHT_LANE and _lane_safe(others, right_dy):
        return LANE_RIGHT, lane + 1, False

    # Road ahead clear → go fast
    if not _blocked_ahead(others, 0.0):
        return FASTER, lane, False

    # Blocked → try to overtake to the left
    left_dy = +LANE_OFFSET
    if lane > 0 and _lane_safe(others, left_dy):
        return LANE_LEFT, lane - 1, True

    # No safe move → slow down
    return SLOWER, lane, False


# ── Evaluation loop ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    env = gymnasium.make(
        "highway-v0",
        config={
            "action": {"type": "DiscreteMetaAction"},
            "lanes_count": LANES,
            "ego_spacing": 1.5,
        },
    )

    N_EPISODES = 10
    metrics = []

    for ep in range(1, N_EPISODES + 1):
        obs, _ = env.reset(seed=ep * 17)
        done, truncated = False, False
        ep_steps   = 0
        ep_return  = 0.0
        lane       = 1
        overtaking = False

        while not (done or truncated):
            action, lane, overtaking = baseline_policy(obs, lane, overtaking)
            obs, reward, done, truncated, _ = env.step(action)
            ep_steps  += 1
            ep_return += reward

        crash = bool(done)
        metrics.append({"episode": ep, "steps": ep_steps, "return": ep_return, "crash": crash})
        print(f"Episode {ep:2d} | Steps: {ep_steps:3d} | Return: {ep_return:.3f} | Crash: {crash}")

    env.close()

    with open(OUTPUT / "metrics_baseline.json", "w") as f:
        json.dump(metrics, f, indent=2)

    avg_return = np.mean([m["return"] for m in metrics])
    crash_rate = np.mean([m["crash"]  for m in metrics])
    print(f"\nBaseline — avg return: {avg_return:.3f} | crash rate: {crash_rate:.1%}")
