"""
Generate training curve plot for the report.

Usage:
    python plot_training.py --metrics metrics_train.json
    python plot_training.py \
        --metrics metrics_train.json metrics_train_bonus.json \
        --labels "DQN (base)" "DQN (bonus)"
    python plot_training.py --metrics metrics_train.json --sample 150 --window 30
"""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os

COLORS  = ["#2b7bba", "#d95f02", "#33a02c", "#984ea3"]
OUTPUT  = Path(__file__).parent.parent / "output"
PLOTS   = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--metrics", nargs="+", default=[str(OUTPUT / "metrics_train.json")])
parser.add_argument("--labels",  nargs="+", default=None)
parser.add_argument("--baseline", type=float, default=18.2)
parser.add_argument("--window",   type=int,   default=30,
                    help="Smoothing window (episodes)")
parser.add_argument("--sample",   type=int,   default=200,
                    help="Downsample smoothed curve to this many points")
parser.add_argument("--out", default=None,
                    help="Output filename (default: curve_<tag>.pdf)")
args = parser.parse_args()

if args.labels is None:
    args.labels = [
        os.path.basename(f)
          .replace("metrics_train_", "DQN (")
          .replace("metrics_train",  "DQN (base")
          .replace(".json", ")")
        for f in args.metrics
    ]

if args.out is None:
    tag = "_".join(
        os.path.basename(f).replace("metrics_train", "").replace(".json", "").strip("_") or "base"
        for f in args.metrics
    )
    args.out = str(PLOTS / f"curve_{tag}.pdf")

# ── Helpers ───────────────────────────────────────────────────────────────────
def load(path):
    with open(path) as f:
        data = json.load(f)
    return (np.array([d["timestep"] for d in data]),
            np.array([d["return"]   for d in data]))

def smooth(x, w):
    return np.convolve(x, np.ones(w) / w, mode="valid")

def downsample(x, y, n):
    idx = np.round(np.linspace(0, len(x) - 1, n)).astype(int)
    return x[idx], y[idx]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 3))

for i, (path, label) in enumerate(zip(args.metrics, args.labels)):
    color = COLORS[i % len(COLORS)]
    ts, returns  = load(path)
    smoothed     = smooth(returns, args.window)
    ts_trimmed   = ts[args.window - 1:]
    ts_s, sm_s   = downsample(ts_trimmed, smoothed, args.sample)
    ax.plot(ts_s, sm_s, color=color, linewidth=1.0, label=label)

ax.axhline(args.baseline, color="#888888", linewidth=0.9,
           linestyle="--", label=f"Baseline ({args.baseline})")

ax.set_xlabel("Environment steps")
ax.set_ylabel("Episode return")
ax.xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"{int(x/1000)}k" if x >= 1000 else str(int(x))
))
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()

plt.savefig(args.out, format="pdf", bbox_inches="tight")
print(f"Saved → {args.out}")
