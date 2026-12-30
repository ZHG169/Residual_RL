"""Short Fig. 2-style test: Residual RL vs Only RL over the first N steps, with the paper's curve for reference.

    uv run python scripts/plot_short.py --runs runs/tune/r0.3_default/rot_0.3 --title "r = 0.3, default settings"

The paper reference is read by eye from Fig. 2 (simulation) at 10K intervals - approximate, labelled as such.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1, 2 (Only RL, Residual RL)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"

# Fig. 2 (simulation), read by eye at t = 0, 10K, ..., 100K
PAPER_T = np.arange(0, 110_000, 10_000)
PAPER = {
    "residual": [0.32, 0.38, 0.32, 0.30, 0.28, 0.28, 0.31, 0.33, 0.35, 0.37, 0.38],
    "rl": [0.00, 0.01, 0.07, 0.08, 0.08, 0.08, 0.08, 0.08, 0.09, 0.09, 0.10],
}


def style(ax):
    ax.set_facecolor("white")
    ax.grid(color=GRID, lw=0.8)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="directory with residual/ and rl/ subdirectories")
    p.add_argument("--title", required=True)
    p.add_argument("--hand", type=float, default=None, help="pi_H success rate (default: residual at t=0)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    root = Path(a.runs)
    out = a.out or f"figures/short_{root.parent.name}.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax in axes:
        style(ax)
    steps = 0
    for m, label, c in [("residual", "Residual RL", ORANGE), ("rl", "Only RL", BLUE)]:
        dfs = [pd.read_csv(p) for p in sorted((root / m).glob("seed_*/progress.csv"))]
        if not dfs:
            continue
        n = min(len(d) for d in dfs)
        t = dfs[0].timesteps.values[:n]
        steps = max(steps, t[-1])
        for ax, key in zip(axes, ("success_rate", "avg_return")):
            for d in dfs:
                ax.plot(t, d[key].values[:n], color=c, lw=0.9, alpha=0.35)
            ax.plot(t, np.mean([d[key].values[:n] for d in dfs], axis=0), color=c, lw=2.2,
                    label=f"{label}: average of {len(dfs)} seeds")
        axes[0].plot(PAPER_T, PAPER[m], color=c, lw=1.6, ls=(0, (1, 1.5)),
                     label=f"{label}: paper Fig. 2 (read by eye)")
        if m == "residual":
            hand = a.hand if a.hand is not None else float(np.mean([d.success_rate.iloc[0] for d in dfs]))
    axes[0].axhline(hand, color=MUTED, lw=1, ls="--")
    axes[0].text(steps, hand, f" π_H ≈ {hand:.2f}", color=MUTED, va="center", fontsize=9)
    axes[0].set(ylabel="Success rate", ylim=(-0.03, 1.05))
    axes[0].set_title("Success rate", loc="left", fontsize=11)
    axes[1].set(ylabel="Return (undiscounted)")
    axes[1].set_title("Return", loc="left", fontsize=11)
    for ax in axes:
        ax.set(xlim=(0, steps), xlabel="Timesteps")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}K"))
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper right")
    fig.suptitle(f"Short test: {a.title} (thin = individual seeds, 20 eval episodes each)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
