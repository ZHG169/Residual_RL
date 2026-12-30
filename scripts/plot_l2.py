"""Action-L2 test vs. default at r = 0.3: success and return over the first 100K steps (same seeds).

    uv run python scripts/plot_l2.py   # -> figures/tune_l2_r0.3.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from plot_short import BLUE, ORANGE, MUTED, PAPER, PAPER_T, style

RUNS = [("runs/tune/r0.3_default", "default (no penalty)", BLUE), ("runs/tune/r0.3_l2_1.0", "action L2 = 1.0", ORANGE)]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax in axes:
        style(ax)
    for root, label, c in RUNS:
        dfs = [pd.read_csv(f"{root}/rot_0.3/residual/seed_{s}/progress.csv") for s in range(3)]
        for ax, key in zip(axes, ("success_rate", "avg_return")):
            for d in dfs:
                ax.plot(d.timesteps, d[key], color=c, lw=0.9, alpha=0.35)
            ax.plot(dfs[0].timesteps, np.mean([d[key] for d in dfs], axis=0), color=c, lw=2.2, label=f"{label}: average of 3 seeds")
    axes[0].plot(PAPER_T, PAPER["residual"], color=MUTED, lw=1.6, ls=(0, (1, 1.5)), label="paper Fig. 2, Residual RL (read by eye)")
    axes[0].set(ylabel="Success rate", ylim=(-0.03, 1.05))
    axes[1].set(ylabel="Return (undiscounted)")
    for ax in axes:
        ax.set(xlim=(0, 100_000), xlabel="Timesteps")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}K"))
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.suptitle("Residual RL, r = 0.3: action penalty vs default (thin = seeds, 20 eval episodes each)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig("figures/tune_l2_r0.3.png", dpi=150, bbox_inches="tight", facecolor="white")
    print("saved figures/tune_l2_r0.3.png")


if __name__ == "__main__":
    main()
