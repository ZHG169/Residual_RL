"""Success rate and residual size over training from eval_checkpoints.py CSVs (100 fresh episodes per checkpoint).

    uv run python scripts/plot_checkpoints.py   # -> figures/slow_pih_r0.3.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

RED, BLUE, GREY = "#E24A33", "#348ABD", "#777777"  # as in plot_fig2_paper.py


def main():
    a = pd.read_csv("runs/diagnostics/checkpoints_r0.3_lr3e-4.csv")
    b = pd.read_csv("runs/diagnostics/checkpoints_r0.3_v0.5.csv")
    curves = [(b, "residual", "Residual RL, slow $\\pi_H$ (0.5 cm/step)", RED, "-", 0.45),
              (a, "residual", "Residual RL, original $\\pi_H$ (1 cm/step)", GREY, "--", 0.31),
              (a, "rl", "Only RL", BLUE, "-", None)]
    plt.style.use("ggplot")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for df, m, label, c, ls, hand in curves:
        for ax, key in zip(axes, ("success", "u")):
            p = df[df.method == m].pivot(index="step", columns="seed", values=key)
            mean, ci = p.mean(axis=1), 1.96 * p.std(axis=1) / np.sqrt(p.shape[1])
            lo, hi = mean - ci, mean + ci
            if key == "success":
                lo, hi = lo.clip(0, 1), hi.clip(0, 1)
            ax.plot(p.index, mean, color=c, ls=ls, lw=1.8, label=label)
            ax.fill_between(p.index, lo, hi, color=c, alpha=0.18, lw=0)
        if hand is not None:
            axes[0].axhline(hand, color=c, ls=":", lw=1.2)
            axes[0].text(200_000, hand + 0.012, f"$\\pi_H$ alone {hand:.2f}", color="0.25", ha="right", fontsize=9)
    axes[0].set(title="Success rate (10 seeds, 95% CI)", ylim=(0, 1.02))
    axes[1].set(title="Network output size $\\|u\\|$", ylim=(0, None))
    for ax in axes:
        ax.set(xlabel="Timesteps", xlim=(10_000, 200_000))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}K"))
    axes[0].legend(loc="lower right", fontsize=8.5, bbox_to_anchor=(1, 0.0))
    fig.tight_layout()
    fig.savefig("figures/slow_pih_r0.3.png", dpi=150)


if __name__ == "__main__":
    main()
