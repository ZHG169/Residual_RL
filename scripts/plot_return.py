"""Return of Residual RL and Only RL against pi_H, the measure of the paper's Fig. 4 (Fig. 2 has no pi_H line).

    uv run python scripts/plot_return.py --csv runs/diagnostics/checkpoints_sawyer_v2_r0_gap1_n0.csv \
        --hand runs/diagnostics/robot_pih_v2_gap1.csv --out figures/return_sawyer_v2_r0_gap1_n0.png

Left: mean of the seeds and 95% CI.  Middle: the same, zoomed in on pi_H.  Right: one dot per seed at the last
checkpoint; a hollow dot fails the strict rule (still) in more than half of the episodes.
All points use the same 100 start states.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

RED, BLUE = "#E24A33", "#348ABD"  # as in plot_fig2_paper.py
METHODS = [("residual", "Residual RL", RED), ("rl", "Only RL", BLUE)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--hand", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--zoom", type=float, nargs=2, default=[-3.6, -0.8])
    a = p.parse_args()
    df = pd.read_csv(a.csv)
    h = pd.read_csv(a.hand)
    hand = h[h.robot == "sawyer"].sort_values("seed").head(100).ret.mean()

    plt.style.use("ggplot")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 0.7]))
    print(f"pi_H {hand:.2f}")
    for i, (m, label, c) in enumerate(METHODS):
        s = df[df.method == m].pivot(index="seed", columns="step", values="ret")
        t, mean, ci = s.columns.values, s.mean(), 1.96 * s.std(ddof=1) / np.sqrt(len(s))
        for ax in axes[:2]:
            ax.plot(t, mean, color=c, lw=1.6, label=label)
            ax.fill_between(t, mean - ci, mean + ci, color=c, alpha=0.25, lw=0)
        last = df[(df.method == m) & (df.step == t[-1])]
        x = i + np.linspace(-0.25, 0.25, len(last))
        axes[2].scatter(x, last.ret, s=45, edgecolor=c, facecolor=[c if v > 0.5 else "none" for v in last.still], zorder=3)
        print(f"{m}: step 0 {mean.iloc[0]:.2f}, last {mean.iloc[-1]:.2f} +- {ci.iloc[-1]:.2f}, median {s.iloc[:, -1].median():.2f}, "
              f"better than pi_H {(last.ret > hand).sum()}/{len(last)}; last 5 checkpoints: mean {s.iloc[:, -5:].values.mean():.2f}, "
              f"better {(s.iloc[:, -5:].mean(axis=1) > hand).sum()}/{len(s)}")
        print("   per checkpoint:", " ".join(f"{v:.2f}" for v in mean))
        print("   per seed:", " ".join(f"{r:.2f}({v:.2f})" for r, v in zip(last.ret, last.still)))
    for ax in axes:
        ax.axhline(hand, color="0.35", ls="--", lw=1.1, label=r"Hand-Engineered ($\pi_H$)")
    for ax in axes[:2]:
        ax.set(xlabel="Timesteps", xlim=(0, t[-1]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}K"))
    axes[0].set(title="Average return", ylabel="Average return (higher is better)")
    axes[1].set(title="Zoomed in on $\\pi_H$", ylim=a.zoom)
    axes[2].set(title=f"Each seed at {t[-1] // 1000}K", xlim=(-0.5, 1.5), ylim=a.zoom)
    axes[2].set_xticks([0, 1], [label for _, label, _ in METHODS])
    axes[2].text(0.5, a.zoom[0] + 0.06, "hollow: strict success $<$ 0.5", ha="center", fontsize=9, color="0.3")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
