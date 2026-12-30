"""Figures of the report: every test from 25 to 37 as small multiples, the action-L2 comparison (tests 17-19), and
target smoothing 0.2 vs 0.1 side by side (tests 36, 37).

    .venv/bin/python scripts/plot_report.py   # -> figures/report_tests25_37.png, report_l2.png, report_smoothing.png

Checkpoint re-evaluations (100 episodes) except test 34, which was stopped early and only has the training evals (20 episodes).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from plot_fig2_paper import BLUE, RED, FuncFormatter

BAD = "sawyer_v2_r0_badpih12_nocap_"
V5 = "sawyer_v5_r0_"
# title, residual tag, Only RL tag, pi_H success rate
TESTS = [("25 / 26: biased $\\pi_H$, mixed noise", BAD + "l2_1.0_qclip_pd4_500k", BAD + "l2_1.0_qclip_pd4_500k_rl", 0.34),
         ("27: Only RL, noise 0.1", None, BAD + "l2_1.0_qclip_pd4_n0.1_rl", None),
         ("28: scene v2, gap 1 mm, noise 0", "sawyer_v2_r0_gap1_n0", "sawyer_v2_r0_gap1_n0", 1.0),
         ("29: scene v3", "sawyer_v3_r0_gap1_n0", "sawyer_v3_r0_gap1_n0", 1.0),
         ("30: scene v4, $\\lambda$ = 1", "sawyer_v4_r0_gap1_n0_lam1", "sawyer_v4_r0_gap1_n0_lam1", 1.0),
         ("31: scene v5, $\\lambda$ = 0.1", V5 + "gap1_n0_lam0.1", V5 + "gap1_n0_lam0.1", 1.0),
         ("32: $\\lambda$ = 0.3", V5 + "gap1_n0_lam0.3_500k", V5 + "gap1_n0_lam0.3_500k", 1.0),
         ("34: $\\lambda$ = 0.1, noise 0.1 (stopped)", V5 + "gap1_n0.1_lam0.1_500k", V5 + "gap1_n0.1_lam0.1_500k", 1.0),
         ("35: gap 3 mm", V5 + "gap3_n0.1_lam0.1", V5 + "gap3_n0.1_lam0.1", 1.0),
         ("36: gap 2 mm, gain 0.3", V5 + "gap2_n0.1_lam0.1_gain0.3", V5 + "gap2_n0.1_lam0.1_gain0.3", 0.91),
         ("37: smoothing 0.2 $\\to$ 0.1", V5 + "gap2_n0.1_lam0.1_gain0.3_tn0.1", V5 + "gap2_n0.1_lam0.1_gain0.3_tn0.1", 0.91)]
L2 = [("17: no L2", BAD + "nol2_500k"), ("18: no L2, Q target clipped", BAD + "nol2_qclip"), ("19: L2 = 1.0, Q target clipped", BAD + "l2_1.0_qclip")]


def load(tag, method):
    csv = Path(f"runs/diagnostics/checkpoints_{tag}.csv")
    if csv.exists():
        d = pd.read_csv(csv)
        s = d[d.method == method].pivot_table(index="seed", columns="step", values="success")
    else:
        fs = sorted(Path(f"runs/tune/{tag}/rot_0.0/{method}").glob("seed_*/progress.csv"))
        s = pd.DataFrame({f.parent.name: pd.read_csv(f).set_index("timesteps").success_rate for f in fs}).dropna().T
    return s.columns.values, s.values


def draw(ax, tag, method, c, label):
    t, s = load(tag, method)
    m, ci = s.mean(0), 1.96 * s.std(0, ddof=1) / np.sqrt(len(s))
    ax.plot(t, m, color=c, lw=1.6, label=label)
    ax.fill_between(t, np.clip(m - ci, 0, 1), np.clip(m + ci, 0, 1), color=c, alpha=0.25, lw=0)
    return t[-1]


def finish(ax, title, end, hand):
    if hand is not None:
        ax.axhline(hand, color="0.45", ls="--", lw=1.0, label=r"Hand-Engineered ($\pi_H$)")
    ax.set(xlim=(0, end), ylim=(-0.03, 1.05))
    ax.set_title(title, fontsize=11)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}K"))


def main():
    plt.style.use("ggplot")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
    fig, axes = plt.subplots(4, 3, figsize=(11, 12))
    for ax, (title, res, rl, hand) in zip(axes.flat, TESTS):
        end = draw(ax, rl, "rl", BLUE, "Only RL")
        if res:
            end = draw(ax, res, "residual", RED, "Residual RL")
        finish(ax, title, end, hand)
    axes.flat[-1].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(h, l, loc="center", fontsize=12, frameon=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Success Rate")
    fig.tight_layout()
    fig.savefig("figures/report_tests25_37.png", dpi=150, bbox_inches="tight")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (title, tag) in zip(axes, L2):
        draw(ax, tag, "residual", RED, "Residual RL")
        finish(ax, title, 300_000, 0.34)
    axes[0].set_ylabel("Success Rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    fig.savefig("figures/report_l2.png", dpi=150, bbox_inches="tight")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, sigma, (_, res, rl, hand) in zip(axes, (0.2, 0.1), TESTS[-2:]):
        draw(ax, rl, "rl", BLUE, "Only RL")
        end = draw(ax, res, "residual", RED, "Residual RL")
        finish(ax, f"$\\sigma$ = {sigma}", end, hand)
        ax.set_xlabel("Timesteps")
    axes[0].set_ylabel("Success Rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    fig.savefig("figures/report_smoothing.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
