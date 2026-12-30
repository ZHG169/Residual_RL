"""Reproduce Fig. 2 (left) and Fig. 4 from runs/ -> figures/*.png

    uv run python scripts/plot.py
Shaded regions: 95% confidence interval of the mean over seeds (as in the paper).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_experiments import MUS, ROTATIONS, SIGMAS

RED, BLUE = "#d62728", "#1f77b4"


def load_curves(d: Path):
    dfs = [pd.read_csv(p) for p in sorted(d.glob("seed_*/progress.csv"))]
    if not dfs:
        return None
    n = min(len(df) for df in dfs)
    t = dfs[0]["timesteps"].values[:n]
    return t, np.stack([df["success_rate"].values[:n] for df in dfs]), np.stack([df["avg_return"].values[:n] for df in dfs])


def mean_ci(x):
    m = x.mean(0)
    ci = 1.96 * x.std(0, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.zeros_like(m)
    return m, ci


def final_return(d: Path, last_k: int):
    c = load_curves(d)
    return None if c is None else c[2][:, -last_k:].mean(1)  # per seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--last-k", type=int, default=5, help="evals averaged for 'final' return")
    a = p.parse_args()
    out = Path("figures")
    out.mkdir(exist_ok=True)
    plt.style.use("ggplot")

    # Fig. 2 left
    hand = pd.read_csv("runs/hand.csv") if Path("runs/hand.csv").exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, r in zip(axes, (0.0, 0.25)):
        for m, label, c in [("residual", "Residual RL", RED), ("rl", "Only RL", BLUE)]:
            cur = load_curves(Path(f"runs/fig2/rot_{r}") / m)
            if cur is None:
                continue
            mean, ci = mean_ci(cur[1])
            ax.plot(cur[0], mean, color=c, label=f"{label} (n={len(cur[1])})")
            ax.fill_between(cur[0], mean - ci, mean + ci, color=c, alpha=0.25)
        if hand is not None:
            h = hand[(hand.exp == "fig4a") & np.isclose(hand.param, r)]
            if len(h):
                ax.axhline(h.success_rate.iloc[0], color="gray", ls="--", label="Hand-Engineered")
        ax.set(title=f"Simulation Learning Curve (r={r})", xlabel="Timesteps", ylabel="Success Rate", ylim=(0, 1.02))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig2_learning_curve.png", dpi=150)

    # Fig. 4
    panels = [
        ("fig4a", "rot", ROTATIONS, "Block Rotation Noise", "Simulation, Effect of Variation"),
        ("fig4b", "sigma", SIGMAS, "Noise Standard Deviation", "Simulation, Effect of Control Noise"),
        ("fig4c", "mu", MUS, "Noise Mean", "Simulation, Effect of Control Bias"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, (exp, key, vals, xlabel, title) in zip(axes, panels):
        xs, ms, cis = [], [], []
        for v in vals:
            r = final_return(Path("runs") / exp / f"{key}_{v}" / "residual", a.last_k)
            if r is not None:
                m, ci = mean_ci(r[:, None])
                xs.append(v), ms.append(m[0]), cis.append(ci[0])
        if xs:
            ms, cis = np.array(ms), np.array(cis)
            ax.plot(xs, ms, color=RED, label="Residual RL")
            ax.fill_between(xs, ms - cis, ms + cis, color=RED, alpha=0.25)
        if hand is not None:
            h = hand[hand.exp == exp]
            ax.plot(h.param, h.avg_return, color=BLUE, label="Hand-Engineered")
        ax.set(title=title, xlabel=xlabel)
    axes[0].set_ylabel("Final Average Return")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "fig4_robustness.png", dpi=150)
    print("saved figures/fig2_learning_curve.png, figures/fig4_robustness.png")


if __name__ == "__main__":
    main()
