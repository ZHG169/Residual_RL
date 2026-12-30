"""Fig. 2 (simulation) in the paper's style, side by side with the paper's own curve.

    uv run python scripts/plot_fig2_paper.py            # -> figures/fig2_paper_style.png
    uv run python scripts/plot_fig2_paper.py --smooth 1  # no smoothing
    uv run python scripts/plot_fig2_paper.py --out figures/fig2_paper_style_r0.3_l2.png \
        --panel runs/fig2/rot_0.3 "Ours: $r = 0.3$, no penalty" \
        --panel runs/fig2_l2_1.0/rot_0.3 "Ours: $r = 0.3$, action L2 = 1.0"

    uv run python scripts/plot_fig2_paper.py --steps 200000 --smooth 1 --out figures/x.png \
        --panel runs/diagnostics/c.csv:success "Ours: success" --panel runs/diagnostics/c.csv:clean "Ours: clean success"

A panel is a run directory (training evals, 20 episodes) or CSV:COLUMN from eval_checkpoints.py (100 episodes).
At t = 0 a zero-init residual is pi_H (value from --hand, same start states) and Only RL does not move (0).
With random init, t = 0 comes from the training evals (20 episodes); the clean curve then starts at the first checkpoint.

Paper: single panel, 10 seeds, 95% CI, no hand-engineered line; r = 0 (Sec. VI-B: the previous experiments had no orientation error).
Ours: r = 0 and r = 0.25 unless --panel is given.  The dashed line is pi_H (= Residual RL at t = 0, same eval episodes).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

# matplotlib "ggplot" colours, as in the paper's figure
RED, BLUE = "#E24A33", "#348ABD"


def load_csv(path: str, column: str, method: str, hand: float):
    df = pd.read_csv(path)
    s = df[df.method == method].pivot_table(index="seed", columns="step", values=column)
    if 0 in s.columns:  # the untrained policy was evaluated too
        return s.columns.values, s.values
    run = Path(df.group.iloc[0]) / method
    if json.loads((run / f"seed_{s.index[0]}" / "config.json").read_text())["zero_init"]:
        s.insert(0, 0, hand if method == "residual" else 0.0)
    elif column == "success":
        s.insert(0, 0, [pd.read_csv(run / f"seed_{i}" / "progress.csv").success_rate.iloc[0] for i in s.index])
    return s.columns.values, s.values


def hand_rate(path: str, column: str, rot: float, episodes: int = 100):
    """pi_H on the Sawyer at rotation rot, half speed, over the first `episodes` start states of eval_robot.py."""
    df = pd.read_csv(path)
    df = df[(df.robot == "sawyer") & (df.rot == rot) & (df.speed == 0.5)].sort_values("seed").head(episodes)
    ok = df.success
    if column == "clean":
        ok = ok & (df.peak_hand_deg <= 2.0)
    elif column == "still":  # same limits as eval_checkpoints.py: 1 mm, 1 deg
        ok = ok & (df.peak_move <= 1.0) & (df.peak_tilt_deg <= 1.0)
    return float(ok.mean())


def load(d: Path):
    dfs = [pd.read_csv(p) for p in sorted(d.glob("seed_*/progress.csv"))]
    n = min(len(df) for df in dfs)
    return dfs[0]["timesteps"].values[:n], np.stack([df["success_rate"].values[:n] for df in dfs])


def smooth(x, k):
    if k <= 1:
        return x
    return pd.DataFrame(x.T).rolling(k, min_periods=1).mean().values.T  # trailing mean per seed


def panel(ax, run_dir: str, title: str, k: int, steps: int, hand_csv: str, rot: float):
    csv, _, column = run_dir.partition(":")
    hand = hand_rate(hand_csv, column, rot) if column else None
    for m, label, c in [("residual", "Residual RL", RED), ("rl", "Only RL", BLUE)]:
        t, s = load_csv(csv, column, m, hand) if column else load(Path(run_dir) / m)
        if m == "residual" and hand is None:
            hand = s[:, 0].mean()
        s = smooth(s, k)
        mean = s.mean(0)
        ci = 1.96 * s.std(0, ddof=1) / np.sqrt(len(s))
        ax.plot(t, mean, color=c, lw=1.6, label=label)
        ax.fill_between(t, np.clip(mean - ci, 0, 1), np.clip(mean + ci, 0, 1), color=c, alpha=0.25, lw=0)
    ax.axhline(hand, color="0.45", ls="--", lw=1.0, label=r"Hand-Engineered ($\pi_H$)")
    ax.set(title=title, xlabel="Timesteps", xlim=(0, steps), ylim=(-0.03, 1.05))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}K"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9, frameon=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smooth", type=int, default=3, help="trailing moving average over N evals (1 = raw)")
    p.add_argument("--paper-img", default="figures/paper_fig2_sim.png")
    p.add_argument("--panel", nargs=2, action="append", metavar=("DIR", "TITLE"), help="run directory and title (repeatable)")
    p.add_argument("--steps", type=int, default=500_000, help="end of the x axis")
    p.add_argument("--hand", default="runs/diagnostics/robot_pih.csv", help="pi_H episodes, only used by CSV panels")
    p.add_argument("--hand-rot", type=float, default=0.3, help="block rotation r of the pi_H episodes")
    p.add_argument("--out", default="figures/fig2_paper_style.png")
    a = p.parse_args()
    panels = a.panel or [("runs/fig2/rot_0.0", "Ours: $r = 0$"), ("runs/fig2/rot_0.25", "Ours: $r = 0.25$")]

    plt.style.use("ggplot")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                         "axes.titlesize": 13, "axes.labelsize": 12})

    fig, axes = plt.subplots(1, 1 + len(panels), figsize=(4.7 * (1 + len(panels)), 3.9),
                             gridspec_kw=dict(width_ratios=[1.05] + [1] * len(panels)))
    axes[0].imshow(plt.imread(a.paper_img))
    axes[0].axis("off")
    axes[0].set_title("Paper (Fig. 2, no block rotation)", fontsize=11, color="0.3")

    note = "" if a.smooth <= 1 else f", {a.smooth}-eval moving avg."
    for ax, (d, title) in zip(axes[1:], panels):
        panel(ax, d, title, a.smooth, a.steps, a.hand, a.hand_rot)
    axes[1].set_ylabel("Success Rate")
    fig.suptitle(f"Simulation Learning Curve: 10 seeds, 95% CI{note}", fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
