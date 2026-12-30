"""Compare a tuning run against the Fig. 2 baseline over the same seeds and steps.

    uv run python scripts/plot_tune.py --tune runs/tune/tn0.05 --label "smoothing σ=0.05" \
        --bias-base runs/diagnostics/critic_fig2.csv --bias-tune runs/diagnostics/critic_tn0.05.csv

Left: learning curves (thin = seeds, thick = mean); right: final success per seed and critic bias Q - G.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1, 2
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def curves(d: Path, seeds, steps):
    out = {}
    for s in seeds:
        p = d / f"seed_{s}" / "progress.csv"
        if p.exists():
            df = pd.read_csv(p)
            out[s] = df[df.timesteps <= steps]
    return out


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
    p.add_argument("--base", default="runs/fig2")
    p.add_argument("--tune", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--base-label", default="baseline (σ=0.2)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--bias-base", default=None)
    p.add_argument("--bias-tune", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or f"figures/tune_{Path(a.tune).name}.png"

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK})
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.6], wspace=0.28, hspace=0.32)
    configs = [(Path(a.base), a.base_label, BLUE, "-"), (Path(a.tune), a.label, ORANGE, "--")]

    finals = {}
    for col, r in enumerate((0.0, 0.25)):
        for row, key, ylab, ylim in [(0, "success_rate", "Success rate", (-0.03, 1.05)),
                                     (1, "avg_return", "Return (undiscounted)", None)]:
            ax = fig.add_subplot(gs[row, col])
            style(ax)
            for root, label, c, ls in configs:
                cs = curves(root / f"rot_{r}" / "residual", a.seeds, a.steps)
                if not cs:
                    continue
                for df in cs.values():
                    ax.plot(df.timesteps, df[key], color=c, lw=0.9, ls=ls, alpha=0.35)
                n = min(len(df) for df in cs.values())
                t = next(iter(cs.values())).timesteps.values[:n]
                m = np.mean([df[key].values[:n] for df in cs.values()], axis=0)
                ax.plot(t, m, color=c, lw=2.2, ls=ls, label=f"{label}: average of {len(cs)} seeds")
                if row == 0:
                    finals[(r, label)] = [df.success_rate.iloc[-1] for df in cs.values()]
            if row == 0:
                ax.axhline(1.0 if r == 0 else 0.65, color=MUTED, lw=1, ls=":")
                ax.text(a.steps, 1.0 if r == 0 else 0.65, " π_H", color=MUTED, va="center", fontsize=9)
                ax.set_title(f"r = {r}", fontsize=11, loc="left")
            ax.set(ylabel=ylab, xlim=(0, a.steps))
            if ylim:
                ax.set_ylim(*ylim)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}K"))
            if row == 1:
                ax.set_xlabel("Timesteps")
    fig.axes[0].legend(fontsize=8.5, loc="lower left", frameon=False)

    # final success per seed (dot plot)
    ax = fig.add_subplot(gs[0, 2])
    style(ax)
    for i, r in enumerate((0.0, 0.25)):
        for j, (_, label, c, _) in enumerate(configs):
            v = finals.get((r, label), [])
            x = i * 3 + j + np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [i * 3 + j]
            ax.scatter(x, v, s=46, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xticks([0.5, 3.5], ["r = 0", "r = 0.25"])
    ax.set(ylim=(-0.05, 1.05), title=f"Success at {a.steps // 1000}K (per seed)")
    ax.title.set_fontsize(10)

    # critic bias
    ax = fig.add_subplot(gs[1, 2])
    style(ax)
    for j, (path, (_, label, c, _)) in enumerate(zip((a.bias_base, a.bias_tune), configs)):
        if not path or not Path(path).exists():
            continue
        d = pd.read_csv(path)
        d = d[d.seed.isin(a.seeds)].groupby(["rot", "seed"]).overest_mean.mean().reset_index()
        for i, r in enumerate((0.0, 0.25)):
            v = d[np.isclose(d.rot, r)].overest_mean.values
            x = i * 3 + j + np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [i * 3 + j]
            ax.scatter(x, v, s=46, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    ax.axhline(0, color=MUTED, lw=1)
    ax.text(5.1, 0.25, "over-estimate ↑", color=MUTED, fontsize=8, ha="right")
    ax.text(5.1, -0.55, "under-estimate ↓", color=MUTED, fontsize=8, ha="right")
    ax.set_xticks([0.5, 3.5], ["r = 0", "r = 0.25"])
    ax.set(xlim=(-0.6, 5.2), title="Critic bias  Q(s, μ(s)) − true G\n(baseline: 500K model, test: 100K model)")
    ax.title.set_fontsize(10)

    fig.suptitle(f"Short test: {a.label} vs {a.base_label} — seeds {a.seeds}, first {a.steps // 1000}K steps",
                 x=0.01, ha="left", fontsize=12)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
