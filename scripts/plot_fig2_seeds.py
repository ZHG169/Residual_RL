"""Fig. 2 per seed: one thin line per seed (success rate and return), to see which seeds degrade and when.

    uv run python scripts/plot_fig2_seeds.py   # -> figures/fig2_seeds.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter


def main():
    plt.style.use("ggplot")
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    cmap = plt.get_cmap("tab10")
    for col, r in enumerate((0.0, 0.25)):
        d = Path(f"runs/fig2/rot_{r}/residual")
        for p in sorted(d.glob("seed_*/progress.csv"), key=lambda p: int(p.parent.name[5:])):
            s = int(p.parent.name[5:])
            df = pd.read_csv(p)
            sm = df.rolling(3, min_periods=1).mean()
            for row, key in enumerate(("success_rate", "avg_return")):
                ax = axes[row, col]
                ax.plot(df.timesteps, sm[key], color=cmap(s), lw=1.2, label=f"seed {s}")
                ax.annotate(str(s), (df.timesteps.iloc[-1], sm[key].iloc[-1]), color=cmap(s),
                            fontsize=8, xytext=(3, 0), textcoords="offset points", va="center")
        axes[0, col].set(title=f"Residual RL, $r = {r}$", ylabel="Success Rate (3-eval avg.)", ylim=(-0.03, 1.05))
        axes[1, col].set(xlabel="Timesteps", ylabel="Average Return (undiscounted)", ylim=(-25, 0.5))
        axes[1, col].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}K"))
    axes[0, 1].legend(fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig("figures/fig2_seeds.png", dpi=150)
    print("saved figures/fig2_seeds.png")


if __name__ == "__main__":
    main()
