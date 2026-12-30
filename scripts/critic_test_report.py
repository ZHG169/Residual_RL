"""Rank correlation of dQ with dG inside each state, per variant (see critic_test.py).

    uv run python scripts/critic_test_report.py runs/diagnostics/critic_test/critics.csv
"""

import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
key = ["variant", "updates", "seed", "ep", "t"]
rng = np.random.default_rng(0)


def rho(a, b):
    a, b = a.rank(), b.rank()
    return a.corr(b) if a.std() > 0 and b.std() > 0 else np.nan


def ci(v):
    v = np.asarray(v)[~np.isnan(v)]
    lo, hi = np.percentile(v[rng.integers(0, len(v), (10_000, len(v)))].mean(1), [2.5, 97.5])
    return f"{v.mean():+.2f} ({lo:+.2f} ~ {hi:+.2f})"


one = d[(d.variant == "base") & (d.updates == d.updates.min())]
u0 = one[one.i == 0].set_index(["seed", "ep", "t"]).G
dup = one[one.i == 1].set_index(["seed", "ep", "t"]).G
print(f"repeatability |dG| of the same action: max {(dup - u0).abs().max():.2e}")

for sigma in (0.1, 0.4):
    g = d[d.sigma == sigma].groupby(key)[["G", "Gn", "Q1", "Q2"]]
    w = g.apply(lambda x: pd.Series(dict(q1=rho(x.Q1, x.G), q1n=rho(x.Q1, x.Gn), q12=rho(x.Q1, x.Q2),
                                         ceiling=rho(x.G, x.Gn))))
    s = w.groupby(["variant", "updates", "seed"]).mean()
    print(f"\n=== sigma {sigma}: mean over seeds (95% CI); q1 = dQ1 vs dG, q1n = vs dG with noisy continuation, "
          "q12 = Q1 vs Q2, ceiling = dG vs noisy dG")
    print(s.groupby(["variant", "updates"]).agg(ci).to_string())
    base = s.q1.unstack("seed")
    n = 100_000 if 100_000 in d.updates.values else d.updates.max()
    print("paired difference from base at", n)
    for v in d.variant.unique():
        if v != "base":
            print(f"  {v:12s}", ci(base.loc[(v, n)] - base.loc[("base", n)]))
    print("  base, longest", ci(base.loc[("base", d.updates.max())] - base.loc[("base", n)]))
