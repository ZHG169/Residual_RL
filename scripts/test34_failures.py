"""test32_failures.py on the stopped test 34 (noise 0.1, gap 1 mm): before the drop (20K) and at 80K / last checkpoint.

    PYTHONPATH=.:scripts .venv/bin/python scripts/test34_failures.py > runs/diagnostics/test34_failures.txt
"""

from multiprocessing import get_context
from pathlib import Path

import pandas as pd

import test32_failures as T
from residual_rl.envs.block_insert import POS_SCALE

T.R = Path("runs/tune/sawyer_v5_r0_gap1_n0.1_lam0.1_500k/rot_0.0")

if __name__ == "__main__":
    jobs = []
    for s in range(10):
        steps = sorted(int(p.stem.split("_")[1]) for p in (T.R / "residual" / f"seed_{s}" / "checkpoints").glob("*.zip"))
        jobs += [("residual", s, k) for k in sorted({20_000, 80_000, steps[-1]} & set(steps))]
    with get_context("fork").Pool(8) as pool:
        df = pd.DataFrame(pool.map(T.run, jobs, chunksize=1))
    df[["x", "y", "z"]] *= 100 * POS_SCALE  # cm from the goal
    print(df.round(2).to_string(index=False))
