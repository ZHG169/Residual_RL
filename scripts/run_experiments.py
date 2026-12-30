"""Launch the paper's simulation experiments in parallel.

    uv run python scripts/run_experiments.py --exp fig2 --seeds 10 --workers 30
    uv run python scripts/run_experiments.py --exp all --seeds 10 --workers 30

fig2  : Residual RL vs Only RL learning curves (Fig. 2 left), r = 0 and r = 0.25
fig4a : block rotation r in {0, .05, ..., .3}           (Fig. 4a)
fig4b : control noise sigma, mu = 0                     (Fig. 4b)
fig4c : control bias mu, sigma = 0.05                   (Fig. 4c)
The hand-engineered baseline for Fig. 4 is evaluated by scripts/eval_hand.py.
"""

import argparse
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROTATIONS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
SIGMAS = [0.01, 0.02, 0.04, 0.06, 0.08, 0.1]
MUS = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2]


def jobs(exp, seeds, steps, extra):
    out = []

    def add(name, method, args):
        for s in range(seeds):
            d = Path("runs") / exp / name
            if (d / method / f"seed_{s}" / "model.zip").exists():
                continue
            out.append(["--method", method, "--seed", str(s), "--steps", str(steps), "--out", str(d), *args, *extra])

    if exp == "fig2":
        for r in (0.0, 0.25):
            for m in ("residual", "rl"):
                add(f"rot_{r}", m, ["--block-rotation", str(r)])
    elif exp == "fig4a":
        for r in ROTATIONS:
            add(f"rot_{r}", "residual", ["--block-rotation", str(r)])
    elif exp == "fig4b":
        for sg in SIGMAS:
            add(f"sigma_{sg}", "residual", ["--noise-sigma", str(sg)])
    elif exp == "fig4c":
        for mu in MUS:
            add(f"mu_{mu}", "residual", ["--noise-mu", str(mu), "--noise-sigma", "0.05"])
    return out


def run(args):
    out = Path(args[args.index("--out") + 1]) / args[args.index("--method") + 1]
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"seed_{args[args.index('--seed') + 1]}.log"
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, "scripts/train.py", *args], stdout=f, stderr=subprocess.STDOUT)
    print(("OK  " if rc == 0 else "FAIL") + " " + " ".join(args), flush=True)
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["fig2", "fig4a", "fig4b", "fig4c", "all"], required=True)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("extra", nargs="*", help="extra args forwarded to train.py (after --)")
    a = p.parse_args()

    exps = ["fig2", "fig4a", "fig4b", "fig4c"] if a.exp == "all" else [a.exp]
    todo = list(itertools.chain.from_iterable(jobs(e, a.seeds, a.steps, a.extra) for e in exps))
    print(f"{len(todo)} runs, {a.workers} workers", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        rcs = list(ex.map(run, todo))
    print(f"done: {rcs.count(0)} ok, {len(rcs) - rcs.count(0)} failed")


if __name__ == "__main__":
    main()
