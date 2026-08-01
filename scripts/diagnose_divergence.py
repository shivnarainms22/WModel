#!/usr/bin/env python
"""Why is a detector anti-predictive on one task? Answers from stored traces.

`reconstruction_error` and `conformal_latent` both rank 1st or 2nd on three DMC
tasks and both fall *below* `step_index` on walker/walk, replicated across three
seeds. That is either a real phenomenon worth reporting or a defect in walker's
divergence labels, and one of those invalidates a row of the results table.

Runs on CPU against `traces.npz`. No GPU, no cluster job.

    python scripts/diagnose_divergence.py /scratch/$USER/WModel/runs/gate_*_s0

Every correlation here is computed **within step index and then averaged**, never
pooled. Pooled correlations are confounded by time -- both divergence and most
detector scores grow with the step, which is exactly the confound that made the
first production sweep unreadable.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from wmfd.eval.diagnostics import (
    across_rollout_spread,
    spread_ratio,
    step_controlled_spearman,
)
from wmfd.rollout.persist import load_traces


def describe(run_dir: Path) -> str:
    loaded = load_traces(run_dir / "traces.npz")
    meta = loaded.metadata
    traces = loaded.traces
    task = f"{meta.get('domain', '?')}/{meta.get('task', '?')} s{meta.get('seed', '?')}"

    divergence = np.stack([t.divergence for t in traces])  # (n, T)
    recon = np.stack([t.recon_error for t in traces])
    imagined = np.stack([t.imagined_states for t in traces])  # (n, T, D)
    real = np.stack([t.real_states for t in traces])
    latents = np.stack([t.latents for t in traces])

    taus = [float(x) for x in meta.get("taus", [])]
    base_rates = [float((divergence > tau).mean()) for tau in taus]

    # Collapse indicator: an imagination that has stopped tracking the world has
    # less across-rollout spread than the world does. Compared per step so the
    # ratio is not dominated by late-rollout blowup.
    imagined_spread = across_rollout_spread(imagined)
    real_spread = across_rollout_spread(real)
    latent_spread = across_rollout_spread(latents)
    ratio = spread_ratio(imagined, real)

    # The bland-imagination test: if the model answers uncertainty by predicting
    # something static, its reconstruction is *easy* exactly when it is wrong.
    per_step_motion = np.linalg.norm(
        np.diff(imagined, axis=1, prepend=imagined[:, :1]), axis=-1
    )  # (n, T)
    motion = per_step_motion.mean(axis=1)  # (n,)
    total_divergence = divergence.mean(axis=1)
    worst = total_divergence >= np.quantile(total_divergence, 0.75)
    best = total_divergence <= np.quantile(total_divergence, 0.25)

    lines = [
        f"== {task}",
        f"  divergence      p50={np.median(divergence):.3f}  p90={np.quantile(divergence, 0.9):.3f}"
        f"  max={divergence.max():.3f}",
        "  base rate at each tau: " + ", ".join(f"{r:.3f}" for r in base_rates),
        f"  step-controlled spearman(recon_error, divergence)   = "
        f"{step_controlled_spearman(recon, divergence):+.4f}",
        f"  step-controlled spearman(imagined motion, divergence) = "
        f"{step_controlled_spearman(per_step_motion, divergence):+.4f}",
        f"  across-rollout spread: imagined={imagined_spread:.4f} real={real_spread:.4f}"
        f"  ratio={ratio:.3f}",
        f"  latent across-rollout spread = {latent_spread:.4f}",
        f"  imagined motion  worst-quartile={motion[worst].mean():.4f}"
        f"  best-quartile={motion[best].mean():.4f}"
        f"  (worst/best={motion[worst].mean() / motion[best].mean():.3f})",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    args = parser.parse_args()

    for run_dir in args.run_dirs:
        if not (run_dir / "traces.npz").exists():
            print(f"skipping {run_dir}: no traces.npz", file=sys.stderr)
            continue
        print(describe(run_dir))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
