#!/usr/bin/env python
"""How much of a detector's reported correlation with rollout error is the clock?

The field's flagship result -- Hansen & Wang, arXiv 2606.27326 -- reports three
label-free hallucination predictors at Spearman rho ~= 0.80 against realised
rollout error. That is a **pooled** correlation: every (rollout, step) pair thrown
into one scatter.

Pooled correlations of this shape are confounded by time. Divergence grows with
the rollout step, and so does almost every uncertainty signal, so the two
correlate through the clock whether or not the signal knows anything about *which*
rollout is going wrong. This project has already been bitten by exactly that: the
first production sweep reported `step_index` -- the rollout step and nothing else
-- as informative, because the lead-time AUROC had not been time-controlled.

This script reports both numbers side by side for every detector:

  pooled            correlation over all (rollout, step) pairs, as commonly reported
  step-controlled   correlation across rollouts *within* each step, then averaged

`step_index` is the calibration row. It contains zero information about which
rollout diverges, by construction. Whatever it scores pooled is the size of the
confound, and step-controlled it must vanish.

    python scripts/confound_check.py /scratch/$USER/WModel/runs/gate_*_s0
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from wmfd.detectors.conformal import ConformalLatentDetector
from wmfd.detectors.trivial import (
    LatentDriftDetector,
    MotionEnergyDetector,
    ReconstructionErrorDetector,
    StepIndexDetector,
)
from wmfd.eval.diagnostics import rank_correlation, step_controlled_spearman
from wmfd.rollout.persist import load_traces

#: Detector name -> the predictor it corresponds to in arXiv 2606.27326, so the
#: comparison is explicit rather than implied.
TAXONOMY = {
    "reconstruction_error": "u_r  tokenizer round-trip residual",
    "sampled_disagreement": "u_s  inter-seed denoising variance",
    "ensemble_disagreement": "(ensemble uncertainty, RWM-U / WIMLE line)",
    "conformal_latent": "(conformal calibration, Foresight line)",
    "step_index": "*** the clock alone: calibration row, no information ***",
}


def divergence_fingerprint(run_dir: Path) -> str:
    """Hash of a run's divergence array, to catch environments duplicated by name.

    Many DMC tasks within a domain differ only in their reward function, and this
    project never reads reward: rollouts use random actions and divergence is
    measured on privileged simulator state. `walker/stand` and `walker/walk` are
    therefore the *same environment* here, with divergence equal to full float
    precision, and counting both would put a duplicate inside every "N of M tasks"
    claim.

    `cartpole/balance` vs `swingup` is the contrasting case and genuinely differs,
    because those vary the initial state distribution rather than only the reward.
    """
    import hashlib

    loaded = load_traces(run_dir / "traces.npz")
    divergence = np.stack([t.divergence for t in loaded.traces])
    return hashlib.sha256(np.ascontiguousarray(divergence, dtype=np.float64)).hexdigest()


def pooled_spearman(scores: np.ndarray, labels: np.ndarray) -> float:
    """Correlation over every (rollout, step) pair, the commonly reported form."""
    return rank_correlation(scores.ravel(), labels.ravel())


def analyse(run_dir: Path) -> tuple[str, list[tuple[str, float, float]]]:
    loaded = load_traces(run_dir / "traces.npz")
    traces = loaded.traces
    meta = loaded.metadata
    divergence = np.stack([t.divergence for t in traces])

    detectors: list = [
        StepIndexDetector(),
        MotionEnergyDetector(),
        LatentDriftDetector(),
        ReconstructionErrorDetector(),
        ConformalLatentDetector(traces),
    ]

    rows: list[tuple[str, float, float]] = []
    for detector in detectors:
        scores = np.stack([detector.score(t) for t in traces])
        rows.append(
            (
                detector.name,
                pooled_spearman(scores, divergence),
                step_controlled_spearman(scores, divergence),
            )
        )

    # Disagreement detectors cannot be rebuilt offline -- they need every member
    # rolled forward again -- so they are served from the persisted scores.
    for name, per_trace in loaded.precomputed_scores.items():
        scores = np.stack(per_trace)
        rows.append(
            (
                name,
                pooled_spearman(scores, divergence),
                step_controlled_spearman(scores, divergence),
            )
        )

    task = f"{meta.get('domain', '?')}/{meta.get('task', '?')} s{meta.get('seed', '?')}"
    lines = [f"== {task}", f"  {'detector':<24}{'pooled':>9}{'step-controlled':>18}   shrinkage"]
    for name, pooled, controlled in sorted(rows, key=lambda r: -abs(r[1])):
        if np.isnan(controlled):
            shrink = "-> vanishes"
        elif abs(pooled) > 1e-9:
            shrink = f"{(1 - abs(controlled) / abs(pooled)) * 100:>5.0f}% lost"
        else:
            shrink = ""
        shown = "   nan" if np.isnan(controlled) else f"{controlled:+.4f}"
        lines.append(f"  {name:<24}{pooled:>+9.4f}{shown:>18}   {shrink}")
        note = TAXONOMY.get(name)
        if note:
            lines.append(f"  {'':<24}{note}")
    return "\n".join(lines), rows


#: Shrinkage above this counts as the confound materially distorting the number.
SEVERE = 0.40


def summarise(collected: dict[str, list[tuple[str, float, float]]]) -> str:
    """Turn per-task numbers into the distribution the claim actually needs.

    "The confound is task-dependent" is an anecdote from four tasks and a claim
    from twelve. What matters is how often it bites and how badly, not its value
    on any one task.
    """
    lines = ["=" * 72, "ACROSS TASKS", ""]

    clock = collected.get("step_index", [])
    if clock:
        magnitudes = sorted((abs(p) for _, p, _ in clock), reverse=True)
        lines += [
            "  The clock alone -- zero rollout information by construction -- reached",
            f"  pooled |rho| up to {magnitudes[0]:.4f} (median {np.median(magnitudes):.4f}) "
            f"over {len(magnitudes)} tasks.",
            "  Any pooled correlation below that magnitude is indistinguishable from",
            "  reporting the rollout step.",
            "",
        ]

    lines.append(
        f"  {'detector':<24}{'tasks':>7}{'median shrink':>15}{'worst':>9}"
        f"{'severe':>8}{'sign flips':>12}"
    )
    for name, rows in sorted(collected.items()):
        if name == "step_index":
            continue
        shrinks, flips = [], 0
        for _, pooled, controlled in rows:
            if np.isnan(controlled) or abs(pooled) < 1e-9:
                continue
            shrinks.append(1.0 - abs(controlled) / abs(pooled))
            if np.sign(pooled) != np.sign(controlled):
                flips += 1
        if not shrinks:
            continue
        severe = sum(1 for s in shrinks if s >= SEVERE)
        lines.append(
            f"  {name:<24}{len(shrinks):>7}{np.median(shrinks) * 100:>14.0f}%"
            f"{max(shrinks) * 100:>8.0f}%{severe:>8}{flips:>12}"
        )

    lines += [
        "",
        f"  severe = shrinkage >= {SEVERE:.0%}, i.e. most of the reported association",
        "  was the rollout step rather than the signal.",
        "  sign flips = the pooled correlation pointed the opposite way once time",
        "  was controlled, which is worse than being merely inflated.",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="print only the across-task distribution, not each task's table",
    )
    args = parser.parse_args()

    seen = 0
    collected: dict[str, list[tuple[str, float, float]]] = {}
    # Identical divergence means identical environment, whatever the task is
    # called. In DMC many tasks within a domain differ ONLY in reward -- and this
    # project never reads reward, so walker/stand and walker/walk are the same
    # environment here, with divergence arrays equal to full float precision.
    # Counting both would silently put a duplicate inside every "N of M tasks"
    # claim, which is worse than losing a task.
    fingerprints: dict[str, str] = {}
    for run_dir in args.run_dirs:
        if not (run_dir / "traces.npz").exists():
            print(f"skipping {run_dir}: no traces.npz", file=sys.stderr)
            continue
        fingerprint = divergence_fingerprint(run_dir)
        if fingerprint in fingerprints:
            print(
                f"EXCLUDING {run_dir.name}: its divergence is identical to "
                f"{fingerprints[fingerprint]}, so it is the same environment under "
                f"another name (reward-only task variant) and would double-count",
                file=sys.stderr,
            )
            continue
        fingerprints[fingerprint] = run_dir.name
        table, rows = analyse(run_dir)
        if not args.summary_only:
            print(table)
            print()
        for name, pooled, controlled in rows:
            collected.setdefault(name, []).append((run_dir.name, pooled, controlled))
        seen += 1

    if not seen:
        return 2

    if seen > 1:
        print(summarise(collected))
        print()
    print("Reading: a large pooled value that collapses under step control was")
    print("measuring the rollout clock, not the model's uncertainty. `step_index`")
    print("is the calibration row -- it has no rollout information by construction,")
    print("so its pooled value is the size of the confound.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
