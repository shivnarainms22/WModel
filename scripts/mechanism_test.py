#!/usr/bin/env python
"""The seven-point test: does the spread ratio predict detector performance?

On the four DMC tasks, the across-rollout spread ratio -- dispersion of imagined
states over dispersion of real ones -- ordered `reconstruction_error`'s
performance exactly:

    balance 13.047 -> 0.7782,  swingup 4.521 -> 0.6905,
    cheetah  1.033 -> 0.5599,  walker  0.913 -> 0.4728

The account is that `reconstruction_error` and `conformal_latent` both ask *how
unusual is this rollout*, which can only track divergence while an unusual
imagination is a diverged one. Once the model's spread matches the world's, being
unusual is just being a different valid rollout.

Four points is a coincidence away from meaning nothing. This adds the three
ViZDoom scenarios and reports the rank correlation across all seven, against
thresholds registered in the spec **before** any pixel model was trained:

    >= 0.7   mechanism holds out of distribution
    0.3-0.7  suggestive only; do not claim a mechanism
    <  0.3   refuted, and that is a result worth reporting

One caveat is structural and is printed with the result rather than buried: the
DMC label is dimension-normalised L2 and the ViZDoom label is 1 - SSIM. No single
metric is valid for both state vectors and frames, so the correlation spans two
label definitions. The spread ratio itself is computed on observations in both
cases and stays comparable.

    python scripts/mechanism_test.py /scratch/$USER/WModel/runs/*_s0
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from wmfd.eval.compare import find_results_file, load_run, rank_at_cell, reference_cell
from wmfd.eval.diagnostics import rank_correlation, spread_ratio
from wmfd.rollout.persist import load_traces

#: Registered in the spec before any pixel model was trained.
SUPPORTS = 0.7
SUGGESTIVE = 0.3

#: Predicted ordering, most dispersed first. Reported separately from the
#: correlation: getting the ordering wrong while the correlation holds is a
#: different result from both holding.
PREDICTED_SCENARIO_ORDER = ("basic", "defend_the_center", "my_way_home")

TARGET_DETECTOR = "reconstruction_error"


def _ratio_from_traces(run_dir: Path) -> float | None:
    """Recompute the spread ratio from `traces.npz`, or None if absent.

    Memory-hungry on pixel runs: 1000 rollouts x 50 steps x 12288 floats is ~2.5 GB
    per array and both are live. Fine on a compute node, fatal on a shared login
    node, which is where this gets run.
    """
    traces_path = run_dir / "traces.npz"
    if not traces_path.exists():
        return None
    loaded = load_traces(traces_path)
    imagined = np.stack([t.imagined_states for t in loaded.traces]).astype(np.float32)
    real = np.stack([t.real_states for t in loaded.traces]).astype(np.float32)
    return spread_ratio(imagined, real)


def _ratio_for(run_dir: Path, provenance: dict, *, recompute: bool) -> float | None:
    """Spread ratio for a run: stored value by default, recomputed on request.

    The stored value is not a shortcut. Pixel runs compute it at run time with the
    same tested function over the same traces, so recomputing changes nothing --
    except that loading three pixel trace files kills a login node. DMC runs
    predate the field and are small, so those are recomputed regardless.

    `--recompute` forces the check anyway, for when a stored value is in doubt and
    the memory is available. Run it on a compute node.
    """
    stored = provenance.get("spread_ratio")
    if stored is not None and not recompute:
        return float(stored)
    return _ratio_from_traces(run_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--lead-time", type=int, default=5)
    parser.add_argument("--detector", default=TARGET_DETECTOR)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="recompute every spread ratio from traces.npz instead of trusting "
        "the stored value. Needs ~5 GB per pixel run -- use a compute node.",
    )
    args = parser.parse_args()

    rows: list[tuple[str, float, float, str]] = []
    for run_dir in args.run_dirs:
        path = find_results_file(run_dir)
        if path is None:
            continue
        try:
            run = load_run(path)
        except ValueError as exc:
            print(f"skipping {run_dir.name}: {exc}", file=sys.stderr)
            continue

        provenance = run.provenance
        if provenance.get("training_gate_passed") is False:
            print(
                f"EXCLUDING {run_dir.name}: it failed its training gate, so its "
                f"detector scores measure an untrained model",
                file=sys.stderr,
            )
            continue

        cell = reference_cell(run.results, lead_time=args.lead_time)
        ranked = rank_at_cell(run.results, cell)
        target = next((r for r in ranked if r.detector == args.detector), None)
        if target is None or np.isnan(target.auroc_ci_low):
            print(
                f"skipping {run_dir.name}: {args.detector} undefined at its reference cell",
                file=sys.stderr,
            )
            continue

        ratio = _ratio_for(run_dir, provenance, recompute=args.recompute)
        if ratio is None:
            print(f"skipping {run_dir.name}: no traces and no stored spread ratio", file=sys.stderr)
            continue

        task = f"{provenance.get('domain', '?')}/{provenance.get('task', '?')}"
        metric = str(provenance.get("divergence_metric", "l2"))
        rows.append((task, ratio, float(target.auroc_ci_low), metric))

    if len(rows) < 3:
        print(f"need at least 3 usable runs, got {len(rows)}", file=sys.stderr)
        return 2

    rows.sort(key=lambda r: -r[1])
    print(f"=== spread ratio vs {args.detector} at k={args.lead_time}\n")
    print(f"  {'task':<26}{'ratio':>10}{'auroc_ci_low':>14}  label")
    for task, ratio, auroc, metric in rows:
        print(f"  {task:<26}{ratio:>10.3f}{auroc:>14.4f}  {metric}")

    ratios = np.array([r[1] for r in rows])
    aurocs = np.array([r[2] for r in rows])
    rho = rank_correlation(ratios, aurocs)

    if rho >= SUPPORTS:
        verdict = "SUPPORTS the mechanism (pre-registered threshold >= 0.7)"
    elif rho >= SUGGESTIVE:
        verdict = "SUGGESTIVE only (0.3-0.7). Do not claim a mechanism."
    else:
        verdict = "REFUTES the mechanism (< 0.3). The DMC relationship did not generalise."

    print(f"\n  rank correlation over {len(rows)} tasks: {rho:+.4f}")
    print(f"  {verdict}")

    metrics = {r[3] for r in rows}
    if len(metrics) > 1:
        print(
            f"\n  CAVEAT: this spans {len(metrics)} label definitions "
            f"({', '.join(sorted(metrics))}).\n"
            "  No single divergence metric is valid for both state vectors and frames,\n"
            "  so the correlation is across tasks whose labels differ. The ratio itself\n"
            "  is computed on observations throughout and stays comparable."
        )

    # The ordering was registered before training; report it on its own.
    pixel = [(task.split("/")[-1], ratio) for task, ratio, _, metric in rows if metric == "1-ssim"]
    if len(pixel) == len(PREDICTED_SCENARIO_ORDER):
        observed = tuple(name for name, _ in sorted(pixel, key=lambda p: -p[1]))
        match = observed == PREDICTED_SCENARIO_ORDER
        print(f"\n  predicted scenario order: {' > '.join(PREDICTED_SCENARIO_ORDER)}")
        print(f"  observed:                 {' > '.join(observed)}")
        print(f"  {'MATCHES' if match else 'DOES NOT MATCH'} the pre-registered prediction")

    return 0


if __name__ == "__main__":
    sys.exit(main())
