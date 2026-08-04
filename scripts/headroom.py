#!/usr/bin/env python
"""How much detectable signal is nobody extracting?

Prints one row per task: the supervised ceiling, the best *deployable* detector,
and the gap between them. That gap is the headroom -- signal present in the cheap
single-trace features that no published-style detector is capturing.

The ceiling is excluded from the "best detector" column by its `is_oracle` flag,
not by name matching, so a future oracle cannot accidentally be ranked as a method.

    python scripts/headroom.py /scratch/$USER/WModel/runs/gate_*_s0
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from wmfd.eval.compare import find_results_file, load_run, rank_at_cell, reference_cell

#: Detectors fitted on the label they predict. Not deployable, not rankable.
ORACLES = {"learned_ceiling"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--lead-time", type=int, default=5)
    args = parser.parse_args()

    rows = []
    missing = []
    for run_dir in args.run_dirs:
        path = find_results_file(run_dir)
        if path is None:
            continue
        try:
            run = load_run(path)
        except ValueError as exc:
            print(f"skipping {run_dir.name}: {exc}", file=sys.stderr)
            continue

        ranked = [
            r
            for r in rank_at_cell(
                run.results, reference_cell(run.results, lead_time=args.lead_time)
            )
            if not np.isnan(r.auroc_ci_low)
        ]
        task = f"{run.provenance.get('domain', '?')}/{run.provenance.get('task', '?')}"

        ceiling = next((r for r in ranked if r.detector in ORACLES), None)
        deployable = [r for r in ranked if r.detector not in ORACLES]
        if ceiling is None or not deployable:
            missing.append(task)
            continue
        best = max(deployable, key=lambda r: r.auroc_ci_low)
        rows.append((task, ceiling.auroc_ci_low, best.detector, best.auroc_ci_low))

    if not rows:
        print("no run has both a ceiling and a deployable detector", file=sys.stderr)
        return 2

    rows.sort(key=lambda r: -(r[1] - r[3]))
    print(f"  {'task':<26}{'ceiling':>9}{'best deployable':>28}{'headroom':>11}")
    for task, ceiling, name, best in rows:
        best_cell = f"{name} {best:.4f}"
        print(f"  {task:<26}{ceiling:>9.4f}{best_cell:>28}{ceiling - best:>+11.4f}")

    gaps = np.array([c - b for _, c, _, b in rows])
    print(
        f"\n  {len(rows)} tasks · median headroom {np.median(gaps):+.4f} · "
        f"max {gaps.max():+.4f} | ceiling ahead on {int((gaps > 0).sum())}/{len(rows)}"
    )
    if missing:
        print(f"  no ceiling yet (rescore needed): {', '.join(sorted(missing))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
