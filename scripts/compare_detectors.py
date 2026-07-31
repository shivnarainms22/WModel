#!/usr/bin/env python
"""Paired detector comparison across one or more finished runs.

Reads `results.json` only -- no traces, no GPU, no cluster. Runs in a second on
whatever is already mirrored.

    python scripts/compare_detectors.py ~/WModel-results/gate_*

Answers the question the sweep table cannot: reporting each detector's best of
~40 cells is a per-detector maximum, not a comparison, and it silently reads
different detectors at different thresholds. Everything here is paired at a
fixed operating point chosen without reference to any detector's score.
"""

import argparse
import sys
from pathlib import Path

from wmfd.eval.compare import (
    find_results_file,
    format_comparison,
    format_seed_aggregate,
    load_run,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+", help="dirs holding results.json")
    parser.add_argument(
        "--lead-time",
        type=int,
        default=5,
        help="lead time to compare at; the reference cell is the densest at this k",
    )
    args = parser.parse_args()

    blocks: list[str] = []
    stale: list[str] = []
    loaded: list = []
    for run_dir in args.run_dirs:
        path = find_results_file(run_dir)
        if path is None:
            # Globbing a results directory also catches the job logs beside it.
            if run_dir.is_dir():
                print(f"skipping {run_dir}: no results.json", file=sys.stderr)
            continue
        try:
            run = load_run(path)
        except ValueError as exc:
            print(f"skipping {run_dir}: {exc}", file=sys.stderr)
            continue

        if run.backfilled:
            stale.append(f"{run.path.parent.name}: {', '.join(run.backfilled)}")
        loaded.append(run)
        blocks.append(format_comparison(run.results, lead_time=args.lead_time, title=run.label()))

    if not blocks:
        print("nothing to compare", file=sys.stderr)
        return 2

    if stale:
        print(
            "WARNING: these runs predate metrics shown below, which read as nan:",
            file=sys.stderr,
        )
        for line in stale:
            print(f"  {line}", file=sys.stderr)
        print(
            "Fill them in without a GPU:  "
            'for d in <run_dirs>; do python scripts/rescore.py "$d"; done\n',
            file=sys.stderr,
        )

    print("\n\n".join(blocks))

    # The replication table means nothing with one seed per task -- it would
    # just restate the block above it.
    tasks = {(r.provenance.get("domain"), r.provenance.get("task")) for r in loaded}
    if len(tasks) < len(loaded):
        print("\n\n" + "=" * 72)
        print("REPLICATION ACROSS SEEDS (the claim: same winner every time)\n")
        print(format_seed_aggregate(loaded, lead_time=args.lead_time))
    return 0


if __name__ == "__main__":
    sys.exit(main())
