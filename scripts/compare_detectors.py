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
import json
import sys
from pathlib import Path

from wmfd.eval.compare import format_comparison
from wmfd.eval.harness import DetectorResult


def load_results(path: Path) -> tuple[list[DetectorResult], dict]:
    """Read a run's sweep rows and provenance."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "results" not in payload:
        raise ValueError(
            f"{path} predates provenance (a bare list of rows). Its config is "
            "unknown, so it cannot be compared against a current run."
        )
    return [DetectorResult(**row) for row in payload["results"]], payload["provenance"]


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
    for run_dir in args.run_dirs:
        path = run_dir / "results.json" if run_dir.is_dir() else run_dir
        if not path.exists():
            print(f"skipping {run_dir}: no results.json", file=sys.stderr)
            continue
        try:
            results, provenance = load_results(path)
        except ValueError as exc:
            print(f"skipping {run_dir}: {exc}", file=sys.stderr)
            continue

        task = provenance.get("task") or provenance.get("env", "?")
        domain = provenance.get("domain")
        label = f"{domain}/{task}" if domain else str(task)
        label += (
            f"  [members={provenance.get('members')} "
            f"steps={provenance.get('steps')} "
            f"free_nats={provenance.get('free_nats')}]"
        )
        blocks.append(format_comparison(results, lead_time=args.lead_time, title=label))

    if not blocks:
        print("nothing to compare", file=sys.stderr)
        return 2

    print("\n\n".join(blocks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
