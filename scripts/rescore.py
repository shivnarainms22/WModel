#!/usr/bin/env python
"""Re-run the detector sweep over saved rollouts, on a laptop, in seconds.

The first production run stored only its summary table. When the lead-time
AUROC turned out to be time-confounded there was nothing to recompute from, and
correcting four tasks meant four more GPU jobs. With `traces.npz` on disk, a
change to a metric, a threshold, or a lead time costs a CPU rescore instead.

    python scripts/rescore.py /scratch/$USER/WModel/runs/gate_cartpole_swingup

Detectors that read a finished trace are rebuilt here. Ensemble disagreement
cannot be -- it needs every member rolled forward again -- so it is served from
the scores persisted alongside the traces.
"""

import argparse
import json
import sys
from pathlib import Path

from wmfd.detectors.conformal import ConformalLatentDetector
from wmfd.detectors.learned import LearnedCeilingDetector, SupervisedLeadDetector
from wmfd.detectors.precomputed import PrecomputedDetector
from wmfd.detectors.trivial import (
    LatentDriftDetector,
    MotionEnergyDetector,
    ReconstructionErrorDetector,
    StepIndexDetector,
)
from wmfd.eval.gate import evaluate_gate
from wmfd.eval.harness import (
    LEAD_TIMES,
    derive_taus,
    describe_divergence,
    evaluate_detectors,
    format_results,
)
from wmfd.rollout.persist import load_traces

ENSEMBLE_COST_PER_MEMBER = 1.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress the ~280-row sweep table. Files are still written and the "
        "gate verdict still printed -- rescoring ten runs otherwise dumps thousands "
        "of rows into a terminal for a summary that scripts/headroom.py prints in ten.",
    )
    parser.add_argument("run_dir", type=Path, help="directory holding traces.npz")
    parser.add_argument("--gate-auroc", type=float, default=0.65)
    parser.add_argument("--gate-detector", default="ensemble_disagreement")
    parser.add_argument(
        "--taus",
        type=float,
        nargs="+",
        default=None,
        help="explicit thresholds; defaults to percentiles of the saved divergence",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where to write the rescored table; defaults to the run dir",
    )
    args = parser.parse_args()

    traces_path = args.run_dir / "traces.npz"
    if not traces_path.exists():
        print(f"no traces at {traces_path}", file=sys.stderr)
        print(
            "Runs from before trace persistence cannot be rescored; they must be regenerated.",
            file=sys.stderr,
        )
        return 2

    loaded = load_traces(traces_path)
    traces = loaded.traces
    if not args.quiet:
        print(f"loaded {len(traces)} traces from {traces_path}")
    if not args.quiet:
        if loaded.metadata:
            print("provenance: " + json.dumps(loaded.metadata, sort_keys=True))
        else:
            print("provenance: none recorded")

    detectors: list = [
        StepIndexDetector(),
        MotionEnergyDetector(),
        LatentDriftDetector(),
        ReconstructionErrorDetector(),
        # A second sophisticated detector, so the Phase 1 claim does not
        # generalise over "sophisticated detectors" from a sample of one. It
        # calibrates against the whole trace set, which is why it takes the
        # traces at construction rather than scoring one in isolation.
        ConformalLatentDetector(traces),
        # An upper bound rather than a proposal: fitted on the labels, so it
        # measures how much signal these features contain at all. Cross-fitted
        # by rollout, and flagged is_oracle so it is never read as a method.
        LearnedCeilingDetector(traces),
        # The deployable version of the above: same features, but trained on the
        # lead-time label rather than a contemporaneous proxy, and ranked as a real
        # detector because it needs labels offline only.
        SupervisedLeadDetector(traces, lead_time=5),
    ]
    for name, scores in loaded.precomputed_scores.items():
        # Both disagreement detectors cost one forward pass per rollout, and the
        # control is sized to the ensemble it controls, so both come to
        # `members`. Recovered from provenance so the cost column, and therefore
        # the matched-cost comparison, stays honest offline.
        members = float(loaded.metadata.get("members", 1))
        detectors.append(
            PrecomputedDetector(name, ENSEMBLE_COST_PER_MEMBER * members, traces, scores)
        )

    if not args.quiet:
        print("\n" + describe_divergence(traces))
    taus = args.taus if args.taus else derive_taus(traces)
    if not args.quiet:
        print("tau sweep: " + ", ".join(f"{t:.4f}" for t in taus))

    results = evaluate_detectors(traces, detectors, taus=taus, lead_times=LEAD_TIMES, persistence=2)
    table = format_results(results)
    if not args.quiet:
        print("\n" + table)

    out = args.out or args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "rescored.txt").write_text(table, encoding="utf-8")
    (out / "rescored.json").write_text(
        json.dumps(
            {
                "provenance": loaded.metadata,
                "rescored_taus": [float(t) for t in taus],
                "results": [r.__dict__ for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out / 'rescored.txt'} and {out / 'rescored.json'}")

    verdict = evaluate_gate(results, detector=args.gate_detector, threshold=args.gate_auroc)
    print("\n" + verdict.describe())
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    sys.exit(main())
