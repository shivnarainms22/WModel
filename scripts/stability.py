#!/usr/bin/env python
"""Stability of `supervised_lead` under its own fitting randomness.

Sibling of `scripts/rescore.py`: loads one run dir's `traces.npz`, but instead
of rescoring the whole sweep it refits `SupervisedLeadDetector` across a grid
of `(fold_seed, tree_seed)` at the run's reference cell, and writes how far the
margin against the best deployable competitor moves.

    python scripts/stability.py /scratch/$USER/WModel/runs/gate_cartpole_swingup_s0

A tight fitting interval is NOT evidence that the headline is robust. It is a
precondition for attributing spread to anything else.
"""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

from wmfd.detectors.conformal import ConformalLatentDetector
from wmfd.detectors.learned import SupervisedLeadDetector
from wmfd.detectors.precomputed import PrecomputedDetector
from wmfd.detectors.trivial import (
    LatentDriftDetector,
    MotionEnergyDetector,
    ReconstructionErrorDetector,
    StepIndexDetector,
)
from wmfd.eval.compare import reference_cell
from wmfd.eval.harness import derive_taus, evaluate_detectors
from wmfd.eval.stability import (
    TARGET,
    assert_grid_is_non_vacuous,
    best_competitor_at_cell,
    derive_seed,
    margin_at_cell,
)
from wmfd.rollout.persist import LoadedTraces, load_traces

ENSEMBLE_COST_PER_MEMBER = 1.0

#: `two_level_budget` reads the first replicate's margin as the reference fit
#: `r0`. It must be `(None, 0)` -- the exact defaults every published number
#: was produced with -- and it must actually be first, not merely present.
REFERENCE_REPLICATE: tuple[int | None, int] = (None, 0)


def _parse_fold_seeds(raw: str) -> list[int | None]:
    tokens = [tok.strip() for tok in raw.split(",")]
    if any(not tok for tok in tokens):
        raise ValueError(
            f"--fold-seeds {raw!r} has an empty entry; pass the literal token 'none' "
            "for the original round-robin partition, not an empty string"
        )
    return [None if tok.lower() == "none" else int(tok) for tok in tokens]


def _parse_tree_seeds(raw: str) -> list[int]:
    tokens = [tok.strip() for tok in raw.split(",")]
    if any(not tok for tok in tokens):
        raise ValueError(
            f"--tree-seeds {raw!r} has an empty entry; pass at least one int (e.g. '0') -- "
            "there is no 'none' token for tree seeds"
        )
    return [int(tok) for tok in tokens]


def _build_grid(
    fold_seeds: list[int | None], tree_seeds: list[int]
) -> list[tuple[int | None, int]]:
    """The fitting grid, with the reference replicate pinned first.

    Relying on the order `--fold-seeds`/`--tree-seeds` happened to be typed in
    would make the "replicate 0 is the reference" assumption silently wrong for
    any other ordering, so the reference is placed first explicitly and
    asserted, rather than trusted to survive a comma list or a dict's
    iteration order.
    """
    combos = list(dict.fromkeys(itertools.product(fold_seeds, tree_seeds)))
    if REFERENCE_REPLICATE not in combos:
        raise ValueError(
            f"the fitting grid must include the reference replicate {REFERENCE_REPLICATE} "
            "(fold_seed=None, tree_seed=0); two_level_budget reads it as r0"
        )
    combos.remove(REFERENCE_REPLICATE)
    grid = [REFERENCE_REPLICATE, *combos]
    assert grid[0] == REFERENCE_REPLICATE, "the reference replicate must be emitted first"
    return grid


def _build_competitor_detectors(loaded: LoadedTraces) -> list:
    """The deterministic competitor set: everything but the two learned detectors.

    This mirrors `scripts/rescore.py:89-116`, minus `LearnedCeilingDetector` and
    `SupervisedLeadDetector` -- deliberately hand-copied rather than shared,
    since `rescore.py` must keep reproducing the published gate verdict exactly
    and is out of scope for this script. The two lists are NOT linked: if one
    changes, the other must be updated by hand, and `test_stability_script.py`
    pins the names this copy currently produces so a silent drift is caught.

    Deterministic given the traces, so the sweep this feeds runs once and its
    rows are reused for every replicate -- see `margin_at_cell`'s docstring for
    why that pairing is what makes the margin meaningful.
    """
    traces = loaded.traces
    competitor_detectors: list = [
        StepIndexDetector(),
        MotionEnergyDetector(),
        LatentDriftDetector(),
        ReconstructionErrorDetector(),
        ConformalLatentDetector(traces),
    ]
    for name, scores in loaded.precomputed_scores.items():
        members = float(loaded.metadata.get("members", 1))
        competitor_detectors.append(
            PrecomputedDetector(name, ENSEMBLE_COST_PER_MEMBER * members, traces, scores)
        )
    return competitor_detectors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="directory holding traces.npz")
    parser.add_argument(
        "--fold-seeds",
        default="none,0,1,2",
        help="comma list; the literal token 'none' is the original round-robin partition",
    )
    parser.add_argument("--tree-seeds", default="0,1,2,3", help="comma list of ints")
    parser.add_argument("--lead-time", type=int, default=5)
    parser.add_argument(
        "--out", type=Path, default=None, help="defaults to run_dir / 'stability.json'"
    )
    args = parser.parse_args(argv)

    traces_path = args.run_dir / "traces.npz"
    if not traces_path.exists():
        print(f"no traces at {traces_path}", file=sys.stderr)
        print(
            "Runs from before trace persistence cannot be measured for stability; "
            "they must be regenerated.",
            file=sys.stderr,
        )
        return 2

    loaded = load_traces(traces_path)
    traces = loaded.traces
    print(f"loaded {len(traces)} traces from {traces_path}", flush=True)

    grid = _build_grid(_parse_fold_seeds(args.fold_seeds), _parse_tree_seeds(args.tree_seeds))
    print(f"fitting grid ({len(grid)} replicates): {grid}", flush=True)

    competitor_detectors = _build_competitor_detectors(loaded)

    taus = derive_taus(traces)
    competitor_rows = evaluate_detectors(
        traces, competitor_detectors, taus=taus, lead_times=[args.lead_time], persistence=2
    )

    # Label-derived (via n_pairs), so it is identical across every refit --
    # computed once, outside the grid loop.
    cell = reference_cell(competitor_rows, lead_time=args.lead_time)
    print(f"reference cell: tau={cell.tau:.6f} lead_time={cell.lead_time}", flush=True)

    # Shared with margin_at_cell (see its docstring): one definition of "best
    # deployable competitor", so competitor_best below can never diverge from
    # the number the margin is actually computed against.
    best_competitor = best_competitor_at_cell(competitor_rows, cell)

    replicates: list[dict[str, float | int | None]] = []
    score_arrays = []
    for i, (fold_seed, tree_seed) in enumerate(grid):
        print(
            f"[{i + 1}/{len(grid)}] fitting fold_seed={fold_seed} tree_seed={tree_seed}",
            flush=True,
        )
        # Fit and score the same list object -- SupervisedLeadDetector scores
        # by id(trace) and raises KeyError on an unregistered trace, so a copy
        # or re-wrap of `traces` between fitting and scoring would break this.
        detector = SupervisedLeadDetector(
            traces, lead_time=args.lead_time, fold_seed=fold_seed, tree_seed=tree_seed
        )
        (row,) = evaluate_detectors(
            traces, [detector], taus=[cell.tau], lead_times=[cell.lead_time], persistence=2
        )
        margin = margin_at_cell([*competitor_rows, row], cell)
        replicates.append(
            {
                "fold_seed": fold_seed,
                "tree_seed": tree_seed,
                "auroc": row.auroc,
                "auroc_ci_low": row.auroc_ci_low,
                "margin": margin,
            }
        )
        score_arrays.append(np.concatenate([detector.score(t) for t in traces]))

    # The gate must run, and must run before anything is written -- a vacuous
    # grid (seeds never actually wired into the fit) must not leave a
    # stability.json that a later aggregation would happily consume.
    non_vacuity_checked = len(grid) >= 2
    if non_vacuity_checked:
        try:
            assert_grid_is_non_vacuous(score_arrays)
        except ValueError as exc:
            # Caught rather than left to propagate as a bare traceback: this is
            # an expected, actionable failure mode (seeds not wired through),
            # and nothing must be written to disk once it fires.
            print(f"non-vacuity gate failed: {exc}", file=sys.stderr)
            return 3
    else:
        # Task 9 times a single fit with a 1x1 grid on purpose; both the gate
        # and fitting_range are meaningless (the latter raises) on one
        # replicate, so this is recorded rather than silently claimed stable.
        print(
            "grid has a single replicate; the non-vacuity gate does not apply "
            "and is skipped, not assumed to pass",
            flush=True,
        )

    seed_origin = derive_seed(args.run_dir.name, loaded.metadata)

    payload = {
        "provenance": loaded.metadata,
        "seed": seed_origin.seed,
        "seed_source": seed_origin.source,
        "reference_cell": {"tau": cell.tau, "lead_time": cell.lead_time},
        "competitor_best": {
            "detector": best_competitor.detector,
            "auroc_ci_low": best_competitor.auroc_ci_low,
        },
        "target": TARGET,
        "non_vacuity_checked": non_vacuity_checked,
        "replicates": replicates,
    }

    out = args.out or (args.run_dir / "stability.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Written atomically: stability_job.sh skips any run dir that already has a
    # stability.json, so a truncated file left by a pre-emption mid-write would
    # be permanently mistaken for completed work and silently drop that run dir
    # from the results, rather than being retried.
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
