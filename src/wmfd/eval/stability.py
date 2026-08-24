"""Stability of the fitted detectors, and the two-level error budget.

`supervised_lead` is the project's strongest claim and its fit contains two
arbitrary constants -- the tree seed and the fold assignment. This module measures
how far the claim moves across them, so that the across-seed spread already on
disk for four tasks can be attributed to the world model rather than to the refit.

A tight fitting interval is NOT evidence that the headline is robust. It is a
precondition for attributing spread to anything else.
"""

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from wmfd.eval.compare import Cell
from wmfd.eval.harness import DetectorResult

#: Fitted on their own labels; never ranked beside real detectors. Mirrors
#: `scripts/headroom.py`, since `DetectorResult` carries no `is_oracle` field.
ORACLES = frozenset({"learned_ceiling"})

TARGET = "supervised_lead"

_SEED_SUFFIX = re.compile(r"_s(\d+)$")


@dataclass(frozen=True)
class SeedOrigin:
    seed: int
    source: str


def derive_seed(run_name: str, provenance: dict[str, Any]) -> SeedOrigin:
    """The replication seed, and which of the two records it came from.

    The four n=3 baseline runs predate the provenance field (commit c496776), so
    the directory name is the only universal key. Where both exist they must
    agree: a mismatch means the mirrored results and the run dir have come apart,
    and silently preferring either would hide it.
    """
    match = _SEED_SUFFIX.search(run_name)
    if match is None:
        raise ValueError(f"{run_name!r} has no _s<N> seed suffix; cannot key a replicate")
    from_name = int(match.group(1))

    recorded = provenance.get("seed")
    if recorded is None:
        return SeedOrigin(from_name, "dirname")
    if int(recorded) != from_name:
        raise ValueError(
            f"{run_name!r} and its provenance disagree on the seed ({from_name} vs {recorded})"
        )
    return SeedOrigin(from_name, "provenance")


def best_competitor_at_cell(results: Sequence[DetectorResult], cell: Cell) -> DetectorResult:
    """The winning non-oracle, non-NaN row at `cell` -- the margin's subtrahend.

    Shared by `margin_at_cell` and `scripts/stability.py` (which reports this
    same row as `competitor_best`) so there is exactly one definition of "best
    deployable competitor" and the human-readable output can never drift from
    the number the margin was actually computed against.

    NaN competitors are skipped: a detector that could not be scored here is
    not a competitor, and treating it as 0.0 would inflate the margin.
    """
    rows = [r for r in results if r.tau == cell.tau and r.lead_time == cell.lead_time]
    competitors = [
        r
        for r in rows
        if r.detector != TARGET and r.detector not in ORACLES and not math.isnan(r.auroc_ci_low)
    ]
    if not competitors:
        raise ValueError(f"no non-oracle competitor is defined at {cell}")
    return max(competitors, key=lambda r: r.auroc_ci_low)


def margin_at_cell(results: Sequence[DetectorResult], cell: Cell) -> float:
    """`supervised_lead`'s lower bound minus the best deployable competitor's.

    Paired by construction: every competitor is deterministic given the traces,
    so the subtrahend is constant across refits and only the target moves. And
    `n_positive` is fixed by the labels at this cell, so movement in
    `auroc_ci_low` is movement in AUROC rather than in the interval width.

    `auroc_ci_low` rather than raw AUROC, because that is what `gate.py` selects
    on.

    This is a paired difference within one task at one cell. It must never be
    pooled across tasks or cells -- that pooling is a different, separate
    aggregation and is not this function's job.
    """
    rows = [r for r in results if r.tau == cell.tau and r.lead_time == cell.lead_time]
    by_name = {r.detector: r for r in rows}
    if TARGET not in by_name:
        raise KeyError(f"{TARGET} absent at {cell}")

    best = best_competitor_at_cell(results, cell)
    return float(by_name[TARGET].auroc_ci_low - best.auroc_ci_low)


def fitting_range(margins: Sequence[float]) -> float:
    """The spread of the margin across the fitting grid, at fixed everything else.

    Requires at least two replicates -- a "range" of one point is not a range,
    it is a single, unrepeated measurement mislabeled as a spread.
    """
    if len(margins) < 2:
        raise ValueError(f"a range needs at least two replicates, got {len(margins)}")
    return float(max(margins) - min(margins))


def assert_grid_is_non_vacuous(scores: Sequence[npt.NDArray[np.floating[Any]]]) -> None:
    """Refuse to report stability from a grid that never moved.

    If every replicate's score array is bit-identical, the fitting range at
    every cell it feeds is exactly 0.0 -- indistinguishable from "the fit is
    perfectly stable". The far more likely explanation is that the seeds were
    never actually wired into the fit (e.g. `fold_seed`/`tree_seed` silently
    ignored), so this raises rather than letting that read as a result.
    """
    if len(scores) < 2:
        raise ValueError("need at least two replicates to check the grid moved")
    first = scores[0]
    if all(np.array_equal(first, other) for other in scores[1:]):
        raise ValueError(
            "every replicate in the grid is bit-identical -- the grid did not "
            "move, which means the seeds were never varied, not that the fit "
            "is stable"
        )


@dataclass(frozen=True)
class TwoLevelBudget:
    """The error budget split between the fit's own randomness and the world model's.

    `seed_range` and `fitting_dominates` are `None`, never `0.0`, when only one
    seed is on disk (six of ten tasks). A zero range there would read as "no
    across-seed variance" when what actually happened is that across-seed
    variance was never measured -- those are different claims and must not be
    conflated.

    `fitting_range` is likewise `None` when no seed carries more than one
    replicate -- a reference-only pass, where the fit was never varied. Zero
    there would read as "the fit does not move" rather than "the fit was not
    varied", which is the same conflation one level down.
    """

    fitting_range: float | None
    seed_range: float | None
    fitting_dominates: bool | None


def two_level_budget(margins_by_seed: dict[int, Sequence[float]]) -> TwoLevelBudget:
    """Aggregate the fitting-grid margins per seed into a two-level budget.

    `fitting_range` is the median of each seed's own within-grid range: the
    typical amount the headline moves under the fit alone. `seed_range` is the
    spread, across seeds, of the margin at a fixed grid position (the first
    replicate) -- the amount attributable to the world model's own randomness,
    holding the fit fixed. `fitting_dominates` (prediction P3) is whether the
    fitting spread is at least as large as the across-seed spread; both are
    `None` when there is only one seed, since there is then nothing to compare
    the fitting spread against.
    """
    if not margins_by_seed:
        raise ValueError("margins_by_seed must not be empty")

    # A reference-only pass holds exactly one replicate per seed, so there is no
    # within-seed range to take. Skip those seeds rather than letting
    # `fitting_range` raise, and report None when none of them qualify: the fit
    # was not varied, which is not the same as a fit that does not move.
    within_seed_ranges = [
        fitting_range(margins) for margins in margins_by_seed.values() if len(margins) > 1
    ]
    fit_range = float(np.median(within_seed_ranges)) if within_seed_ranges else None

    if len(margins_by_seed) < 2:
        return TwoLevelBudget(fitting_range=fit_range, seed_range=None, fitting_dominates=None)

    first_replicate_by_seed = [margins[0] for margins in margins_by_seed.values()]
    seed_spread = fitting_range(first_replicate_by_seed)
    return TwoLevelBudget(
        fitting_range=fit_range,
        seed_range=seed_spread,
        # P3 is unanswerable without a fitting range to compare against.
        fitting_dominates=None if fit_range is None else fit_range >= seed_spread,
    )


@dataclass(frozen=True)
class AxisRanges:
    """How far each arbitrary fitting choice moves the margin, measured separately.

    Registered predictions P1 and P2 are about the two axes individually, so a
    single pooled fitting range cannot answer them -- it conflates "the tree seed
    does nothing" with "the fold assignment does nothing", which call for
    opposite remedies (more trees vs more folds).

    Either field is `None`, never `0.0`, when that axis was not varied. An axis
    held fixed did not fail to move; it was never asked to. This is the same
    distinction `TwoLevelBudget` draws one level up, and it matters more here:
    `tree_seed` is additionally a no-op below ~10,000 training rows per fold
    (see the spec's section 0.3), so a zero would be doubly ambiguous.
    """

    tree: float | None
    fold: float | None


def axis_ranges(replicates: Sequence[Mapping[str, Any]]) -> AxisRanges:
    """Split a fitting grid's spread into its tree-seed and fold-seed components.

    Each axis is measured with the *other* held fixed, then combined by taking the
    **worst** per-group range. Taking a range over replicates that vary both at
    once would attribute the sum of both effects to whichever axis was inspected.

    **A 2x2 grid cannot separate main effects here, and the numbers say so
    loudly.** On `walker_walk_s0` the tree seed moved the margin by 0.0165 at one
    fold assignment and by 0.00006 at the other -- an interaction far larger than
    either main effect. Treat a two-level result as "this axis can move the
    margin by at least X", never as "this axis contributes X".

    `replicates` are the dicts written into `stability.json`: each carries
    `fold_seed`, `tree_seed` and `margin`.
    """

    def _range_holding(key: str) -> float | None:
        groups: dict[Any, list[float]] = defaultdict(list)
        for replicate in replicates:
            groups[replicate[key]].append(float(replicate["margin"]))
        spreads = [fitting_range(v) for v in groups.values() if len(v) > 1]
        # MAX, not median. Two reasons, and the first one is fatal to the median.
        #
        # 1. On a 2x2 grid, median-of-two is mean-of-two, and the two axis means
        #    are algebraically the SAME NUMBER: |a-b| + |c-d| = b+c-a-d and
        #    |a-c| + |b-d| = b+c-a-d. So the median form cannot distinguish the
        #    axes at all -- it reported tree == fold to four decimals on three
        #    separate runs, which is what exposed it.
        # 2. P1 is a bound ("the range is below 0.01"), and a bound is decided by
        #    the worst case. Averaging a large effect with a nil one hid a real
        #    0.0165 tree-seed swing behind a comfortable 0.0083.
        return float(max(spreads)) if spreads else None

    # Grouping BY fold_seed holds the fold assignment fixed, so what varies
    # inside each group is the tree seed -- and vice versa.
    return AxisRanges(tree=_range_holding("fold_seed"), fold=_range_holding("tree_seed"))
