"""Comparing detectors without letting the sweep pick the winner.

Reporting each detector's best cell out of ~40 is not a comparison. It is a
maximum taken separately for each detector, which favours whichever one varies
most across the sweep, and it lands different detectors on different thresholds
and lead times -- so the numbers being set side by side were never measured
under the same conditions. On the first corrected run that framing put
`latent_drift` at 0.9039 against the ensemble's 0.7984 without establishing
that the two were ever evaluated at the same operating point.

Three views replace it, all paired:

  - **A reference cell**, chosen by a rule that cannot see any detector's
    score, at which every detector is read together.
  - **Win counts across every cell**, which a maximum cannot fake.
  - **A cost frontier** at the reference cell: the best bound available at or
    below each price. This is the question a practitioner actually has -- not
    "which detector is best" but "does paying more buy anything".
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from wmfd.eval.harness import DetectorResult

#: Fields added after runs had already been written. A stored row missing one
#: is not corrupt, it is older than the metric -- so it loads as NaN with a
#: pointer at the rescore that can fill it in for real. Anything else missing is
#: a genuine mismatch and raises.
_BACKFILLABLE = {"auprc": float("nan"), "auprc_baseline": float("nan")}

#: Preferred first: a rescore is by definition at least as current as the run
#: that produced it.
_RESULT_FILENAMES = ("rescored.json", "results.json")


@dataclass(frozen=True)
class Cell:
    """One operating point of the sweep."""

    tau: float
    lead_time: int


@dataclass(frozen=True)
class LoadedRun:
    """A finished run's sweep rows, its provenance, and where they came from."""

    results: list[DetectorResult]
    provenance: dict[str, Any]
    path: Path
    #: Metrics the stored file predates. Present means the numbers are NaN and a
    #: rescore against traces.npz would fill them in without touching a GPU.
    backfilled: tuple[str, ...]

    def label(self) -> str:
        task = self.provenance.get("task") or self.provenance.get("env", "?")
        domain = self.provenance.get("domain")
        name = f"{domain}/{task}" if domain else str(task)
        return (
            f"{name}  [members={self.provenance.get('members')} "
            f"steps={self.provenance.get('steps')} "
            f"free_nats={self.provenance.get('free_nats')}]"
        )


def find_results_file(run_dir: Path) -> Path | None:
    """The most current sweep file in `run_dir`, or None."""
    if run_dir.is_file():
        return run_dir if run_dir.suffix == ".json" else None
    for name in _RESULT_FILENAMES:
        candidate = run_dir / name
        if candidate.exists():
            return candidate
    return None


def load_run(path: Path) -> LoadedRun:
    """Read a run's sweep rows, tolerating files written before newer metrics.

    Adding a required field to `DetectorResult` would otherwise make every
    previously written `results.json` unloadable, which is how the first
    AUPRC-aware comparison failed against the runs it was meant to analyse.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "results" not in payload:
        raise ValueError(
            f"{path} predates provenance (a bare list of rows). Its config is "
            "unknown, so it cannot be compared against a current run."
        )

    known = {f.name for f in fields(DetectorResult)}
    backfilled: set[str] = set()
    rows: list[DetectorResult] = []
    for row in payload["results"]:
        missing = known - row.keys()
        unfillable = missing - _BACKFILLABLE.keys()
        if unfillable:
            raise ValueError(f"{path} is missing required fields {sorted(unfillable)}")
        backfilled |= missing
        kwargs: dict[str, Any] = {k: v for k, v in row.items() if k in known}
        kwargs.update({k: _BACKFILLABLE[k] for k in missing})
        rows.append(DetectorResult(**kwargs))

    return LoadedRun(
        results=rows,
        provenance=payload["provenance"],
        path=path,
        backfilled=tuple(sorted(backfilled)),
    )


@dataclass(frozen=True)
class FrontierPoint:
    """The best bound purchasable at or below `cost`."""

    cost: float
    detector: str
    auroc_ci_low: float
    #: True when this tier beats every cheaper one, i.e. the extra spend earned
    #: something. False means the cheaper incumbent carried forward unbeaten.
    improved: bool


def _defined(row: DetectorResult) -> bool:
    return not np.isnan(row.auroc_ci_low)


def reference_cell(results: Sequence[DetectorResult], *, lead_time: int = 5) -> Cell:
    """The densest cell at `lead_time`, chosen by comparable-pair count.

    `n_pairs` is a function of the labels alone -- it depends on `tau` and the
    lead time, never on what any detector scored. Selecting on it therefore
    cannot favour a detector, which is what makes this a defensible fixed
    operating point rather than another maximum.
    """
    rows = [r for r in results if r.lead_time == lead_time]
    if not rows:
        available = sorted({r.lead_time for r in results})
        raise ValueError(f"no cells at lead time {lead_time}; sweep has {available}")
    densest = max(rows, key=lambda r: r.n_pairs)
    return Cell(tau=densest.tau, lead_time=lead_time)


def rank_at_cell(results: Sequence[DetectorResult], cell: Cell) -> list[DetectorResult]:
    """Every detector at one operating point, best lower bound first.

    Undefined cells sort last rather than being dropped: a detector that could
    not be scored here is part of the picture.
    """
    rows = [r for r in results if r.tau == cell.tau and r.lead_time == cell.lead_time]
    return sorted(
        rows,
        key=lambda r: (_defined(r), r.auroc_ci_low if _defined(r) else 0.0),
        reverse=True,
    )


def win_counts(results: Sequence[DetectorResult]) -> dict[str, int]:
    """How many cells of the sweep each detector wins outright.

    The check on a max-selected table: a detector that tops one cell out of
    forty and a detector that tops thirty look identical when only the best of
    each is reported.
    """
    cells: dict[tuple[float, int], list[DetectorResult]] = {}
    for row in results:
        cells.setdefault((row.tau, row.lead_time), []).append(row)

    tally: dict[str, int] = {}
    for rows in cells.values():
        scored = [r for r in rows if _defined(r)]
        if not scored:
            continue  # nothing was measurable here; not a win for anyone
        winner = max(scored, key=lambda r: r.auroc_ci_low)
        tally[winner.detector] = tally.get(winner.detector, 0) + 1
    return tally


def cost_frontier(ranked: Sequence[DetectorResult]) -> list[FrontierPoint]:
    """Best bound at or below each price tier, cheapest tier first."""
    scored = [r for r in ranked if _defined(r)]
    if not scored:
        return []

    frontier: list[FrontierPoint] = []
    best_so_far = -np.inf
    for cost in sorted({r.relative_cost for r in scored}):
        affordable = [r for r in scored if r.relative_cost <= cost]
        best = max(affordable, key=lambda r: r.auroc_ci_low)
        improved = bool(best.auroc_ci_low > best_so_far)
        best_so_far = max(best_so_far, best.auroc_ci_low)
        frontier.append(
            FrontierPoint(
                cost=cost,
                detector=best.detector,
                auroc_ci_low=best.auroc_ci_low,
                improved=improved,
            )
        )
    return frontier


@dataclass(frozen=True)
class DetectorSummary:
    """One detector's behaviour across every replication of a task.

    `wins` is the claim: "reconstruction error beats a 5x ensemble" means the
    same detector tops the reference cell in every seed, not that it topped the
    one seed that got run. `top_tier_earns_its_cost` answers the practitioner's
    question per replication -- pooling it would hide a split verdict.
    """

    detector: str
    relative_cost: float
    mean_ci_low: float
    min_ci_low: float
    max_ci_low: float
    wins: int
    n_seeds: int
    top_tier_earns_its_cost: int


def _task_key(provenance: dict[str, Any]) -> str:
    task = provenance.get("task") or provenance.get("env", "?")
    domain = provenance.get("domain")
    return f"{domain}/{task}" if domain else str(task)


def aggregate_by_task(
    runs: Sequence["LoadedRun"], *, lead_time: int = 5
) -> dict[str, list[DetectorSummary]]:
    """Summarise replications of each task at their own reference cells.

    Each replication collects its own data, so its taus -- and therefore its
    densest cell -- differ slightly. That is correct: what replicates is the
    *ranking* at a comparably-chosen operating point, not agreement to the
    fourth decimal at one hardcoded threshold.
    """
    grouped: dict[str, list[LoadedRun]] = {}
    for run in runs:
        grouped.setdefault(_task_key(run.provenance), []).append(run)

    summaries: dict[str, list[DetectorSummary]] = {}
    for task, task_runs in grouped.items():
        scores: dict[str, list[float]] = {}
        costs: dict[str, float] = {}
        wins: dict[str, int] = {}
        earned = 0

        for run in task_runs:
            ranked = rank_at_cell(run.results, reference_cell(run.results, lead_time=lead_time))
            scored = [r for r in ranked if _defined(r)]
            if not scored:
                continue
            for row in scored:
                scores.setdefault(row.detector, []).append(row.auroc_ci_low)
                costs[row.detector] = row.relative_cost
            wins[scored[0].detector] = wins.get(scored[0].detector, 0) + 1
            frontier = cost_frontier(scored)
            earned += bool(frontier and frontier[-1].improved)

        summaries[task] = sorted(
            (
                DetectorSummary(
                    detector=name,
                    relative_cost=costs[name],
                    mean_ci_low=float(np.mean(values)),
                    min_ci_low=float(np.min(values)),
                    max_ci_low=float(np.max(values)),
                    wins=wins.get(name, 0),
                    n_seeds=len(values),
                    top_tier_earns_its_cost=earned,
                )
                for name, values in scores.items()
            ),
            key=lambda d: d.mean_ci_low,
            reverse=True,
        )
    return summaries


def format_seed_aggregate(runs: Sequence["LoadedRun"], *, lead_time: int = 5) -> str:
    """The replication table: does the ranking survive independent reruns?"""
    lines: list[str] = []
    for task, summaries in aggregate_by_task(runs, lead_time=lead_time).items():
        if not summaries:
            continue
        n_seeds = max(d.n_seeds for d in summaries)
        lines.append(f"== {task}  ({n_seeds} replications)")
        lines.append(f"  {'detector':<24} {'cost':>8} {'mean':>8} {'range':>17} {'wins':>7}")
        for d in summaries:
            span = f"{d.min_ci_low:.4f}-{d.max_ci_low:.4f}"
            lines.append(
                f"  {d.detector:<24} {d.relative_cost:>8.4f} {d.mean_ci_low:>8.4f} "
                f"{span:>17} {f'{d.wins}/{d.n_seeds}':>7}"
            )
        earned = summaries[0].top_tier_earns_its_cost
        lines.append(f"  the dearest tier earns its cost in {earned}/{n_seeds} replications")
        lines.append("")
    return "\n".join(lines).rstrip()


def format_comparison(
    results: Sequence[DetectorResult], *, lead_time: int = 5, title: str = ""
) -> str:
    """The three paired views as one block of text."""
    cell = reference_cell(results, lead_time=lead_time)
    ranked = rank_at_cell(results, cell)
    sample = ranked[0] if ranked else None

    lines: list[str] = []
    if title:
        lines.append(f"== {title}")
    lines.append(
        f"reference cell: tau={cell.tau:.4f} k={cell.lead_time} "
        f"({sample.n_positive if sample else 0} scoreable positives, "
        f"{sample.n_pairs if sample else 0} pairs, "
        f"{sample.n_dropped if sample else 0} rollouts dropped)"
    )
    lines.append("  rule: densest cell at this lead time; pair count cannot see any score")
    lines.append("")
    base = sample.auprc_baseline if sample else float("nan")
    lines.append(
        f"  {'detector':<24} {'cost':>8} {'auroc':>8} {'ci_low':>8} {'auprc':>8} {'lift':>6}"
    )
    for row in ranked:
        auroc = "nan" if np.isnan(row.auroc) else f"{row.auroc:.4f}"
        ci = "nan" if np.isnan(row.auroc_ci_low) else f"{row.auroc_ci_low:.4f}"
        auprc = "nan" if np.isnan(row.auprc) else f"{row.auprc:.4f}"
        # Lift over the base rate is what says whether the precision is usable;
        # an AUROC near 0.9 can sit on an AUPRC barely above chance when
        # positives are this rare.
        lift = (
            "nan"
            if np.isnan(row.auprc) or np.isnan(row.auprc_baseline) or row.auprc_baseline <= 0
            else f"{row.auprc / row.auprc_baseline:.1f}x"
        )
        lines.append(
            f"  {row.detector:<24} {row.relative_cost:>8.4f} {auroc:>8} {ci:>8} "
            f"{auprc:>8} {lift:>6}"
        )
    if not np.isnan(base):
        lines.append(f"  (chance auprc at this cell = base rate {base:.4f})")

    total_cells = len({(r.tau, r.lead_time) for r in results})
    lines.append("")
    lines.append(f"  wins across all {total_cells} cells of the sweep:")
    tally = win_counts(results)
    if tally:
        for name, count in sorted(tally.items(), key=lambda kv: -kv[1]):
            lines.append(f"    {name:<24} {count:>3}")
    else:
        lines.append("    (no cell was measurable)")

    lines.append("")
    lines.append("  cost frontier at the reference cell:")
    frontier = cost_frontier(ranked)
    if not frontier:
        lines.append("    (nothing measurable at this cell)")
    for point in frontier:
        verdict = "improves" if point.improved else "no gain over cheaper"
        lines.append(
            f"    cost <= {point.cost:<8.4f} {point.detector:<24} "
            f"{point.auroc_ci_low:.4f}  ({verdict})"
        )
    return "\n".join(lines)
