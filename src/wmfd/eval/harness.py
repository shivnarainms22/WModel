"""The detector sweep — this module produces the project's headline table.

Three reporting rules are enforced here rather than left to the caller, because
each of them is a way results get quietly overstated:

  - **Every row names its `tau` and lead time.** An AUROC without them is not
    interpretable, and threshold choice is the study's main methodological risk.
  - **NaN rows are kept, not dropped.** A NaN means the metric was undefined at
    that setting, usually because nothing diverged. Omitting it hides how much
    of the sweep produced no signal at all.
  - **Cost travels with accuracy.** An ensemble at 5x inference cost must be
    read against its price, never on AUROC alone.
  - **Every row names its sample size and its uncertainty.** `n_pairs` is how
    many positive-negative comparisons the AUROC actually rests on, and it
    collapses at the extreme thresholds; `auroc_ci_low` prices that in. Without
    them, taking the best cell of the sweep just selects the noisiest one.
  - **Rollouts excluded from scoring are counted.** A rollout diverging at step
    0 has no pre-onset window, so it is dropped from the AUROC while still
    counting as diverged. `n_dropped` keeps those two populations legible.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from wmfd.divergence.onset import find_onset
from wmfd.eval.leadtime import auroc_ci_low, label_at_lead_time, stratified_leadtime_auroc
from wmfd.protocols import Detector, Trace


@dataclass(frozen=True)
class DetectorResult:
    """One cell of the sweep: a detector, at a threshold, at a lead time."""

    detector: str
    relative_cost: float
    tau: float
    lead_time: int
    auroc: float
    auroc_ci_low: float
    n_evaluable: int
    n_positive: int
    n_pairs: int
    n_dropped: int
    diverged_fraction: float


def evaluate_detectors(
    traces: Sequence[Trace],
    detectors: Sequence[Detector],
    *,
    taus: Sequence[float],
    lead_times: Sequence[int],
    persistence: int = 2,
) -> list[DetectorResult]:
    """Score every detector across the full threshold and lead-time sweep.

    `traces` must be `PairedTrace` instances — the divergence label is read here
    to build onsets, but is never handed to a detector.
    """
    if not traces:
        raise ValueError("traces must not be empty")
    if not detectors:
        raise ValueError("detectors must not be empty")
    if not taus:
        raise ValueError("taus must not be empty")
    if not lead_times:
        raise ValueError("lead_times must not be empty")

    scores_by_detector = {d.name: [d.score(t) for t in traces] for d in detectors}
    cost_by_detector = {d.name: float(d.relative_cost) for d in detectors}

    results: list[DetectorResult] = []
    for tau in taus:
        onsets = [
            find_onset(t.divergence, tau=tau, persistence=persistence)  # type: ignore[attr-defined]
            for t in traces
        ]
        diverged_fraction = sum(o is not None for o in onsets) / len(onsets)
        # Diverged at step 0: counted as diverged, but there is no window before
        # onset in which a detector could have warned, so it cannot be scored.
        n_dropped = sum(o is not None and o <= 0 for o in onsets)

        for lead_time in lead_times:
            labels = [
                label_at_lead_time(onset=o, n_steps=int(s.size), k=lead_time)
                for o, s in zip(onsets, scores_by_detector[detectors[0].name], strict=True)
            ]
            n_evaluable = int(sum(y.size for y in labels))
            n_positive = int(sum(int(y.sum()) for y in labels))

            for detector in detectors:
                detail = stratified_leadtime_auroc(
                    scores_by_detector[detector.name], onsets, k=lead_time
                )
                results.append(
                    DetectorResult(
                        detector=detector.name,
                        relative_cost=cost_by_detector[detector.name],
                        tau=float(tau),
                        lead_time=int(lead_time),
                        auroc=detail.auroc,
                        auroc_ci_low=auroc_ci_low(
                            detail.auroc,
                            n_positive=detail.n_positive,
                            n_negative=detail.n_negative,
                        ),
                        n_evaluable=n_evaluable,
                        n_positive=n_positive,
                        n_pairs=detail.n_pairs,
                        n_dropped=n_dropped,
                        diverged_fraction=diverged_fraction,
                    )
                )
    return results


def format_results(results: Sequence[DetectorResult]) -> str:
    """Render the sweep as a fixed-width table, NaNs shown explicitly."""
    header = (
        f"{'detector':<24} {'cost':>7} {'tau':>7} {'k':>4} "
        f"{'auroc':>8} {'ci_low':>8} {'pos/eval':>14} {'pairs':>10} "
        f"{'dropped':>8} {'diverged':>9}"
    )
    if not results:
        return header + "\n(no results)"

    lines = [header, "-" * len(header)]
    for row in results:
        auroc = "nan" if np.isnan(row.auroc) else f"{row.auroc:.4f}"
        ci_low = "nan" if np.isnan(row.auroc_ci_low) else f"{row.auroc_ci_low:.4f}"
        lines.append(
            f"{row.detector:<24} {row.relative_cost:>7.4f} {row.tau:>7.3f} "
            f"{row.lead_time:>4d} {auroc:>8} {ci_low:>8} "
            f"{f'{row.n_positive}/{row.n_evaluable}':>14} {row.n_pairs:>10d} "
            f"{row.n_dropped:>8d} {row.diverged_fraction:>9.2f}"
        )
    return "\n".join(lines)
