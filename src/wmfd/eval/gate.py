"""The pass/fail decision, kept out of the scripts so it can be tested.

The first production sweep decided the gate with `max(auroc)` over every cell.
That is a maximum taken across roughly forty estimates whose positive counts
span two orders of magnitude, so it lands preferentially on the thinnest cell in
the sweep: cartpole/balance reported 0.6171 from a threshold at which only 1% of
rollouts diverged, leaving 75 positives. Read as a near-miss, it was noise.

Two guards replace it. A cell decides the gate on its lower confidence bound
rather than its point estimate, so a thin cell pays for its own uncertainty; and
a cell too thin for that bound to mean anything is reported but not eligible.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from wmfd.eval.harness import DetectorResult

#: Below roughly this many positives the normal approximation behind the
#: Hanley-McNeil bound stops being trustworthy, so the bound cannot be relied on
#: to discount the cell on its own. Such cells are still reported -- they are
#: part of the sweep's coverage -- but they may not decide the outcome.
MIN_POSITIVE_TO_DECIDE = 30


@dataclass(frozen=True)
class GateVerdict:
    """The outcome, and the cell that produced it."""

    passed: bool
    detector: str
    threshold: float
    best: DetectorResult | None
    n_eligible: int
    n_reported: int

    def describe(self) -> str:
        if self.best is None:
            return (
                f"GATE FAILED: no {self.detector} cell had at least "
                f"{MIN_POSITIVE_TO_DECIDE} scoreable positives "
                f"({self.n_reported} cells reported)"
            )
        verdict = "GATE PASSED" if self.passed else "GATE FAILED"
        return (
            f"{verdict}: {self.detector} lower bound {self.best.auroc_ci_low:.4f} "
            f"vs threshold {self.threshold:.2f} "
            f"(auroc {self.best.auroc:.4f}, tau {self.best.tau:.4f}, "
            f"k {self.best.lead_time}, {self.best.n_positive} positives; "
            f"{self.n_eligible}/{self.n_reported} cells eligible)"
        )


def evaluate_gate(
    results: Sequence[DetectorResult],
    *,
    detector: str,
    threshold: float,
    min_positive: int = MIN_POSITIVE_TO_DECIDE,
) -> GateVerdict:
    """Decide the gate on the best defensible cell for `detector`.

    "Best" is by lower confidence bound, not by point estimate -- selecting on
    the same quantity the threshold is applied to is what stops the search from
    rewarding noise.
    """
    reported = [r for r in results if r.detector == detector]
    eligible = [
        r for r in reported if not np.isnan(r.auroc_ci_low) and r.n_positive >= min_positive
    ]

    best = max(eligible, key=lambda r: r.auroc_ci_low, default=None)
    return GateVerdict(
        passed=best is not None and best.auroc_ci_low > threshold,
        detector=detector,
        threshold=threshold,
        best=best,
        n_eligible=len(eligible),
        n_reported=len(reported),
    )
