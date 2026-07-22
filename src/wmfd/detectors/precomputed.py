"""Adapter letting externally-computed signals enter the detector sweep.

Some detectors cannot score a finished trace. Ensemble disagreement, for
instance, needs to roll every member forward on the same action sequence, so it
produces its scores before the sweep runs rather than during it.

Scores are keyed by trace identity, and the detector keeps references to the
traces it was built with — without that, a trace could be garbage collected and
its `id` reused by a different object, silently mismatching scores to rollouts.
"""

from collections.abc import Sequence

import numpy as np

from wmfd.protocols import Trace


class PrecomputedDetector:
    """Serves scores computed ahead of time, matched to traces by identity."""

    def __init__(
        self,
        name: str,
        relative_cost: float,
        traces: Sequence[Trace],
        scores: Sequence[np.ndarray],
    ) -> None:
        if relative_cost <= 0:
            raise ValueError(f"relative_cost must be positive, got {relative_cost}")
        if len(traces) != len(scores):
            raise ValueError(
                f"length mismatch: {len(traces)} traces vs {len(scores)} score arrays"
            )
        for trace, score in zip(traces, scores, strict=True):
            if score.size != len(trace):
                raise ValueError(
                    f"score length {score.size} does not match trace length {len(trace)}"
                )

        self.name = name
        self.relative_cost = float(relative_cost)
        # Held deliberately: keeps identity keys valid for the detector's life.
        self.traces = tuple(traces)
        self._by_identity = {
            id(trace): np.asarray(score, dtype=float)
            for trace, score in zip(traces, scores, strict=True)
        }

    def score(self, trace: Trace) -> np.ndarray:
        try:
            return self._by_identity[id(trace)]
        except KeyError:
            raise KeyError(
                f"trace not registered with precomputed detector {self.name!r}"
            ) from None
