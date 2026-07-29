"""Persisting paired rollouts so the sweep can be recomputed without a GPU.

The first production run stored only `results.json` -- the summary table. When
the lead-time AUROC turned out to be time-confounded, there was no way to
rescore the existing rollouts and the correction cost a second round of cluster
jobs. Traces are cheap next to the compute that produced them; keeping them
makes every later change to a metric, a threshold, or a lead time free.

Precomputed scores are stored alongside. Ensemble disagreement cannot be
recovered from a finished trace -- it needs every member rolled forward again --
so a file without it cannot rescore the detector the gate is actually about.

Arrays are written at full float64 precision deliberately. Onsets come from
thresholding the divergence series, so a rounded reload would shift labels and
silently break reproducibility against the run that generated the file.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wmfd.rollout.paired import PairedTrace

_FIELDS = (
    "real_states",
    "imagined_states",
    "latents",
    "actions",
    "divergence",
    "recon_error",
)
_SCORE_PREFIX = "score__"


@dataclass(frozen=True)
class LoadedTraces:
    """Everything needed to rerun a sweep offline."""

    traces: list[PairedTrace]
    precomputed_scores: dict[str, list[np.ndarray]]
    metadata: dict[str, Any]


def save_traces(
    path: str | Path,
    traces: Sequence[PairedTrace],
    *,
    precomputed_scores: Mapping[str, Sequence[np.ndarray]] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write rollouts, any precomputed detector scores, and run provenance."""
    if not traces:
        raise ValueError("traces must not be empty")

    horizon = len(traces[0])
    for i, trace in enumerate(traces):
        if len(trace) != horizon:
            raise ValueError(
                f"ragged traces: trace 0 has horizon {horizon}, trace {i} has {len(trace)}"
            )

    payload: dict[str, np.ndarray] = {
        field: np.stack([getattr(t, field) for t in traces]) for field in _FIELDS
    }

    for name, scores in (precomputed_scores or {}).items():
        if len(scores) != len(traces):
            raise ValueError(
                f"score count mismatch for {name!r}: {len(scores)} arrays for {len(traces)} traces"
            )
        for i, score in enumerate(scores):
            if score.size != horizon:
                raise ValueError(
                    f"score length mismatch for {name!r} at index {i}: "
                    f"{score.size} vs horizon {horizon}"
                )
        payload[_SCORE_PREFIX + name] = np.stack([np.asarray(s, dtype=float) for s in scores])

    payload["_metadata"] = np.array(json.dumps(dict(metadata or {})))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # numpy types `allow_pickle` as a keyword-only bool, so a **dict of arrays is
    # rejected on the chance it supplies that name. Every key here is either a
    # fixed field or `score__`-prefixed, so the collision cannot occur.
    np.savez_compressed(path, **payload)  # type: ignore[arg-type]


def load_traces(path: str | Path) -> LoadedTraces:
    """Read back what `save_traces` wrote."""
    with np.load(Path(path), allow_pickle=False) as data:
        arrays = {field: data[field] for field in _FIELDS}
        scores = {
            key[len(_SCORE_PREFIX) :]: data[key]
            for key in data.files
            if key.startswith(_SCORE_PREFIX)
        }
        metadata = json.loads(str(data["_metadata"]))

    n = len(arrays["divergence"])
    traces = [PairedTrace(**{field: arrays[field][i] for field in _FIELDS}) for i in range(n)]
    return LoadedTraces(
        traces=traces,
        precomputed_scores={name: list(stack) for name, stack in scores.items()},
        metadata=metadata,
    )
