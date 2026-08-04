"""The learned-classifier ceiling: how much signal is available at all.

Every other detector here is a proposal. This one is a **measuring instrument**. It
is fitted directly on the divergence labels, using only the quantities a real
detector may read, and its score is therefore an empirical upper bound on what any
detector built from those quantities could achieve.

That turns a ranking into a statement about information. "The cheap baseline wins"
invites the reply *then find a better detector*. "The cheap baseline is within a few
points of a model fitted on the labels themselves" answers it: there is little left
to extract, and a cleverer method has nowhere to go. If instead the ceiling sits far
above everything, that gap is the characterised opening the design doc says would
justify proposing a new detector.

**It is an oracle and is marked as one.** `is_oracle` is True, there is no honest
deployment cost for something fitted on its own labels, and it must never be ranked
beside real detectors as though it were one.

**Cross-fitting is the entire correctness story.** Folds are over *rollouts*, never
over steps: consecutive steps within a rollout are strongly correlated, so a
step-wise split leaks a rollout's own neighbouring frames into its training set and
inflates the ceiling silently. A trace is only ever scored by a model trained
without it. A leaked implementation passes every shape and range test and reads
close to 1.0, which would invert the conclusion into "a near-perfect detector is
possible" -- so the null test, where labels are independent of every feature and the
ceiling must read chance, is the one that actually guards this.
"""

from collections.abc import Sequence

import numpy as np

from wmfd.protocols import Trace


def _features(trace: Trace) -> np.ndarray:
    """Per-step feature matrix from imagination alone.

    Deliberately the union of what the other detectors read, so the ceiling is
    over the same information they have and the comparison is fair: latents
    (`latent_drift`, `conformal_latent`), reconstruction error
    (`reconstruction_error`), frame-to-frame motion (`motion_energy`), and the step
    index (`step_index`). `divergence` and `real_states` are absent from `Trace` by
    construction, so they cannot leak in as features.
    """
    latents = np.asarray(trace.latents, dtype=float)
    imagined = np.asarray(trace.imagined_states, dtype=float)
    horizon = latents.shape[0]

    motion = np.linalg.norm(np.diff(imagined, axis=0, prepend=imagined[:1]), axis=-1)
    drift = np.linalg.norm(latents - latents[0], axis=-1)
    step = np.arange(horizon, dtype=float)

    return np.column_stack(
        [
            latents,
            np.asarray(trace.recon_error, dtype=float),
            motion,
            drift,
            step,
        ]
    )


def feature_names(latent_dim: int) -> list[str]:
    return [f"latent_{i}" for i in range(latent_dim)] + [
        "recon_error",
        "motion_energy",
        "latent_drift",
        "step_index",
    ]


class LearnedCeilingDetector:
    """Cross-fitted regressor on the divergence label. An upper bound, not a method."""

    name = "learned_ceiling"
    #: Reads stored quantities and rolls no models, but the number is not a price:
    #: nothing fitted on its own labels can be deployed. See `is_oracle`.
    relative_cost = 0.01
    #: Never rank this beside real detectors as though it were one.
    is_oracle = True

    def __init__(self, calibration: Sequence[Trace], *, n_folds: int = 5) -> None:
        if n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {n_folds}")
        if len(calibration) < n_folds:
            raise ValueError(
                f"cross-fitting needs at least {n_folds} rollouts, got {len(calibration)}"
            )

        from sklearn.ensemble import HistGradientBoostingRegressor

        # Held so the identity keys below stay valid for the detector's lifetime,
        # as in PrecomputedDetector.
        self._calibration = tuple(calibration)
        self.feature_names = feature_names(np.asarray(calibration[0].latents).shape[-1])

        features = [_features(t) for t in calibration]
        # The label is a training target only. It is read from PairedTrace here,
        # never from `Trace`, and never enters `_features`.
        # `Trace` deliberately has no `divergence`, so mypy cannot see it here. That
        # is the protocol doing its job: only this class, which needs the label as a
        # training target, reaches past it -- and only ever as a target.
        targets = [
            np.asarray(getattr(t, "divergence"), dtype=float)  # noqa: B009
            for t in calibration
        ]

        # Folds over rollouts, assigned round-robin so every fold gets an even
        # share regardless of ordering.
        self._fold_of = {id(t): i % n_folds for i, t in enumerate(calibration)}
        self._index_of = {id(t): i for i, t in enumerate(calibration)}
        self._n_folds = n_folds

        self._scores: dict[int, np.ndarray] = {}
        for fold in range(n_folds):
            train = [i for i, t in enumerate(calibration) if self._fold_of[id(t)] != fold]
            held = [i for i, t in enumerate(calibration) if self._fold_of[id(t)] == fold]
            if not train or not held:
                continue

            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0)
            model.fit(
                np.concatenate([features[i] for i in train]),
                np.concatenate([targets[i] for i in train]),
            )
            for i in held:
                self._scores[id(calibration[i])] = np.asarray(
                    model.predict(features[i]), dtype=float
                )

    # -- introspection, so the cross-fitting is testable rather than asserted ---

    def fold_of(self, trace: Trace) -> int:
        try:
            return self._fold_of[id(trace)]
        except KeyError:
            raise KeyError("trace not registered with the ceiling detector") from None

    def training_indices_for(self, trace: Trace) -> set[int]:
        """Indices the model that scored `trace` was trained on. Excludes its own."""
        fold = self.fold_of(trace)
        return {i for i, t in enumerate(self._calibration) if self._fold_of[id(t)] != fold}

    def score(self, trace: Trace) -> np.ndarray:
        try:
            return self._scores[id(trace)]
        except KeyError:
            raise KeyError(
                "trace not registered with the ceiling detector: it has no held-out "
                "fold, and scoring it in-sample would inflate the ceiling"
            ) from None
