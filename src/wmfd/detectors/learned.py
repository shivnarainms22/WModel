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


class _CrossFittedRegressor:
    """Shared machinery: fit on the divergence label, score out of fold.

    `lead_time` decides what is being learned, and it is the only difference
    between a measurement and a method. 0 targets divergence at the current step,
    which is a proxy for the task and cannot be deployed honestly. k > 0 targets
    divergence k steps ahead, which IS the task the sweep scores.
    """

    name = "cross_fitted"
    relative_cost = 0.01
    is_oracle = True

    def __init__(
        self,
        calibration: Sequence[Trace],
        *,
        n_folds: int = 5,
        lead_time: int = 0,
        max_iter: int = 200,
        fold_seed: int | None = None,
        tree_seed: int = 0,
    ) -> None:
        if n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {n_folds}")
        if lead_time < 0:
            raise ValueError(f"lead_time must be >= 0, got {lead_time}")
        if fold_seed is not None and fold_seed < 0:
            raise ValueError(f"fold_seed must be >= 0 or None, got {fold_seed}")
        if tree_seed < 0:
            raise ValueError(f"tree_seed must be >= 0, got {tree_seed}")
        horizon = len(calibration[0]) if calibration else 0
        if lead_time >= horizon:
            raise ValueError(
                f"lead_time {lead_time} leaves no labelled steps in a rollout of {horizon}"
            )
        self.lead_time = lead_time
        self.fold_seed = fold_seed
        self.tree_seed = tree_seed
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
        raw = [
            np.asarray(getattr(t, "divergence"), dtype=float)  # noqa: B009
            for t in calibration
        ]
        # The final `lead_time` steps of each rollout have no t+k label, so they
        # are dropped from TRAINING. They are still scored at inference: a short
        # score array would misalign every downstream index.
        keep = slice(0, len(raw[0]) - lead_time) if lead_time else slice(None)
        targets = [d[lead_time:] if lead_time else d for d in raw]

        # Folds over rollouts, never over steps. `fold_seed=None` is the original
        # round-robin over calibration order and is what every stored result was
        # produced with -- a permutation seeded 0 is not the identity, so None
        # rather than 0 is what preserves it.
        order: Sequence[int] | np.ndarray
        if fold_seed is None:
            order = range(len(calibration))
        else:
            order = np.random.default_rng(fold_seed).permutation(len(calibration))
        self._fold_of = {id(calibration[j]): i % n_folds for i, j in enumerate(order)}
        self._index_of = {id(t): i for i, t in enumerate(calibration)}
        self._n_folds = n_folds

        self._scores: dict[int, np.ndarray] = {}
        for fold in range(n_folds):
            train = [i for i, t in enumerate(calibration) if self._fold_of[id(t)] != fold]
            held = [i for i, t in enumerate(calibration) if self._fold_of[id(t)] == fold]
            if not train or not held:
                continue

            model = HistGradientBoostingRegressor(
                max_iter=max_iter, learning_rate=0.1, random_state=tree_seed
            )
            model.fit(
                np.concatenate([features[i][keep] for i in train]),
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


class LearnedCeilingDetector(_CrossFittedRegressor):
    """A measurement, not a method: how much signal do these features carry?

    Targets divergence at the *current* step. That is a proxy for the task the sweep
    scores, which is why it is not an upper bound in the strict sense -- it loses on
    2 of 10 DMC tasks. See FINDINGS.md section 2.

    The name is a misnomer and stays anyway: it is written into `rescored.json`
    across every run, and renaming it would make stored results unmatchable.
    """

    name = "learned_ceiling"
    #: Reads stored quantities and rolls no models, but this is not a price --
    #: nothing fitted on its own labels can be deployed. See `is_oracle`.
    relative_cost = 0.01
    #: Never rank this beside real detectors as though it were one.
    is_oracle = True

    def __init__(
        self,
        calibration: Sequence[Trace],
        *,
        n_folds: int = 5,
        max_iter: int = 200,
        fold_seed: int | None = None,
        tree_seed: int = 0,
    ) -> None:
        super().__init__(
            calibration,
            n_folds=n_folds,
            lead_time=0,
            max_iter=max_iter,
            fold_seed=fold_seed,
            tree_seed=tree_seed,
        )


class SupervisedLeadDetector(_CrossFittedRegressor):
    """A deployable detector trained on the lead-time label.

    The point of the whole project's strongest finding: a world model hands you
    objective divergence labels for free, because you can step the simulator
    alongside the imagined rollout. All eight methods in the motivating literature
    design *unsupervised* uncertainty signals anyway. This trains on the labels.

    **Deployable, not an oracle.** It needs labels to fit and none to run: train
    offline on simulator-labelled rollouts, then monitor with no simulator present.
    That is exactly the situation the field studies, which is what makes the
    unsupervised constraint self-imposed.

    **Its real cost is not compute.** A gradient-boosted tree beside a world-model
    forward pass is free, so `relative_cost` is the cheap tier. What it needs is a
    *simulator* to generate the offline labels -- which the unsupervised methods do
    not. That constraint belongs in any comparison and is stated in FINDINGS.md.

    Targets divergence at `lead_time` steps ahead, so it optimises the task the sweep
    actually scores rather than a correlate of it.
    """

    name = "supervised_lead"
    relative_cost = 0.01
    is_oracle = False

    def __init__(
        self,
        calibration: Sequence[Trace],
        *,
        n_folds: int = 5,
        lead_time: int = 5,
        max_iter: int = 200,
        fold_seed: int | None = None,
        tree_seed: int = 0,
    ) -> None:
        if lead_time < 1:
            raise ValueError(f"lead_time must be >= 1 for a lead-time detector, got {lead_time}")
        super().__init__(
            calibration,
            n_folds=n_folds,
            lead_time=lead_time,
            max_iter=max_iter,
            fold_seed=fold_seed,
            tree_seed=tree_seed,
        )
