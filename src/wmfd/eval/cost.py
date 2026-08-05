"""Cost bookkeeping so accuracy is never reported without its price.

Cost is expressed in multiples of a single world-model forward pass, which is
the dominant term for every detector under consideration.

Two different prices are needed, and conflating them is how an expensive
detector looks affordable:

`CostBudget.relative_cost` is **inference only**. It is the right number for a
deployed detector, where the world model already exists and monitoring cost is
what recurs.

`attributable_cost` adds the **training** a detector forces you to pay. An
N-member ensemble needs N trained models; every other detector here reads a
rollout from the one model you were going to train anyway. Priced inference-only,
a 5-member ensemble and its cost-matched sampling control are both `5.0` -- yet
one needs five trainings and the other needs one. That gap is the entire cost
question on the single task where the ensemble wins.

Neither price is universally correct: training is one-off and inference recurs,
so the honest ratio depends on how many rollouts get monitored.
`rollouts_to_amortize_training` reports the crossover instead of quietly
picking whichever end of it flatters the conclusion.
"""

from dataclasses import dataclass

#: Extra trained models a detector needs beyond the one that produces the
#: rollout. Only the ensemble pays this. Membership is explicit rather than
#: defaulted so that a renamed or misspelled detector raises instead of being
#: silently priced as free -- the failure mode would understate the dearest
#: detector in the table.
_TRAINS_EXTRA_MEMBERS = "ensemble_disagreement"

_SINGLE_MODEL_DETECTORS = frozenset(
    {
        "reconstruction_error",
        "latent_drift",
        "motion_energy",
        "step_index",
        "sampled_disagreement",
        # Sophisticated but single-model: it calibrates against stored latents
        # rather than training more members, so it carries no training premium.
        "conformal_latent",
        # An oracle, not a deployable detector -- it is fitted on the labels it
        # predicts. Listed so cost lookups do not raise; its number is a
        # measurement budget, not a price. See detectors/learned.py.
        "learned_ceiling",
        # Deployable: trained offline on simulator-labelled rollouts, run with no
        # simulator. Its real cost is needing labelled data, not compute.
        "supervised_lead",
    }
)

#: Forward-pass equivalents of one training step's backward pass, on the usual
#: rule of thumb that backward costs roughly twice forward.
_FORWARD_BACKWARD_MULTIPLIER = 3.0


@dataclass(frozen=True)
class CostBudget:
    """Inference cost of a detector, relative to one world-model forward pass."""

    name: str
    relative_cost: float

    def __post_init__(self) -> None:
        if self.relative_cost <= 0:
            raise ValueError(f"relative_cost must be positive, got {self.relative_cost}")


def matched_sample_count(expensive: CostBudget, cheap: CostBudget) -> int:
    """How many samples of `cheap` fit in one sample of `expensive`.

    Returns at least 1 — a baseline always gets one sample even when it is the
    dearer of the pair.
    """
    return max(1, int(expensive.relative_cost // cheap.relative_cost))


@dataclass(frozen=True)
class AttributableCost:
    """Forward-pass equivalents a detector costs *because it was chosen*.

    Excludes training the base world model: that model exists to be used, not to
    be monitored, so charging it to a detector that merely reads its rollout
    would price every detector identically and hide the real difference.
    """

    detector: str
    train_passes: float
    infer_passes: float

    @property
    def total_passes(self) -> float:
        return self.train_passes + self.infer_passes


def training_forward_passes(
    *,
    steps: int,
    batch_size: int,
    seq_len: int,
    backward_multiplier: float = _FORWARD_BACKWARD_MULTIPLIER,
) -> float:
    """Cost of training one model, in forward-pass equivalents.

    Every sequence element in every batch of every step is one forward pass;
    `backward_multiplier` prices the backward pass alongside it.
    """
    for name, value in (("steps", steps), ("batch_size", batch_size), ("seq_len", seq_len)):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if backward_multiplier <= 0:
        raise ValueError(f"backward_multiplier must be positive, got {backward_multiplier}")
    return float(steps) * float(batch_size) * float(seq_len) * float(backward_multiplier)


def extra_models_trained(detector: str, *, members: int) -> int:
    """Trained models a detector needs beyond the one producing the rollout."""
    if detector == _TRAINS_EXTRA_MEMBERS:
        return max(0, members - 1)
    if detector in _SINGLE_MODEL_DETECTORS:
        return 0
    raise KeyError(
        f"unknown detector {detector!r}: add it to _SINGLE_MODEL_DETECTORS or "
        f"_TRAINS_EXTRA_MEMBERS rather than letting it price as free"
    )


def inference_forward_passes(
    *, relative_cost: float, eval_rollouts: int, eval_horizon: int
) -> float:
    """Cost of scoring the whole evaluation set, in forward-pass equivalents."""
    return float(relative_cost) * float(eval_rollouts) * float(eval_horizon)


def _require(provenance: dict[str, object], key: str) -> int:
    if key not in provenance:
        raise KeyError(f"provenance is missing {key!r}, so cost cannot be computed")
    value = provenance[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"provenance[{key!r}] must be numeric, got {type(value).__name__}")
    return int(value)


def attributable_cost(
    detector: str, *, provenance: dict[str, object], relative_cost: float | None = None
) -> AttributableCost:
    """Total forward-pass equivalents attributable to `detector`.

    `relative_cost` defaults to the value the detectors declare, so a run's
    stored provenance is enough to price it without re-running anything.
    """
    members = _require(provenance, "members")
    steps = _require(provenance, "steps")
    batch_size = _require(provenance, "batch_size")
    seq_len = _require(provenance, "seq_len")
    eval_rollouts = _require(provenance, "eval_rollouts")
    eval_horizon = _require(provenance, "eval_horizon")

    if relative_cost is None:
        relative_cost = declared_inference_cost(detector, members=members)

    per_model = training_forward_passes(steps=steps, batch_size=batch_size, seq_len=seq_len)
    return AttributableCost(
        detector=detector,
        train_passes=per_model * extra_models_trained(detector, members=members),
        infer_passes=inference_forward_passes(
            relative_cost=relative_cost,
            eval_rollouts=eval_rollouts,
            eval_horizon=eval_horizon,
        ),
    )


def rollouts_to_amortize_training(
    detector: str, *, provenance: dict[str, object], relative_cost: float | None = None
) -> float:
    """Monitored rollouts at which recurring inference equals one-off training.

    Below this, the detector's price is dominated by the models it had to train;
    above it, by the rollouts it scores. Zero for any detector that trains
    nothing extra. Reporting this is the alternative to choosing whichever
    accounting favours the answer you wanted.
    """
    cost = attributable_cost(detector, provenance=provenance, relative_cost=relative_cost)
    if cost.train_passes == 0.0:
        return 0.0
    per_rollout = cost.infer_passes / float(_require(provenance, "eval_rollouts"))
    return cost.train_passes / per_rollout


def declared_inference_cost(detector: str, *, members: int) -> float:
    """The inference cost the detector itself declares.

    Read from the detector classes rather than copied, so the two cannot drift.
    Both disagreement detectors price themselves by how many rollouts they need
    — the ensemble one per member, the control one per sample, matched — and
    neither is a class constant, so it comes from `members` here. Hardcoding 5.0
    would silently misprice any run with a different ensemble size.
    """
    from wmfd.detectors.conformal import ConformalLatentDetector
    from wmfd.detectors.learned import LearnedCeilingDetector, SupervisedLeadDetector
    from wmfd.detectors.trivial import (
        LatentDriftDetector,
        MotionEnergyDetector,
        ReconstructionErrorDetector,
        StepIndexDetector,
    )

    if detector in ("ensemble_disagreement", "sampled_disagreement"):
        return float(members)

    declared = {
        cls.name: float(cls.relative_cost)
        for cls in (
            StepIndexDetector,
            MotionEnergyDetector,
            LatentDriftDetector,
            ReconstructionErrorDetector,
            ConformalLatentDetector,
            LearnedCeilingDetector,
            SupervisedLeadDetector,
        )
    }
    if detector not in declared:
        raise KeyError(f"unknown detector {detector!r}: no declared inference cost")
    return declared[detector]
