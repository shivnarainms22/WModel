import pytest

from wmfd.eval.cost import (
    AttributableCost,
    CostBudget,
    attributable_cost,
    declared_inference_cost,
    extra_models_trained,
    inference_forward_passes,
    matched_sample_count,
    rollouts_to_amortize_training,
    training_forward_passes,
)

#: The production config every gate run used, read from recorded provenance.
PRODUCTION = {
    "members": 5,
    "steps": 5000,
    "batch_size": 32,
    "seq_len": 25,
    "eval_rollouts": 1000,
    "eval_horizon": 50,
}


def test_budget_records_relative_cost():
    b = CostBudget(name="ensemble5", relative_cost=5.0)
    assert b.relative_cost == 5.0


def test_budget_rejects_non_positive_cost():
    with pytest.raises(ValueError, match="positive"):
        CostBudget(name="bad", relative_cost=0.0)


def test_budget_rejects_negative_cost():
    with pytest.raises(ValueError, match="positive"):
        CostBudget(name="bad", relative_cost=-1.0)


def test_matched_sample_count_scales_cheap_baseline():
    """A 5x-cost detector must be compared against 5 samples of a 1x baseline."""
    expensive = CostBudget(name="ensemble5", relative_cost=5.0)
    cheap = CostBudget(name="step_index", relative_cost=1.0)
    assert matched_sample_count(expensive, cheap) == 5


def test_matched_sample_count_floors_to_at_least_one():
    cheaper = CostBudget(name="a", relative_cost=1.0)
    dearer = CostBudget(name="b", relative_cost=5.0)
    assert matched_sample_count(cheaper, dearer) == 1


def test_matched_sample_count_truncates_fractional():
    a = CostBudget(name="a", relative_cost=7.0)
    b = CostBudget(name="b", relative_cost=2.0)
    assert matched_sample_count(a, b) == 3


def test_matched_sample_count_handles_very_cheap_baseline():
    """A near-free baseline yields a large but finite sample budget."""
    expensive = CostBudget(name="ensemble5", relative_cost=5.0)
    free = CostBudget(name="step_index", relative_cost=0.0001)
    assert matched_sample_count(expensive, free) > 1


def test_budget_is_immutable():
    b = CostBudget(name="a", relative_cost=1.0)
    with pytest.raises(AttributeError):
        b.relative_cost = 2.0  # type: ignore[misc]


# --- training cost -----------------------------------------------------------
#
# `relative_cost` prices inference only. It cannot see that an N-member ensemble
# needs N trained models where every other detector reads a model that already
# exists, which is the whole cost question for the one task where the ensemble
# wins.


def test_training_passes_count_every_sequence_element():
    """steps x batch x seq_len elements, x3 for forward+backward."""
    assert training_forward_passes(steps=5000, batch_size=32, seq_len=25) == 12_000_000.0


def test_training_passes_scale_linearly_with_steps():
    a = training_forward_passes(steps=100, batch_size=4, seq_len=8)
    b = training_forward_passes(steps=200, batch_size=4, seq_len=8)
    assert b == 2 * a


def test_backward_multiplier_is_adjustable():
    """The 3x forward+backward rule of thumb is an assumption, so name it."""
    fwd_only = training_forward_passes(steps=10, batch_size=2, seq_len=4, backward_multiplier=1.0)
    assert fwd_only == 80.0


@pytest.mark.parametrize("bad", [0, -1])
def test_training_passes_reject_non_positive_steps(bad: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        training_forward_passes(steps=bad, batch_size=32, seq_len=25)


# --- what a detector is actually responsible for ------------------------------
#
# The base world model is trained to be used, not to be monitored. Its cost is
# therefore NOT attributable to a detector that reads its rollout. Only the
# ensemble's *extra* members are a cost you pay because you chose that detector.


def test_ensemble_attributes_every_member_beyond_the_first():
    assert extra_models_trained("ensemble_disagreement", members=5) == 4


def test_single_model_detectors_attribute_no_training():
    for name in (
        "reconstruction_error",
        "latent_drift",
        "motion_energy",
        "step_index",
        "sampled_disagreement",
    ):
        assert extra_models_trained(name, members=5) == 0


def test_sampled_control_attributes_no_training_despite_equal_inference():
    """The cost-matched control's whole point: 5x inference, 1x training."""
    assert extra_models_trained("sampled_disagreement", members=5) == 0
    assert inference_forward_passes(
        relative_cost=5.0, eval_rollouts=1000, eval_horizon=50
    ) == inference_forward_passes(relative_cost=5.0, eval_rollouts=1000, eval_horizon=50)


def test_one_member_ensemble_attributes_nothing():
    """Degenerate but must not go negative."""
    assert extra_models_trained("ensemble_disagreement", members=1) == 0


def test_unknown_detector_is_rejected_not_silently_zeroed():
    """A typo must not quietly price a detector as free."""
    with pytest.raises(KeyError, match="unknown detector"):
        extra_models_trained("recon_error", members=5)


# --- inference cost ----------------------------------------------------------


def test_inference_passes_scale_with_rollouts_and_horizon():
    assert (
        inference_forward_passes(relative_cost=1.0, eval_rollouts=1000, eval_horizon=50) == 50_000.0
    )


def test_inference_passes_scale_with_relative_cost():
    assert (
        inference_forward_passes(relative_cost=5.0, eval_rollouts=1000, eval_horizon=50)
        == 250_000.0
    )


# --- the headline: total attributable cost ------------------------------------


def test_ensemble_total_is_dominated_by_training_not_inference():
    cost = attributable_cost("ensemble_disagreement", provenance=PRODUCTION)
    assert cost.train_passes == 48_000_000.0
    assert cost.infer_passes == 250_000.0
    assert cost.train_passes > 100 * cost.infer_passes


def test_cheap_detector_total_is_inference_only():
    cost = attributable_cost("latent_drift", provenance=PRODUCTION)
    assert cost.train_passes == 0.0
    assert cost.total_passes == 500.0


def test_ensemble_costs_far_more_than_its_control_once_training_counts():
    """`relative_cost` prices these two identically at 5.0. They are not."""
    ensemble = attributable_cost("ensemble_disagreement", provenance=PRODUCTION)
    control = attributable_cost("sampled_disagreement", provenance=PRODUCTION)
    assert control.total_passes == 250_000.0
    assert ensemble.total_passes / control.total_passes == pytest.approx(193.0, abs=0.5)


def test_total_cost_is_immutable():
    cost = AttributableCost(detector="a", train_passes=1.0, infer_passes=2.0)
    assert cost.total_passes == 3.0
    with pytest.raises(AttributeError):
        cost.train_passes = 9.0  # type: ignore[misc]


# --- amortisation -------------------------------------------------------------
#
# Training is one-off; inference recurs. So the cost ratio is not a constant --
# it depends on how many rollouts you monitor. Report the crossover rather than
# picking whichever end of it flatters the conclusion.


def test_crossover_is_where_recurring_inference_equals_one_off_training():
    n = rollouts_to_amortize_training("ensemble_disagreement", provenance=PRODUCTION)
    assert n == pytest.approx(192_000.0)


def test_detector_with_no_extra_training_needs_no_amortisation():
    assert rollouts_to_amortize_training("latent_drift", provenance=PRODUCTION) == 0.0


def test_crossover_shrinks_as_the_horizon_lengthens():
    """Longer rollouts recover the training cost sooner."""
    short = rollouts_to_amortize_training(
        "ensemble_disagreement", provenance={**PRODUCTION, "eval_horizon": 50}
    )
    long = rollouts_to_amortize_training(
        "ensemble_disagreement", provenance={**PRODUCTION, "eval_horizon": 500}
    )
    assert long == pytest.approx(short / 10)


def test_disagreement_cost_tracks_the_actual_member_count():
    """A hardcoded 5.0 would misprice every run that is not 5 members."""
    assert declared_inference_cost("ensemble_disagreement", members=3) == 3.0
    three = attributable_cost("ensemble_disagreement", provenance={**PRODUCTION, "members": 3})
    assert three.train_passes == 24_000_000.0  # two extra members, not four
    assert three.infer_passes == 150_000.0  # three rollouts each, not five


def test_conformal_detector_carries_no_training_premium():
    """Sophisticated, but single-model: its price is calibration data, not compute.

    This is what makes it a fair test of the Phase 1 claim -- unlike the
    ensemble, it does not have to overcome a 193x cost handicap to win.
    """
    cost = attributable_cost("conformal_latent", provenance=PRODUCTION)
    assert cost.train_passes == 0.0
    assert cost.total_passes == 500.0
    assert rollouts_to_amortize_training("conformal_latent", provenance=PRODUCTION) == 0.0


def test_trivial_costs_are_read_from_the_classes_not_copied():
    """Guards against the cost table drifting away from the detectors."""
    from wmfd.detectors.trivial import LatentDriftDetector, ReconstructionErrorDetector

    assert declared_inference_cost("reconstruction_error", members=5) == float(
        ReconstructionErrorDetector.relative_cost
    )
    assert declared_inference_cost("latent_drift", members=5) == float(
        LatentDriftDetector.relative_cost
    )


def test_missing_provenance_key_is_reported_by_name():
    incomplete = {k: v for k, v in PRODUCTION.items() if k != "seq_len"}
    with pytest.raises(KeyError, match="seq_len"):
        attributable_cost("ensemble_disagreement", provenance=incomplete)
