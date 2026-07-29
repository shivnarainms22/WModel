import numpy as np
import pytest

from wmfd.detectors.ensemble import (
    EnsembleDisagreementDetector,
    SampledDisagreementDetector,
)
from wmfd.testing.stub import StubEnv, StubWorldModel


def _env_factory():
    return StubEnv(dim=3)


def test_identical_members_disagree_nowhere():
    members = [StubWorldModel(dim=3, drift_start=None) for _ in range(3)]
    det = EnsembleDisagreementDetector(members, env_factory=_env_factory)
    scores = det.score_from_seed(seed=0, horizon=8)
    assert np.allclose(scores, 0.0)


def test_divergent_members_disagree_after_drift():
    members = [StubWorldModel(dim=3, drift_start=4, drift_rate=r) for r in (0.1, 0.3, 0.5)]
    det = EnsembleDisagreementDetector(members, env_factory=_env_factory)
    scores = det.score_from_seed(seed=0, horizon=10)
    assert scores[:4].mean() < scores[5:].mean()


def test_disagreement_is_zero_before_drift_begins():
    members = [StubWorldModel(dim=3, drift_start=4, drift_rate=r) for r in (0.1, 0.5)]
    det = EnsembleDisagreementDetector(members, env_factory=_env_factory)
    scores = det.score_from_seed(seed=0, horizon=10)
    assert np.allclose(scores[:4], 0.0)


def test_score_length_matches_horizon():
    members = [StubWorldModel(dim=3, drift_rate=r) for r in (0.1, 0.2)]
    det = EnsembleDisagreementDetector(members, env_factory=_env_factory)
    assert det.score_from_seed(seed=0, horizon=7).size == 7


def test_cost_scales_with_member_count():
    members = [StubWorldModel(dim=3) for _ in range(5)]
    det = EnsembleDisagreementDetector(members, env_factory=_env_factory)
    assert det.relative_cost == pytest.approx(5.0)


def test_ensemble_is_more_expensive_than_every_trivial_baseline():
    from wmfd.detectors.trivial import ReconstructionErrorDetector

    members = [StubWorldModel(dim=3) for _ in range(5)]
    det = EnsembleDisagreementDetector(members, env_factory=_env_factory)
    assert det.relative_cost > ReconstructionErrorDetector().relative_cost


def test_rejects_fewer_than_two_members():
    with pytest.raises(ValueError, match="at least 2"):
        EnsembleDisagreementDetector([StubWorldModel(dim=3)], env_factory=_env_factory)


def test_rejects_empty_membership():
    with pytest.raises(ValueError, match="at least 2"):
        EnsembleDisagreementDetector([], env_factory=_env_factory)


def test_is_deterministic_under_same_seed():
    def build():
        members = [StubWorldModel(dim=3, drift_start=3, drift_rate=r) for r in (0.1, 0.4)]
        return EnsembleDisagreementDetector(members, env_factory=_env_factory)

    a = build().score_from_seed(seed=7, horizon=9)
    b = build().score_from_seed(seed=7, horizon=9)
    assert np.allclose(a, b)


def _rssm_model(seed=0):
    """A real stochastic model. Stubs sample nothing, so they cannot catch this."""
    import torch

    from wmfd.models.bridge import TorchWorldModel
    from wmfd.models.rssm import RSSM, RSSMConfig

    torch.manual_seed(seed)
    return TorchWorldModel(
        RSSM(RSSMConfig(state_dim=3, action_dim=3, deter_dim=16, stoch_dim=4, hidden_dim=16))
    )


def test_identical_stochastic_members_disagree_nowhere():
    """Five copies of one model have zero epistemic disagreement, by definition.

    RSSM.step samples from the prior on every call, so without a seeded
    generator each member draws different noise and the detector reports spread
    where there is no model difference at all. Measured at 0.0897 on a toy model
    before this was fixed -- on an easy task, where members really do agree,
    that noise is the entire signal.
    """
    model = _rssm_model()
    det = EnsembleDisagreementDetector([model] * 5, env_factory=_env_factory)
    assert np.allclose(det.score_from_seed(seed=7, horizon=10), 0.0)


def test_genuinely_different_stochastic_members_do_disagree():
    """The counterpart: seeding the noise must not flatten real disagreement."""
    members = [_rssm_model(seed=s) for s in range(3)]
    det = EnsembleDisagreementDetector(members, env_factory=_env_factory)
    assert det.score_from_seed(seed=7, horizon=10).mean() > 0.0


def test_sampled_disagreement_costs_the_same_as_the_ensemble_it_controls():
    """The whole point of the control is that the budgets match exactly."""
    model = _rssm_model()
    ensemble = EnsembleDisagreementDetector([model] * 5, env_factory=_env_factory)
    sampled = SampledDisagreementDetector(model, n_samples=5, env_factory=_env_factory)
    assert sampled.relative_cost == ensemble.relative_cost


def test_sampled_disagreement_measures_sampling_noise_on_one_model():
    """A stochastic model disagrees with itself; that is the quantity wanted."""
    sampled = SampledDisagreementDetector(_rssm_model(), n_samples=5, env_factory=_env_factory)
    assert sampled.score_from_seed(seed=3, horizon=10).mean() > 0.0


def test_a_deterministic_model_samples_no_disagreement():
    """No sampling means no noise, so the control correctly reports nothing."""
    sampled = SampledDisagreementDetector(
        StubWorldModel(dim=3, drift_start=2, drift_rate=0.3),
        n_samples=4,
        env_factory=_env_factory,
    )
    assert np.allclose(sampled.score_from_seed(seed=3, horizon=8), 0.0)


def test_sampled_disagreement_is_reproducible():
    def build():
        return SampledDisagreementDetector(_rssm_model(), n_samples=4, env_factory=_env_factory)

    np.testing.assert_array_equal(
        build().score_from_seed(seed=2, horizon=8),
        build().score_from_seed(seed=2, horizon=8),
    )


def test_different_eval_seeds_do_not_share_a_noise_stream():
    """Offsetting by sample index keeps each rollout on its own stream."""
    sampled = SampledDisagreementDetector(_rssm_model(), n_samples=3, env_factory=_env_factory)
    a = sampled.score_from_seed(seed=1, horizon=8)
    b = sampled.score_from_seed(seed=2, horizon=8)
    assert not np.array_equal(a, b)


def test_sampled_score_length_matches_horizon():
    sampled = SampledDisagreementDetector(_rssm_model(), n_samples=3, env_factory=_env_factory)
    assert sampled.score_from_seed(seed=0, horizon=9).size == 9


def test_sampling_rejects_fewer_than_two_rollouts():
    with pytest.raises(ValueError, match="at least 2"):
        SampledDisagreementDetector(_rssm_model(), n_samples=1, env_factory=_env_factory)
