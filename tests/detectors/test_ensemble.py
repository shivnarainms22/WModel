import numpy as np
import pytest

from wmfd.detectors.ensemble import EnsembleDisagreementDetector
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
