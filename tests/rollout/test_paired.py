import numpy as np
import pytest

from wmfd.divergence.onset import find_onset
from wmfd.rollout.paired import paired_rollout
from wmfd.testing.stub import StubEnv, StubWorldModel


def test_trace_lengths_match_horizon():
    env, wm = StubEnv(dim=3), StubWorldModel(dim=3, drift_start=5, drift_rate=0.3)
    trace = paired_rollout(env, wm, horizon=10, seed=0)
    assert trace.divergence.size == 10
    assert trace.recon_error.size == 10
    assert trace.real_states.shape == (10, 3)
    assert trace.imagined_states.shape == (10, 3)
    assert trace.latents.shape[0] == 10
    assert len(trace) == 10


def test_no_divergence_before_drift_start():
    env, wm = StubEnv(dim=3), StubWorldModel(dim=3, drift_start=5, drift_rate=0.3)
    trace = paired_rollout(env, wm, horizon=10, seed=0)
    assert np.allclose(trace.divergence[:5], 0.0)


def test_divergence_grows_after_drift_start():
    env, wm = StubEnv(dim=3), StubWorldModel(dim=3, drift_start=5, drift_rate=0.3)
    trace = paired_rollout(env, wm, horizon=10, seed=0)
    after = trace.divergence[5:]
    assert np.all(np.diff(after) > 0)


def test_never_drifting_stub_has_zero_divergence_throughout():
    env, wm = StubEnv(dim=3), StubWorldModel(dim=3, drift_start=None, drift_rate=0.0)
    trace = paired_rollout(env, wm, horizon=10, seed=0)
    assert np.allclose(trace.divergence, 0.0)


def test_lossy_decoder_produces_divergence_without_any_drift():
    """A lossy decoder alone causes divergence — the two error sources are distinct."""
    env = StubEnv(dim=3)
    wm = StubWorldModel(dim=3, drift_start=None, drift_rate=0.0, recon_scale=0.1)
    trace = paired_rollout(env, wm, horizon=10, seed=0)
    assert np.all(trace.divergence > 0.0)
    assert np.all(trace.recon_error > 0.0)


def test_lossless_decoder_has_zero_reconstruction_error():
    env, wm = StubEnv(dim=3), StubWorldModel(dim=3, recon_scale=0.0)
    trace = paired_rollout(env, wm, horizon=6, seed=0)
    assert np.allclose(trace.recon_error, 0.0)


def test_rollout_is_deterministic_under_same_seed():
    a = paired_rollout(
        StubEnv(dim=3),
        StubWorldModel(dim=3, drift_start=4, drift_rate=0.2),
        horizon=8,
        seed=42,
    )
    b = paired_rollout(
        StubEnv(dim=3),
        StubWorldModel(dim=3, drift_start=4, drift_rate=0.2),
        horizon=8,
        seed=42,
    )
    assert np.allclose(a.divergence, b.divergence)
    assert np.allclose(a.actions, b.actions)


def test_different_seeds_give_different_trajectories():
    a = paired_rollout(
        StubEnv(dim=3),
        StubWorldModel(dim=3, drift_start=4, drift_rate=0.2),
        horizon=8,
        seed=1,
    )
    b = paired_rollout(
        StubEnv(dim=3),
        StubWorldModel(dim=3, drift_start=4, drift_rate=0.2),
        horizon=8,
        seed=2,
    )
    assert not np.allclose(a.actions, b.actions)


def test_rejects_non_positive_horizon():
    with pytest.raises(ValueError, match="horizon"):
        paired_rollout(StubEnv(dim=3), StubWorldModel(dim=3), horizon=0, seed=0)


def test_injected_onset_is_recovered_by_labeller():
    """End-to-end contract: a deliberately injected drift must be found."""
    env, wm = StubEnv(dim=3), StubWorldModel(dim=3, drift_start=6, drift_rate=0.5)
    trace = paired_rollout(env, wm, horizon=20, seed=0)
    onset = find_onset(trace.divergence, tau=0.1, persistence=2)
    assert onset is not None
    assert onset >= 6


def test_paired_trace_satisfies_the_detector_facing_protocol():
    """PairedTrace must be usable wherever a Trace is expected."""
    from wmfd.protocols import Trace

    trace = paired_rollout(StubEnv(dim=3), StubWorldModel(dim=3), horizon=4, seed=0)
    assert isinstance(trace, Trace)


def test_linear_stub_handles_action_dim_differing_from_state_dim():
    """Real environments have action_dim != state_dim; the stub must cope."""
    from wmfd.testing.stub import LinearStubWorldModel

    class WideEnv:
        """State is 6-dimensional but actions are 2-dimensional.

        Deliberately not a StubEnv subclass — StubEnv's own dynamics assume
        matching dimensionality, which is the asymmetry under test here.
        """

        state_dim, action_dim = 6, 2

        def __init__(self):
            self._state = np.zeros(self.state_dim)
            self._lift = np.eye(self.state_dim)[:, : self.action_dim]

        def reset(self, seed):
            self._state = np.zeros(self.state_dim)
            return self._state.copy()

        def step(self, action):
            self._state = self._state + self._lift @ action
            return self._state.copy()

        def privileged_state(self):
            return self._state.copy()

        def sample_action(self, rng):
            return rng.normal(size=self.action_dim)

    model = LinearStubWorldModel(state_dim=6, action_dim=2)
    trace = paired_rollout(WideEnv(), model, horizon=5, seed=0)
    assert trace.divergence.size == 5
    assert np.all(np.isfinite(trace.divergence))


def test_linear_stub_rejects_wrong_action_shape():
    from wmfd.testing.stub import LinearStubWorldModel

    model = LinearStubWorldModel(state_dim=4, action_dim=2)
    with pytest.raises(ValueError, match="shape"):
        model.step(np.zeros(4), np.zeros(5))


def test_linear_stub_rejects_degenerate_dimensions():
    from wmfd.testing.stub import LinearStubWorldModel

    with pytest.raises(ValueError, match="dimensions"):
        LinearStubWorldModel(state_dim=0, action_dim=2)


def test_linear_stub_is_deterministic_across_instances():
    from wmfd.testing.stub import LinearStubWorldModel

    a = LinearStubWorldModel(state_dim=4, action_dim=2, seed=7)
    b = LinearStubWorldModel(state_dim=4, action_dim=2, seed=7)
    latent, action = np.ones(4), np.ones(2)
    assert np.allclose(a.step(latent, action), b.step(latent, action))


def test_rollout_is_reproducible_with_a_stochastic_model():
    """Same seed, same model, identical trace -- including the divergence label.

    RSSM.step draws from the prior each call. Left on the global RNG, two
    identically-seeded rollouts produced different imagined trajectories and so
    different ground-truth labels (max delta 0.166 on a toy model). Divergence
    labels that move between runs are not labels.
    """
    import torch

    from wmfd.models.bridge import TorchWorldModel
    from wmfd.models.rssm import RSSM, RSSMConfig

    torch.manual_seed(0)
    model = TorchWorldModel(
        RSSM(RSSMConfig(state_dim=3, action_dim=3, deter_dim=16, stoch_dim=4, hidden_dim=16))
    )

    a = paired_rollout(StubEnv(dim=3), model, horizon=10, seed=7)
    b = paired_rollout(StubEnv(dim=3), model, horizon=10, seed=7)

    np.testing.assert_array_equal(a.imagined_states, b.imagined_states)
    np.testing.assert_array_equal(a.divergence, b.divergence)


def test_different_seeds_still_give_different_rollouts():
    """Seeding the sampler must not collapse every rollout onto one trajectory."""
    import torch

    from wmfd.models.bridge import TorchWorldModel
    from wmfd.models.rssm import RSSM, RSSMConfig

    torch.manual_seed(0)
    model = TorchWorldModel(
        RSSM(RSSMConfig(state_dim=3, action_dim=3, deter_dim=16, stoch_dim=4, hidden_dim=16))
    )

    a = paired_rollout(StubEnv(dim=3), model, horizon=10, seed=1)
    b = paired_rollout(StubEnv(dim=3), model, horizon=10, seed=2)
    assert not np.array_equal(a.imagined_states, b.imagined_states)


def _stochastic_model():
    import torch

    from wmfd.models.bridge import TorchWorldModel
    from wmfd.models.rssm import RSSM, RSSMConfig

    torch.manual_seed(0)
    return TorchWorldModel(
        RSSM(RSSMConfig(state_dim=3, action_dim=3, deter_dim=16, stoch_dim=4, hidden_dim=16))
    )


def test_model_seed_varies_sampling_while_holding_actions_fixed():
    """Separating the two streams is what makes a cost-matched control possible.

    Ensemble disagreement needs every member on the same actions AND the same
    noise, so spread isolates the models. Its matched-cost counterpart needs one
    model on the same actions and DIFFERENT noise, so spread isolates sampling.
    """
    model = _stochastic_model()
    a = paired_rollout(StubEnv(dim=3), model, horizon=10, seed=5, model_seed=1)
    b = paired_rollout(StubEnv(dim=3), model, horizon=10, seed=5, model_seed=2)

    np.testing.assert_array_equal(a.actions, b.actions)
    np.testing.assert_array_equal(a.real_states, b.real_states)
    assert not np.array_equal(a.imagined_states, b.imagined_states)


def test_model_seed_defaults_to_the_rollout_seed():
    model = _stochastic_model()
    a = paired_rollout(StubEnv(dim=3), model, horizon=10, seed=5)
    b = paired_rollout(StubEnv(dim=3), model, horizon=10, seed=5, model_seed=5)
    np.testing.assert_array_equal(a.imagined_states, b.imagined_states)
