import numpy as np
import pytest
import torch
from torch import nn

from wmfd.models.bridge import TorchWorldModel
from wmfd.protocols import WorldModel


class DummyModule(nn.Module):
    """Minimal Torch model satisfying the encode/step/decode surface."""

    def __init__(self, state_dim: int = 4, action_dim: int = 2):
        super().__init__()
        self.latent_dim = state_dim
        self.action_dim = action_dim
        self.enc = nn.Linear(state_dim, state_dim)
        self.dyn = nn.Linear(state_dim + action_dim, state_dim)
        self.dec = nn.Linear(state_dim, state_dim)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.enc(obs)

    def step(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.dyn(torch.cat([latent, action], dim=-1))

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.dec(latent)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TorchWorldModel(DummyModule(), device="cpu")


def test_satisfies_world_model_protocol(model):
    assert isinstance(model, WorldModel)


def test_encode_returns_numpy(model):
    out = model.encode(np.zeros(4))
    assert isinstance(out, np.ndarray)
    assert out.shape == (4,)


def test_step_returns_numpy(model):
    out = model.step(np.zeros(4), np.zeros(2))
    assert isinstance(out, np.ndarray)
    assert out.shape == (4,)


def test_decode_returns_numpy(model):
    out = model.decode(np.zeros(4))
    assert isinstance(out, np.ndarray)
    assert out.shape == (4,)


def test_outputs_are_float64_regardless_of_torch_dtype(model):
    """The NumPy side of the protocol is float64 throughout."""
    assert model.encode(np.zeros(4)).dtype == np.float64
    assert model.step(np.zeros(4), np.zeros(2)).dtype == np.float64


def test_latent_dim_is_exposed(model):
    assert model.latent_dim == 4


def test_runs_without_building_a_graph(model):
    """Rollouts are inference; retaining a graph would leak memory over 1000s of steps."""
    latent = model.encode(np.zeros(4))
    assert not isinstance(latent, torch.Tensor)
    for p in model.module.parameters():
        assert p.grad is None


def test_is_deterministic_for_identical_input(model):
    a = model.step(np.ones(4), np.ones(2))
    b = model.step(np.ones(4), np.ones(2))
    assert np.allclose(a, b)


def test_module_is_placed_in_eval_mode():
    """Dropout and batchnorm must not be active during rollouts."""
    module = DummyModule()
    module.train()
    wrapped = TorchWorldModel(module, device="cpu")
    assert not wrapped.module.training


def test_rejects_non_finite_input(model):
    with pytest.raises(ValueError, match="finite"):
        model.encode(np.array([np.nan, 0.0, 0.0, 0.0]))


def test_integrates_with_the_paired_rollout_harness():
    """The spine must accept a Torch model with no modification."""
    from wmfd.rollout.paired import paired_rollout
    from wmfd.testing.stub import StubEnv

    class FourDimEnv(StubEnv):
        def __init__(self):
            super().__init__(dim=4)

        def sample_action(self, rng):
            return rng.normal(size=2)

        def step(self, action):
            self._state = self._state + np.pad(action, (0, 2))
            return self._state.copy()

    torch.manual_seed(0)
    model = TorchWorldModel(DummyModule(), device="cpu")
    trace = paired_rollout(FourDimEnv(), model, horizon=6, seed=0)
    assert trace.divergence.size == 6
    assert np.all(np.isfinite(trace.divergence))


@pytest.mark.gpu
def test_moves_inputs_to_cuda_when_configured():
    model = TorchWorldModel(DummyModule(), device="cuda")
    out = model.encode(np.zeros(4))
    assert isinstance(out, np.ndarray)
