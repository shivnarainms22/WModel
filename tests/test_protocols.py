import numpy as np

from wmfd.protocols import Detector, Trace, WorldModel


class _Impl:
    latent_dim = 4

    def reset(self, seed: int | None = None) -> None:
        pass

    def encode(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(4)

    def step(self, latent: np.ndarray, action: np.ndarray) -> np.ndarray:
        return latent

    def decode(self, latent: np.ndarray) -> np.ndarray:
        return np.zeros((2, 2))


def test_stub_satisfies_worldmodel_protocol():
    assert isinstance(_Impl(), WorldModel)


def test_a_model_without_reset_is_not_a_worldmodel():
    """Seeded reset is the determinism contract, so its absence must be caught.

    A stochastic model that skips it silently reintroduces irreproducible
    divergence labels and an ensemble detector measuring its own sampling noise.
    """

    class NoReset:
        latent_dim = 4

        def encode(self, obs: np.ndarray) -> np.ndarray:
            return np.zeros(4)

        def step(self, latent: np.ndarray, action: np.ndarray) -> np.ndarray:
            return latent

        def decode(self, latent: np.ndarray) -> np.ndarray:
            return np.zeros((2, 2))

    assert not isinstance(NoReset(), WorldModel)


def test_detector_protocol_requires_score():
    class Impl:
        name = "x"
        relative_cost = 1.0

        def score(self, trace: Trace) -> np.ndarray:
            return np.zeros(3)

    assert isinstance(Impl(), Detector)


def test_trace_protocol_does_not_expose_the_divergence_label():
    """Detectors type against Trace, which structurally lacks `divergence`.

    This makes the label leak a type error rather than a convention.
    """
    assert "divergence" not in Trace.__annotations__
    assert "recon_error" in Trace.__annotations__
