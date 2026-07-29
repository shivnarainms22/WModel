"""NumPy↔Torch boundary for world models.

The `WorldModel` protocol is NumPy-typed. Rather than weaken it to `Any` so a
Torch module can satisfy it, this adapter converts at the edge. Everything above
it — `paired_rollout`, every detector, every metric, and the spine's whole test
suite — stays unaware that Torch exists, and continues to guard the Torch path
without modification.

Conversion cost is negligible relative to the model forward pass it wraps.
"""

from typing import Protocol

import numpy as np
import torch
from torch import nn


class _TorchWorldModule(Protocol):
    """The Torch-side surface a wrapped module must expose."""

    latent_dim: int

    def encode(self, obs: torch.Tensor) -> torch.Tensor: ...

    def step(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor: ...

    def decode(self, latent: torch.Tensor) -> torch.Tensor: ...


class TorchWorldModel:
    """Presents a Torch module through the NumPy `WorldModel` protocol.

    The module is placed in eval mode and every call runs under `no_grad`.
    Rollouts are inference: retaining a graph across thousands of imagination
    steps would leak memory, and active dropout would make rollouts
    non-deterministic, silently corrupting divergence labels.
    """

    def __init__(self, module: _TorchWorldModule, device: str = "cpu") -> None:
        if not isinstance(module, nn.Module):
            raise TypeError(f"expected an nn.Module, got {type(module).__name__}")
        self.device = torch.device(device)
        self.module = module.to(self.device).eval()
        self.latent_dim = int(module.latent_dim)

    def _to_torch(self, array: np.ndarray) -> torch.Tensor:
        array = np.asarray(array, dtype=np.float32)
        if not np.all(np.isfinite(array)):
            raise ValueError("model inputs must be finite")
        return torch.from_numpy(array).to(self.device)

    @staticmethod
    def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().cpu().numpy().astype(np.float64)

    def reset(self, seed: int | None = None) -> None:
        """Pin the wrapped module's sampling stream, when it has one.

        A stochastic module left on the global RNG makes rollouts irreproducible
        and makes ensemble spread reflect noise rather than model disagreement.
        Modules that sample nothing simply have nothing to seed.
        """
        if seed is None:
            return
        set_seed = getattr(self.module, "set_sampling_seed", None)
        if callable(set_seed):
            set_seed(seed)

    def encode(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self._to_numpy(self.module.encode(self._to_torch(obs)))

    def step(self, latent: np.ndarray, action: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = self.module.step(self._to_torch(latent), self._to_torch(action))
        return self._to_numpy(out)

    def decode(self, latent: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self._to_numpy(self.module.decode(self._to_torch(latent)))
