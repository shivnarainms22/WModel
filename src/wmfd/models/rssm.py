"""Recurrent State-Space Model — the incumbent world-model architecture.

DreamerV3-style: a deterministic GRU path carrying history, plus a stochastic
Gaussian latent capturing what the deterministic path cannot predict. The latent
handed to the rest of the system is `concat(deter, stoch)`.

Operates on state vectors rather than pixels. Phase 1's question is about
detectors, not perception, and state-space keeps rollouts cheap enough for the
thousands of samples the statistics require.

Two paths matter and are kept strictly separate:
  - `observe`: posterior, conditioned on real observations. Used for training.
  - `imagine`: prior only, closed-loop on the model's own predictions. Used for
    rollouts, and never allowed to consult the encoder.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class RSSMConfig:
    """Architecture sizes. Deliberately small — tuned per task, not prescribed."""

    state_dim: int
    action_dim: int
    deter_dim: int = 200
    stoch_dim: int = 32
    hidden_dim: int = 200
    min_std: float = 0.1
    kl_balance: float = 0.8
    free_nats: float = 1.0
    #: How the reconstruction term reduces over observation dimensions.
    #: "mean" divides by the observation width, which is harmless at 24 dims
    #: and fatal at 12288: the term becomes ~300x smaller than a 1-nat KL
    #: floor, the floor contributes no gradient, and the posterior collapses
    #: onto the prior. Observed on ViZDoom -- kl pinned at exactly 1.0000 for
    #: 5000 steps while recon fell to 0.0034. "sum" is the DreamerV3
    #: formulation and keeps the two terms commensurable at any width.
    #: Defaults to "mean" so the DMC arm reproduces exactly.
    recon_reduction: str = "mean"

    def __post_init__(self) -> None:
        sizes = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "deter_dim": self.deter_dim,
            "stoch_dim": self.stoch_dim,
            "hidden_dim": self.hidden_dim,
        }
        bad = [name for name, value in sizes.items() if value < 1]
        if bad:
            raise ValueError(f"{', '.join(bad)} must be >= 1")
        if self.min_std <= 0:
            raise ValueError(f"min_std must be positive, got {self.min_std}")
        if not 0.0 <= self.kl_balance <= 1.0:
            raise ValueError(f"kl_balance must be in [0, 1], got {self.kl_balance}")
        if self.free_nats < 0:
            raise ValueError(f"free_nats must be >= 0, got {self.free_nats}")
        if self.recon_reduction not in ("mean", "sum"):
            raise ValueError(
                f'recon_reduction must be "mean" or "sum", got {self.recon_reduction!r}'
            )


@dataclass(frozen=True)
class RSSMLosses:
    """Loss decomposition, kept separate so training curves are diagnosable."""

    total: Tensor
    reconstruction: Tensor
    kl: Tensor


class RSSM(nn.Module):
    """Recurrent state-space world model over state vectors."""

    def __init__(
        self,
        config: RSSMConfig,
        *,
        obs_encoder: nn.Module | None = None,
        decoder: nn.Module | None = None,
    ) -> None:
        """Args:
        config: sizes and loss weights.
        obs_encoder: replaces the default MLP observation encoder. The pixel
            arm injects a conv stack here. Supplying one means the MLP is
            never constructed, which matters because a flattened 64x64 frame
            would build a 12288-wide layer only to discard it.
        decoder: replaces the default MLP decoder, on the same terms.
        """
        super().__init__()
        self.config = config
        self.latent_dim = config.deter_dim + config.stoch_dim

        h, d, s = config.hidden_dim, config.deter_dim, config.stoch_dim

        # Posterior: observation -> stochastic latent, given history.
        self.obs_encoder = (
            obs_encoder
            if obs_encoder is not None
            else nn.Sequential(nn.Linear(config.state_dim, h), nn.ELU(), nn.Linear(h, h), nn.ELU())
        )
        self.posterior = nn.Sequential(nn.Linear(d + h, h), nn.ELU(), nn.Linear(h, 2 * s))

        # Deterministic path: (stoch, action) -> GRU -> deter.
        self.pre_gru = nn.Sequential(nn.Linear(s + config.action_dim, h), nn.ELU())
        self.gru = nn.GRUCell(h, d)

        # Prior: deter -> stochastic latent, without seeing the observation.
        self.prior = nn.Sequential(nn.Linear(d, h), nn.ELU(), nn.Linear(h, 2 * s))

        self.decoder = (
            decoder
            if decoder is not None
            else nn.Sequential(
                nn.Linear(self.latent_dim, h), nn.ELU(), nn.Linear(h, config.state_dim)
            )
        )

        # None means "draw from the global RNG", which is what training wants --
        # train() seeds globally once per member. Evaluation sets this instead,
        # so a rollout's noise depends on the rollout seed and nothing else.
        self._generator: torch.Generator | None = None

    def set_sampling_seed(self, seed: int) -> None:
        """Pin prior/posterior sampling to a stream derived from `seed`.

        Rollouts must be reproducible: onsets come from thresholding divergence,
        so noise drawn from the shared global RNG makes the ground-truth labels
        depend on whatever ran beforehand. It also breaks the ensemble detector,
        which attributes member spread to the models -- true only when every
        member draws the same noise.
        """
        device = next(self.parameters()).device
        self._generator = torch.Generator(device=device).manual_seed(int(seed))

    # -- latent plumbing -------------------------------------------------

    def _split(self, latent: Tensor) -> tuple[Tensor, Tensor]:
        return latent[..., : self.config.deter_dim], latent[..., self.config.deter_dim :]

    def _dist(self, params: Tensor) -> tuple[Tensor, Tensor]:
        """Mean and standard deviation, with `min_std` keeping the std positive."""
        mean, raw_std = params.chunk(2, dim=-1)
        return mean, torch.nn.functional.softplus(raw_std) + self.config.min_std

    def _sample(self, mean: Tensor, std: Tensor) -> Tensor:
        noise = torch.randn(
            std.shape, generator=self._generator, device=std.device, dtype=std.dtype
        )
        return mean + std * noise

    # -- WorldModel surface ----------------------------------------------

    def _zeros(self, *shape: int, like: Tensor) -> Tensor:
        """Zeroed recurrent state on the model's dtype, not the observation's.

        `observations.new_zeros(...)` looked equivalent while every observation
        was float32. It is not: the pixel arm feeds uint8 frames, and an integer
        recurrent state reaches the GRU as `mat1 and mat2 must have the same
        dtype`. Internal state belongs to the model.
        """
        # The tuple is passed, not unpacked: an empty shape must yield a scalar,
        # and `torch.zeros()` with no size argument is a TypeError.
        return torch.zeros(shape, dtype=next(self.parameters()).dtype, device=like.device)

    def encode(self, obs: Tensor) -> Tensor:
        """Initial latent from an observation, with zeroed deterministic history."""
        deter = self._zeros(*obs.shape[:-1], self.config.deter_dim, like=obs)
        mean, std = self._dist(self.posterior(torch.cat([deter, self.obs_encoder(obs)], -1)))
        return torch.cat([deter, self._sample(mean, std)], dim=-1)

    def step(self, latent: Tensor, action: Tensor) -> Tensor:
        """One prior transition. No observation is consulted."""
        deter, stoch = self._split(latent)
        squeeze = deter.dim() == 1
        if squeeze:
            deter, stoch, action = deter[None], stoch[None], action[None]

        deter = self.gru(self.pre_gru(torch.cat([stoch, action], dim=-1)), deter)
        mean, std = self._dist(self.prior(deter))
        latent = torch.cat([deter, self._sample(mean, std)], dim=-1)
        return latent[0] if squeeze else latent

    def decode(self, latent: Tensor) -> Tensor:
        decoded: Tensor = self.decoder(latent)
        return decoded

    # -- sequence paths ---------------------------------------------------

    def observe(self, observations: Tensor, actions: Tensor) -> Tensor:
        """Posterior latents for a sequence, conditioned on real observations.

        Shapes: (B, T, state_dim) and (B, T, action_dim) -> (B, T, latent_dim).
        """
        batch, horizon, _ = observations.shape
        deter = self._zeros(batch, self.config.deter_dim, like=observations)
        stoch = self._zeros(batch, self.config.stoch_dim, like=observations)

        latents = []
        for t in range(horizon):
            deter = self.gru(self.pre_gru(torch.cat([stoch, actions[:, t]], dim=-1)), deter)
            features = self.obs_encoder(observations[:, t])
            mean, std = self._dist(self.posterior(torch.cat([deter, features], dim=-1)))
            stoch = self._sample(mean, std)
            latents.append(torch.cat([deter, stoch], dim=-1))
        return torch.stack(latents, dim=1)

    def imagine(self, latent: Tensor, actions: Tensor) -> Tensor:
        """Closed-loop rollout from `latent`, one latent per action.

        Never touches the encoder: imagination runs on the model's own
        predictions, which is the entire point of a world model.
        """
        latents = []
        for t in range(actions.shape[1]):
            latent = self.step(latent, actions[:, t])
            latents.append(latent)
        return torch.stack(latents, dim=1)

    # -- training ---------------------------------------------------------

    def loss(self, observations: Tensor, actions: Tensor, targets: Tensor) -> RSSMLosses:
        """Reconstruction plus a KL-balanced divergence between posterior and prior.

        KL balancing (DreamerV3) splits the divergence into two terms with
        opposite stop-gradients:

          - dynamics term, `KL(sg(post) || prior)`, trains the *prior*
          - representation term, `KL(post || sg(prior))`, trains the *posterior*

        Both are required. Detaching only the prior — the obvious-looking
        simplification — leaves the prior network with no gradient at all, and
        the prior is exactly what `imagine()` rolls forward at inference time.
        An untrained prior yields fluent-looking but meaningless imagination,
        which is precisely the failure this project sets out to measure.
        """
        batch, horizon, _ = observations.shape
        deter = self._zeros(batch, self.config.deter_dim, like=observations)
        stoch = self._zeros(batch, self.config.stoch_dim, like=observations)

        recon_loss = self._zeros(like=observations)
        kl_loss = self._zeros(like=observations)

        for t in range(horizon):
            deter = self.gru(self.pre_gru(torch.cat([stoch, actions[:, t]], dim=-1)), deter)
            prior_mean, prior_std = self._dist(self.prior(deter))

            features = self.obs_encoder(observations[:, t])
            post_mean, post_std = self._dist(self.posterior(torch.cat([deter, features], dim=-1)))
            stoch = self._sample(post_mean, post_std)

            prediction = self.decoder(torch.cat([deter, stoch], dim=-1))
            squared = (prediction - targets[:, t]) ** 2
            if self.config.recon_reduction == "sum":
                recon_loss = recon_loss + squared.sum(dim=-1).mean()
            else:
                recon_loss = recon_loss + squared.mean()

            # Free bits: below `free_nats` the term is constant, so no gradient
            # flows. Without this the posterior and prior fight indefinitely —
            # as reconstruction sharpens, the posterior encodes detail the prior
            # cannot predict, and KL grows without bound while reconstruction
            # falls. Total loss then *rises* on a model that is learning fine.
            floor = self.config.free_nats
            dynamics = _gaussian_kl(
                post_mean.detach(), post_std.detach(), prior_mean, prior_std
            ).clamp(min=floor)
            representation = _gaussian_kl(
                post_mean, post_std, prior_mean.detach(), prior_std.detach()
            ).clamp(min=floor)
            alpha = self.config.kl_balance
            kl_loss = kl_loss + alpha * dynamics + (1.0 - alpha) * representation

        recon_loss = recon_loss / horizon
        kl_loss = kl_loss / horizon
        return RSSMLosses(total=recon_loss + kl_loss, reconstruction=recon_loss, kl=kl_loss)


def _gaussian_kl(mean_q: Tensor, std_q: Tensor, mean_p: Tensor, std_p: Tensor) -> Tensor:
    """KL(q || p) for diagonal Gaussians, averaged over batch and dimensions."""
    var_q, var_p = std_q**2, std_p**2
    kl = torch.log(std_p / std_q) + (var_q + (mean_q - mean_p) ** 2) / (2 * var_p) - 0.5
    return kl.sum(dim=-1).mean()
