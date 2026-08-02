"""The pixel world model: the existing RSSM with a conv encoder/decoder injected.

Nothing about the recurrent core, the KL balancing, the free-nats floor, or the
seeded sampling changes. Only the two modules that touch observations do, which is
why the pixel arm reuses `train()`, `TorchWorldModel`, `paired_rollout`, trace
persistence and every detector unmodified.

`PixelRSSM` exists for one reason: to normalise the reconstruction target. The
buffer holds `uint8` frames and `ConvDecoder` emits unit-interval floats, so an
un-normalised target would have the loss compare 0-255 against 0-1. That raises
nothing -- it trains the model to predict a constant, which looks exactly like
underfitting and is close to undiagnosable from a loss curve. Handling it here
rather than asking callers to remember is the difference between a correct default
and a trap.
"""

from torch import Tensor, nn

from wmfd.models.conv import FLAT_DIM, ConvDecoder, ConvEncoder, normalise_frames
from wmfd.models.rssm import RSSM, RSSMConfig, RSSMLosses


class PixelRSSM(RSSM):
    """RSSM over 64x64 RGB frames, normalising its reconstruction target."""

    def loss(self, observations: Tensor, actions: Tensor, targets: Tensor) -> RSSMLosses:
        return super().loss(observations, actions, normalise_frames(targets))


def build_pixel_rssm(
    *,
    action_dim: int,
    deter_dim: int = 200,
    stoch_dim: int = 32,
    hidden_dim: int = 200,
    free_nats: float = 1.0,
) -> PixelRSSM:
    """A pixel world model sized for many cheap runs, not one good one.

    The parent spec's 15-50M belongs to the Phase 2 artifact. This arm needs
    several scenarios times several seeds, so the conv stack stays small (~3.2M
    parameters for the encoder/decoder pair).
    """
    config = RSSMConfig(
        state_dim=FLAT_DIM,
        action_dim=action_dim,
        deter_dim=deter_dim,
        stoch_dim=stoch_dim,
        hidden_dim=hidden_dim,
        free_nats=free_nats,
        # Summed over the 12288 pixels, not averaged. Averaged, the term is
        # ~300x smaller than a 1-nat KL floor: the floor stops contributing
        # gradient, the posterior collapses onto the prior, and the model
        # cannot beat predicting the mean frame. Measured on ViZDoom, where
        # kl sat at exactly 1.0000 for all 5000 steps.
        recon_reduction="sum",
    )
    encoder: nn.Module = ConvEncoder(hidden_dim=hidden_dim)
    decoder: nn.Module = ConvDecoder(latent_dim=deter_dim + stoch_dim)
    return PixelRSSM(config, obs_encoder=encoder, decoder=decoder)
