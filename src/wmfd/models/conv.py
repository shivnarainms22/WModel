"""Conv encoder/decoder for 64x64 RGB observations.

**Flat in, flat out.** These take `(B, 12288)` and return `(B, 12288)`, reshaping
to and from `(B, 3, 64, 64)` internally. Every consumer above the model already
speaks flat observations -- `observe`, `imagine`, `loss`, `TorchWorldModel`,
`paired_rollout`, trace persistence, and five detectors -- so an image-shaped
interface would have meant touching all of them to gain nothing.

**Normalisation happens here and nowhere else.** The replay buffer stores frames
as `uint8` because 800,000 of them are 9.8 GB that way and 39 GB as float32.
Somewhere they have to become unit-interval floats, and if the encoder and the
reconstruction target ever disagree about that, the loss compares 0-255 against
0-1. That does not raise -- it just trains the model to predict a constant, which
looks like underfitting and is nearly impossible to diagnose from the loss curve.
`normalise_frames` is idempotent so applying it twice cannot halve the scale
again.
"""

import torch
from torch import Tensor, nn

OBS_SIDE = 64
CHANNELS = 3
FLAT_DIM = OBS_SIDE * OBS_SIDE * CHANNELS

#: Spatial size after four stride-2 convolutions from 64x64.
_BOTTLENECK = 4
_BOTTLENECK_CHANNELS = 256
_BOTTLENECK_FLAT = _BOTTLENECK_CHANNELS * _BOTTLENECK * _BOTTLENECK


def normalise_frames(frames: Tensor) -> Tensor:
    """Integer frames to floats in [0, 1]; floats pass through unchanged.

    Idempotent by design: the pixel path has several entry points and a
    double-applied division would be silent.
    """
    if frames.is_floating_point():
        return frames
    return frames.float().div(255.0)


def _check_flat(observations: Tensor) -> None:
    if observations.shape[-1] != FLAT_DIM:
        raise ValueError(
            f"expected flat observations of width {FLAT_DIM} (64x64x3), "
            f"got {observations.shape[-1]}"
        )


class ConvEncoder(nn.Module):
    """`(B, 12288)` uint8 or float observations to `(B, hidden_dim)` features."""

    def __init__(self, hidden_dim: int = 200) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Conv2d(CHANNELS, 32, 4, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(128, _BOTTLENECK_CHANNELS, 4, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(_BOTTLENECK_FLAT, hidden_dim),
            nn.ELU(),
        )

    def forward(self, observations: Tensor) -> Tensor:
        _check_flat(observations)
        # Leading dimensions are folded away and restored. `nn.Linear` preserved
        # rank, so the MLP encoder this replaces returned 1-D for the unbatched
        # observation the rollout path feeds it. A bare reshape(-1, C, H, W) would
        # promote that to 2-D and fail two frames later inside RSSM.encode.
        leading = observations.shape[:-1]
        frames = normalise_frames(observations)
        images = frames.reshape(-1, OBS_SIDE, OBS_SIDE, CHANNELS).permute(0, 3, 1, 2)
        features: Tensor = self.net(images)
        return features.reshape(*leading, self.hidden_dim)


class ConvDecoder(nn.Module):
    """`(B, latent_dim)` to `(B, 12288)` in normalised units."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        self.latent_dim = latent_dim
        self.project = nn.Linear(latent_dim, _BOTTLENECK_FLAT)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(_BOTTLENECK_CHANNELS, 128, 4, stride=2, padding=1),
            nn.ELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ELU(),
            # No output activation. A sigmoid here saturates and kills the
            # reconstruction gradient early in training, precisely when the model
            # has learned nothing and the signal matters most.
            nn.ConvTranspose2d(32, CHANNELS, 4, stride=2, padding=1),
        )

    def forward(self, latent: Tensor) -> Tensor:
        leading = latent.shape[:-1]
        projected = self.project(latent).reshape(-1, _BOTTLENECK_CHANNELS, _BOTTLENECK, _BOTTLENECK)
        images = self.net(projected)
        flat = torch.flatten(images.permute(0, 2, 3, 1), start_dim=1)
        return flat.reshape(*leading, FLAT_DIM)
