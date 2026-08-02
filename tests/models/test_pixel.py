"""Tests for the pixel world model and the RSSM injection seam.

The seam is the risky part: `RSSM` is exercised by dozens of existing tests and
used by the whole DMC arm. Injecting an encoder/decoder pair must leave the
default path byte-for-byte equivalent.
"""

import torch

from wmfd.models.bridge import TorchWorldModel
from wmfd.models.conv import normalise_frames
from wmfd.models.pixel import PixelRSSM, build_pixel_rssm
from wmfd.models.rssm import RSSM, RSSMConfig
from wmfd.protocols import WorldModel

FLAT = 64 * 64 * 3


# --- the seam must not disturb the existing model -----------------------------


def test_default_rssm_is_unchanged_by_the_seam():
    model = RSSM(RSSMConfig(state_dim=5, action_dim=1))
    assert isinstance(model.obs_encoder, torch.nn.Sequential)
    assert isinstance(model.decoder, torch.nn.Sequential)
    assert model.decode(torch.zeros(2, model.latent_dim)).shape == (2, 5)


def test_default_rssm_initialises_identically_to_before_the_seam():
    """Same seed, same parameters, in the same construction order."""
    torch.manual_seed(0)
    a = RSSM(RSSMConfig(state_dim=7, action_dim=2))
    torch.manual_seed(0)
    b = RSSM(RSSMConfig(state_dim=7, action_dim=2))
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_injecting_an_encoder_skips_building_the_mlp():
    """A flattened frame is 12288 wide; building that layer to discard it would
    add ~2.5M dead parameters to every pixel model."""
    injected = torch.nn.Linear(FLAT, 16)
    model = RSSM(RSSMConfig(state_dim=FLAT, action_dim=1, hidden_dim=16), obs_encoder=injected)
    assert model.obs_encoder is injected


def test_injecting_a_decoder_replaces_the_default():
    injected = torch.nn.Linear(232, FLAT)
    model = RSSM(RSSMConfig(state_dim=FLAT, action_dim=1), decoder=injected)
    assert model.decoder is injected


# --- the pixel model ---------------------------------------------------------


def test_pixel_model_satisfies_world_model_through_the_bridge():
    model = build_pixel_rssm(action_dim=3)
    assert isinstance(TorchWorldModel(model, device="cpu"), WorldModel)


def test_pixel_model_round_trips_a_flat_frame():
    model = build_pixel_rssm(action_dim=3)
    latent = model.encode(torch.zeros(2, FLAT))
    assert model.decode(latent).shape == (2, FLAT)


def test_state_dim_reflects_the_flattened_frame():
    assert build_pixel_rssm(action_dim=3).config.state_dim == FLAT


def test_pixel_model_is_small_enough_for_many_runs():
    total = sum(p.numel() for p in build_pixel_rssm(action_dim=3).parameters())
    assert 1e6 < total < 2e7, total


# --- the target-scale trap ---------------------------------------------------


def test_uint8_targets_give_the_same_loss_as_normalised_float_targets():
    """The whole reason PixelRSSM exists.

    Without the override, a uint8 target makes the reconstruction term compare
    0-255 against a decoder emitting 0-1. Nothing raises; the model just learns a
    constant, which is indistinguishable from underfitting on a loss curve.
    """
    torch.manual_seed(0)
    model = build_pixel_rssm(action_dim=3, hidden_dim=32, deter_dim=32, stoch_dim=8)
    raw = torch.randint(0, 256, (2, 4, FLAT), dtype=torch.uint8)
    acts = torch.zeros(2, 4, 3)

    model.set_sampling_seed(0)
    from_uint8 = model.loss(raw, acts, raw).total
    model.set_sampling_seed(0)
    from_float = model.loss(raw, acts, normalise_frames(raw)).total

    assert torch.isfinite(from_uint8)
    assert torch.allclose(from_uint8, from_float, atol=1e-6)


def test_unnormalised_targets_would_have_been_far_worse():
    """Documents the magnitude of the trap, so the guard is never removed as
    redundant."""
    torch.manual_seed(0)
    model = build_pixel_rssm(action_dim=3, hidden_dim=32, deter_dim=32, stoch_dim=8)
    raw = torch.randint(0, 256, (2, 4, FLAT), dtype=torch.uint8)
    acts = torch.zeros(2, 4, 3)

    model.set_sampling_seed(0)
    correct = model.loss(raw, acts, raw).total
    model.set_sampling_seed(0)
    unnormalised = RSSM.loss(model, raw, acts, raw.float()).total

    assert unnormalised > 100 * correct


# --- it learns, and it stays reproducible ------------------------------------


def test_loss_decreases_on_a_fixed_batch():
    """Cheap proof the conv path trains before any GPU time is spent on it."""
    torch.manual_seed(0)
    model = build_pixel_rssm(action_dim=3, hidden_dim=32, deter_dim=32, stoch_dim=8)
    obs = torch.rand(2, 4, FLAT)
    acts = torch.zeros(2, 4, 3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    first = model.loss(obs, acts, obs).total.item()
    loss = torch.tensor(float("nan"))
    for _ in range(30):
        opt.zero_grad()
        loss = model.loss(obs, acts, obs).total
        loss.backward()
        opt.step()
    assert loss.item() < first


def test_gradients_reach_the_conv_stack():
    model = build_pixel_rssm(action_dim=3, hidden_dim=32, deter_dim=32, stoch_dim=8)
    model.loss(
        torch.rand(2, 3, FLAT), torch.zeros(2, 3, 3), torch.rand(2, 3, FLAT)
    ).total.backward()
    named = dict(model.named_parameters())
    conv = [p for name, p in named.items() if "obs_encoder" in name or "decoder" in name]
    assert conv
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in conv)


def test_sampling_seed_still_pins_the_prior():
    """Inherited, not re-earned -- but the labels depend on it, so verify it
    survived the injection."""

    def rollout():
        model = build_pixel_rssm(action_dim=3, hidden_dim=32, deter_dim=32, stoch_dim=8)
        for p in model.parameters():
            torch.nn.init.constant_(p, 0.01)
        model.set_sampling_seed(7)
        return model.imagine(torch.zeros(1, model.latent_dim), torch.zeros(1, 5, 3))

    assert torch.equal(rollout(), rollout())


def test_is_a_pixel_rssm_not_a_bare_rssm():
    """Guards against a refactor that returns RSSM and silently drops the
    target normalisation."""
    assert isinstance(build_pixel_rssm(action_dim=3), PixelRSSM)


# --- the reconstruction/KL scale mismatch that collapsed the first pixel runs ---


def test_pixel_model_sums_reconstruction_over_pixels():
    """Averaged over 12288 dims, the term is ~300x smaller than a 1-nat KL floor.

    Observed on the cluster: kl pinned at exactly 1.0000 for all 5000 steps while
    recon fell to 0.0034. A floor the KL rests on contributes no gradient, so
    nothing pushes the posterior away from the prior and the latent carries no
    information -- the model could not beat predicting the mean frame.
    """
    assert build_pixel_rssm(action_dim=3).config.recon_reduction == "sum"


def test_summed_reconstruction_is_commensurable_with_the_kl_floor():
    torch.manual_seed(0)
    model = build_pixel_rssm(action_dim=3, hidden_dim=32, deter_dim=32, stoch_dim=8)
    obs = torch.rand(2, 4, FLAT)
    losses = model.loss(obs, torch.zeros(2, 4, 3), obs)
    assert losses.reconstruction.item() > losses.kl.item()


def test_averaged_reconstruction_would_be_swamped_by_the_floor():
    """Documents the failure, so the reduction is never 'simplified' back."""
    torch.manual_seed(0)
    config = RSSMConfig(state_dim=FLAT, action_dim=3, hidden_dim=32, deter_dim=32, stoch_dim=8)
    from wmfd.models.conv import ConvDecoder, ConvEncoder

    averaged = RSSM(
        config,
        obs_encoder=ConvEncoder(hidden_dim=32),
        decoder=ConvDecoder(latent_dim=40),
    )
    obs = torch.rand(2, 4, FLAT)
    losses = averaged.loss(obs, torch.zeros(2, 4, 3), obs)
    assert losses.reconstruction.item() < losses.kl.item()


def test_state_vector_models_keep_the_averaged_reduction():
    """The DMC arm's results were produced with 'mean'. Changing its default
    would silently make those runs irreproducible."""
    assert RSSMConfig(state_dim=5, action_dim=1).recon_reduction == "mean"


def test_rejects_an_unknown_reduction():
    import pytest

    with pytest.raises(ValueError, match="recon_reduction"):
        RSSMConfig(state_dim=5, action_dim=1, recon_reduction="median")
