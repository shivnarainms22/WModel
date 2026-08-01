"""Tests for the conv encoder/decoder pair.

The interface is deliberately **flat in, flat out**: `(B, 12288)` observations,
not `(B, 3, 64, 64)`. Everything above the model -- `observe`, `imagine`, `loss`,
`TorchWorldModel`, `paired_rollout`, persistence, five detectors -- already speaks
flat observations, and making the pipeline image-shaped end to end would touch all
of it for no gain.
"""

import torch

from wmfd.models.conv import ConvDecoder, ConvEncoder, normalise_frames

FLAT = 64 * 64 * 3


def test_encoder_takes_flat_observations_and_returns_features():
    enc = ConvEncoder(hidden_dim=200)
    assert enc(torch.zeros(4, FLAT)).shape == (4, 200)


def test_decoder_returns_flat_observations():
    dec = ConvDecoder(latent_dim=232)
    assert dec(torch.zeros(4, 232)).shape == (4, FLAT)


def test_round_trip_shapes_compose():
    enc, dec = ConvEncoder(hidden_dim=200), ConvDecoder(latent_dim=200)
    assert dec(enc(torch.zeros(3, FLAT))).shape == (3, FLAT)


def test_encoder_rejects_a_wrong_width():
    enc = ConvEncoder(hidden_dim=32)
    try:
        enc(torch.zeros(2, 999))
    except ValueError as exc:
        assert "12288" in str(exc)
    else:
        raise AssertionError("expected ValueError")


# --- rank must be preserved, like the MLP encoder it replaces ----------------
#
# `RSSM.encode` and `RSSM.step` accept unbatched input: the rollout path feeds one
# observation at a time. `nn.Linear` preserves rank, so the default MLP encoder
# returned 1-D for 1-D. A conv stack reshaping to (-1, C, H, W) silently promotes
# everything to 2-D, and the failure lands two frames later as
# "Tensors must have same number of dimensions: got 1 and 2".


def test_encoder_preserves_unbatched_rank():
    enc = ConvEncoder(hidden_dim=32)
    assert enc(torch.zeros(FLAT)).shape == (32,)


def test_decoder_preserves_unbatched_rank():
    dec = ConvDecoder(latent_dim=16)
    assert dec(torch.zeros(16)).shape == (FLAT,)


def test_encoder_preserves_a_sequence_dimension():
    """`observe` passes (B, T, state_dim) slices; `loss` may pass the whole thing."""
    enc = ConvEncoder(hidden_dim=32)
    assert enc(torch.zeros(2, 5, FLAT)).shape == (2, 5, 32)


def test_decoder_preserves_a_sequence_dimension():
    dec = ConvDecoder(latent_dim=16)
    assert dec(torch.zeros(2, 5, 16)).shape == (2, 5, FLAT)


def test_batched_and_unbatched_agree():
    torch.manual_seed(0)
    enc = ConvEncoder(hidden_dim=16)
    frame = torch.rand(FLAT)
    assert torch.allclose(enc(frame), enc(frame[None])[0], atol=1e-6)


# --- normalisation, which must happen exactly once ---------------------------
#
# The buffer holds uint8 frames; the decoder emits unbounded floats. If the two
# ever meet on different scales the reconstruction loss is comparing 0-255
# against 0-1, which does not error -- it just trains the model to a constant.


def test_normalise_maps_uint8_to_unit_interval():
    out = normalise_frames(torch.tensor([[0, 128, 255]], dtype=torch.uint8))
    assert out.dtype == torch.float32
    assert torch.allclose(out, torch.tensor([[0.0, 128 / 255, 1.0]]), atol=1e-6)


def test_normalise_leaves_floats_untouched():
    """Idempotent, so applying it twice cannot silently divide by 255 twice."""
    already = torch.tensor([[0.0, 0.5, 1.0]])
    assert torch.allclose(normalise_frames(already), already)


def test_encoder_output_is_identical_for_uint8_and_its_normalised_float():
    """The property that proves normalisation is applied consistently."""
    torch.manual_seed(0)
    enc = ConvEncoder(hidden_dim=32)
    raw = torch.randint(0, 256, (3, FLAT), dtype=torch.uint8)
    assert torch.allclose(enc(raw), enc(raw.float() / 255.0), atol=1e-6)


def test_encoder_accepts_uint8_without_overflowing():
    enc = ConvEncoder(hidden_dim=32)
    out = enc(torch.full((2, FLAT), 255, dtype=torch.uint8))
    assert torch.isfinite(out).all()


# --- gradients and initialisation --------------------------------------------


def test_gradients_reach_every_encoder_parameter():
    enc = ConvEncoder(hidden_dim=64)
    enc(torch.rand(2, FLAT)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in enc.parameters())


def test_gradients_reach_every_decoder_parameter():
    dec = ConvDecoder(latent_dim=32)
    dec(torch.zeros(2, 32)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in dec.parameters())


def test_same_seed_initialises_identically():
    torch.manual_seed(0)
    a = ConvEncoder(hidden_dim=32)
    torch.manual_seed(0)
    b = ConvEncoder(hidden_dim=32)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_decoder_has_no_saturating_output_activation():
    """A final sigmoid makes the reconstruction gradient vanish early in training,
    exactly when the model has learned nothing and needs the signal most."""
    dec = ConvDecoder(latent_dim=16)
    out = dec(torch.randn(8, 16) * 50)
    assert out.min() < 0.0 or out.max() > 1.0


def test_parameter_count_is_in_the_intended_range():
    """This arm needs many cheap models, not one good one. A silent jump to tens
    of millions would blow the compute envelope without failing anything else."""
    total = sum(p.numel() for p in ConvEncoder(hidden_dim=200).parameters())
    total += sum(p.numel() for p in ConvDecoder(latent_dim=232).parameters())
    assert 1e6 < total < 2e7, total
