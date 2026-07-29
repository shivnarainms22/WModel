import numpy as np
import pytest
import torch

from wmfd.models.rssm import RSSM, RSSMConfig

STATE_DIM, ACTION_DIM = 6, 3


@pytest.fixture
def config():
    return RSSMConfig(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        deter_dim=32,
        stoch_dim=8,
        hidden_dim=32,
    )


@pytest.fixture
def model(config):
    torch.manual_seed(0)
    return RSSM(config)


def test_latent_dim_is_deter_plus_stoch(model, config):
    assert model.latent_dim == config.deter_dim + config.stoch_dim


def test_encode_returns_a_latent_of_declared_size(model):
    latent = model.encode(torch.zeros(STATE_DIM))
    assert latent.shape == (model.latent_dim,)


def test_step_preserves_latent_size(model):
    latent = model.encode(torch.zeros(STATE_DIM))
    assert model.step(latent, torch.zeros(ACTION_DIM)).shape == (model.latent_dim,)


def test_decode_returns_an_observation(model):
    latent = model.encode(torch.zeros(STATE_DIM))
    assert model.decode(latent).shape == (STATE_DIM,)


def test_handles_batched_input(model):
    latent = model.encode(torch.zeros(4, STATE_DIM))
    assert latent.shape == (4, model.latent_dim)
    stepped = model.step(latent, torch.zeros(4, ACTION_DIM))
    assert stepped.shape == (4, model.latent_dim)
    assert model.decode(stepped).shape == (4, STATE_DIM)


def test_observe_returns_a_latent_per_timestep(model):
    obs = torch.zeros(2, 5, STATE_DIM)
    actions = torch.zeros(2, 5, ACTION_DIM)
    latents = model.observe(obs, actions)
    assert latents.shape == (2, 5, model.latent_dim)


def test_imagine_returns_exactly_the_requested_horizon(model):
    latent = model.encode(torch.zeros(2, STATE_DIM))
    actions = torch.zeros(2, 7, ACTION_DIM)
    assert model.imagine(latent, actions).shape == (2, 7, model.latent_dim)


def test_imagine_never_consults_the_encoder(model):
    """Imagination must be closed-loop on the model's own predictions."""
    latent = model.encode(torch.zeros(1, STATE_DIM))
    actions = torch.zeros(1, 4, ACTION_DIM)

    def explode(*_args, **_kwargs):
        raise AssertionError("imagine() must not call encode()")

    original, model.encode = model.encode, explode
    try:
        model.imagine(latent, actions)
    finally:
        model.encode = original


def test_loss_is_finite_and_produces_gradients(model):
    obs = torch.randn(2, 5, STATE_DIM)
    actions = torch.randn(2, 5, ACTION_DIM)
    losses = model.loss(obs, actions, obs)
    assert torch.isfinite(losses.total)
    losses.total.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"parameters received no gradient: {missing}"


def test_kl_loss_is_non_negative(model):
    obs = torch.randn(2, 5, STATE_DIM)
    actions = torch.randn(2, 5, ACTION_DIM)
    assert model.loss(obs, actions, obs).kl.item() >= 0.0


def test_same_seed_initialises_identically(config):
    torch.manual_seed(7)
    a = RSSM(config)
    torch.manual_seed(7)
    b = RSSM(config)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(pa, pb)


def test_training_reduces_loss_on_a_fixed_batch(model):
    torch.manual_seed(0)
    obs = torch.randn(4, 6, STATE_DIM)
    actions = torch.randn(4, 6, ACTION_DIM)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    first = model.loss(obs, actions, obs).total.item()
    for _ in range(60):
        opt.zero_grad()
        loss = model.loss(obs, actions, obs).total
        loss.backward()
        opt.step()
    assert model.loss(obs, actions, obs).total.item() < first


def test_satisfies_world_model_protocol_through_the_bridge(model):
    from wmfd.models.bridge import TorchWorldModel
    from wmfd.protocols import WorldModel

    assert isinstance(TorchWorldModel(model), WorldModel)


def test_integrates_with_the_paired_rollout_harness(model):
    from wmfd.envs.mujoco_env import MujocoEnvAdapter
    from wmfd.models.bridge import TorchWorldModel
    from wmfd.rollout.paired import paired_rollout

    env = MujocoEnvAdapter(_two_dof_xml())
    cfg = RSSMConfig(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        deter_dim=16,
        stoch_dim=4,
        hidden_dim=16,
    )
    torch.manual_seed(0)
    wrapped = TorchWorldModel(RSSM(cfg))
    trace = paired_rollout(env, wrapped, horizon=8, seed=0)
    assert trace.divergence.size == 8
    assert np.all(np.isfinite(trace.divergence))


def test_rejects_degenerate_config():
    with pytest.raises(ValueError, match="must be >= 1"):
        RSSMConfig(state_dim=0, action_dim=2, deter_dim=8, stoch_dim=4, hidden_dim=8)


def _two_dof_xml() -> str:
    return """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="a" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.05 0.3"/>
          <body pos="0 0 -0.6">
            <joint name="b" type="hinge" axis="0 1 0"/>
            <geom type="capsule" size="0.05 0.3"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor joint="a" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="b" ctrllimited="true" ctrlrange="-1 1"/>
      </actuator>
    </mujoco>
    """


def _prior_grads(model):
    return [p.grad for n, p in model.named_parameters() if n.startswith("prior.")]


def test_prior_network_receives_gradient(config):
    """The prior is the dynamics model `imagine()` uses at rollout time.

    Detaching it in the KL — an easy and plausible-looking simplification —
    leaves it untrained, producing fluent but meaningless imagination. KL
    balancing keeps both directions alive.

    Uses `free_nats=0` to isolate the gradient path: with a floor in place the
    KL may legitimately be clamped, which is a separate behaviour tested below.
    """
    from dataclasses import replace

    torch.manual_seed(0)
    model = RSSM(replace(config, free_nats=0.0))
    obs = torch.randn(2, 4, STATE_DIM)
    actions = torch.randn(2, 4, ACTION_DIM)
    model.loss(obs, actions, obs).total.backward()

    grads = _prior_grads(model)
    assert grads, "expected a prior network"
    assert all(g is not None and torch.any(g != 0) for g in grads)


def test_free_bits_intentionally_stop_kl_gradient_below_the_floor(config):
    """Below the floor the KL is constant, so it contributes no gradient.

    This is the point of free bits, but it has teeth: a floor set above the
    typical KL silently disables prior learning altogether, reintroducing the
    untrained-prior failure by another route. Tune `free_nats` to the scale of
    the actual KL, and check the prior still trains.
    """
    from dataclasses import replace

    torch.manual_seed(0)
    model = RSSM(replace(config, free_nats=1e6))
    obs = torch.randn(2, 4, STATE_DIM)
    actions = torch.randn(2, 4, ACTION_DIM)
    model.loss(obs, actions, obs).total.backward()

    assert all(g is None or torch.all(g == 0) for g in _prior_grads(model))


def test_kl_balance_extremes_are_accepted(config):
    from dataclasses import replace

    for alpha in (0.0, 1.0):
        RSSM(replace(config, kl_balance=alpha))


def test_rejects_kl_balance_outside_unit_interval(config):
    from dataclasses import replace

    with pytest.raises(ValueError, match="kl_balance"):
        replace(config, kl_balance=1.5)


def test_free_bits_floor_the_kl_term(config):
    """Below the floor the KL is constant, so posterior and prior stop fighting."""
    from dataclasses import replace

    torch.manual_seed(0)
    model = RSSM(replace(config, free_nats=5.0))
    obs = torch.randn(2, 4, STATE_DIM)
    actions = torch.randn(2, 4, ACTION_DIM)
    assert model.loss(obs, actions, obs).kl.item() == pytest.approx(5.0)


def test_zero_free_nats_leaves_the_kl_unclamped(config):
    from dataclasses import replace

    torch.manual_seed(0)
    model = RSSM(replace(config, free_nats=0.0))
    obs = torch.randn(2, 4, STATE_DIM)
    actions = torch.randn(2, 4, ACTION_DIM)
    assert model.loss(obs, actions, obs).kl.item() < 5.0


def test_rejects_negative_free_nats(config):
    from dataclasses import replace

    with pytest.raises(ValueError, match="free_nats"):
        replace(config, free_nats=-1.0)
