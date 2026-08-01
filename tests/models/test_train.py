import numpy as np
import pytest
import torch

from wmfd.data.replay import ReplayBuffer, Trajectory
from wmfd.models.rssm import RSSM, RSSMConfig
from wmfd.models.train import (
    TrainConfig,
    TrainHistory,
    load_checkpoint,
    save_checkpoint,
    train,
)

STATE_DIM, ACTION_DIM = 5, 2


def _buffer(
    n_traj: int = 4, length: int = 20, seed: int = 0, dtype: np.dtype | type = np.float64
) -> ReplayBuffer:
    """Trajectories from a linear dynamical system: `s' = 0.9 s + B a`.

    The data must have learnable temporal structure. With i.i.d. random
    observations the prior cannot predict the next latent even in principle, so
    the KL term grows without bound and total loss *rises* while reconstruction
    falls — which looks exactly like a broken model but is correct behaviour on
    unpredictable data.
    """
    rng = np.random.default_rng(seed)
    projection = rng.normal(scale=0.5, size=(STATE_DIM, ACTION_DIM))
    buf = ReplayBuffer(capacity=n_traj)

    for _ in range(n_traj):
        actions = rng.normal(scale=0.5, size=(length, ACTION_DIM))
        states = np.zeros((length + 1, STATE_DIM))
        states[0] = rng.normal(scale=0.1, size=STATE_DIM)
        for t in range(length):
            states[t + 1] = 0.9 * states[t] + projection @ actions[t]
        # `dtype` exists so the uint8 pixel path can be exercised: an integer
        # buffer must reach the device uncast, a floating one must not.
        if np.issubdtype(np.dtype(dtype), np.integer):
            scaled = np.clip((states - states.min()) * 40.0, 0, 255)
            observations = scaled[:-1].astype(dtype)
            next_observations = scaled[1:].astype(dtype)
        else:
            observations = states[:-1].astype(dtype)
            next_observations = states[1:].astype(dtype)
        buf.add(
            Trajectory(
                observations=observations,
                actions=actions,
                next_observations=next_observations,
            )
        )
    return buf


def _model(seed: int = 0) -> RSSM:
    torch.manual_seed(seed)
    return RSSM(
        RSSMConfig(
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            deter_dim=16,
            stoch_dim=4,
            hidden_dim=16,
        )
    )


def _config(**overrides) -> TrainConfig:
    base = {
        "steps": 10,
        "batch_size": 4,
        "seq_len": 5,
        "learning_rate": 1e-3,
        "seed": 0,
        "checkpoint_every": 5,
    }
    return TrainConfig(**{**base, **overrides})


def test_training_returns_one_loss_per_step(tmp_path):
    history = train(_model(), _buffer(), _config(steps=6), checkpoint_dir=tmp_path)
    assert len(history) == 6


def test_training_reduces_loss(tmp_path):
    history = train(_model(), _buffer(), _config(steps=120), checkpoint_dir=tmp_path)
    assert np.mean(history.total[-20:]) < np.mean(history.total[:20])


def test_checkpoint_is_written(tmp_path):
    train(_model(), _buffer(), _config(steps=5, checkpoint_every=5), checkpoint_dir=tmp_path)
    assert (tmp_path / "checkpoint.pt").exists()


def test_resume_restores_parameters_exactly(tmp_path):
    model = _model()
    train(model, _buffer(), _config(steps=5, checkpoint_every=5), checkpoint_dir=tmp_path)

    fresh = _model(seed=99)  # deliberately different initialisation
    load_checkpoint(tmp_path / "checkpoint.pt", fresh, torch.optim.Adam(fresh.parameters()))

    for (name, a), (_, b) in zip(model.named_parameters(), fresh.named_parameters(), strict=True):
        assert torch.allclose(a, b), name


def test_resume_restores_optimizer_state(tmp_path):
    """Restoring weights but not optimizer moments is a classic silent bug."""
    model = _model()
    train(model, _buffer(), _config(steps=8, checkpoint_every=8), checkpoint_dir=tmp_path)

    fresh = _model(seed=99)
    opt = torch.optim.Adam(fresh.parameters())
    state = load_checkpoint(tmp_path / "checkpoint.pt", fresh, opt)

    assert state.step == 8
    assert opt.state, "optimizer state was not restored"
    exp_avg = next(iter(opt.state.values()))["exp_avg"]
    assert torch.any(exp_avg != 0)


def test_interrupted_run_resumes_to_the_same_loss_trajectory(tmp_path):
    """Split training must match uninterrupted training step for step."""
    uninterrupted = train(_model(), _buffer(), _config(steps=12), checkpoint_dir=tmp_path / "a")

    split_dir = tmp_path / "b"
    model = _model()
    first = train(model, _buffer(), _config(steps=6, checkpoint_every=6), checkpoint_dir=split_dir)
    resumed = train(_model(seed=99), _buffer(), _config(steps=12), checkpoint_dir=split_dir)

    assert np.allclose(first.total, uninterrupted.total[:6], atol=1e-5)
    assert np.allclose(resumed.total, uninterrupted.total[6:], atol=1e-5)


def test_resume_from_empty_directory_starts_fresh(tmp_path):
    """The training script must be idempotent: fresh dir means fresh run."""
    history = train(_model(), _buffer(), _config(steps=4), checkpoint_dir=tmp_path)
    assert len(history) == 4


def test_resume_past_the_step_budget_does_no_work(tmp_path):
    train(_model(), _buffer(), _config(steps=6, checkpoint_every=6), checkpoint_dir=tmp_path)
    again = train(_model(seed=99), _buffer(), _config(steps=6), checkpoint_dir=tmp_path)
    assert len(again) == 0


def test_save_is_atomic_leaving_no_temp_file(tmp_path):
    """SLURM preempts mid-write; a partial checkpoint must never be observable."""
    model = _model()
    save_checkpoint(tmp_path / "checkpoint.pt", model, torch.optim.Adam(model.parameters()), step=3)
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "checkpoint.pt"]
    assert not leftovers, f"stray files after save: {leftovers}"


def test_failed_save_does_not_destroy_the_previous_checkpoint(tmp_path):
    """Write-to-temp-then-rename means a crash mid-save keeps the old checkpoint."""
    model = _model()
    opt = torch.optim.Adam(model.parameters())
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, opt, step=1)
    original = path.read_bytes()

    class Unpicklable:
        def __reduce__(self):
            raise RuntimeError("simulated failure mid-save")

    with pytest.raises(RuntimeError, match="simulated failure"):
        save_checkpoint(path, model, opt, step=2, extra={"bad": Unpicklable()})

    assert path.read_bytes() == original


def test_loading_a_missing_checkpoint_raises(tmp_path):
    model = _model()
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pt", model, torch.optim.Adam(model.parameters()))


def test_rejects_non_positive_steps():
    with pytest.raises(ValueError, match="steps"):
        _config(steps=0)


def test_rejects_non_positive_checkpoint_interval():
    with pytest.raises(ValueError, match="checkpoint_every"):
        _config(checkpoint_every=0)


def test_batch_tensors_follow_the_model_device(tmp_path):
    """train() must build batches on the model's device, not always CPU.

    This is the cpu-vs-cuda bug that only surfaced on the cluster: the gate
    script moves the model to CUDA, and CPU batch tensors then fail the first
    matmul. On a CPU-only box both devices are 'cpu', so the assertion checks
    the invariant (input device == parameter device) rather than a literal.
    """
    seen: list[torch.device] = []
    model = _model()
    real_loss = model.loss

    def spy(obs, act, tgt):
        seen.append(obs.device)
        return real_loss(obs, act, tgt)

    model.loss = spy  # type: ignore[method-assign]
    train(model, _buffer(), _config(steps=2), checkpoint_dir=tmp_path)

    param_device = next(model.parameters()).device
    assert seen and all(d == param_device for d in seen)


def test_integer_observations_transfer_without_a_host_side_float_cast(tmp_path):
    """uint8 frames should reach the device as uint8, then normalise on it.

    Not an OOM fix -- a batch is only 32x25x12288 -- but it is 4x less host-to-
    device bandwidth on every one of 5000 steps, and it is what makes the uint8
    replay buffer pay off past the point of merely fitting in host memory.
    """
    seen: list[torch.dtype] = []
    model = _model()
    real_loss = model.loss

    def spy(obs, act, tgt):
        seen.append(obs.dtype)
        return real_loss(obs.float(), act, tgt.float())

    model.loss = spy  # type: ignore[method-assign]
    train(model, _buffer(dtype=np.uint8), _config(steps=2), checkpoint_dir=tmp_path)

    assert seen and all(d == torch.uint8 for d in seen)


def test_floating_observations_are_still_cast_to_float32(tmp_path):
    """The DMC arm's buffers are float64. Passing those through unchanged would
    give float64 tensors against float32 parameters -- a dtype mismatch, and
    slower where it does work. Only integer buffers skip the cast."""
    seen: list[torch.dtype] = []
    model = _model()
    real_loss = model.loss

    def spy(obs, act, tgt):
        seen.append(obs.dtype)
        return real_loss(obs, act, tgt)

    model.loss = spy  # type: ignore[method-assign]
    train(model, _buffer(dtype=np.float64), _config(steps=2), checkpoint_dir=tmp_path)

    assert seen and all(d == torch.float32 for d in seen)


def test_history_records_the_loss_split(tmp_path):
    """Both terms are computed anyway; recording only the total hid the KL floor."""
    history = train(_model(), _buffer(), _config(steps=5), checkpoint_dir=tmp_path)
    assert len(history.reconstruction) == 5
    assert len(history.kl) == 5
    for total, recon, kl in zip(history.total, history.reconstruction, history.kl, strict=True):
        assert total == pytest.approx(recon + kl, rel=1e-5)


def test_summarise_warns_when_the_kl_is_pinned():
    """A motionless KL means free_nats is above what the task needs.

    cartpole/swingup trained with recon ~0.08 against a 1.0-nat floor: the term
    was constant, its gradient zero, the prior never trained, and all five
    members collapsed onto the same solution.
    """
    pinned = TrainHistory(total=[1.08] * 60, reconstruction=[0.08] * 60, kl=[1.0] * 60)
    assert "frozen at 1.0000" in pinned.summarise()
    assert "resting on the free_nats floor 1" in pinned.summarise(free_nats=1.0)


def test_summarise_catches_a_kl_hovering_just_above_the_floor():
    """The real signature. A clamped KL jitters; it is never perfectly still.

    Measured on a pendulum smoke run: free_nats=0.1 with the KL settling to
    0.1003. Testing only for a motionless series missed it entirely.
    """
    rng = np.random.default_rng(0)
    kl = [0.1 + abs(float(rng.normal(scale=3e-4))) for _ in range(60)]
    hovering = TrainHistory(total=[0.13] * 60, reconstruction=[0.03] * 60, kl=kl)
    assert "resting on the free_nats floor" in hovering.summarise(free_nats=0.1)


def test_summarise_is_quiet_when_the_kl_clears_the_floor():
    kl = [1.0 - 0.005 * i for i in range(60)]
    healthy = TrainHistory(total=[2.0] * 60, reconstruction=[1.0] * 60, kl=kl)
    assert "WARNING" not in healthy.summarise(free_nats=0.1)


def test_summarise_is_quiet_when_the_kl_is_training():
    moving = TrainHistory(
        total=[3.0 - 0.01 * i for i in range(60)],
        reconstruction=[2.0 - 0.005 * i for i in range(60)],
        kl=[1.0 - 0.005 * i for i in range(60)],
    )
    assert "WARNING" not in moving.summarise()


def test_summarise_reports_all_three_terms():
    history = TrainHistory(total=[2.0, 1.0], reconstruction=[1.5, 0.6], kl=[0.5, 0.4])
    text = history.summarise()
    assert "loss" in text and "recon" in text and "kl" in text


def test_summarise_handles_a_run_that_did_no_work():
    assert TrainHistory([], [], []).summarise() == "no steps executed"
