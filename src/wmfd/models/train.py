"""Training loop for world models, built to survive SLURM preemption.

Two properties are load-bearing and both are pinned by tests:

  - **Atomic checkpoints.** Writes go to a temporary file and are renamed into
    place. A job killed mid-write leaves the previous checkpoint intact rather
    than a truncated file that fails to load hours later.
  - **Exact resume.** Model weights, optimizer moments, and RNG state are all
    restored, so a run split across two jobs reproduces the loss trajectory of
    an uninterrupted one. Restoring weights but not optimizer moments is a
    classic silent bug: training appears to continue but Adam's second-moment
    estimates restart from zero, quietly wrecking the first hundred steps.

Hyperparameters are not prescribed here. They belong in a config tuned against
held-out reconstruction loss, not in library code.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wmfd.data.replay import ReplayBuffer
from wmfd.models.rssm import RSSM

CHECKPOINT_NAME = "checkpoint.pt"


@dataclass(frozen=True)
class TrainHistory:
    """Per-step losses, kept split rather than summed.

    Only the total used to be recorded, which made a pinned KL floor invisible:
    diagnosing one meant inferring the split from the total after the fact, and
    confirming a `free_nats` override meant reasoning about whether the total
    could have fallen below the old floor. Both terms are computed anyway.
    """

    total: list[float]
    reconstruction: list[float]
    kl: list[float]

    def __len__(self) -> int:
        return len(self.total)

    def summarise(self, *, tail: int = 50, free_nats: float | None = None) -> str:
        """First and final losses, with the KL floor called out when it bites.

        Pass `free_nats` to make the floor check exact. A clamped KL does not
        sit perfectly still -- it hovers a hair above the floor -- so testing
        for a motionless series alone misses it.
        """
        if not self.total:
            return "no steps executed"

        def ends(values: list[float]) -> str:
            return f"{values[0]:.4f} -> {float(np.mean(values[-tail:])):.4f}"

        line = f"loss {ends(self.total)} | recon {ends(self.reconstruction)} | kl {ends(self.kl)}"

        # A KL resting on the floor is the signature of free_nats set above what
        # the task needs: the term is constant in the region that matters, its
        # gradient is zero, and the prior never trains. Every ensemble member
        # then collapses onto the same solution and their disagreement carries
        # nothing -- which is how cartpole came back at exactly chance.
        recent = self.kl[-tail:]
        if not recent:
            return line
        settled = float(np.mean(recent))
        if free_nats is not None and free_nats > 0 and settled <= free_nats * 1.01:
            line += (
                f"  [WARNING: kl {settled:.4f} is resting on the free_nats floor "
                f"{free_nats:g}; the prior is not training]"
            )
        elif len(recent) > 1 and float(np.ptp(recent)) < 1e-6:
            line += f"  [WARNING: kl frozen at {settled:.4f}; the prior is not training]"
        return line


@dataclass(frozen=True)
class TrainConfig:
    """Training schedule. Sizes belong to the caller, not to this module."""

    steps: int
    batch_size: int
    seq_len: int
    learning_rate: float
    seed: int = 0
    checkpoint_every: int = 100
    grad_clip: float = 100.0

    def __post_init__(self) -> None:
        positive = {
            "steps": self.steps,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "checkpoint_every": self.checkpoint_every,
        }
        bad = [name for name, value in positive.items() if value < 1]
        if bad:
            raise ValueError(f"{', '.join(bad)} must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")


@dataclass
class TrainState:
    """What must be restored for a resumed run to be indistinguishable."""

    step: int
    extra: dict[str, Any] = field(default_factory=dict)


def save_checkpoint(
    path: Path,
    model: RSSM,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    extra: dict[str, Any] | None = None,
) -> None:
    """Write a checkpoint atomically.

    Serialisation happens to a temporary file in the same directory, then an
    atomic rename replaces the target. If serialisation raises, the temporary
    file is removed and any existing checkpoint is untouched.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "extra": extra or {},
    }
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_checkpoint(path: Path, model: RSSM, optimizer: torch.optim.Optimizer) -> TrainState:
    """Restore weights, optimizer moments, and RNG state in place."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {path}")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng"])
    return TrainState(step=int(payload["step"]), extra=dict(payload.get("extra", {})))


def _to_device(array: np.ndarray, device: torch.device) -> torch.Tensor:
    """Move observations to `device`, casting floats to float32 and integers not at all.

    Pixel buffers hold `uint8` frames, and transferring them as uint8 is a quarter
    of the host-to-device bandwidth on every step; the pixel encoder normalises
    them once they arrive. Floating buffers must still be cast, because the DMC
    arm's are float64 and float64 tensors against float32 parameters is a dtype
    mismatch where it is not merely slower.
    """
    if np.issubdtype(array.dtype, np.integer):
        return torch.as_tensor(array, device=device)
    return torch.as_tensor(array, dtype=torch.float32, device=device)


def train(
    model: RSSM,
    buffer: ReplayBuffer,
    config: TrainConfig,
    *,
    checkpoint_dir: Path,
) -> TrainHistory:
    """Train `model`, resuming from `checkpoint_dir` if a checkpoint is present.

    Idempotent by design: pointed at an existing checkpoint it resumes, pointed
    at an empty directory it starts fresh, and pointed at a finished run it does
    nothing. That is what makes a requeued SLURM job safe to launch blindly.

    Returns the per-step losses for the steps executed by *this* call — an empty
    list when the run was already complete.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_path = checkpoint_dir / CHECKPOINT_NAME

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    start_step = 0
    if checkpoint_path.exists():
        start_step = load_checkpoint(checkpoint_path, model, optimizer).step
    else:
        torch.manual_seed(config.seed)

    history = TrainHistory([], [], [])
    model.train()

    # Follow the model onto its device. The caller may have moved it to CUDA;
    # batch tensors are built on CPU and must land on the same device or the
    # first matmul fails with a cpu-vs-cuda mismatch.
    device = next(model.parameters()).device

    for step in range(start_step, config.steps):
        # Deriving the batch seed from the step keeps data order identical
        # across a resume, which the trajectory-equality test depends on.
        batch = buffer.sample(
            batch_size=config.batch_size,
            seq_len=config.seq_len,
            seed=config.seed + step,
        )
        observations = _to_device(batch.observations, device)
        actions = torch.as_tensor(batch.actions, dtype=torch.float32, device=device)
        targets = _to_device(batch.next_observations, device)

        optimizer.zero_grad()
        losses = model.loss(observations, actions, targets)
        losses.total.backward()  # type: ignore[no-untyped-call]  # torch stubs
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        history.total.append(float(losses.total.item()))
        history.reconstruction.append(float(losses.reconstruction.item()))
        history.kl.append(float(losses.kl.item()))

        completed = step + 1
        if completed % config.checkpoint_every == 0 or completed == config.steps:
            save_checkpoint(checkpoint_path, model, optimizer, step=completed)

    return history
