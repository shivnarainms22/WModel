#!/usr/bin/env python
"""One ViZDoom scenario, one seed: train a pixel world model and score detectors.

Mirrors `run_validation_gate.py`, with three deliberate differences.

**One model, not five.** The ensemble is cut on evidence rather than budget: at
the DMC arm's reference cells it costs 193x its own cost-matched control in
attributable terms and cannot pay for itself below ~192,000 monitored rollouts.
Dropping it is what makes this arm affordable, and it takes the sampling control
with it -- with no ensemble there is nothing left for that control to control.

**`1 - SSIM` is the divergence label.** `paired_rollout` compares the real
observation to the imagined one, which for DMC state vectors was a
privileged-state label by coincidence. On frames the default would be per-pixel
L2, which the design doc rules out. Passing `divergence_fn` explicitly is not
optional here.

**Learning is verified before any detector number is printed.** A pixel model that
underfits produces detectors that all fail, and that failure is indistinguishable
from a finding unless the training is checked first. The check is a null: the
model must beat predicting the mean frame.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from wmfd.data.collect import collect_trajectories
from wmfd.detectors.conformal import ConformalLatentDetector
from wmfd.detectors.trivial import (
    LatentDriftDetector,
    MotionEnergyDetector,
    ReconstructionErrorDetector,
    StepIndexDetector,
)
from wmfd.divergence.metrics import ssim_distance
from wmfd.eval.diagnostics import spread_ratio
from wmfd.eval.harness import (
    LEAD_TIMES,
    derive_taus,
    describe_divergence,
    evaluate_detectors,
    format_results,
)
from wmfd.models.bridge import TorchWorldModel
from wmfd.models.pixel import build_pixel_rssm
from wmfd.models.train import TrainConfig, train
from wmfd.rollout.paired import paired_rollout
from wmfd.rollout.persist import save_traces

SCENARIOS = ("basic", "defend_the_center", "my_way_home")


def check_data_arithmetic(args, *, max_epochs: float = 20.0) -> None:
    """Fail loudly when training would loop over the buffer too many times.

    A replay buffer that wraps produces no warning at all. TinyLM trained four
    days on 1B tokens repeated 21x while its config claimed 20B. Pixel frames make
    this tighter, not looser: 2000x400 is 9.8 GB as uint8 and only 5 epochs, and
    the cheaper configs that fit more comfortably in memory are exactly the ones
    that repeat the data.
    """
    available = args.train_trajectories * args.train_horizon
    consumed = args.steps * args.batch_size * args.seq_len
    epochs = consumed / available
    frame_gb = available * 64 * 64 * 3 / 1e9

    print(
        f"data: {available:,} transitions available ({frame_gb:.1f} GB as uint8), "
        f"{consumed:,} consumed ({epochs:.1f} epochs)"
    )
    if args.train_horizon < args.seq_len:
        raise SystemExit(
            f"train_horizon ({args.train_horizon}) < seq_len ({args.seq_len}): "
            "no trajectory is long enough to sample from"
        )
    if epochs > max_epochs:
        raise SystemExit(
            f"training would pass over the buffer {epochs:.1f}x, above the "
            f"{max_epochs:.0f}x limit. Collect more trajectories or shorten training."
        )


def held_out_reconstruction(model, buffer, *, batch_size: int, seq_len: int, batches: int = 8):
    """Model reconstruction error on unseen data, against a mean-frame baseline.

    The baseline is the point. A reconstruction number alone says nothing -- it
    has no scale, and a model that has collapsed to predicting a constant still
    reports a finite loss. Predicting the dataset mean frame is what a model that
    learned nothing would do, so beating it is the weakest claim worth making, and
    failing to beat it means every detector result below is measuring an untrained
    model rather than a detector.
    """
    from wmfd.models.conv import normalise_frames

    model.eval()
    model_errors: list[float] = []
    baseline_errors: list[float] = []
    with torch.no_grad():
        for i in range(batches):
            batch = buffer.sample(batch_size=batch_size, seq_len=seq_len, seed=10_000 + i)
            observations = torch.as_tensor(batch.observations)
            actions = torch.as_tensor(batch.actions, dtype=torch.float32)
            targets = normalise_frames(torch.as_tensor(batch.next_observations))

            latents = model.observe(observations, actions)
            predicted = model.decode(latents)
            model_errors.append(float(torch.mean((predicted - targets) ** 2)))

            mean_frame = targets.mean(dim=(0, 1), keepdim=True)
            baseline_errors.append(float(torch.mean((mean_frame - targets) ** 2)))
    model.train()
    return float(np.mean(model_errors)), float(np.mean(baseline_errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="basic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-trajectories", type=int, default=2000)
    parser.add_argument("--train-horizon", type=int, default=400)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--free-nats", type=float, default=1.0)
    parser.add_argument("--deter-dim", type=int, default=200)
    parser.add_argument("--stoch-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=200)
    parser.add_argument("--eval-rollouts", type=int, default=1000)
    parser.add_argument("--eval-horizon", type=int, default=50)
    parser.add_argument("--max-epochs", type=float, default=20.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    check_data_arithmetic(args, max_epochs=args.max_epochs)

    from wmfd.envs.vizdoom_env import VizdoomEnvAdapter

    def env_factory():
        return VizdoomEnvAdapter(args.scenario)

    probe = env_factory()
    action_dim = probe.action_dim
    print(f"scenario={args.scenario} action_dim={action_dim} obs=64x64x3 uint8")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"collecting {args.train_trajectories} trajectories (seed {args.seed})...")
    buffer = collect_trajectories(
        env_factory,
        n_trajectories=args.train_trajectories,
        horizon=args.train_horizon,
        seed=args.seed,
    )

    torch.manual_seed(args.seed)
    model = build_pixel_rssm(
        action_dim=action_dim,
        deter_dim=args.deter_dim,
        stoch_dim=args.stoch_dim,
        hidden_dim=args.hidden_dim,
        free_nats=args.free_nats,
    ).to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    print("training...")
    history = train(
        model,
        buffer,
        TrainConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            learning_rate=args.learning_rate,
            seed=args.seed,
            checkpoint_every=max(1, args.steps // 10),
        ),
        checkpoint_dir=args.out / "model",
    )
    # summarise(), not a hand-rolled print: it warns when the KL rests on the
    # free-nats floor. That warning is the signature of the failure that cost
    # this arm its first three runs -- kl pinned at exactly 1.0000 for 5000
    # steps, no gradient from the floor, posterior collapsed onto the prior --
    # and it was already implemented and already called by the DMC script.
    print("  " + history.summarise(free_nats=args.free_nats))

    # ---- the training gate, before any detector number is read ----
    held_out = collect_trajectories(
        env_factory,
        n_trajectories=max(8, args.train_trajectories // 20),
        horizon=args.train_horizon,
        seed=args.seed + 9_000,
    )
    model_mse, baseline_mse = held_out_reconstruction(
        model.cpu(), held_out, batch_size=args.batch_size, seq_len=args.seq_len
    )
    model.to(device)
    learned = model_mse < baseline_mse
    print(
        f"\nheld-out reconstruction MSE: model={model_mse:.6f} "
        f"mean-frame baseline={baseline_mse:.6f} "
        f"({baseline_mse / model_mse:.2f}x better)"
        if model_mse > 0
        else ""
    )
    if not learned:
        print(
            "TRAINING GATE FAILED: the model does not beat predicting the mean frame.\n"
            "Every detector number below would be measuring an untrained model, not a\n"
            "detector. Fix training before reading any of it.",
            file=sys.stderr,
        )

    # ---- rollouts ----
    print(f"\ngenerating {args.eval_rollouts} paired rollouts...")
    bridged = TorchWorldModel(model, device=device)
    traces = [
        paired_rollout(
            env_factory(),
            bridged,
            horizon=args.eval_horizon,
            seed=args.seed * 100_000 + i,
            model_seed=args.seed * 100_000 + i,
            divergence_fn=ssim_distance,
        )
        for i in range(args.eval_rollouts)
    ]

    # float32, not float64. At 1000 rollouts x 50 steps x 12288 these arrays are
    # 2.5 GB each in single precision and 5 GB in double, and both are live at
    # once alongside a 9.8 GB replay buffer. A standard deviation does not need
    # the extra precision; the node does need the memory.
    imagined = np.stack([t.imagined_states for t in traces]).astype(np.float32)
    real = np.stack([t.real_states for t in traces]).astype(np.float32)
    ratio = spread_ratio(imagined, real)
    del imagined, real
    print(f"\nspread ratio (imagined/real across rollouts): {ratio:.3f}")
    print("  the arm's primary outcome measure; predicted before training, see the spec")

    print("\n" + describe_divergence(traces))
    taus = derive_taus(traces)
    print("tau sweep: " + ", ".join(f"{t:.4f}" for t in taus))

    detectors = [
        StepIndexDetector(),
        MotionEnergyDetector(),
        LatentDriftDetector(),
        ReconstructionErrorDetector(),
        ConformalLatentDetector(traces),
    ]
    results = evaluate_detectors(traces, detectors, taus=taus, lead_times=LEAD_TIMES, persistence=2)
    table = format_results(results)
    print("\n" + table)

    provenance = {
        "env": "vizdoom",
        "domain": "vizdoom",
        "task": args.scenario,
        "scenario": args.scenario,
        "seed": args.seed,
        "members": 1,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "learning_rate": args.learning_rate,
        "free_nats": args.free_nats,
        "deter_dim": args.deter_dim,
        "stoch_dim": args.stoch_dim,
        "hidden_dim": args.hidden_dim,
        "eval_rollouts": args.eval_rollouts,
        "eval_horizon": args.eval_horizon,
        "train_trajectories": args.train_trajectories,
        "train_horizon": args.train_horizon,
        "divergence_metric": "1-ssim",
        "spread_ratio": ratio,
        "held_out_mse": model_mse,
        "mean_frame_mse": baseline_mse,
        "training_gate_passed": bool(learned),
        "taus": [float(t) for t in taus],
    }

    (args.out / "results.txt").write_text(table, encoding="utf-8")
    (args.out / "results.json").write_text(
        json.dumps({"provenance": provenance, "results": [r.__dict__ for r in results]}, indent=2),
        encoding="utf-8",
    )
    save_traces(args.out / "traces.npz", traces, metadata=provenance)
    print(f"\nwrote results and traces to {args.out}")

    # A run whose model never learned is not a usable result, and exiting 0 would
    # let a chained submission treat it as one.
    return 0 if learned else 1


if __name__ == "__main__":
    sys.exit(main())
