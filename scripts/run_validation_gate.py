#!/usr/bin/env python
"""Phase 1 validation gate.

Trains an RSSM ensemble, generates paired real-vs-imagined rollouts, and scores
every detector across the full threshold and lead-time sweep.

**Gate criterion:** ensemble disagreement reaches AUROC clearly above chance
(default > 0.65) at some lead time, for at least one `tau` in the sweep.

**What this deliberately does not assert:** that the ensemble beats the trivial
baselines. That is the research question. Encoding the hoped-for answer as a
passing condition would assume the conclusion — the gate only checks that the
harness recovers a non-trivial signal where published work found one.

Usage:
    python scripts/run_validation_gate.py --env pendulum --members 5
    python scripts/run_validation_gate.py --env dmc --domain cartpole --task swingup
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from wmfd.data.collect import collect_trajectories
from wmfd.detectors.ensemble import EnsembleDisagreementDetector
from wmfd.detectors.precomputed import PrecomputedDetector
from wmfd.detectors.trivial import (
    LatentDriftDetector,
    MotionEnergyDetector,
    ReconstructionErrorDetector,
    StepIndexDetector,
)
from wmfd.eval.harness import evaluate_detectors, format_results
from wmfd.models.bridge import TorchWorldModel
from wmfd.models.rssm import RSSM, RSSMConfig
from wmfd.models.train import TrainConfig, train
from wmfd.rollout.paired import paired_rollout

LEAD_TIMES = [1, 5, 10, 25]

# Percentiles of the observed divergence distribution, used to derive the tau
# sweep. A hardcoded list cannot work: the usable band is narrow and depends on
# how well the model actually trained. Too low and onset fires on step 0,
# leaving no pre-onset window to predict in; too high and nothing ever diverges,
# so every AUROC is NaN. The smoke run showed both failure modes inside one
# fixed list. Deriving thresholds from the data keeps the sweep centred on the
# band where the question is answerable.
TAU_PERCENTILES = [50, 75, 90, 95, 99]


def derive_taus(traces) -> list[float]:
    """Thresholds at fixed percentiles of pooled per-step divergence."""
    pooled = np.concatenate([t.divergence for t in traces])
    return [float(np.percentile(pooled, p)) for p in TAU_PERCENTILES]


def describe_divergence(traces) -> str:
    pooled = np.concatenate([t.divergence for t in traces])
    quantiles = np.percentile(pooled, [0, 25, 50, 75, 90, 95, 99, 100])
    labels = ["min", "p25", "p50", "p75", "p90", "p95", "p99", "max"]
    return "divergence: " + "  ".join(
        f"{name}={value:.4f}" for name, value in zip(labels, quantiles, strict=True)
    )


def check_data_arithmetic(args, *, max_epochs: float = 20.0) -> None:
    """Fail loudly when training would loop over the buffer too many times.

    A replay buffer that wraps produces no warning at all. TinyLM trained for
    four days on 1B tokens repeated 21x while its config claimed 20B unique —
    caught only because someone asked. This is that check, in code, so it cannot
    be skipped.
    """
    available = args.train_trajectories * args.train_horizon
    consumed = args.steps * args.batch_size * args.seq_len
    epochs = consumed / available

    print(
        f"data: {available:,} transitions available, {consumed:,} consumed "
        f"per member ({epochs:.1f} epochs)"
    )

    if args.train_horizon < args.seq_len:
        raise SystemExit(
            f"train_horizon ({args.train_horizon}) < seq_len ({args.seq_len}): "
            "no trajectory is long enough to sample from"
        )
    if epochs > max_epochs:
        raise SystemExit(
            f"training would pass over the buffer {epochs:.1f}x, above the "
            f"{max_epochs:.0f}x limit. Collect more trajectories, shorten "
            f"training, or pass --max-epochs to override deliberately."
        )


def build_env_factory(args):
    if args.env == "pendulum":
        from wmfd.envs.mujoco_env import PENDULUM_XML, MujocoEnvAdapter

        return lambda: MujocoEnvAdapter(PENDULUM_XML)

    from wmfd.envs.dmc_env import DMCEnvAdapter

    return lambda: DMCEnvAdapter(args.domain, args.task)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=["pendulum", "dmc"], default="pendulum")
    parser.add_argument("--domain", default="cartpole")
    parser.add_argument("--task", default="swingup")
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--train-trajectories", type=int, default=2000)
    parser.add_argument("--train-horizon", type=int, default=500)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--free-nats", type=float, default=1.0)
    # Defaults are cluster-sized. Smoke runs on a CPU laptop should shrink these
    # aggressively — rollout generation dominates wall-clock and scales with them.
    parser.add_argument("--deter-dim", type=int, default=200)
    parser.add_argument("--stoch-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=200)
    parser.add_argument("--eval-rollouts", type=int, default=1000)
    parser.add_argument("--eval-horizon", type=int, default=50)
    parser.add_argument("--gate-auroc", type=float, default=0.65)
    parser.add_argument(
        "--max-epochs",
        type=float,
        default=20.0,
        help="fail if training would pass over the replay buffer more times",
    )
    parser.add_argument(
        "--taus",
        type=float,
        nargs="+",
        default=None,
        help="explicit divergence thresholds; defaults to percentiles of the data",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/validation_gate"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    check_data_arithmetic(args, max_epochs=args.max_epochs)

    args.out.mkdir(parents=True, exist_ok=True)
    env_factory = build_env_factory(args)
    probe = env_factory()
    print(f"env={args.env} state_dim={probe.state_dim} action_dim={probe.action_dim}")

    print(f"collecting {args.train_trajectories} trajectories...")
    buffer = collect_trajectories(
        env_factory,
        n_trajectories=args.train_trajectories,
        horizon=args.train_horizon,
        seed=0,
    )

    config = RSSMConfig(
        state_dim=probe.state_dim,
        action_dim=probe.action_dim,
        deter_dim=args.deter_dim,
        stoch_dim=args.stoch_dim,
        hidden_dim=args.hidden_dim,
        free_nats=args.free_nats,
    )

    members = []
    for member in range(args.members):
        print(f"training member {member + 1}/{args.members}...")
        torch.manual_seed(member)
        model = RSSM(config).to(args.device)
        history = train(
            model,
            buffer,
            TrainConfig(
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                learning_rate=args.learning_rate,
                seed=member,
                checkpoint_every=max(1, args.steps // 10),
            ),
            checkpoint_dir=args.out / f"member_{member}",
        )
        if history:
            print(f"  loss {history[0]:.4f} -> {np.mean(history[-50:]):.4f}")
        members.append(TorchWorldModel(model, device=args.device))

    print(f"generating {args.eval_rollouts} paired rollouts...")
    traces = [
        paired_rollout(env_factory(), members[0], horizon=args.eval_horizon, seed=seed)
        for seed in range(args.eval_rollouts)
    ]

    # Ensemble disagreement rolls every member on the same action sequence, so
    # it cannot score a finished trace. It is computed up front and injected
    # through the precomputed adapter.
    print("computing ensemble disagreement...")
    ensemble = EnsembleDisagreementDetector(members, env_factory=env_factory)
    ensemble_scores = [
        ensemble.score_from_seed(seed=seed, horizon=args.eval_horizon)
        for seed in range(args.eval_rollouts)
    ]

    detectors = [
        StepIndexDetector(),
        MotionEnergyDetector(),
        LatentDriftDetector(),
        ReconstructionErrorDetector(),
        PrecomputedDetector(
            ensemble.name, ensemble.relative_cost, traces, ensemble_scores
        ),
    ]

    print("\n" + describe_divergence(traces))
    taus = args.taus if args.taus else derive_taus(traces)
    print("tau sweep: " + ", ".join(f"{t:.4f}" for t in taus))

    results = evaluate_detectors(
        traces, detectors, taus=taus, lead_times=LEAD_TIMES, persistence=2
    )
    table = format_results(results)
    print("\n" + table)

    (args.out / "results.txt").write_text(table, encoding="utf-8")
    (args.out / "results.json").write_text(
        json.dumps([r.__dict__ for r in results], indent=2), encoding="utf-8"
    )

    ensemble_rows = [
        r for r in results if r.detector == "ensemble_disagreement" and not np.isnan(r.auroc)
    ]
    best = max((r.auroc for r in ensemble_rows), default=float("nan"))
    passed = bool(ensemble_rows) and best > args.gate_auroc

    print(f"\nbest ensemble AUROC: {best:.4f} (gate: > {args.gate_auroc})")
    print("GATE PASSED" if passed else "GATE FAILED")
    if not passed:
        print(
            "A failure here is the harness or the training, not a finding. "
            "Check held-out reconstruction loss before touching any threshold."
        )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
