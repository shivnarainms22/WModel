#!/usr/bin/env python
"""Phase 1 validation gate.

Trains an RSSM ensemble, generates paired real-vs-imagined rollouts, and scores
every detector across the full threshold and lead-time sweep.

**Gate criterion:** ensemble disagreement clears AUROC 0.65 by default at some
lead time and `tau` -- judged on the lower confidence bound, not the point
estimate, because the sweep reports ~40 cells and taking the best of them
otherwise selects whichever rests on the fewest positives.

**What this deliberately does not assert:** that the ensemble beats the trivial
baselines, or its own cost-matched control. That is the research question.
Encoding the hoped-for answer as a passing condition would assume the
conclusion — the gate only checks that the harness recovers a non-trivial
signal where published work found one.

**How to read the table.** `step_index` is the clock alone and must measure
0.5000; anything else means the evaluation is confounded and no other row can
be trusted. `sampled_disagreement` is the ensemble's matched-cost control --
one model rolled the same number of times under different noise. If it scores
alike, the ensemble's extra training bought nothing that sampling did not.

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
from wmfd.detectors.ensemble import (
    EnsembleDisagreementDetector,
    SampledDisagreementDetector,
)
from wmfd.detectors.precomputed import PrecomputedDetector
from wmfd.detectors.trivial import (
    LatentDriftDetector,
    MotionEnergyDetector,
    ReconstructionErrorDetector,
    StepIndexDetector,
)
from wmfd.eval.gate import evaluate_gate
from wmfd.eval.harness import (
    derive_taus,
    describe_divergence,
    evaluate_detectors,
    format_results,
)
from wmfd.models.bridge import TorchWorldModel
from wmfd.models.rssm import RSSM, RSSMConfig
from wmfd.models.train import TrainConfig, train
from wmfd.rollout.paired import paired_rollout
from wmfd.rollout.persist import save_traces

LEAD_TIMES = [1, 5, 10, 25]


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
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="replication seed; varies training data and every member's init",
    )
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

    # A replication varies the training data as well as the initialisation --
    # both are sources of run-to-run variance, and reporting robustness against
    # only one of them would overstate it. Evaluation seeds are deliberately NOT
    # varied (see below), so replications stay paired on identical scenarios.
    print(f"collecting {args.train_trajectories} trajectories (seed {args.seed})...")
    buffer = collect_trajectories(
        env_factory,
        n_trajectories=args.train_trajectories,
        horizon=args.train_horizon,
        seed=args.seed,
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
        # Distinct across every (replication, member) pair, so no two members
        # anywhere in the sweep share an initialisation or a batch order.
        member_seed = args.seed * args.members + member
        print(f"training member {member + 1}/{args.members} (seed {member_seed})...")
        torch.manual_seed(member_seed)
        model = RSSM(config).to(args.device)
        history = train(
            model,
            buffer,
            TrainConfig(
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                learning_rate=args.learning_rate,
                seed=member_seed,
                checkpoint_every=max(1, args.steps // 10),
            ),
            checkpoint_dir=args.out / f"member_{member}",
        )
        print("  " + history.summarise(free_nats=args.free_nats))
        members.append(TorchWorldModel(model, device=args.device))

    # Evaluation seeds are fixed at range(eval_rollouts) across replications on
    # purpose: every seed then faces the identical set of scenarios, so a
    # difference between replications is a difference in the models rather than
    # in what they were asked about.
    print(f"generating {args.eval_rollouts} paired rollouts...")
    traces = [
        paired_rollout(env_factory(), members[0], horizon=args.eval_horizon, seed=rollout)
        for rollout in range(args.eval_rollouts)
    ]

    # Ensemble disagreement rolls every member on the same action sequence, so
    # it cannot score a finished trace. It is computed up front and injected
    # through the precomputed adapter.
    print("computing ensemble disagreement...")
    ensemble = EnsembleDisagreementDetector(members, env_factory=env_factory)
    ensemble_scores = [
        ensemble.score_from_seed(seed=rollout, horizon=args.eval_horizon)
        for rollout in range(args.eval_rollouts)
    ]

    # The cost-matched control: one model rolled `members` times under differing
    # noise, for exactly the ensemble's budget. Computed here rather than added
    # later because, like the ensemble, it needs the trained models and cannot
    # be recovered from a saved trace.
    print(f"computing sampled disagreement ({args.members} samples, one model)...")
    sampled = SampledDisagreementDetector(
        members[0], n_samples=args.members, env_factory=env_factory
    )
    sampled_scores = [
        sampled.score_from_seed(seed=rollout, horizon=args.eval_horizon)
        for rollout in range(args.eval_rollouts)
    ]

    # Every member now draws the same seeded noise, so the ensemble spread is
    # model disagreement alone. Near zero means the members learned the same
    # function and the detector has nothing to report at any threshold -- worth
    # seeing directly rather than inferring from an AUROC near chance. Read the
    # two magnitudes together: an ensemble spread at or below the sampling
    # spread means five trained models bought nothing over one sampled five times.
    for label, scores in (("ensemble", ensemble_scores), ("sampled ", sampled_scores)):
        pooled = np.concatenate(scores)
        print(
            f"  {label} disagreement magnitude: mean={pooled.mean():.6f} "
            f"p50={np.percentile(pooled, 50):.6f} max={pooled.max():.6f}"
        )

    detectors = [
        StepIndexDetector(),
        MotionEnergyDetector(),
        LatentDriftDetector(),
        ReconstructionErrorDetector(),
        PrecomputedDetector(ensemble.name, ensemble.relative_cost, traces, ensemble_scores),
        PrecomputedDetector(sampled.name, sampled.relative_cost, traces, sampled_scores),
    ]

    print("\n" + describe_divergence(traces))
    taus = args.taus if args.taus else derive_taus(traces)
    print("tau sweep: " + ", ".join(f"{t:.4f}" for t in taus))

    results = evaluate_detectors(traces, detectors, taus=taus, lead_times=LEAD_TIMES, persistence=2)
    table = format_results(results)
    print("\n" + table)

    # Provenance travels with the numbers. results.json used to hold the table
    # and nothing else, so confirming which free_nats produced a run meant
    # inferring it from the loss afterwards.
    provenance = {
        "env": args.env,
        "seed": args.seed,
        # Only meaningful for dmc; recording the unused argparse defaults would
        # label a pendulum run "cartpole/swingup".
        **({"domain": args.domain, "task": args.task} if args.env == "dmc" else {}),
        "members": args.members,
        "steps": args.steps,
        "free_nats": args.free_nats,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "deter_dim": args.deter_dim,
        "stoch_dim": args.stoch_dim,
        "hidden_dim": args.hidden_dim,
        "eval_rollouts": args.eval_rollouts,
        "eval_horizon": args.eval_horizon,
        "train_trajectories": args.train_trajectories,
        "train_horizon": args.train_horizon,
        "gate_auroc": args.gate_auroc,
        "taus": [float(t) for t in taus],
    }

    (args.out / "results.txt").write_text(table, encoding="utf-8")
    (args.out / "results.json").write_text(
        json.dumps({"provenance": provenance, "results": [r.__dict__ for r in results]}, indent=2),
        encoding="utf-8",
    )

    # Keeping the rollouts makes any later change to a metric, threshold, or
    # lead time a CPU rescore instead of another round of cluster jobs. The
    # ensemble scores must ride along: they cannot be recomputed from a trace.
    save_traces(
        args.out / "traces.npz",
        traces,
        precomputed_scores={
            ensemble.name: ensemble_scores,
            sampled.name: sampled_scores,
        },
        metadata=provenance,
    )
    print(f"\nwrote traces to {args.out / 'traces.npz'} (rescore with scripts/rescore.py)")

    verdict = evaluate_gate(results, detector=ensemble.name, threshold=args.gate_auroc)
    print("\n" + verdict.describe())
    if not verdict.passed:
        print(
            "A failure here is the harness or the training, not a finding. "
            "Check the reconstruction/KL split and the disagreement magnitude "
            "above before touching any threshold."
        )
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    sys.exit(main())
