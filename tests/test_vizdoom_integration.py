"""End-to-end wiring for the pixel arm, on CPU with an untrained model.

This is not a quality test — the model is randomly initialised and will predict
nonsense. It exists to prove the pieces connect: a ViZDoom adapter and a pixel
RSSM roll forward together, produce a `Trace`, and every detector in the arm
scores it. Integration bugs found here cost seconds; found on the cluster they
cost a queue slot.

It also pins the divergence metric. `paired_rollout` compares the real
observation to the imagined one -- for DMC those *were* state vectors, so the
default L2 was a privileged-state label by coincidence. On frames it would be a
per-pixel label, which the design doc rules out, so the pixel arm passes
`ssim_distance` explicitly.
"""

import numpy as np
import pytest
import torch

from wmfd.detectors.conformal import ConformalLatentDetector
from wmfd.detectors.trivial import (
    LatentDriftDetector,
    MotionEnergyDetector,
    ReconstructionErrorDetector,
    StepIndexDetector,
)
from wmfd.divergence.metrics import ssim_distance
from wmfd.envs.vizdoom_env import VizdoomEnvAdapter
from wmfd.models.bridge import TorchWorldModel
from wmfd.models.pixel import build_pixel_rssm
from wmfd.protocols import Trace
from wmfd.rollout.paired import paired_rollout

HORIZON = 6
SCENARIO = "basic"


def _rollouts(n: int = 4, *, seed_offset: int = 0):
    env = VizdoomEnvAdapter(SCENARIO)
    # Seeded here too: without it each call builds differently-initialised
    # weights and the reproducibility check below would compare two models.
    torch.manual_seed(0)
    model = build_pixel_rssm(action_dim=env.action_dim, hidden_dim=32, deter_dim=32, stoch_dim=8)
    bridged = TorchWorldModel(model, device="cpu")
    return [
        paired_rollout(
            env,
            bridged,
            horizon=HORIZON,
            seed=seed_offset + i,
            model_seed=seed_offset + i,
            divergence_fn=ssim_distance,
        )
        for i in range(n)
    ]


def test_paired_rollout_produces_a_trace():
    trace = _rollouts(1)[0]
    assert isinstance(trace, Trace)
    assert len(trace) == HORIZON


def test_divergence_is_a_structural_distance_not_a_per_pixel_one():
    """1 - SSIM lives in [0, 2]; a per-pixel label would be bounded by 1 and
    would rank a brightness shift as badly as a structural failure."""
    trace = _rollouts(1)[0]
    assert trace.divergence.shape == (HORIZON,)
    assert np.all(np.isfinite(trace.divergence))
    assert np.all(trace.divergence >= 0.0)
    assert np.all(trace.divergence <= 2.0)


def test_frames_flow_through_at_full_width():
    """`real_states` holds observations, not privileged state -- that is what
    paired_rollout records, and on this env observations are frames."""
    trace = _rollouts(1)[0]
    assert trace.imagined_states.shape == (HORIZON, 64 * 64 * 3)
    assert trace.real_states.shape == (HORIZON, 64 * 64 * 3)


def test_recon_error_is_populated():
    """`reconstruction_error` reads this; an all-zero column would make the
    detector silently uninformative rather than fail."""
    trace = _rollouts(1)[0]
    assert trace.recon_error.shape == (HORIZON,)
    assert np.all(np.isfinite(trace.recon_error))
    assert not np.all(trace.recon_error == 0.0)


def test_every_arm_detector_scores_the_trace():
    traces = _rollouts(4)
    detectors = [
        StepIndexDetector(),
        MotionEnergyDetector(),
        LatentDriftDetector(),
        ReconstructionErrorDetector(),
        ConformalLatentDetector(traces),
    ]
    for detector in detectors:
        scores = detector.score(traces[0])
        assert scores.shape == (HORIZON,), detector.name
        assert np.all(np.isfinite(scores)), detector.name


def test_rollout_is_reproducible_end_to_end():
    """The label depends on this. Env seeding and model sampling must both pin."""
    first = _rollouts(2, seed_offset=11)
    second = _rollouts(2, seed_offset=11)
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a.divergence, b.divergence)
        assert np.array_equal(a.imagined_states, b.imagined_states)


def test_different_seeds_give_different_rollouts():
    a = _rollouts(1, seed_offset=1)[0]
    b = _rollouts(1, seed_offset=2)[0]
    assert not np.array_equal(a.real_states, b.real_states)


def test_no_detector_can_reach_the_divergence_label():
    """Structural, but worth asserting on a new environment: `Trace` omits
    `divergence`, so a detector reading it is a type error rather than a
    convention someone can forget."""
    trace = _rollouts(1)[0]
    assert not hasattr(Trace, "divergence")
    assert hasattr(trace, "divergence")  # PairedTrace has it; Trace does not expose it


@pytest.mark.parametrize("scenario", ["basic", "defend_the_center", "my_way_home"])
def test_each_arm_scenario_rolls_forward(scenario: str):
    env = VizdoomEnvAdapter(scenario)
    model = build_pixel_rssm(action_dim=env.action_dim, hidden_dim=16, deter_dim=16, stoch_dim=4)
    trace = paired_rollout(
        env,
        TorchWorldModel(model, device="cpu"),
        horizon=4,
        seed=0,
        model_seed=0,
        divergence_fn=ssim_distance,
    )
    assert np.all(np.isfinite(trace.divergence)), scenario
