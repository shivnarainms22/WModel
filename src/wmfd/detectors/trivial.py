"""Cheap detectors that any sophisticated method must beat to justify its cost.

The LLM hallucination literature found simple baselines matching elaborate
detectors once comparisons were run at matched cost. These exist so that the
same question gets asked honestly here.

Every detector takes a `Trace`, which structurally lacks the divergence label
and the real environment states. The leak is a type error, not a convention.
"""

import numpy as np

from wmfd.protocols import Trace


class StepIndexDetector:
    """Rollout step index alone. The null hypothesis: error accumulates with time."""

    name = "step_index"
    relative_cost = 0.0001  # effectively free; nonzero so cost ratios stay finite

    def score(self, trace: Trace) -> np.ndarray:
        return np.arange(1, len(trace) + 1, dtype=float)


class MotionEnergyDetector:
    """Frame-to-frame change in the decoded observation."""

    name = "motion_energy"
    relative_cost = 0.01

    def score(self, trace: Trace) -> np.ndarray:
        obs = trace.imagined_states
        deltas = np.linalg.norm(np.diff(obs, axis=0), axis=-1)
        return np.concatenate([[0.0], deltas])


class LatentDriftDetector:
    """Distance of the current latent from the rollout's starting latent."""

    name = "latent_drift"
    relative_cost = 0.01

    def score(self, trace: Trace) -> np.ndarray:
        origin = trace.latents[0]
        return np.asarray(np.linalg.norm(trace.latents - origin, axis=-1), dtype=float)


class ReconstructionErrorDetector:
    """Encode/decode round-trip error, computed by the harness during rollout.

    Reads `trace.recon_error`, which is built from imagined quantities only.
    """

    name = "reconstruction_error"
    relative_cost = 1.0

    def score(self, trace: Trace) -> np.ndarray:
        return trace.recon_error.astype(float)
