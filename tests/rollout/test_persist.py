import numpy as np
import pytest

from wmfd.detectors.trivial import ReconstructionErrorDetector, StepIndexDetector
from wmfd.eval.harness import evaluate_detectors
from wmfd.rollout.paired import paired_rollout
from wmfd.rollout.persist import load_traces, save_traces
from wmfd.testing.stub import StubEnv, StubWorldModel


def _traces(n=6, horizon=12, drift_starts=(3, 6, 9, None)):
    return [
        paired_rollout(
            StubEnv(dim=3),
            StubWorldModel(
                dim=3,
                drift_start=drift_starts[s % len(drift_starts)],
                drift_rate=0.4,
                recon_scale=0.05,
            ),
            horizon=horizon,
            seed=s,
        )
        for s in range(n)
    ]


def test_round_trip_preserves_every_array_exactly(tmp_path):
    """Bitwise, not approximately. Onsets depend on divergence to the last bit."""
    original = _traces()
    path = tmp_path / "traces.npz"
    save_traces(path, original)

    loaded = load_traces(path).traces
    assert len(loaded) == len(original)
    for a, b in zip(original, loaded, strict=True):
        for field in (
            "real_states",
            "imagined_states",
            "latents",
            "actions",
            "divergence",
            "recon_error",
        ):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_rescoring_loaded_traces_reproduces_the_original_sweep(tmp_path):
    """The whole point: a metric change must not cost another GPU run."""
    original = _traces()
    path = tmp_path / "traces.npz"
    save_traces(path, original)

    detectors = [StepIndexDetector(), ReconstructionErrorDetector()]
    kwargs = {"taus": [0.5, 2.0], "lead_times": [1, 5], "persistence": 2}
    before = evaluate_detectors(original, detectors, **kwargs)
    after = evaluate_detectors(load_traces(path).traces, detectors, **kwargs)

    assert [r.auroc for r in before] == [r.auroc for r in after]
    assert [r.n_pairs for r in before] == [r.n_pairs for r in after]


def test_precomputed_scores_survive_the_round_trip(tmp_path):
    """Ensemble disagreement cannot be recomputed without the trained members.

    If it is not persisted alongside the traces, offline rescoring silently
    loses the one detector the gate is about.
    """
    original = _traces()
    scores = {"ensemble_disagreement": [np.arange(len(t), dtype=float) for t in original]}
    path = tmp_path / "traces.npz"
    save_traces(path, original, precomputed_scores=scores)

    loaded = load_traces(path)
    assert set(loaded.precomputed_scores) == {"ensemble_disagreement"}
    for a, b in zip(
        scores["ensemble_disagreement"],
        loaded.precomputed_scores["ensemble_disagreement"],
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


def test_metadata_records_the_run_configuration(tmp_path):
    """results.json records no config, which is why a free_nats override could
    not be confirmed after the fact without inferring it from the loss."""
    path = tmp_path / "traces.npz"
    save_traces(path, _traces(), metadata={"free_nats": 0.1, "members": 5, "steps": 5000})

    meta = load_traces(path).metadata
    assert meta["free_nats"] == 0.1
    assert meta["members"] == 5


def test_metadata_defaults_to_empty(tmp_path):
    path = tmp_path / "traces.npz"
    save_traces(path, _traces())
    assert load_traces(path).metadata == {}


def test_rejects_empty_traces(tmp_path):
    with pytest.raises(ValueError, match="traces"):
        save_traces(tmp_path / "traces.npz", [])


def test_rejects_score_arrays_that_do_not_match_their_traces(tmp_path):
    traces = _traces()
    with pytest.raises(ValueError, match="length"):
        save_traces(
            tmp_path / "traces.npz",
            traces,
            precomputed_scores={"bad": [np.zeros(3) for _ in traces]},
        )


def test_rejects_score_list_of_the_wrong_count(tmp_path):
    traces = _traces()
    with pytest.raises(ValueError, match="count"):
        save_traces(
            tmp_path / "traces.npz",
            traces,
            precomputed_scores={"bad": [np.zeros(len(traces[0]))]},
        )


def test_rejects_ragged_traces(tmp_path):
    """Fixed-horizon stacking is the storage contract; a mismatch is a caller bug."""
    ragged = [*_traces(n=2, horizon=12), *_traces(n=1, horizon=8)]
    with pytest.raises(ValueError, match="horizon"):
        save_traces(tmp_path / "traces.npz", ragged)
