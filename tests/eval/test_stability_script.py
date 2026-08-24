"""Smoke tests for `scripts/stability.py`, run against a synthetic run dir.

The fixture is deliberately small (per `tests/detectors/test_supervised.py`'s
comment: full-depth cross-fitting x every test is minutes). Per spec 0.3,
`tree_seed` only reaches the fit through the early-stopping validation split,
which needs > ~10,000 training rows per fold -- this fixture has a few hundred.
So a grid that varies only `tree_seed` on this fixture is *correctly* reported
vacuous by the non-vacuity gate: that is not a fixture bug, it is the gate
doing its job, and `test_a_tree_seed_only_grid_on_this_small_fixture_is_correctly_vacuous`
asserts that honestly rather than sizing the fixture up to exercise it
positively.
"""

import importlib
import json

import numpy as np
import pytest

from wmfd.rollout.paired import paired_rollout
from wmfd.rollout.persist import load_traces, save_traces
from wmfd.testing.stub import StubEnv, StubWorldModel

stability_script = importlib.import_module("scripts.stability")


def _traces(n=30, horizon=30, drift_starts=(4, 8, 12, None)):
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


def _run_dir(tmp_path, name="gate_task_s0"):
    run_dir = tmp_path / name
    save_traces(run_dir / "traces.npz", _traces())
    return run_dir


def test_missing_traces_returns_2_without_writing_anything(tmp_path):
    run_dir = tmp_path / "gate_task_s0"
    run_dir.mkdir()

    exit_code = stability_script.main([str(run_dir)])

    assert exit_code == 2
    assert not (run_dir / "stability.json").exists()


def test_multi_fold_seed_grid_writes_a_valid_stability_json(tmp_path):
    """Varying fold_seed changes the held-out partition, so even this small
    fixture moves and the non-vacuity gate passes -- the happy path."""
    run_dir = _run_dir(tmp_path)
    out = run_dir / "stability.json"

    exit_code = stability_script.main(
        [str(run_dir), "--fold-seeds", "none,0", "--tree-seeds", "0", "--out", str(out)]
    )

    assert exit_code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["seed"] == 0
    assert payload["seed_source"] == "dirname"
    assert payload["target"] == "supervised_lead"
    assert set(payload["reference_cell"]) == {"tau", "lead_time"}
    assert set(payload["competitor_best"]) == {"detector", "auroc_ci_low"}
    assert payload["non_vacuity_checked"] is True
    assert len(payload["replicates"]) == 2
    for replicate in payload["replicates"]:
        assert set(replicate) == {"fold_seed", "tree_seed", "auroc", "auroc_ci_low", "margin"}


def test_the_reference_replicate_is_always_first_regardless_of_cli_order(tmp_path):
    """`two_level_budget` reads replicate 0 as r0 = (fold_seed=None, tree_seed=0);
    the script must not rely on the order seeds were typed on the command line."""
    run_dir = _run_dir(tmp_path)
    out = run_dir / "stability.json"

    exit_code = stability_script.main(
        [str(run_dir), "--fold-seeds", "1,none,0", "--tree-seeds", "0", "--out", str(out)]
    )

    assert exit_code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert len(payload["replicates"]) == 3
    first = payload["replicates"][0]
    assert first["fold_seed"] is None
    assert first["tree_seed"] == 0


def test_a_single_replicate_grid_does_not_crash_and_skips_the_gate(tmp_path):
    """Task 9 times exactly one fit this way; the gate and fitting_range are
    meaningless on one replicate, so this must succeed and say so, not crash."""
    run_dir = _run_dir(tmp_path)
    out = run_dir / "stability.json"

    exit_code = stability_script.main(
        [str(run_dir), "--fold-seeds", "none", "--tree-seeds", "0", "--out", str(out)]
    )

    assert exit_code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert len(payload["replicates"]) == 1
    assert payload["non_vacuity_checked"] is False


def test_a_tree_seed_only_grid_on_this_small_fixture_is_correctly_vacuous(tmp_path):
    """`tree_seed` is a no-op below ~10,000 training rows per fold (spec 0.3),
    and this fixture is far smaller than that. Varying only `tree_seed` here
    must therefore be caught as vacuous by the gate -- not made to pass by
    growing the fixture to production size, which the task instructions
    forbid, and not silently accepted as "the grid didn't move but that's
    fine". Nothing is written to disk."""
    run_dir = _run_dir(tmp_path)
    out = run_dir / "stability.json"

    exit_code = stability_script.main(
        [str(run_dir), "--fold-seeds", "none", "--tree-seeds", "0,1,2", "--out", str(out)]
    )

    assert exit_code == 3
    assert not out.exists()


def test_competitor_best_matches_what_the_margin_was_computed_against(tmp_path):
    """Fix 1: `competitor_best` and each replicate's `margin` must come from the
    same "best non-oracle competitor" row. Recomputing the margin from the
    written `auroc_ci_low`s catches a divergence directly from the JSON, so the
    two can never silently drift apart again."""
    run_dir = _run_dir(tmp_path)
    out = run_dir / "stability.json"

    exit_code = stability_script.main(
        [str(run_dir), "--fold-seeds", "none,0", "--tree-seeds", "0", "--out", str(out)]
    )

    assert exit_code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    competitor_ci_low = payload["competitor_best"]["auroc_ci_low"]
    for replicate in payload["replicates"]:
        expected_margin = replicate["auroc_ci_low"] - competitor_ci_low
        assert replicate["margin"] == pytest.approx(expected_margin)


def test_empty_fold_seeds_names_the_none_token_not_an_int_parse_traceback():
    with pytest.raises(ValueError, match="none"):
        stability_script._parse_fold_seeds("")


def test_whitespace_only_fold_seeds_is_treated_as_empty():
    with pytest.raises(ValueError, match="none"):
        stability_script._parse_fold_seeds("   ")


def test_an_empty_entry_among_otherwise_valid_fold_seeds_is_still_caught():
    with pytest.raises(ValueError, match="none"):
        stability_script._parse_fold_seeds("0,,1")


def test_empty_tree_seeds_is_a_clear_error_not_an_int_parse_traceback():
    with pytest.raises(ValueError, match="tree-seeds"):
        stability_script._parse_tree_seeds("")


def test_whitespace_only_tree_seeds_is_treated_as_empty():
    with pytest.raises(ValueError, match="tree-seeds"):
        stability_script._parse_tree_seeds("   ")


def test_output_json_is_valid_and_the_atomic_tmp_file_is_not_left_behind(tmp_path):
    run_dir = _run_dir(tmp_path)
    out = run_dir / "stability.json"

    exit_code = stability_script.main(
        [str(run_dir), "--fold-seeds", "none,0", "--tree-seeds", "0", "--out", str(out)]
    )

    assert exit_code == 0
    # json.loads succeeding is itself the assertion a non-atomic, truncated
    # write would fail: a half-written file is not valid JSON.
    json.loads(out.read_text(encoding="utf-8"))
    assert not out.with_name(out.name + ".tmp").exists()


def test_competitor_detector_names_are_pinned_and_cannot_drift_silently(tmp_path):
    """`_build_competitor_detectors` is a hand-copy of `scripts/rescore.py:89-116`
    minus the two learned detectors, deliberately not shared (see the comment at
    its definition). The two copies are not linked, so this pins the names the
    copy currently produces -- the only thing that will notice if it drifts."""
    run_dir = _run_dir(tmp_path)
    loaded = load_traces(run_dir / "traces.npz")

    detectors = stability_script._build_competitor_detectors(loaded)

    assert [d.name for d in detectors] == [
        "step_index",
        "motion_energy",
        "latent_drift",
        "reconstruction_error",
        "conformal_latent",
    ]


DISAGREEMENT = ("ensemble_disagreement", "sampled_disagreement")


def _run_dir_with_disagreement(tmp_path, name="gate_task_s0", members=5):
    """A run dir shaped like a real one, with the disagreement scores persisted.

    Every real gate dir carries `score__ensemble_disagreement` and
    `score__sampled_disagreement`: those two cannot be rebuilt offline because
    they need every member rolled forward again, so they are stored instead.
    A fixture without them never executes the branch that turns them into
    competitors and recovers their cost from `members` -- a branch that is on
    the path of *every* real run, and whose failure would not raise. It would
    just quietly drop the two most expensive competitors, inflating the margin
    that the project's headline claim is measured by.
    """
    traces = _traces()
    scores = {
        detector: [np.linspace(0.0, 1.0, len(t)) for t in traces] for detector in DISAGREEMENT
    }
    run_dir = tmp_path / name
    save_traces(
        run_dir / "traces.npz",
        traces,
        precomputed_scores=scores,
        metadata={"members": members},
    )
    return run_dir


def test_persisted_disagreement_scores_become_competitors_at_their_recovered_cost(
    tmp_path,
):
    members = 5
    run_dir = _run_dir_with_disagreement(tmp_path, members=members)
    loaded = load_traces(run_dir / "traces.npz")

    detectors = stability_script._build_competitor_detectors(loaded)
    names = [d.name for d in detectors]
    by_name = {d.name: d for d in detectors}

    # The deterministic five keep their construction order; the precomputed ones
    # follow in whatever order the npz yields, so compare those as a set.
    assert names[:5] == [
        "step_index",
        "motion_energy",
        "latent_drift",
        "reconstruction_error",
        "conformal_latent",
    ]
    assert set(names[5:]) == set(DISAGREEMENT)

    # Cost is recovered from provenance, not hardcoded: a 5-member ensemble costs
    # five single-model forward passes. Getting this wrong would misprice the one
    # comparison the cost argument turns on.
    expected = stability_script.ENSEMBLE_COST_PER_MEMBER * members
    for detector in DISAGREEMENT:
        assert by_name[detector].relative_cost == pytest.approx(expected)


def test_a_realistic_run_dir_with_disagreement_scores_completes(tmp_path):
    """End-to-end over the shape every real run dir actually has."""
    run_dir = _run_dir_with_disagreement(tmp_path)

    exit_code = stability_script.main([str(run_dir), "--fold-seeds", "none,0", "--tree-seeds", "0"])

    assert exit_code == 0
    payload = json.loads((run_dir / "stability.json").read_text(encoding="utf-8"))
    assert len(payload["replicates"]) == 2
    # The disagreement detectors were eligible to win the competitor slot.
    assert payload["competitor_best"]["detector"] in set(DISAGREEMENT) | {
        "step_index",
        "motion_energy",
        "latent_drift",
        "reconstruction_error",
        "conformal_latent",
    }
