"""Tests for `scripts/stability_report.py`.

This file exists because its absence let real defects ship. Nothing imported the
report script, so a full green suite could not catch a syntax error in it, an
unused constant from a patch that silently failed to apply, or a verdict branch
that was never reached. Two of those actually happened.

The fixtures are pure JSON -- no fitting -- so these run in milliseconds and there
is no excuse for not having them.
"""

import importlib
import json

report = importlib.import_module("scripts.stability_report")


def _payload(replicates, *, seed=0, tau=1.0, lead_time=5, best="ensemble_disagreement"):
    return {
        "provenance": {"domain": "fake", "task": "task"},
        "seed": seed,
        "seed_source": "dirname",
        "target": "supervised_lead",
        "reference_cell": {"tau": tau, "lead_time": lead_time},
        "competitor_best": {"detector": best, "auroc_ci_low": 0.5},
        "non_vacuity_checked": True,
        "replicates": [
            {
                "fold_seed": fold,
                "tree_seed": tree,
                "auroc": 0.6,
                "auroc_ci_low": 0.55,
                "margin": margin,
            }
            for fold, tree, margin in replicates
        ],
    }


def _run_dir(root, name, replicates):
    # Seed comes from the `_s<N>` suffix, as the real writer does via
    # `derive_seed`. Hardcoding it collapsed two run dirs onto one seed key and
    # silently made the across-seed range unmeasurable.
    seed = int(name.rsplit("_s", 1)[1])
    d = root / name
    d.mkdir(parents=True)
    (d / "stability_grid.json").write_text(
        json.dumps(_payload(replicates, seed=seed)), encoding="utf-8"
    )
    return d


#: A "crossed" 2x2: the tree and fold ranges come out equal by construction.
#: tree = max(|.10-.12|, |.12-.10|) = .02; fold = max(|.10-.12|, |.12-.10|) = .02
_CROSSED = [(None, 0, 0.10), (None, 1, 0.12), (0, 0, 0.12), (0, 1, 0.10)]

#: tree = max(|.01-.03|, |.02-(-.005)|) = .025;  fold = max(.01, .035) = .035
#: min margin is negative, so this run fails the pre-registered criterion.
_LOSING = [(None, 0, 0.01), (None, 1, 0.03), (0, 0, 0.02), (0, 1, -0.005)]


def test_no_matching_files_returns_1(tmp_path, capsys):
    assert report.main([str(tmp_path), "--name", "stability_grid.json"]) == 1
    assert "no stability_grid.json" in capsys.readouterr().out


def test_equal_axis_ranges_report_indistinguishable_not_violated(tmp_path, capsys):
    """A strict `fold > tree` renders an exact tie as VIOLATED, which reads as
    'fold matters less' when the finding is 'the two are the same size'. This
    pins the branch that a silently-failed patch left unreachable."""
    _run_dir(tmp_path, "gate_fake_s0", _CROSSED)

    assert report.main([str(tmp_path), "--name", "stability_grid.json"]) == 0
    out = capsys.readouterr().out
    assert "INDISTINGUISHABLE" in out
    assert "VIOLATED" not in out.split("P2")[1].split("\n")[0]


def test_a_negative_minimum_is_flagged_and_named(tmp_path, capsys):
    _run_dir(tmp_path, "gate_fake_s0", _CROSSED)
    _run_dir(tmp_path, "gate_fake_s1", _LOSING)

    assert report.main([str(tmp_path), "--name", "stability_grid.json"]) == 0
    out = capsys.readouterr().out
    assert "FAILS criterion" in out
    assert "wins (margin > 0 across every replicate present): 1/2 runs" in out
    assert "gate_fake_s1" in out.split("does NOT survive")[1]


def test_p1_violation_prints_the_early_stopping_explanation(tmp_path, capsys):
    """The gated remedy text. It was unconditional, then a failed patch left it
    unreachable; neither state was caught because nothing ran this script."""
    _run_dir(tmp_path, "gate_fake_s0", _LOSING)

    assert report.main([str(tmp_path), "--name", "stability_grid.json"]) == 0
    out = capsys.readouterr().out
    assert "P1  tree-seed range < 0.01" in out
    assert "VIOLATED" in out.split("P1")[1].split("\n")[0]
    assert "early_stopping" in out
    assert "cannot apportion an interaction" in out


def test_a_reference_only_pass_reports_dashes_not_zeros(tmp_path, capsys):
    """One replicate per run: no axis was varied and no fitting range exists.
    Printing 0.0 would claim the fit does not move."""
    _run_dir(tmp_path, "gate_fake_s0", [(None, 0, 0.10)])

    assert report.main([str(tmp_path), "--name", "stability_grid.json"]) == 0
    out = capsys.readouterr().out
    assert "P1, P2: not evaluable" in out
    assert "not measurable yet" in out


def test_the_two_level_ratio_is_reported(tmp_path, capsys):
    """Two seeds, each with a grid, so both levels of the budget are defined."""
    _run_dir(tmp_path, "gate_fake_s0", _CROSSED)
    _run_dir(tmp_path, "gate_fake_s1", _LOSING)

    assert report.main([str(tmp_path), "--name", "stability_grid.json"]) == 0
    out = capsys.readouterr().out
    assert "W/A" in out
    # The banded reading must appear rather than a bare boolean verdict.
    assert any(word in out for word in ("CONTAMINATED", "comparable", "dominates"))
