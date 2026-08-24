"""Tests for `scripts/mirror_results.py`.

It overwrites committed data, so the dry-run default and the "what would change"
report are the load-bearing behaviours, not conveniences. Written up front this
time: the last two scripts added without tests each shipped a defect.
"""

import importlib
import json

mirror = importlib.import_module("scripts.mirror_results")


def _sweep(detectors):
    return {
        "provenance": {"domain": "d", "task": "t"},
        "rescored_taus": [1.0],
        "results": [
            {"detector": name, "tau": 1.0, "lead_time": 5, "auroc_ci_low": 0.5}
            for name in detectors
        ],
    }


def _run(root, name, detectors):
    d = root / name
    d.mkdir(parents=True)
    (d / "rescored.json").write_text(json.dumps(_sweep(detectors)), encoding="utf-8")
    return d


def _mirror(results, name, detectors):
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{name}.json").write_text(json.dumps(_sweep(detectors)), encoding="utf-8")


STALE = ["step_index", "latent_drift"]
CURRENT = ["step_index", "latent_drift", "supervised_lead"]


def test_dry_run_reports_but_writes_nothing(tmp_path, capsys):
    runs, results = tmp_path / "runs", tmp_path / "results"
    _run(runs, "gate_t_s1", CURRENT)
    _mirror(results, "gate_t_s1", STALE)
    before = (results / "gate_t_s1.json").read_bytes()

    assert mirror.main([str(runs), "--results", str(results)]) == 0

    assert (results / "gate_t_s1.json").read_bytes() == before, "dry run wrote"
    out = capsys.readouterr().out
    assert "would copy 1" in out
    assert "supervised_lead" in out
    assert "rerun with --write" in out


def test_write_updates_the_mirror(tmp_path, capsys):
    runs, results = tmp_path / "runs", tmp_path / "results"
    _run(runs, "gate_t_s1", CURRENT)
    _mirror(results, "gate_t_s1", STALE)

    assert mirror.main([str(runs), "--results", str(results), "--write"]) == 0

    updated = json.loads((results / "gate_t_s1.json").read_text(encoding="utf-8"))
    assert {r["detector"] for r in updated["results"]} == set(CURRENT)
    assert "copied 1" in capsys.readouterr().out


def test_an_identical_mirror_is_reported_as_current(tmp_path, capsys):
    runs, results = tmp_path / "runs", tmp_path / "results"
    _run(runs, "gate_t_s0", CURRENT)
    _mirror(results, "gate_t_s0", CURRENT)
    # Byte-identical: written from the same payload builder.
    (results / "gate_t_s0.json").write_bytes((runs / "gate_t_s0" / "rescored.json").read_bytes())

    assert mirror.main([str(runs), "--results", str(results)]) == 0
    assert "already current 1" in capsys.readouterr().out


def test_a_missing_mirror_is_created(tmp_path):
    runs, results = tmp_path / "runs", tmp_path / "results"
    _run(runs, "gate_new_s0", CURRENT)

    assert mirror.main([str(runs), "--results", str(results), "--write"]) == 0
    assert (results / "gate_new_s0.json").exists()


def test_the_pixel_arm_is_mirrored_too(tmp_path, capsys):
    runs, results = tmp_path / "runs", tmp_path / "results"
    _run(runs, "pixel_basic_s0", STALE)

    assert mirror.main([str(runs), "--results", str(results)]) == 0
    assert "pixel_basic_s0" in capsys.readouterr().out


def test_an_unrelated_directory_is_ignored(tmp_path, capsys):
    runs, results = tmp_path / "runs", tmp_path / "results"
    _run(runs, "scratchwork_s0", CURRENT)

    assert mirror.main([str(runs), "--results", str(results)]) == 1
    assert "no */rescored.json" in capsys.readouterr().out


def test_an_unreadable_source_is_skipped_not_copied(tmp_path, capsys):
    """A truncated rescored.json must not overwrite a good mirror.

    This is the failure that matters: the mirror is the committed artefact, so a
    corrupt source silently replacing it would lose data that only exists on a
    filesystem that reaps by atime.
    """
    runs, results = tmp_path / "runs", tmp_path / "results"
    d = runs / "gate_t_s0"
    d.mkdir(parents=True)
    (d / "rescored.json").write_text('{"results": [', encoding="utf-8")
    _mirror(results, "gate_t_s0", CURRENT)
    before = (results / "gate_t_s0.json").read_bytes()

    assert mirror.main([str(runs), "--results", str(results), "--write"]) == 0
    assert (results / "gate_t_s0.json").read_bytes() == before
    assert "SKIP gate_t_s0" in capsys.readouterr().out


def test_a_missing_runs_root_returns_2(tmp_path, capsys):
    assert mirror.main([str(tmp_path / "nope")]) == 2
    assert "no such directory" in capsys.readouterr().out
