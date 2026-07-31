# WModel — World-Model Failure Detection

## Stack
Python 3.11+, NumPy, scikit-learn, pytest, ruff, mypy.
PyTorch is NOT a dependency of the spine — it arrives with the model plans.

## Commands
Console scripts are not on PATH in this environment — always invoke via `python -m`.

- Install: `pip install -e ".[dev]"`
- Test (laptop, no GPU): `python -m pytest -m "not gpu"`
- Test (cluster): `python -m pytest`
- Lint: `python -m ruff check src tests`
- Format: `python -m ruff format src tests`
- Types: `python -m mypy src`

## Environment constraints (verified 2026-07-22, not assumed)
- `mujoco` 3.10.0 installs on the Windows laptop and replays deterministically.
- `dm_control` does NOT install on Windows — its `labmaze` dependency needs a C
  toolchain. DMC work is cluster-only, marked `@pytest.mark.dmc`.
- `torch` 2.11.0+cpu locally; CUDA on the cluster.

## Conventions
- The dev laptop has NO GPU. All correctness-critical logic must be CPU-importable
  and testable. Anything requiring CUDA is marked `@pytest.mark.gpu`; anything
  requiring dm_control is marked `@pytest.mark.dmc`.
- Metric definitions live in NumPy, not Torch. Torch is plumbing only.
- Rollout comparison requires seeded, reproducible env stepping **and seeded
  model sampling**. Determinism is a correctness requirement — ground-truth
  divergence labels depend on it. `WorldModel.reset(seed)` is required, not
  optional: the RSSM samples its prior every step, and left on the global RNG it
  made labels irreproducible and made ensemble spread measure its own noise.
- `tau` (divergence threshold) is never defaulted. Callers must state it; results
  must be reported across a sweep.
- Detectors must never read `trace.divergence` — that is the label they predict.
  Enforced by a test.
- **`step_index` must read exactly 0.5000.** It is the clock alone, the designed
  null. Any other value means the evaluation is confounded and no other row in
  the table can be trusted — it read 0.3901 through the whole first production
  sweep. Pinned by tests at both unit and harness level.
- **Every metric needs a null test**: feed it something known to carry no
  information and assert it measures exactly chance. Mechanical tests over
  shapes and NaNs will not catch a confounded statistic. Beware fixtures too
  deterministic to exercise the property — the stubs sample nothing, so they
  cannot catch a sampling bug however many are added.
- Expensive detectors are reported against a **cost-matched control**, not just
  cheap baselines. For an N-member ensemble that is one model rolled N times
  under different noise (`SampledDisagreementDetector`).
- Never work on `main`.

## Layout
`src/wmfd/divergence` — what counts as broken.
`src/wmfd/eval` — how well a detector predicted it.
`src/wmfd/detectors` — the signals.
`src/wmfd/rollout` — orchestration, and trace persistence.
`src/wmfd/testing` — stubs with injectable divergence, used by every test.

## Rescoring instead of re-running
Every gate run writes `traces.npz` beside its results. `python scripts/rescore.py
<run_dir>` replays the entire sweep on CPU in seconds and reproduces the gate
verdict exactly. **Any change to a metric, threshold, or lead time is a rescore,
never a new GPU job.** Only a change to the models, the rollouts, or a detector
that must roll models forward (the two disagreement detectors) needs the cluster.

## Git
- **No `Co-Authored-By` trailer in commits.** The user asked for this on TinyLM
  (2026-05-31); it applies to all their projects. Overrides the global CLAUDE.md rule.
- `docs/` is untracked here by deliberate global policy ("Never publish docs to
  GitHub"). Do not add a `!docs/` override.
- `.gitattributes` forces LF on scripts. Windows CRLF produces
  `bad interpreter: /bin/bash^M` on the cluster.

## Cluster: Northeastern Explorer (`login.explorer.northeastern.edu`)

Distilled from TinyLM, DiffMamba, and Parameter Golf. Each line cost hours once.

**Hardware**
- **No H100s** on the `gpu` partition — H200 (best, nodes d4052-4055) and A100 only.
  H100x4 exists solely on `sharing` (d4041).
- **The quota is 4 queued JOBS, not 4 simultaneous cards.** They run as GPUs free
  up, possibly hours apart. So: request `--gres=gpu:a100:1` per job, never `:4`
  (which blocks until four cards are free on one node). Never write work that
  needs jobs running concurrently. Every job must be independently valuable — if
  only one of four ever runs, it should still produce a usable result. Use
  **job arrays**: `slurm/validation_gate_array.sbatch` runs one DMC task per
  element.
- `--gres=gpu:a100:1` draws a **40GB or 80GB** card at random. Size for 40GB and
  log the card at job start.
- Never plain `--gres=gpu:1` — it can land on a V100 (sm_70), which torch
  2.11+cu128 dropped. Model `.to('cuda')` warns, then the first kernel crashes.

**Partitions**: `gpu` = 8h cap (request 07:50:00), `gpu-interactive` / `gpu-short` = 2h,
`short` = 2 days but CPU only.

**Environment**
- On a login node: `source scripts/env.sh` (source it, don't execute it). It
  loads the module, activates `wmfd`, fixes PATH shadowing, and health-checks
  the env. A fresh shell or a different login node has none of this — the
  symptom is `ModuleNotFoundError: No module named 'wmfd'`.
- `module load anaconda3/2024.06 cuda/12.8.0`
- Driver is 570.x → torch must be **cu128**. A cu130 wheel imports fine and then
  reports `is_available() == False`, wasting the allocation.
- `bash script.sh` has no `module` or `conda` — they are shell functions, not
  exported. Source an Lmod init file explicitly, then
  `source "$(conda info --base)/etc/profile.d/conda.sh"`.
- **`/scratch` reaps by atime and will gut a conda env between runs** —
  `__pycache__` survives, `.py` sources vanish, the env looks present and the
  interpreter dies. Check `python -c "import encodings"` before trusting it.
- `$HOME` quota is tight; keep runs and data on `/scratch`, but mirror anything
  irreplaceable elsewhere.

**Job scripts**
- Never `sbatch --wrap` for anything non-trivial. Never paste heredocs into the
  cluster terminal (auto-indent breaks the shebang) — write files locally,
  commit, and `git pull` on the cluster.
- `--signal=B:SIGTERM@N` signals the batch **shell, not python**. Background the
  training and `trap` it through, or the handler never runs. TinyLM lost 9 days
  and 17 segments to exactly this.
- Never `|| echo` after the training command. It masks a crash as success and,
  with chained submission, produces a silent infinite crash loop.
- Always `python -u`; buffered stdout makes a live job look dead.

## Pre-launch checklist — non-negotiable before any cluster run

1. **Arithmetic check.** Verify data volume against consumption:
   `n_trajectories x horizon >= steps x batch_size x seq_len`. A replay buffer
   that wraps produces no warning. TinyLM trained 4 days on 1B tokens repeated
   21x while the config claimed 20B.
2. **Total compute estimated and approved** before the first job, for *all* runs,
   not just one. TinyLM planned a 4-run ablation, could afford 1, and shipped a
   demo instead of an experiment.
3. **Eval infrastructure ready first.** Here: the sweep harness exists and is
   tested. If you cannot evaluate a checkpoint, do not produce one.
4. **Toy run stays a toy run.** Cap it in its own config, kill it after the gates
   pass. Do not let it drift into the production run.
5. **Checkpoint reachable within one segment.** `checkpoint_every` must land well
   inside the walltime, and a checkpoint must be verified on disk in segment 1.
   An auto-rechaining job with an empty `checkpoints/` is an infinite
   no-progress loop, not a long run.
6. **Config values are aspirational.** Cross-check every scale claim against what
   is actually on disk.

## Docs (local only — not tracked)
- Spec: `docs/superpowers/specs/2026-07-22-world-model-failure-detection-design.md`
- Plans: `docs/superpowers/plans/2026-07-22-phase1-{spine,models}.md`
