# Cluster Runbook — Northeastern Explorer

Same shape as the TinyLM and DiffMamba workflow: `setup_hpc.sh` once,
`submit_hpc.sh` per run, results on `/scratch`.

Read `CLAUDE.md` for why each precaution exists — every one traces to a
post-mortem from one of those projects.

```
scripts/setup_hpc.sh    one-time env build, idempotent and self-healing
scripts/hpc_job.sh      the SLURM job (do not run directly)
scripts/submit_hpc.sh   the submitter
```

Layout, matching the other projects:

```
~/WModel/                          git checkout, code
/scratch/$USER/WModel/runs/<run>/  per-run outputs, checkpoints, results
/scratch/$USER/WModel/logs/        SLURM stdout per job
```

---

## 0. Sync the code up

No git remote. From the **Windows laptop**:

```bash
rsync -av --exclude '.git' --exclude 'runs' --exclude '__pycache__' \
      --exclude '*.egg-info' --exclude '.pytest_cache' --exclude '.mypy_cache' \
      /d/WModel/ sarin.s@login.explorer.northeastern.edu:~/WModel/
```

> Never paste file contents into the cluster terminal — auto-indent breaks
> shebangs and `sbatch` then rejects the script ("This does not look like a
> batch script"). Sync files, don't paste them.

---

## 1. Build the environment — inside an allocation, never the login node

```bash
ssh sarin.s@login.explorer.northeastern.edu

srun --partition=short --time=1:00:00 --cpus-per-task=4 --mem=16G --pty bash
bash ~/WModel/scripts/setup_hpc.sh
exit
```

The login node SIGKILLs memory-hungry processes and kills `conda create`
mid-extraction. `short` is CPU-only, which is fine here.

Idempotent and self-healing: it rebuilds the env if missing **or gutted by a
`/scratch` atime purge** (an env can look present while its interpreter is dead).

**Watch the dm_control tests at the end.** They have never executed anywhere —
`dm_control` cannot install on Windows, so this is genuinely first contact.
Failures here are free; the same failures inside a GPU allocation are not.

---

## 2. First submission — one element

```bash
cd ~/WModel
bash scripts/submit_hpc.sh 0
```

Index 0 is `cartpole/swingup`, the simplest task. One element means DMC-specific
breakage costs one queue slot instead of four.

> `cd ~/WModel` first, always. TinyLM and DiffMamba have scripts with these exact
> names; submitting from the wrong directory runs the wrong project's code. That
> happened, and it crash-looped writing nothing.

Even cheaper probe first, if you want the pipeline exercised in ~2 minutes:

```bash
bash scripts/submit_hpc.sh 0 STEPS=500 EVAL_ROLLOUTS=50 MEMBERS=2
```

Monitor:

```bash
squeue -u $USER
tail -f /scratch/$USER/WModel/logs/gate_*_0.log
```

---

## 3. Verify before trusting it

```bash
# A checkpoint must actually exist. An auto-resuming job with an empty
# checkpoint dir is an infinite no-progress loop, not a long run.
ls -la /scratch/$USER/WModel/runs/gate_cartpole_swingup/member_0/

# Loss must fall. Reconstruction down while KL climbs means free_nats is wrong.
grep -E "loss|kl" /scratch/$USER/WModel/logs/gate_*_0.log
```

### The `free_nats` trap — the failure I'd bet on

`free_nats=1.0` is the DreamerV3 default and is **not** guaranteed right for DMC
state vectors. If the floor sits above the typical KL, the KL term goes constant,
contributes no gradient, and **the prior stops training entirely**. The prior is
what `imagine()` rolls forward, so you get fluent, meaningless imagination —
exactly the failure this project measures, manufactured by the apparatus itself.

- **Symptom:** `kl` printed as exactly `1.0000` for the whole run.
- **Fix:** `bash scripts/submit_hpc.sh 0 FREE_NATS=0.1`

---

## 4. The remaining three tasks

Only after element 0 produces a sensible table:

```bash
bash scripts/submit_hpc.sh 1-3
```

Four *queued jobs*, not four simultaneous cards — they run as GPUs free up,
possibly hours apart. Each element is independently valuable, so a partial run
is still a usable result.

---

## 5. Collect results

```bash
rsync -av 'sarin.s@login.explorer.northeastern.edu:/scratch/sarin.s/WModel/runs/*/results.*' \
      /d/WModel/runs/cluster/
```

Each run writes `results.txt` (fixed-width table) and `results.json`.

---

## Gate criterion

Ensemble disagreement reaches AUROC > 0.65 at some lead time, for at least one
`tau` in the sweep.

It deliberately does **not** require the ensemble to beat the trivial baselines.
That is the research question; encoding the hoped-for answer as a passing
condition would assume the conclusion. A gate failure means the harness or the
training is wrong — not that a finding was made.

Laptop smoke run, for reference only (toy pendulum, undertrained, proves
nothing): `step_index` scored **0.8036** against `ensemble_disagreement` at
**0.7053**, at 1/30000th the cost. Whether that survives on trained DMC models
is the experiment.

---

## Not carried over from TinyLM/DiffMamba, deliberately

- **No auto-rechaining.** Those runs needed multi-day chains across the 8h cap.
  This gate is ~1h for 15-50M models on state vectors, so `--requeue` plus
  resumable training is sufficient. No chain means no infinite-chain failure
  mode, so the loop-breaker they needed is not required here.
- **No HF checkpoint backup.** Checkpoints are small and reproducible; the
  deliverable is `results.json`. If that changes, **pin `REPO=` explicitly and
  use an absolute script path** — an unpinned `HF_HUB_REPO_ID` with
  `--export=ALL` uploaded DiffMamba checkpoints into a TinyLM repo twice.
- **No WandB.** Runs are short and the output is a results table, not a curve.
