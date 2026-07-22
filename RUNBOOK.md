# Cluster Runbook — Northeastern Explorer

Copy-paste sequence for the Phase 1 validation gate. Read `CLAUDE.md` for why
each precaution exists; every one traces to a TinyLM / DiffMamba / Parameter
Golf post-mortem.

---

## 0. Get the code onto the cluster

There is no git remote. From the **Windows laptop**:

```bash
rsync -av --exclude '.git' --exclude 'runs' --exclude '__pycache__' \
      --exclude '*.egg-info' --exclude '.pytest_cache' --exclude '.mypy_cache' \
      /d/WModel/ sarin.s@login.explorer.northeastern.edu:~/WModel/
```

If `rsync` is unavailable, `scp -r` works but re-copies everything each time.

> Do **not** paste file contents into the cluster terminal. Terminals auto-indent
> multi-line pastes, which breaks shebangs and makes `sbatch` reject the script
> ("This does not look like a batch script").

---

## 1. Set up the environment — inside an allocation, never on the login node

```bash
ssh sarin.s@login.explorer.northeastern.edu

srun --partition=short --time=1:00:00 --cpus-per-task=4 --mem=16G --pty bash
bash ~/WModel/scripts/setup_cluster.sh
exit
```

The login node SIGKILLs memory-hungry processes and will kill `conda create`
mid-extraction. `short` is CPU-only, which is fine — nothing here needs a GPU.

The script is idempotent and self-healing: it rebuilds the env if it is missing
**or gutted by a `/scratch` purge**.

**Watch the dm_control test output at the end.** Those tests have never executed
— `dm_control` cannot be installed on Windows, so this is genuinely first
contact. Failures here are expected and cheap; failures later cost a GPU
allocation.

---

## 2. First job — one array element, not four

```bash
sbatch --array=0 ~/WModel/slurm/validation_gate_array.sbatch
```

Element 0 is `cartpole/swingup`, the simplest task. Submitting one element means
DMC-specific breakage costs a single queue slot instead of all four.

Monitor:

```bash
squeue -u $USER
tail -f /scratch/$USER/wmodel/logs/wmfd-gate-*_0.out
```

---

## 3. Verify before trusting it

Two checks, both learned the hard way:

```bash
# A checkpoint must actually land. An auto-resuming job with an empty
# checkpoint dir is an infinite no-progress loop, not a long run.
ls -la /scratch/$USER/wmodel/runs/gate_cartpole_swingup/member_0/

# Loss must be falling. If reconstruction falls while KL climbs, free_nats is
# mis-scaled for real DMC data — see below.
grep "loss" /scratch/$USER/wmodel/logs/wmfd-gate-*_0.out
```

### The `free_nats` trap

`free_nats=1.0` is the DreamerV3 default and is **not** guaranteed right here.
If the floor sits above the typical KL, the KL term is constant, contributes no
gradient, and the **prior stops training entirely**. The prior is what
`imagine()` rolls forward, so the result is fluent, meaningless imagination —
precisely the failure this project exists to measure, introduced by the
measurement apparatus itself.

Symptom: `kl` pinned at exactly `1.0000` for the whole run.
Fix: re-run with `--free-nats 0.1` or `--free-nats 0.0`.

---

## 4. The remaining three tasks

Only after element 0 produces a sensible table:

```bash
sbatch --array=1-3 ~/WModel/slurm/validation_gate_array.sbatch
```

The quota is four *queued jobs*, not four simultaneous cards — these will run as
GPUs free up, possibly hours apart. Each element is independently valuable, so a
partial run is still a usable result.

---

## 5. Collect results

```bash
rsync -av 'sarin.s@login.explorer.northeastern.edu:/scratch/sarin.s/wmodel/runs/*/results.*' \
      /d/WModel/runs/cluster/
```

Each run writes `results.txt` (fixed-width table) and `results.json`.

---

## Gate criterion

Ensemble disagreement reaches AUROC > 0.65 at some lead time, for at least one
`tau` in the sweep.

The gate deliberately does **not** require the ensemble to beat the trivial
baselines. That is the research question, and encoding the hoped-for answer as a
passing condition would assume the conclusion. A gate failure means the harness
or the training is wrong — not that a finding was made. Check held-out
reconstruction loss before touching any threshold.

The laptop smoke run, for reference (toy pendulum, undertrained, proves nothing):
`step_index` scored **0.8036** against `ensemble_disagreement` at **0.7053**, at
1/30000th the cost. Whether that survives on trained DMC models is the experiment.
