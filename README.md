# WModel — a head-to-head benchmark for world-model failure detection

Eight methods for detecting when a world model's imagined rollout has gone wrong
appeared in roughly six months of 2026. Every one evaluated on its own setup.
There was no head-to-head.

This is the head-to-head, with **cost-matched** comparisons and **objective**
divergence labels.

The methodological advantage that makes it tractable: world models have ground
truth available. Step the real simulator alongside the imagined rollout under the
same action sequence and you know, frame by frame, when and by how much the model
drifted. No annotators, no judge model, no contested labels.

---

**→ [POST.md](POST.md)** is the short version, written to be read.
**→ [FINDINGS.md](FINDINGS.md)** is the full write-up: four findings, two failed
hypotheses, and the limitations that bound them.

## The result

**A 0.01-cost supervised detector beats every published-style method on 10 of 10
DeepMind Control tasks — median +0.111 AUROC — including beating a 5-member
ensemble at 1/96,500th its attributable cost.** The field declines those labels to
avoid annotation cost; a simulator supplies them for free.

Underneath that: **it is cost, not sophistication, that fails to pay.**

| task | winner | its cost | ensemble's rank |
|---|---|---|---|
| cartpole/balance | `reconstruction_error` | 1.0 | 5th of 7 |
| cartpole/swingup | `conformal_latent` | **0.01** | 3rd |
| cheetah/run | `conformal_latent` | **0.01** | 3rd |
| walker/walk | `ensemble_disagreement` | 5.0 | 1st |

- **A 0.01-cost detector wins 3 of 4 tasks.** The ranking is identical in all
  three seeds.
- **A sophisticated detector does beat the trivial baselines** — `conformal_latent`
  takes two tasks. But it is a *cheap* sophisticated detector. The expensive tier
  wins once.
- **Once training is counted, the ensemble wins nothing it pays for.** Inference-only
  cost prices a 5-member ensemble and its cost-matched sampling control identically
  at 5.0. Their *attributable* costs differ by **193×**, because one needs five
  trained models and the other needs one. On the single task where the ensemble
  leads, it buys +0.0180 AUROC at 1.2× lift for that 193×.

Two findings that only appeared because the harness was built to look for them:

- **Reporting each detector's best cell is not a comparison.** Ensemble
  disagreement reads 0.7984 at its own best threshold and **0.5204** at a paired
  operating point chosen without reference to any score. It discriminates
  *catastrophic* divergence, not *typical* divergence.
- **AUROC flatters a rare-positive problem.** Best lift anywhere is 3.3×; the
  winning detector on walker/walk has lift 1.2×, near-worthless operationally
  despite a passing gate.

Two further findings, across all 10 DMC tasks:

- **Step-normalise your signal or time will eat it.** Pooled correlation with rollout
  error — the standard validation — lost ≥40% of its value under step control in 8 of
  50 detector-task pairs, worst 91%, with **4 sign flips**. On one task a signal with
  *zero* information about which rollout diverges reaches |ρ| = 0.51. The one detector
  that calibrates per step by construction was untouched: 0 severe, 0 flips.
- **The field declines free labels for a reason that doesn't apply.** Published methods
  stay unsupervised to avoid annotation cost, but a simulator supplies divergence
  labels for nothing — see the headline above. An earlier oracle *reference*, trained
  on contemporaneous divergence rather than the lead-time target, put the available
  gain at +0.053 median; the deployable detector trained on the right target reaches
  **+0.111**, so that reference understated it by roughly half.

And a hypothesis that **failed**: across-rollout dispersion predicting detector
efficacy passed its pre-registered threshold (+0.75 against ≥0.7) and still should not
be believed — the correlation is between-group rather than causal, and both of its
predictions failed. Reported as a failure.

## Design commitments

These are enforced by tests, not convention, because each was learned by getting
it wrong first.

- **Every metric needs a null.** Feed it something known to carry no information
  and assert it measures *exactly* chance. `step_index` — the rollout clock alone —
  must read `0.5000`, and its AUPRC must equal the base rate. It read 0.3901
  through an entire production sweep before this was pinned, meaning the lead-time
  AUROC was time-confounded and no other row was trustworthy. 218 mechanical tests
  over shapes and NaNs had missed it.
- **Detectors cannot see the label.** `Trace` structurally omits `divergence`.
  A leak is a type error.
- **`tau` is never defaulted.** Callers state the threshold; results are reported
  across a sweep.
- **Expensive detectors are compared against a cost-matched control**, not only
  against cheap baselines. For an N-member ensemble that is one model rolled N
  times under different noise.
- **Determinism is a correctness requirement.** Labels come from thresholding
  divergence, so unseeded model sampling makes them depend on whatever ran first.
  Both the environment and the model's sampling are seeded.
- **Training is verified before detectors are read.** A model that underfits makes
  every detector fail, and that is indistinguishable from a finding. The check is
  itself a null: the model must beat predicting the mean frame.

## Layout

```
src/wmfd/divergence   what counts as broken
src/wmfd/eval         how well a detector predicted it
src/wmfd/detectors    the signals
src/wmfd/envs         MuJoCo, DeepMind Control, ViZDoom
src/wmfd/models       RSSM, conv encoder/decoder, the NumPy<->Torch bridge
src/wmfd/rollout      orchestration and trace persistence
src/wmfd/testing      stubs with injectable divergence, used by every test
```

Metric definitions live in NumPy. Torch is plumbing.

## Getting started

```bash
pip install -e ".[dev]"
python -m pytest -m "not gpu and not dmc"     # 473 tests, no GPU required
```

`dm_control` will not install on Windows (`labmaze` needs a C toolchain), so DMC
tests are marked `dmc` and run on Linux only. ViZDoom ships wheels and runs
everywhere, so the pixel arm is fully laptop-testable.

### Reproducing the results

Every run writes `traces.npz` beside its results, so **a change to a metric, a
threshold or a lead time is a CPU rescore, not a new GPU job**:

```bash
python scripts/rescore.py <run_dir>              # replays a whole sweep in seconds
python scripts/compare_detectors.py <run_dirs>   # paired comparison + replication table
python scripts/headroom.py <run_dirs>            # how much signal nobody is extracting
python scripts/headroom.py results/*_s0.json --vs supervised_lead   # the headline table
python scripts/confound_check.py <run_dirs>      # pooled vs step-controlled correlation
python scripts/diagnose_divergence.py <run_dirs> # why a detector works, or does not
python scripts/make_figures.py <run_dirs>        # the figures in POST.md
```

Only a change to the models, the rollouts, or a detector that must roll models
forward needs a GPU.

### Running the benchmark

```bash
python scripts/run_validation_gate.py --env dmc --domain cartpole --task swingup \
    --members 5 --steps 5000 --eval-rollouts 1000 --free-nats 0.1 --seed 0 --out runs/demo

python scripts/run_pixel_arm.py --scenario basic --seed 0 --out runs/pixel_demo
```

SLURM submission for both arms is in `scripts/submit_hpc.sh` and
`scripts/submit_pixel.sh`.

## Status

| axis | covered |
|---|---|
| environments | DeepMind Control (**10 tasks**), ViZDoom (3 scenarios, 64×64 pixels) |
| architectures | RSSM (state-space and pixel) |
| detectors | 4 trivial, 2 sophisticated, 1 cost-matched control, 1 supervised, 1 oracle reference (9 total) |
| metrics | AUROC, AUPRC vs base rate, attributable cost incl. training, step-controlled correlation |
| seeds | 3 on the 4 core DMC tasks; 1 on the other 6 and on ViZDoom |

Not yet covered: MC-dropout and Δ-JEPA detectors; a second architecture; ECE
(implemented but unwired — detector scores are unbounded and the score-to-probability
mapping is an open choice); `action_entropy`, blocked because rollouts use random
actions and there is no policy to measure; and the playable artifact from the design
doc, which is a deliberate scope cut rather than an oversight.
