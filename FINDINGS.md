# Do world-model failure detectors beat trivial baselines at matched cost?

Eight methods for detecting when a world model's imagined rollout has gone wrong
appeared in roughly six months of 2026. Each was evaluated on its own setup; none
was compared against another. This is that comparison.

**Four findings, in order of strength. All are architecture-independent and none
requires a large model.**

1. **The labels are free and nobody uses them.** A model trained on simulator
   divergence labels, reading only cheap single-trace features, matches or beats
   every published-style detector on all 4 tasks — including matching a 5-member
   ensemble at **1/193rd** its cost — and beats the best unsupervised detector by
   **0.13 AUROC** on two of them.
2. **Cost accounting that ignores training understates an ensemble by 193×**, which
   reverses the only task where ensembles appeared to win.
3. **Cheap detectors win 3 of 4 tasks** — and on two of them the winner is a *cheap
   sophisticated* detector, so the story is not "simple beats clever" but "cost does
   not buy accuracy."
4. **Step-normalise an uncertainty signal and the time confound cannot reach it.**
   Detectors that don't can lose up to 91% of their apparent association, and 4 of
   50 detector-task pairs point the *wrong direction* until time is controlled.

Two hypotheses were tested and failed; both are reported in §6 rather than dropped.

---

## 1. Setup

**Objective divergence labels.** Step the real simulator alongside the imagined
rollout under the same action sequence, and the difference in resulting state is
attributable to the model alone. No annotators, no judge model, no contested
labels. This is the methodological advantage that makes the comparison tractable
here and not in LLM hallucination work.

| | |
|---|---|
| environments | DeepMind Control (10 tasks), ViZDoom (3 scenarios, 64×64 RGB) |
| architecture | RSSM (DreamerV3-style), state-space and pixel variants |
| detectors | 5 trivial, 2 sophisticated, 1 cost-matched control, 1 supervised ceiling |
| seeds | 3 on the core 4 DMC tasks; 1 on the remaining 6 and on ViZDoom |
| labels | dimension-normalised L2 on privileged state (DMC); 1 − SSIM (pixels) |
| metrics | lead-time AUROC with 95% CI, AUPRC vs base rate, attributable cost |

**Detectors.** `step_index` (the rollout clock alone — the designed null),
`motion_energy`, `latent_drift`, `reconstruction_error`, `conformal_latent`,
`ensemble_disagreement` (5 members), `sampled_disagreement` (one model rolled 5
times under different noise — the cost-matched control).

Mapped onto the taxonomy of arXiv 2606.27326: `reconstruction_error` is its `u_r`
(tokenizer round-trip residual) and `sampled_disagreement` is its `u_s` (inter-seed
denoising variance). Both were implemented here independently.

## 2. Finding 1 — the labels are free and nobody uses them

Every one of the eight methods in §1 designs an **unsupervised** uncertainty signal.
But a world model has something an LLM does not: step the simulator alongside the
imagined rollout and you get an objective divergence label, for free, at benchmark
time. Nobody trains a detector on them.

`LearnedCeilingDetector` does. Gradient boosting on the union of what the cheap
detectors already read — latents, reconstruction error, frame motion, latent drift,
step index — fitted on the divergence label, **cross-fitted over rollouts** so no
rollout is ever scored by a model that saw it.

| task | ceiling | best published-style detector | gap |
|---|---|---|---|
| cartpole/balance | **0.9096** | `reconstruction_error` 0.7662 | **+0.143** |
| cartpole/swingup | **0.9255** | `conformal_latent` 0.7952 | **+0.130** |
| cheetah/run | **0.6585** | `conformal_latent` 0.6263 | +0.032 |
| walker/walk | 0.5375 | `ensemble_disagreement` 0.5383 | −0.001 |

It wins 20/20 sweep cells on balance and 18/20 on swingup, at 5.6× and 9.5× lift
against the best real detector's 3.3× and 5.1×.

**The walker row is the one to dwell on.** That was the only task where the 5-member
ensemble ranked first, and a supervised model on 0.01-cost features **ties it to
within 0.0008** — at 1/193rd the attributable cost (§3). The ensemble's advantage
there was not information no cheap signal could reach; it was information nobody had
bothered to extract.

Three qualifications, because this is the strongest claim here:

- **It is an oracle at training time, not at deployment.** It needs labels to fit
  and none to run. That is exactly the available situation: train offline on
  simulator-labelled rollouts, deploy without the simulator. `is_oracle` is set on
  the class so it is never ranked as though it were a deployable method.
- **It bounds cheap features, not all detectors.** Disagreement scores need multiple
  models rolled forward and cannot be derived from one trace, so they are not among
  its features. At a non-reference cell on walker (`tau=4.050`) the ensemble does
  beat it — the tie holds at the paired operating point, not everywhere.
- **It is trained on contemporaneous divergence, not the k-step-ahead label**, so it
  is not even optimised for the task being scored. The true ceiling is likely
  higher, which makes the headroom larger rather than smaller.

The headroom is task-dependent: large where the model tracks the world well
(cartpole), near zero where it does not (walker). But on no task does an
unsupervised signal beat it.

## 3. Finding 2 — the cost metric is wrong

![Charging training reprices one detector by 193x](figures/fig1-cost-reaccounting.png)

*Hollow marks are inference-only cost, as commonly reported; filled marks add the
models a detector forces you to train. Six of seven detectors do not move. One
does, by 193x, and it is the only one that ranked first on accuracy.*

Inference-only cost prices a 5-member ensemble and its own cost-matched control
**identically at 5.0**. One needs five trained models; the other needs one.

Charging each detector only for what it forces you to pay beyond running the world
model you already wanted, in forward-pass equivalents:

| detector | training | inference | total |
|---|---|---|---|
| `step_index` | 0 | 5 | 5 |
| `latent_drift` | 0 | 500 | 500 |
| `motion_energy` | 0 | 500 | 500 |
| `conformal_latent` | 0 | 500 | 500 |
| `reconstruction_error` | 0 | 50,000 | 50,000 |
| `sampled_disagreement` | 0 | 250,000 | 250,000 |
| `ensemble_disagreement` | **48,000,000** | 250,000 | **48,250,000** |

| comparison | inference-only says | actually |
|---|---|---|
| ensemble vs its cost-matched control | **1.0×** | **193×** |
| ensemble vs `reconstruction_error` | 5× | **965×** |
| ensemble vs `latent_drift` | 500× | **96,500×** |

**This reverses walker/walk**, the one task where the ensemble ranked first. It
buys +0.0180 AUROC at 1.2× lift for 193× the cost of the control scoring 0.5247
against its 0.5427.

Training is one-off and inference recurs, so the ratio is not constant. The
crossover — where recurring inference equals one-off training — is **192,000
monitored rollouts**; this evaluation used **1,000**. Above the crossover the
premium converges to 5×, still for 0.0180 AUROC on one task of four. The cost
column does not rescue the ensemble at any deployment scale.

## 4. Finding 3 — cost does not buy accuracy

![Every seed, not a mean with an error bar](figures/fig3-seed-stability.png)

*Each dot is one seed's score at the paired reference cell. The ranking is what
replicates, so every seed is plotted rather than a mean with an error bar.*

Paired at a pre-registered reference cell: the densest cell at k=5, chosen by
comparable-pair count, which is a function of the labels alone and cannot favour
any detector. `auroc_ci_low` is the 95% lower bound, so a detector cannot win a
cell by having too few pairs to be measurably wrong.

| task | winner | its cost | ensemble's rank | ranking stable across seeds? |
|---|---|---|---|---|
| cartpole/balance | `reconstruction_error` | 1.0 | 5th of 7 | 3/3 |
| cartpole/swingup | **`conformal_latent`** | **0.01** | 3rd | 3/3 |
| cheetah/run | **`conformal_latent`** | **0.01** | 3rd | 3/3 |
| walker/walk | `ensemble_disagreement` | 5.0 | 1st | 3/3 |

A 0.01-cost detector wins 3 of 4. The identical ranking recurs in all three seeds
on every task.

**A sophisticated detector does beat the trivial baselines** — `conformal_latent`
takes two tasks — but it costs 0.01, the same tier as `latent_drift`. What fails to
pay is expenditure, not sophistication.

Two qualifications that matter more than the ranking:

**Reporting each detector's best cell is not a comparison.** Ensemble disagreement
reads **0.7984** at its own best threshold and **0.5204** at the paired cell on the
same task. It discriminates *catastrophic* divergence, not *typical* divergence.
Per-detector maxima also silently read different detectors at different thresholds.

**AUROC flatters a rare-positive problem.** Best lift anywhere is 3.3×
(`reconstruction_error` on balance, AUPRC 0.2796 against a base rate of 0.0839).
Everything else is 1.0–2.1×. The *winning* detector on walker/walk has lift 1.2× —
near-worthless operationally despite a passing gate.

## 5. Finding 4 — step-normalisation defeats the time confound

![On the diagonal, time explains nothing](figures/fig2-time-confound.png)

*One panel per detector, one point per task. On the identity line, time explained
nothing; below it, time explained that fraction of the reported association;
orange marks a point whose correlation changed sign once time was controlled.*

Correlation with rollout error is commonly reported **pooled** over every
(rollout, step) pair. Divergence grows with the rollout step and so does nearly
every uncertainty signal, so the two can correlate through the clock alone.

Across 10 unique DMC tasks, pooled versus step-controlled (correlation across
rollouts *within* each step, then averaged):

| detector | severe (of 10) | sign flips | worst shrinkage |
|---|---|---|---|
| **`conformal_latent`** | **0** | **0** | **0%** |
| `ensemble_disagreement` | 1 | 0 | 42% |
| `latent_drift` | 1 | 1 | 44% |
| `reconstruction_error` | 1 | 1 | 67% |
| `sampled_disagreement` | 2 | **2** | 68% |
| `motion_energy` | 3 | 0 | 91% |

*severe* = ≥40% of the association lost under step control.

`conformal_latent` is the only detector never affected, and its immunity is
**structural rather than empirical**: its scores are per-step conformal p-values,
so the clock is divided out before the score exists. 0% was predictable a priori.

The empirical content is the damage to the others — up to 91% of an apparent
association, and four of fifty pairs pointing the wrong way until time is
controlled. `sampled_disagreement`, the `u_s` analogue, is worst on both counts,
consistent with it also being the weakest performer.

**Calibration.** `step_index` contains no information about *which* rollout
diverges, by construction. Its pooled |ρ| reaches **0.5136** on cheetah/run
(median 0.0768 across tasks). On that task any pooled correlation below ~0.5 is
indistinguishable from reporting the step number.

## 6. Two hypotheses that failed

Reported because a pre-registered test that fails is a result, and because both
were registered before the data existed.

**The spread-ratio mechanism.** Across-rollout dispersion of imagined vs real
states ordered `reconstruction_error`'s performance *perfectly* on the original four
DMC tasks (13.047, 4.521, 1.033, 0.913 against 0.7782, 0.6905, 0.5599, 0.4728). The
pre-registered out-of-distribution test on ViZDoom returned ρ = **+0.75** against a
≥0.7 threshold — and should not be believed. Decomposed: +1.00 on the four points
the hypothesis came from (circular), +0.50 on three ViZDoom points with the
predicted ordering **reversed**. What remains is between-group separation across
groups differing in environment, modality, label metric, architecture *and*
training quality. The substantive prediction is contradicted outright:
`my_way_home` has a 183× smaller ratio than `walker/walk` and a *higher* AUROC.

**"The published headline is measuring the clock."** Predicted before running §5:
that pooled correlations were largely the time confound. **Wrong.** Median
shrinkage is −2% to 8% and the clock's median pooled |ρ| is 0.0768. The confound is
occasional and severe, not general.

## 7. What makes the numbers trustworthy

Each of these was learned by getting it wrong first, and each is enforced by a test
rather than a convention.

- **Every metric has a null.** `step_index` must read exactly `0.5000` and its
  AUPRC must equal the base rate. It read **0.3901** through an entire production
  sweep before this was pinned — the lead-time AUROC was time-confounded and no row
  was trustworthy. 218 mechanical tests over shapes and NaNs had missed it.
- **Detectors cannot see the label.** `Trace` structurally omits `divergence`; a
  leak is a type error.
- **`tau` is never defaulted** — callers state the threshold and results are swept.
- **Expensive detectors face a cost-matched control**, not only cheap baselines.
- **Determinism is a correctness requirement.** Labels come from thresholding
  divergence, so unseeded model sampling makes them depend on execution order.
- **Training is verified before detectors are read**, itself against a null: the
  model must beat predicting the mean frame. Three pixel runs failed this and were
  excluded rather than reported.
- **Duplicate environments are detected by fingerprint.** Many DMC tasks within a
  domain differ *only* in reward, which this pipeline never reads — `walker/stand`
  and `walker/walk` produced divergence identical to 15 significant figures.

## 8. Limitations

Stated plainly because they bound every claim above.

- **Scale.** 3.5M-parameter models; arXiv 2606.27326 uses 350M across 210 tasks.
  This is the first objection and it is a fair one.
- **One architecture family.** RSSM only. The detector claims are about detectors,
  but all evidence comes from one dynamics model.
- **The `u_s` comparison is not apples-to-apples.** Their inter-seed variance is
  across *denoising* seeds in a flow model; ours is prior-sampling variance in an
  RSSM. The defensible claim is "the analogous signal fails in our setting," not a
  refutation.
- **Finding 1 is n=1 per task, on 4 tasks.** The ceiling was computed at seed 0 on
  the four core tasks; the +0.13 headroom has not been shown to replicate across
  seeds, and the six added tasks have no ceiling yet.
- **The ceiling bounds cheap features, not every detector.** Disagreement scores
  need multiple models rolled forward and are not among its inputs, so it is an
  upper bound on single-trace detection rather than on detection in general.
- **Finding 4 is n=1 per task.** Ten tasks, one seed each. The three severe cases
  have not been shown to replicate across seeds.
- **ViZDoom is n=1** and its models trained unevenly (1.05× to 14.25× over the
  mean-frame baseline); the weakest barely cleared its gate.
- **Random-action rollouts.** No policy, so `action_entropy` — one of five intended
  trivial baselines — is unmeasurable, and state-action coverage is unrepresentative
  of deployment.
- **ECE is implemented but unwired.** Detector scores are unbounded and the
  score-to-probability mapping is an open choice.
- **Two label metrics** across the seven-point mechanism test (L2 on state vectors,
  1 − SSIM on frames). Unavoidable — no single metric is valid for both.

## 9. Reproducing it

Every run persists `traces.npz`, so any change to a metric, threshold or lead time
is a CPU rescore rather than a new GPU job.

```bash
pip install -e ".[dev]"                      # add [figures] for matplotlib
python -m pytest -m "not gpu and not dmc"        # 446 tests, no GPU

python scripts/rescore.py <run_dir>              # replay a full sweep in seconds
python scripts/compare_detectors.py <run_dirs>   # §2 and §4, paired + replication
python scripts/confound_check.py <run_dirs>      # §5, pooled vs step-controlled
python scripts/diagnose_divergence.py <run_dirs> # why a detector works, or does not
python scripts/mechanism_test.py <run_dirs>      # §6, the pre-registered test
python scripts/make_figures.py <run_dirs>        # the figures above
```

`make_figures.py` reads every number from `results.json` or recomputes it from
`traces.npz` — no figure hardcodes a result, and the cost figure's headline ratio
is computed into its own title. `--only confound` recomputes correlations from
traces and wants a compute node.

A GPU is needed only to change the models, the rollouts, or one of the two
disagreement detectors that must roll models forward.

## 10. References

- Hansen & Wang, *Hallucination in World Models is Predictable and Preventable*,
  [arXiv:2606.27326](https://arxiv.org/abs/2606.27326) — `u_r`, `u_f`, `u_s`, and
  the low-coverage account.
- *Foresight*, [arXiv:2606.23085](https://arxiv.org/abs/2606.23085) — the
  conformal/calibrated-latent line `conformal_latent` follows.
- RWM-U, [arXiv:2504.16680](https://arxiv.org/abs/2504.16680) — ensemble
  uncertainty propagated over rollouts.
- *Biased Dreams*, [arXiv:2604.25416](https://arxiv.org/abs/2604.25416) — argues
  epistemic UQ in latent models is fundamentally limited.
- The LLM analogues that ran this reckoning first: *The Illusion of Progress*
  [arXiv:2508.08285](https://arxiv.org/abs/2508.08285), *The Mirage of
  Hallucination Detection* [arXiv:2504.18114](https://arxiv.org/abs/2504.18114).
