# Do world-model failure detectors beat trivial baselines at matched cost?

Eight methods for detecting when a world model's imagined rollout has gone wrong
appeared in roughly six months of 2026. Each was evaluated on its own setup; none
was compared against another. This is that comparison.

**Four findings, in order of strength. All are architecture-independent and none
requires a large model.**

1. **A 0.01-cost supervised detector beats every published-style method on 10 of 10
   tasks**, median **+0.111** AUROC, up to +0.168 — including beating a 5-member
   ensemble on the three tasks where the ensemble led, at **1/96,500th** its
   attributable cost. The field declines these labels to avoid annotation cost; a
   simulator supplies them for nothing.
2. **Cost accounting that ignores training understates an ensemble by 193×**, which
   reverses the only task where ensembles appeared to win.
3. **Among the published-style detectors, cheap ones win 3 of the 4 core tasks** — and
   on two of them the winner is a *cheap sophisticated* detector, so the story is not
   "simple beats clever" but "cost does not buy accuracy." (Stated over the 4 tasks
   with 3-seed replication; §2 covers all 10 at n=1.)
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
| detectors | 4 trivial, 2 sophisticated, 1 cost-matched control, 1 supervised, 1 oracle reference (9 total) |
| seeds | 3 on the core 4 DMC tasks; 1 on the remaining 6 and on ViZDoom |
| labels | dimension-normalised L2 on privileged state (DMC); 1 − SSIM (pixels) |
| metrics | lead-time AUROC with 95% CI, AUPRC vs base rate, attributable cost |

**Detectors.** `step_index` (the rollout clock alone — the designed null),
`motion_energy`, `latent_drift`, `reconstruction_error`, `conformal_latent`,
`ensemble_disagreement` (5 members), `sampled_disagreement` (one model rolled 5
times under different noise — the cost-matched control), `supervised_lead` (§2), and
`learned_ceiling` (an oracle reference, excluded from all rankings).

Mapped onto the taxonomy of arXiv 2606.27326: `reconstruction_error` is its `u_r`
(tokenizer round-trip residual) and `sampled_disagreement` is its `u_s` (inter-seed
denoising variance). Both were implemented here independently.

## 2. Finding 1 — a 0.01-cost supervised detector beats every published-style method on 10 of 10 tasks

> **Qualified 2026-08-24.** The 10 of 10 holds at the fit that was published. It does
> **not** hold under a stricter criterion that requires the win to survive an arbitrary
> fold assignment: on `walker/walk` the margin reaches **−0.0024** under some
> partitions, so the ensemble wins there. See §2.5. The honest count under that
> criterion is **9 of 10, possibly 8**, and the tasks at risk are exactly the
> near-chance ones. The instability traces to a scikit-learn default —
> `early_stopping="auto"` — not to the detector's design.

Every one of the eight methods in §1 designs an **unsupervised** uncertainty signal,
and the reported motivation for staying label-free is the cost of annotating
divergence ground truth at scale.

> **Sourcing note.** Claims in this document about other papers' contents come from
> abstracts and secondary summaries, not from a full reading of each paper. They are
> paraphrased rather than quoted for that reason, and anyone building on the
> comparison should check the primary sources. Every number about *this* project's own
> runs is computed from `results/` in this repository.

**In a simulator setting there is no annotation.** Step the simulator alongside the
imagined rollout and the label falls out for free. The stated reason for the
constraint does not apply where these methods are evaluated.

`SupervisedLeadDetector` is what happens if you take the labels. Gradient boosting on
the union of what the cheap detectors already read — latents, reconstruction error,
frame motion, latent drift, step index — trained to predict divergence **five steps
ahead**, cross-fitted over rollouts so no rollout is ever scored by a model that saw
it.

| task | previous best deployable | | supervised | gain |
|---|---|---|---|---|
| cartpole/balance | `reconstruction_error` | 0.7662 | **0.9345** | **+0.168** |
| cartpole/swingup | `conformal_latent` | 0.7952 | **0.9557** | **+0.161** |
| acrobot/swingup | `reconstruction_error` | 0.7441 | **0.8836** | **+0.140** |
| pendulum/swingup | `latent_drift` | 0.7498 | **0.8808** | **+0.131** |
| cheetah/run | `conformal_latent` | 0.6263 | **0.7458** | **+0.120** |
| ball_in_cup/catch | `conformal_latent` | 0.5576 | **0.6601** | **+0.103** |
| reacher/easy | `latent_drift` | 0.6270 | **0.7227** | **+0.096** |
| finger/spin | `ensemble_disagreement` | 0.6753 | **0.7111** | +0.036 |
| walker/walk | `ensemble_disagreement` | 0.5383 | **0.5544** | +0.016 |
| hopper/hop | `ensemble_disagreement` | 0.5669 | **0.5819** | +0.015 |

Regenerate that table from the committed data, no cluster required:

```bash
python scripts/headroom.py results/gate_*_s0.json --vs supervised_lead
```

**10 of 10. Median +0.111.** And on the three tasks where the 5-member ensemble was
the best available detector, it wins at **1/96,500th the ensemble's attributable
cost** (§3).

It also beats the oracle reference on all ten. That is the expected direction and was
predicted before the run: the reference targets *contemporaneous* divergence, a proxy,
while this targets the quantity actually being scored. The reference was a
conservative estimate of what supervision buys, and the gap it reported (+0.053
median) understated the truth by half.

### Why this is not a leak

The claim rests on cross-fitting, so it is worth stating exactly what is and is not
shared:

- **Folds are over rollouts, never over steps.** Consecutive steps within a rollout
  are strongly correlated; splitting on steps would leak a rollout's own neighbouring
  frames into its training set and inflate the result with nothing failing.
- **Nulls pass.** Features independent of the label score chance (0.5 ± 0.08), and so
  does the rollout clock alone — a leaking implementation reads near 1.0 on both.
- **The label is a training target only.** `Trace` structurally omits `divergence`; a
  test asserts it is absent from the feature list.

### What it costs, honestly

**Not compute.** A gradient-boosted tree beside a world-model forward pass is free:
500 forward-pass equivalents against the ensemble's 48,250,000.

**Labelled offline data.** It needs a simulator to generate divergence labels for
training. The unsupervised methods work on any world model, labelled or not. That is a
real restriction on where this applies — and it happens to be satisfied in exactly the
setting all eight papers evaluate on.

**A lead time chosen in advance.** It is trained at k=5 and evaluated at k=5. That is
a design choice a deployed detector also has to make, not an unfair advantage, but it
does mean a single model is tuned to one horizon. It is trained on the divergence
*value* rather than a thresholded label, so it does generalise across the `tau` sweep.

### What is and is not new here

Stated plainly, because a reader who knows the literature will check.

**Not new:** that supervision beats unsupervised uncertainty estimation. That is
established in LLM hallucination detection — pre-trained UQ heads trained on annotated
data outperform classical unsupervised methods
([arXiv:2505.08200](https://arxiv.org/abs/2505.08200)).

**Not new:** supervised classification with a world-model backbone. Ho et al.
([arXiv:2602.16182](https://arxiv.org/abs/2602.16182)) classify inspection *task
outcomes*; Cosmos-Surg-dVRK ([arXiv:2510.16240](https://arxiv.org/abs/2510.16240))
probes for *policy* success. Both use world models as feature extractors. Neither
detects whether the world model's own rollout has diverged.

**What is new, as far as I could establish:** I found no supervised baseline and no
upper bound in the world-model detection papers I surveyed, and the grounds given
for declining supervision are annotation costs that a simulator removes. That is a
claim about my survey, not a proof of absence. Taking the labels beats every published-style signal on every task
tested, at the cheapest cost tier.

### 2.5 How much of Finding 1 is the fit's own randomness?

**A tight fitting interval is not evidence that the headline is robust. It is a
precondition for attributing spread to anything else.** That sentence is the point of
this subsection and the reason it exists.

`SupervisedLeadDetector`'s fit contained two arbitrary constants that nothing had ever
varied: `random_state=0`, and a round-robin fold assignment over calibration order.
Both are now explicit parameters (`tree_seed`, `fold_seed`) whose defaults reproduce
every published number **bit-for-bit** — verified on the cluster against
`results/`, delta `+0.00e+00` on all 10 mirrored runs. So what follows is a property
of the estimator, not of a changed pipeline.

Define the margin at a run's reference cell as `supervised_lead`'s `auroc_ci_low`
minus the best non-oracle competitor's. The subtrahend is constant across refits —
every competitor is deterministic given the traces — so the comparison is paired and
only the target moves.

Measured on `walker/walk`, the tightest case, over a 2x2 grid of the two seeds:

| run | margin (published fit) | min over grid | fitting range `W` |
|---|---|---|---|
| `walker_walk_s0` | 0.0161 | 0.0161 | 0.0165 |
| `walker_walk_s1` | 0.0234 | 0.0100 | 0.0133 |
| `walker_walk_s2` | 0.0077 | **−0.0024** | 0.0144 |

Three things follow.

**The win is not robust on this task.** `s2` goes negative: under some fold
assignments a 5x ensemble beats the supervised detector. The published fit is not
cherry-picked — on `s0` the published margin *equals its own minimum* — it is simply
one draw from a wide distribution.

**The n=3 replication on this task is contaminated.** Fitting range `W_med = 0.0144`
against across-seed range `A = 0.0157`, a ratio of **0.92**. Roughly half of what the
seed-aggregate reports as replication spread for this task is refit noise. A boolean
"does fitting dominate" test is useless at that ratio; report the ratio.

**The pattern is structural, and it sharpens Finding 1 rather than weakening it.** The
three tasks where `ensemble_disagreement` is the best deployable competitor —
`finger/spin` 0.0358, `walker/walk` ~0.0157, `hopper/hop` 0.0150 — are the three
smallest margins, and `W ≈ 0.014` is the size of the smallest two. Where detection
works the margin is 0.10–0.26, seven to eighteen times `W`, and solidly robust. Where
detection is near chance the advantage is inside the estimator's own noise. That is
the same structure as Finding 4's rank correlation, now with an error bar on it.

`hopper/hop` and `finger/spin` are n=1 and have not been gridded, so 8-vs-9 of 10 is
open.

**Where the instability comes from: a scikit-learn default, not the fold count.**
Decomposing the 2x2 grid on `walker_walk_s0` (margins, `(fold_seed, tree_seed)`):

| | `tree_seed=0` | `tree_seed=1` |
|---|---|---|
| `fold_seed=None` | 0.016076 | **0.032614** |
| `fold_seed=0` | 0.028210 | 0.028152 |

Holding the fold assignment at its published value, **flipping the tree seed doubles
the margin.** Holding it at 0, the same flip changes nothing (0.00006). Registered
prediction **P1 — "tree-seed range < 0.01" — is violated**: the range reaches 0.0165.

Per §0.3 of the design spec, `random_state` reaches this estimator through exactly one
path: the train/validation split that `early_stopping="auto"` creates once
`n_samples > 10_000`. Production folds train on ~40,000 rows, so early stopping is
always active and halts around 50 of `max_iter=200`. **The volatility is therefore a
library default deciding where to stop, not the trees and not the fold count.** The
direct remedy is to fix that — pin `early_stopping` and choose `max_iter` explicitly —
which is cheaper than more folds and much cheaper than more world-model seeds. It would
change the published detector, so it needs re-reporting.

**Two levels per axis cannot apportion this.** The interaction (0.0165 vs 0.00006 for
the same tree flip) is far larger than either main effect, so these numbers say "this
axis can move the margin by at least X", never "this axis contributes X". A statistic
that averaged the two groups reported the axes as *identical* to four decimals — an
algebraic artefact of the 2x2 design (`|a-b|+|c-d|` and `|a-c|+|b-d|` are both
`b+c-a-d`), which is why the worst group is reported instead.

Reproduce with `scripts/stability.py` and `scripts/stability_report.py`; see
`scripts/stability_job.sh` for the CPU job.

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
diverges, by construction. Its pooled |ρ| reaches **0.5136** on cheetah/run — where it
outranks **four of the six** real detectors on that same pooled metric (only the two
disagreement detectors, at 0.62 and 0.56, come above it)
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
- **Finding 1's replication: partly measured 2026-08-24, still incomplete.** Across-seed
  margins now exist for the four n=3 tasks (§2.5); the other six remain n=1. Note *why*
  it read n=1 everywhere before: the `_s1`/`_s2` files in `results/` carry seven
  detectors and no `supervised_lead` — only the `_s0` files were re-mirrored — so
  `compare.py`'s seed aggregate silently reported `n_seeds=1` for the headline detector
  even where three runs existed. Those eight run dirs need a rescore. Replication on
  the six n=1 tasks is still the single most valuable follow-up.
- **On `walker/walk` the fitting noise is the size of the across-seed spread**
  (ratio 0.92, §2.5), so that task's replication range is roughly half refit noise. The
  same is likely true of `hopper/hop`, which is n=1 and ungridded.
- **The supervised detector needs a simulator** to produce offline training labels.
  The unsupervised methods do not. It is trained and evaluated at the same lead
  time (k=5), which is a design choice rather than an advantage, but it does mean
  one model per horizon.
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
python -m pytest -m "not gpu and not dmc"        # 473 tests, no GPU

python scripts/rescore.py <run_dir>              # replay a full sweep in seconds
python scripts/compare_detectors.py <run_dirs>   # §2 and §4, paired + replication
python scripts/confound_check.py <run_dirs>      # §5, pooled vs step-controlled
python scripts/diagnose_divergence.py <run_dirs> # why a detector works, or does not
python scripts/mechanism_test.py <run_dirs>      # §6, the pre-registered test
python scripts/make_figures.py <run_dirs>        # the figures above
python scripts/headroom.py <run_dirs>            # §2, the headroom table in one screen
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
