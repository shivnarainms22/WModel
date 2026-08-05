# The world-model field is throwing away free labels

Eight methods for detecting when a world model's imagined rollout has gone wrong
appeared in about six months of 2026. Every one was evaluated on its own setup. None
was compared against another.

I built the comparison. The headline: **every one of those methods is unsupervised,
and a simulator hands you divergence labels for free. Taking them beats the best
published-style detector on 10 of 10 tasks — median +0.111 AUROC — including beating
a 5-model ensemble at 1/96,500th its cost.**

Three more findings below, two of them measurement errors the field is making. Two
hypotheses of my own died on the way; those are here too.

Everything below is reproducible from traces on disk in seconds, on a laptop:
[github.com/shivnarainms22/WModel](https://github.com/shivnarainms22/WModel).

---

## Why world models are the right place to run this experiment

The LLM hallucination-detection field went through this reckoning already. Once
rigorous comparisons were run, the papers were titled *"The Illusion of Progress"*
and *"The Mirage of Hallucination Detection"*: no uncertainty estimator was
consistently best, and simple baselines matched elaborate ones.

That took years, because getting ground truth meant human annotators arguing about
whether a paragraph was a hallucination.

World models don't have that problem. **Step the real simulator alongside the
imagined rollout under the same action sequence, and you know frame-by-frame when
the model drifted and by how much.** No annotators, no judge model, no contested
labels. The instrument is objective and it's sitting unused.

So: 10 DeepMind Control tasks, 3 ViZDoom scenarios, 9 detectors, 3 seeds on the core
tasks, ~1000 paired rollouts each.

## 1. Take the free labels, and a 0.01-cost detector beats everything

Every one of the eight methods is unsupervised. The stated motivation for staying
label-free is the cost of annotating divergence ground truth at scale.

**In a simulator setting there is no annotation.** That's the point above — the
labels fall out of stepping the sim.

So I took them. Gradient boosting on the features the cheap detectors already read,
trained to predict divergence five steps ahead, cross-fitted over rollouts so nothing
is ever scored by a model that saw it.

| task | previous best | | supervised | gain |
|---|---|---|---|---|
| cartpole/balance | reconstruction error | 0.766 | **0.935** | **+0.168** |
| cartpole/swingup | conformal latent | 0.795 | **0.956** | **+0.161** |
| acrobot/swingup | reconstruction error | 0.744 | **0.884** | **+0.140** |
| pendulum/swingup | latent drift | 0.750 | **0.881** | **+0.131** |
| cheetah/run | conformal latent | 0.626 | **0.746** | **+0.120** |
| ball in cup/catch | conformal latent | 0.558 | **0.660** | **+0.103** |
| reacher/easy | latent drift | 0.627 | **0.723** | **+0.096** |
| finger/spin | **ensemble** (5 models) | 0.675 | **0.711** | +0.036 |
| walker/walk | **ensemble** (5 models) | 0.538 | **0.554** | +0.016 |
| hopper/hop | **ensemble** (5 models) | 0.567 | **0.582** | +0.015 |

**10 of 10 tasks. Median +0.111 AUROC.**

And read the last three rows against §2: those are the tasks where a five-member
ensemble was the best thing available. A gradient-boosted tree beats it on all three
— at **1/96,500th the attributable cost**.

The honest costs, because there are two:

- **It needs a simulator** to generate offline training labels. The unsupervised
  methods work on any world model. That's a real restriction — and it is satisfied in
  exactly the setting all eight papers evaluate on.
- **It's trained and evaluated at one lead time** (5 steps). A deployed detector has
  to pick a horizon too, so this isn't an unfair advantage, but it does mean one model
  per horizon.

What it is *not* is a compute story. 500 forward-pass equivalents against the
ensemble's 48,250,000.

## 2. The cost metric everyone reports understates ensembles by 193×

Ensemble disagreement — train N models, measure how much they disagree about the
future — is the most-cited signal in this space. Its cost is reported as inference
cost: five models rolled forward is 5×.

But the honest comparison for a 5-member ensemble is **one model rolled five times
under different noise**. Same inference budget. And priced inference-only, those two
are *identical at 5.0*.

They are not identical. One needs five *trained* models; the other needs one.

Charging each detector only for what it forces you to pay beyond running the world
model you already wanted:

| comparison | inference-only says | actually |
|---|---|---|
| ensemble vs its cost-matched control | **1.0×** | **193×** |
| ensemble vs reconstruction error | 5× | **965×** |
| ensemble vs latent drift | 500× | **96,500×** |

![cost re-accounting](figures/fig1-cost-reaccounting.png)

This reverses the one task where the ensemble ranked first. It buys **+0.018 AUROC at
1.2× lift for 193× the cost** of the control it beats.

Training is one-off and inference recurs, so the ratio isn't constant. The crossover
— where recurring inference equals one-off training — is **192,000 monitored
rollouts**. This evaluation used 1,000. Above the crossover the premium falls to 5×,
still for 0.018 AUROC on one task of four.

## 3. Reporting each detector's best threshold is not a comparison

Ensemble disagreement scores **0.7984** at its own best operating point and **0.5204**
at a paired point chosen without reference to any detector's score — on the same task,
same data, same lead time.

Both numbers are real. The first is a per-detector maximum over ~40 cells, and it
silently reads different detectors at different thresholds. It also sits far out in
the tail where only ~50 positives survive.

The honest reading: **ensemble disagreement discriminates catastrophic divergence, not
typical divergence.** Which is a finding, but not the one the headline number implies.

And AUROC flatters a rare-positive problem. Best lift anywhere is 3.3×. The *winning*
detector on walker/walk has lift 1.2× — operationally near-worthless despite clearing
a passing gate.

## 4. Step-normalise your signal, or time will eat it

The standard way to validate an uncertainty signal is to correlate it with realised
rollout error, pooled over every (rollout, step) pair. The flagship paper reports a strong correlation (ρ≈0.8) that way.

Divergence grows with the rollout step. So does nearly every uncertainty signal. They
can correlate through the clock alone, whether or not the signal knows *which* rollout
is going wrong.

I measured how much. My prediction — that the confound was large and general — was
**wrong**: median shrinkage under step control is ~0–8%. But the tail is ugly.

![time confound](figures/fig2-time-confound.png)

Across 10 tasks and 6 detectors: **8 of 50 detector-task pairs lost ≥40% of their
apparent association**, worst 91%, and **4 pairs changed sign** once time was
controlled. On one task a signal containing *zero information about which rollout
diverges* reaches |ρ| = 0.51 — outranking **four of the six** real detectors on that
same metric.

One detector was untouched: 0 severe cases, 0 sign flips, worst case 0%. It's the one
that **calibrates per step by construction** — it asks how extreme this latent is
relative to other rollouts *at the same step*, so the clock is divided out before the
score exists.

That's not luck, it's design, and it's the takeaway: **step-normalise the signal and
the confound cannot reach it.**

## What I got wrong

Both of these were pre-registered and both failed, which is why they're here.

**A mechanism that didn't generalise.** Across-rollout dispersion of imagined vs real
states ordered detector performance *perfectly* on the first four tasks. Its
pre-registered out-of-distribution test returned ρ = +0.75 against a ≥0.7 threshold —
and shouldn't be believed. Decomposed: +1.00 on the four points the hypothesis came
from (circular), +0.50 on three new points with the predicted ordering **reversed**.
The substantive prediction is contradicted outright: one task has a 183× smaller
dispersion ratio and a *higher* AUROC.

**"The headline is measuring the clock."** See §3. Wrong. The confound is occasional
and severe, not general.

## What this is not

- **Small models.** 3.5M parameters against the 350M the flagship paper uses across
  210 tasks. That's the first fair objection and I can't answer it.
- **One architecture.** RSSM only.
- **Not a novelty claim.** That supervision beats unsupervised UQ is established in the
  LLM literature. Supervised classification with world-model backbones exists too —
  but for *task* outcomes, not model divergence. What I could not find anywhere in the
  world-model literature I surveyed is a supervised baseline or an upper bound at
  all — though absence of evidence in a survey is not proof of absence.
- **n=1 per task** for findings 3 and 4 on the 10-task set.

## What it is

A head-to-head that didn't exist, with objective labels, cost-matched comparisons, a
null test on every metric, and both failures reported at the same length as the
successes.

If you work on this: **report step-controlled correlations, price your ensemble's
training, pick your operating point before you look at scores, and train on the labels
your simulator is already giving you for free.** That last one was worth +0.111 AUROC
on every task I tried.

Code, traces, and the full write-up with limitations:
[github.com/shivnarainms22/WModel](https://github.com/shivnarainms22/WModel)
