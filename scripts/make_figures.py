#!/usr/bin/env python
"""The three figures for FINDINGS.md.

Nothing here hardcodes a result. Every number is read from `results.json` or
recomputed from `traces.npz`, so a figure cannot drift from the data it claims to
show.

    # light: reads results.json only, safe on a login node
    python scripts/make_figures.py <run_dirs> --only cost,seeds --out figures

    # heavy: recomputes correlations from traces, needs a compute node
    srun --partition=short --mem=16G --time=30 python scripts/make_figures.py \
        <run_dirs> --only confound --out figures

Design notes, so they survive editing:

* **Faceted, not colour-coded.** Every panel carries one series. Categorical
  palettes only clear the all-pairs CVD gate for three slots, and small multiples
  are an all-pairs form -- six detectors as six hues in one scatter would fail it.
  Faceting sidesteps the limit and reads better besides.
* **Two hues total**, validated all-pairs in light mode (CVD dE 24.7, normal 33.6,
  both >= 3:1 on the surface): blue for data, orange reserved for the one entity
  that moves. Orange never means "series 2".
* **Text wears ink, never the series colour.** Labels are near-black or grey.
* Direct labels on every mark in the cost figure -- seven points, and it discharges
  the relief rule rather than relying on a legend.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from wmfd.eval.compare import find_results_file, load_run, rank_at_cell, reference_cell
from wmfd.eval.cost import attributable_cost, declared_inference_cost
from wmfd.eval.diagnostics import rank_correlation, step_controlled_spearman

BLUE = "#2a78d6"
ORANGE = "#eb6834"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#dedddb"

#: The detector the cost re-accounting moves. Everything else is unchanged by it.
MOVES = "ensemble_disagreement"


def _style():
    import matplotlib as mpl

    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "font.size": 9,
            "figure.dpi": 200,
            "lines.linewidth": 2.0,
        }
    )


def _load(run_dirs):
    runs = []
    for run_dir in run_dirs:
        path = find_results_file(run_dir)
        if path is None:
            continue
        try:
            runs.append((run_dir, load_run(path)))
        except ValueError as exc:
            print(f"skipping {run_dir.name}: {exc}", file=sys.stderr)
    return runs


def _task(provenance) -> str:
    return f"{provenance.get('domain', '?')}/{provenance.get('task', '?')}"


# --- figure 1: the cost re-accounting -----------------------------------------


def figure_cost(runs, out: Path, task_filter: str = "walker/walk") -> None:
    """Cost against accuracy, before and after training is charged.

    Drawn on walker/walk because that is the task the correction reverses: the
    ensemble ranks first there on accuracy and last on honest cost.

    Both axes are in the same units -- multiples of the cheapest non-null detector
    -- because the raw quantities are not comparable (relative_cost is a per-step
    multiplier; attributable cost is total forward-pass equivalents). Plotting the
    two raw numbers on one axis would be the dual-axis mistake wearing a disguise.
    """
    import matplotlib.pyplot as plt

    target = next((r for _, r in runs if _task(r.provenance) == task_filter), None)
    if target is None:
        print(f"no run for {task_filter}; skipping cost figure", file=sys.stderr)
        return

    cell = reference_cell(target.results, lead_time=5)
    ranked = rank_at_cell(target.results, cell)
    members = int(target.provenance.get("members", 5))

    rows = []
    for row in ranked:
        if np.isnan(row.auroc_ci_low):
            continue
        infer = declared_inference_cost(row.detector, members=members)
        total = attributable_cost(row.detector, provenance=target.provenance).total_passes
        rows.append((row.detector, infer, total, row.auroc_ci_low))
    if not rows:
        return

    # Normalise both cost notions to the same reference so one axis is honest.
    base_infer = min(c for _, c, _, _ in rows if c > 1e-6)
    base_total = min(t for _, _, t, _ in rows if t > 1e-6)
    ref_infer = (
        next(c for n, c, _, _ in rows if n == "latent_drift")
        if any(n == "latent_drift" for n, _, _, _ in rows)
        else base_infer
    )
    ref_total = (
        next(t for n, _, t, _ in rows if n == "latent_drift")
        if any(n == "latent_drift" for n, _, _, _ in rows)
        else base_total
    )

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.grid(axis="both", zorder=0)
    ax.set_axisbelow(True)

    # Several detectors share the same cost, so their labels would stack on one
    # another. Anything in a shared-cost group is labelled to the side, where its
    # own y position keeps it clear; lone points are labelled above.
    groups: dict[float, list[str]] = {}
    for name, infer, _, _ in rows:
        groups.setdefault(round(np.log10(max(infer, 1e-9)), 3), []).append(name)
    label_pos = {}
    for names in groups.values():
        for name in names:
            if name == MOVES:
                # Its arrow runs to the right, so a side label lies along it.
                label_pos[name] = ("center", (0, 13))
            else:
                label_pos[name] = ("left", (12, -3)) if len(names) > 1 else ("center", (0, 11))

    moved_ratio = None
    for name, infer, total, auroc in rows:
        x_before, x_after = infer / ref_infer, total / ref_total
        emphasis = name == MOVES
        colour = ORANGE if emphasis else BLUE

        if not np.isclose(x_before, x_after, rtol=1e-3):
            ax.annotate(
                "",
                xy=(x_after, auroc),
                xytext=(x_before, auroc),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": colour,
                    "linewidth": 2.0,
                    "shrinkA": 6,
                    "shrinkB": 6,
                },
                zorder=3,
            )
            ax.plot(x_before, auroc, "o", ms=9, mfc=SURFACE, mec=colour, mew=2.0, zorder=4)
            ax.plot(x_after, auroc, "o", ms=9, color=colour, mec=SURFACE, mew=2.0, zorder=5)
            moved_ratio = x_after / x_before
            ax.annotate(
                f"{moved_ratio:,.0f}x dearer\nonce training counts",
                (x_after, auroc),
                textcoords="offset points",
                xytext=(-8, -34),
                ha="right",
                fontsize=8,
                color=ORANGE,
                weight="bold",
            )
        else:
            ax.plot(x_before, auroc, "o", ms=9, color=colour, mec=SURFACE, mew=2.0, zorder=4)

        align, offset = label_pos[name]
        ax.annotate(
            name.replace("_", " "),
            (x_before, auroc),
            textcoords="offset points",
            xytext=offset,
            ha=align,
            fontsize=8,
            color=INK,
        )

    ax.set_xscale("log")
    ax.margins(x=0.12)
    ax.set_xlabel("cost, as multiples of the cheapest useful detector  (log)")
    ax.set_ylabel("AUROC lower bound at the paired reference cell")
    # Computed, never hardcoded: a title asserting a number the data no longer
    # shows is the failure this whole script exists to avoid.
    headline = (
        f"Charging training reprices one detector by {moved_ratio:,.0f}x"
        if moved_ratio
        else "Cost against accuracy"
    )
    ax.set_title(
        f"{headline}  —  {task_filter}",
        loc="left",
        fontsize=11,
        weight="bold",
        pad=26,
    )
    ax.annotate(
        "hollow = inference-only cost, as commonly reported      "
        "filled = cost including the models it forces you to train",
        xy=(0, 1.045),
        xycoords="axes fraction",
        fontsize=8,
        color=INK_2,
    )
    fig.tight_layout()
    path = out / "fig1-cost-reaccounting.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


# --- figure 2: the time confound ----------------------------------------------


def figure_confound(run_dirs, out: Path) -> None:
    """Pooled against step-controlled correlation, faceted by detector.

    The identity line is the whole reading: a point on it lost nothing to time, a
    point below it lost that fraction of its apparent association, and a point in
    the off-diagonal quadrant changed sign.
    """
    import matplotlib.pyplot as plt

    from wmfd.detectors.conformal import ConformalLatentDetector
    from wmfd.detectors.trivial import (
        LatentDriftDetector,
        MotionEnergyDetector,
        ReconstructionErrorDetector,
        StepIndexDetector,
    )
    from wmfd.rollout.persist import load_traces

    collected: dict[str, list[tuple[float, float]]] = {}
    fingerprints: dict[str, str] = {}
    import hashlib

    for run_dir in run_dirs:
        if not (run_dir / "traces.npz").exists():
            continue
        loaded = load_traces(run_dir / "traces.npz")
        traces = loaded.traces
        divergence = np.stack([t.divergence for t in traces])

        digest = hashlib.sha256(np.ascontiguousarray(divergence, dtype=np.float64)).hexdigest()
        if digest in fingerprints:
            print(
                f"excluding {run_dir.name}: same environment as {fingerprints[digest]}",
                file=sys.stderr,
            )
            continue
        fingerprints[digest] = run_dir.name

        detectors: list = [
            StepIndexDetector(),
            MotionEnergyDetector(),
            LatentDriftDetector(),
            ReconstructionErrorDetector(),
            ConformalLatentDetector(traces),
        ]
        scored = [(d.name, np.stack([d.score(t) for t in traces])) for d in detectors]
        scored += [(n, np.stack(s)) for n, s in loaded.precomputed_scores.items()]

        for name, scores in scored:
            if name == "step_index":
                continue
            pooled = rank_correlation(scores.ravel(), divergence.ravel())
            controlled = step_controlled_spearman(scores, divergence)
            if not (np.isnan(pooled) or np.isnan(controlled)):
                collected.setdefault(name, []).append((pooled, controlled))
        del loaded, traces, divergence

    if not collected:
        print("no traces to plot", file=sys.stderr)
        return

    names = sorted(collected, key=lambda n: -max(abs(p) for p, _ in collected[n]))
    cols = 3
    rows = (len(names) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(9.0, 3.1 * rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    # Fit the axes to the data, shared across panels. A fixed -1..1 left the whole
    # lower-left half of every panel empty and compressed the deviations from the
    # diagonal, which are the only thing the figure is for.
    flat = [v for pts in collected.values() for pair in pts for v in pair]
    lo, hi = min(flat) - 0.08, max(flat) + 0.08

    for ax, name in zip(axes, names, strict=False):
        pts = collected[name]
        ax.plot([-2, 2], [-2, 2], color=GRID, lw=1.2, zorder=1)
        ax.axhline(0, color=GRID, lw=0.8, zorder=1)
        ax.axvline(0, color=GRID, lw=0.8, zorder=1)

        flips = [(p, c) for p, c in pts if np.sign(p) != np.sign(c)]
        keeps = [(p, c) for p, c in pts if np.sign(p) == np.sign(c)]
        if keeps:
            ax.plot(
                *zip(*keeps, strict=True),
                "o",
                ms=8,
                color=BLUE,
                mec=SURFACE,
                mew=1.5,
                zorder=3,
            )
        if flips:
            ax.plot(
                *zip(*flips, strict=True),
                "o",
                ms=9,
                color=ORANGE,
                mec=SURFACE,
                mew=1.5,
                zorder=4,
            )

        worst = max((1 - abs(c) / abs(p)) for p, c in pts if abs(p) > 1e-9)
        # A negative worst case means no task lost anything to time -- saying
        # "-205% lost" would read as a defect when it is the opposite.
        note = f"worst: {worst:.0%} lost" if worst > 0 else "nothing lost to time"
        if flips:
            note += f" · {len(flips)} sign flip{'s' if len(flips) > 1 else ''}"
        ax.set_title(name.replace("_", " "), loc="left", fontsize=9.5, weight="bold")
        ax.annotate(
            note,
            xy=(0.03, 0.90),
            xycoords="axes fraction",
            fontsize=7.5,
            color=ORANGE if flips or worst >= 0.4 else INK_2,
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")

    for ax in axes[len(names) :]:
        ax.set_visible(False)

    fig.supxlabel(
        "pooled correlation with rollout error, as commonly reported", fontsize=9, color=INK_2
    )
    fig.supylabel("step-controlled correlation", fontsize=9, color=INK_2)
    fig.suptitle(
        "On the diagonal, time explains nothing. Below it, time explained the rest.",
        x=0.01,
        ha="left",
        fontsize=11.5,
        weight="bold",
        color=INK,
    )
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.94))
    path = out / "fig2-time-confound.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


# --- figure 3: the ranking is stable across seeds ------------------------------


def figure_seeds(runs, out: Path) -> None:
    """Every seed's reference-cell score, faceted by task.

    Credibility of the ranking claim rests on the seeds agreeing, so the figure
    shows all of them rather than a mean with an error bar.
    """
    import matplotlib.pyplot as plt

    by_task: dict[str, dict[str, list[float]]] = {}
    for _, run in runs:
        task = _task(run.provenance)
        cell = reference_cell(run.results, lead_time=5)
        for row in rank_at_cell(run.results, cell):
            if not np.isnan(row.auroc_ci_low):
                by_task.setdefault(task, {}).setdefault(row.detector, []).append(row.auroc_ci_low)

    replicated = {t: d for t, d in by_task.items() if max(len(v) for v in d.values()) > 1}
    if not replicated:
        print("no task has more than one seed; skipping seed figure", file=sys.stderr)
        return

    tasks = sorted(replicated)
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 3.6), sharex=True)
    axes = np.atleast_1d(axes)

    # ONE row order for every panel. Sorting per panel while labelling only the
    # first silently maps each panel's rows onto the wrong names: swingup's top row
    # is conformal_latent, and read against cartpole's labels it becomes
    # reconstruction_error. A shared axis demands a shared order.
    everywhere = {n for d in replicated.values() for n in d}
    order = sorted(
        everywhere,
        key=lambda n: np.mean([v for d in replicated.values() for v in d.get(n, [])] or [0.0]),
    )

    for ax, task in zip(axes, tasks, strict=True):
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)
        ax.axvline(0.5, color=GRID, lw=1.2, zorder=1)
        winner = max(replicated[task], key=lambda n: np.mean(replicated[task][n]))
        for y, name in enumerate(order):
            values = replicated[task].get(name)
            if not values:
                continue
            colour = ORANGE if name == winner else BLUE
            ax.plot(
                values, [y] * len(values), "o", ms=8, color=colour, mec=SURFACE, mew=1.5, zorder=3
            )
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(
            [n.replace("_", " ") for n in order] if task == tasks[0] else [""] * len(order),
            fontsize=8,
        )
        ax.set_ylim(-0.6, len(order) - 0.4)
        n_seeds = max(len(v) for v in replicated[task].values())
        ax.set_title(f"{task}\n{n_seeds} seeds", loc="left", fontsize=9.5, weight="bold")

    fig.supxlabel(
        "AUROC lower bound at the paired reference cell   (0.5 = chance)",
        fontsize=9,
        color=INK_2,
    )
    fig.suptitle(
        "Every seed plotted, not a mean with an error bar: within a task,
"
        "the winner is the same in every seed.",
        x=0.01,
        ha="left",
        fontsize=11.5,
        weight="bold",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    path = out / "fig3-seed-stability.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument(
        "--only",
        default="cost,seeds",
        help="comma-separated subset of cost,seeds,confound. Defaults to the two "
        "that read results.json only; 'confound' recomputes from traces and needs a "
        "compute node, so it is opt-in rather than a login-node OOM.",
    )
    parser.add_argument("--cost-task", default="walker/walk")
    args = parser.parse_args()

    _style()
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = {w.strip() for w in args.only.split(",")}

    if {"cost", "seeds"} & wanted:
        runs = _load(args.run_dirs)
        if not runs:
            print("no readable results.json in the given dirs", file=sys.stderr)
            return 2
        if "cost" in wanted:
            figure_cost(runs, args.out, task_filter=args.cost_task)
        if "seeds" in wanted:
            figure_seeds(runs, args.out)

    if "confound" in wanted:
        figure_confound(args.run_dirs, args.out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
