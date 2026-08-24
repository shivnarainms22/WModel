"""Aggregate the stability sweep: N4b, the across-seed range, and the budget.

Reads one `stability*.json` per run dir and reports three things:

1. **N4b** -- does the reference refit reproduce the `auroc_ci_low` already stored
   in `results/<run>.json`? If it does not, the refit is not reproducing the
   published number and every margin below is measuring something else. That
   check gates believing any of the rest, so it is printed first and loudest.
2. **A(t)**, the across-seed range of the margin, for tasks with more than one
   seed. This is the denominator of the two-level budget and needs only the
   reference replicate, which is why it is available from a 1-replicate pass.
3. **W(d)** and the budget, but only where a run actually holds more than one
   replicate. A single-replicate pass reports `--` rather than `0.0`: a range of
   zero would read as "no fitting variance" when it means "not measured".

Reads only JSON. No traces, no models, no GPU.
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from wmfd.eval.stability import axis_ranges, fitting_range, two_level_budget

REPO = Path(__file__).resolve().parent.parent

#: Refit-vs-stored agreement tighter than this is treated as reproduction. Not
#: zero: the stored number came from a different process on a different machine,
#: and HistGradientBoosting's exact output is not portable across builds (see
#: spec 0.3). A real partition or feature change moves AUROC far more than this.
N4B_TOLERANCE = 1e-6

#: P1's registered threshold: a tree-seed range below this is "does not move the
#: headline". Registered before any of this was measured, so it is not tuned.
P1_THRESHOLD = 0.01

#: Below this the two axis ranges are reported as indistinguishable rather than
#: as one exceeding the other. Two levels per axis cannot resolve a difference
#: finer than this, and a strict `>` turned exact ties into a false "VIOLATED".
TIE_BAND = 1e-4


def _task_of(run_name: str) -> str:
    return re.sub(r"_s\d+$", "", run_name)


def _stored_ci_low(run_name: str, cell: dict) -> tuple[float | None, str]:
    """The published `supervised_lead` lower bound at the same cell, and why not.

    Returns a reason rather than a bare None, because the three ways this can
    come back empty need different actions and lumping them together hid a real
    finding once: eight runs reported "no mirror" when the files were present and
    simply predated `supervised_lead`, which meant the headline detector had n=1
    in `results/` while the runs themselves were n=3.
    """
    path = REPO / "results" / f"{run_name}.json"
    if not path.exists():
        return None, "no file"
    rows = json.loads(path.read_text(encoding="utf-8"))["results"]
    if not any(row["detector"] == "supervised_lead" for row in rows):
        return None, "stale: needs rescore"
    for row in rows:
        if (
            row["detector"] == "supervised_lead"
            and row["lead_time"] == cell["lead_time"]
            and math.isclose(row["tau"], cell["tau"], rel_tol=1e-12, abs_tol=1e-12)
        ):
            return float(row["auroc_ci_low"]), "ok"
    return None, "cell mismatch"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_root", type=Path, help="directory holding gate_* run dirs")
    parser.add_argument(
        "--name",
        default="stability_ref.json",
        help="filename to read in each run dir (default: stability_ref.json)",
    )
    args = parser.parse_args(argv)

    paths = sorted(args.runs_root.glob(f"gate_*/{args.name}"))
    if not paths:
        print(f"no {args.name} under {args.runs_root}/gate_*")
        return 1

    records = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        run = path.parent.name
        cell = payload["reference_cell"]
        replicates = payload["replicates"]
        stored, why = _stored_ci_low(run, cell)
        records.append(
            {
                "run": run,
                "task": _task_of(run),
                "seed": payload["seed"],
                "cell": cell,
                "margins": [r["margin"] for r in replicates],
                "replicates": replicates,
                "ref_ci_low": replicates[0]["auroc_ci_low"],
                "stored": stored,
                "why": why,
                "best": payload["competitor_best"]["detector"],
            }
        )

    # ---- 1. N4b, first because everything else depends on it ----------------
    print("== N4b: does the reference refit reproduce the published number? ==")
    print(f"{'run':32}{'refit':>10}{'stored':>10}{'delta / why':>20}")
    mismatched, unmirrored = [], []
    for rec in records:
        if rec["stored"] is None:
            unmirrored.append(rec["run"])
            print(f"{rec['run']:32}{rec['ref_ci_low']:>10.5f}{'--':>10}{rec['why']:>20}")
            continue
        delta = rec["ref_ci_low"] - rec["stored"]
        if abs(delta) > N4B_TOLERANCE:
            mismatched.append((rec["run"], delta))
        print(f"{rec['run']:32}{rec['ref_ci_low']:>10.5f}{rec['stored']:>10.5f}{delta:>+20.2e}")

    print()
    if mismatched:
        print(f"!! {len(mismatched)} of {len(records)} runs DISAGREE beyond {N4B_TOLERANCE:g}")
        print("!! The refit is not reproducing the published numbers. Every margin")
        print("!! below is then measuring something other than what results/ holds.")
        print("!! Diagnose before reporting anything downstream.")
    else:
        checked = len(records) - len(unmirrored)
        print(f"OK: all {checked} mirrored runs reproduce within {N4B_TOLERANCE:g}")
    if unmirrored:
        print(f"   {len(unmirrored)} run(s) unusable for N4b:")
        for run in unmirrored:
            why = next(r["why"] for r in records if r["run"] == run)
            print(f"     {run:32}{why}")

    # ---- 2. per-run margins -------------------------------------------------
    print("\n== margin at the reference cell (supervised_lead - best deployable) ==")
    print(
        f"{'run':30}{'seed':>5}{'margin':>9}{'min':>9}{'W(d)':>9}"
        f"{'tree':>9}{'fold':>9}  best competitor"
    )
    losers = []
    for rec in records:
        margins = rec["margins"]
        spread = f"{fitting_range(margins):.4f}" if len(margins) > 1 else "--"
        worst = min(margins)
        # The pre-registered criterion is on the MINIMUM across the grid, not on
        # the reference fit, so the minimum is the number that decides a win. A
        # table showing only the reference margin hides which run actually failed.
        flag = "" if worst > 0 else "  <-- FAILS criterion"
        if worst <= 0:
            losers.append(rec["run"])
        ax = axis_ranges(rec["replicates"])
        rec["axes"] = ax
        tree = "--" if ax.tree is None else f"{ax.tree:.4f}"
        fold = "--" if ax.fold is None else f"{ax.fold:.4f}"
        print(
            f"{rec['run']:30}{rec['seed']:>5}{margins[0]:>9.4f}{worst:>9.4f}"
            f"{spread:>9}{tree:>9}{fold:>9}  {rec['best']}{flag}"
        )

    wins = len(records) - len(losers)
    print(f"\nwins (margin > 0 across every replicate present): {wins}/{len(records)} runs")
    if losers:
        print("runs whose win does NOT survive every fitting choice:")
        for run in losers:
            print(f"  {run}")

    # ---- registered predictions P1 and P2 -----------------------------------
    # These are about the two axes SEPARATELY, so the pooled W(d) above cannot
    # answer them. Reporting only P3 and P4 because they were the convenient
    # ones is the selective reporting the pre-registration exists to prevent.
    gridded = [r for r in records if r["axes"].tree is not None and r["axes"].fold is not None]
    print("\n== registered predictions on the fitting axes ==")
    if not gridded:
        print("P1, P2: not evaluable -- no run varies both axes")
    else:
        p1_hits = [r for r in gridded if r["axes"].tree < P1_THRESHOLD]
        p2_hits = [r for r in gridded if r["axes"].fold > r["axes"].tree]
        print(
            f"P1  tree-seed range < {P1_THRESHOLD:g}:"
            f" {len(p1_hits)}/{len(gridded)} gridded runs"
            f"   -> {'HELD' if len(p1_hits) == len(gridded) else 'VIOLATED'}"
        )
        # A strict `>` reports an exact tie as VIOLATED, which reads as "fold
        # matters less" when the finding is "the two are indistinguishable" --
        # the same misreading the `fitting_dominates` boolean produced.
        ties = [r for r in gridded if abs(r["axes"].fold - r["axes"].tree) < TIE_BAND]
        if len(ties) * 2 > len(gridded):
            p2_verdict = "INDISTINGUISHABLE -- both axes move it by similar amounts"
        elif len(p2_hits) * 2 > len(gridded):
            p2_verdict = "HELD"
        else:
            p2_verdict = "VIOLATED -- the fold count is not the dominant axis"
        print(
            f"P2  fold range > tree range:"
            f" {len(p2_hits)}/{len(gridded)} gridded runs   -> {p2_verdict}"
        )
        if len(p1_hits) < len(gridded):
            print(
                "    P1 violated: the early-stopping validation split moves the fit.\n"
                "    It does NOT mean the trees are under-fit -- max_iter is never\n"
                "    reached (spec 0.3). Pinning early_stopping is the direct remedy."
            )
        if any(len(r["replicates"]) <= 4 for r in gridded):
            print(
                "    NOTE: two levels per axis cannot apportion an interaction larger\n"
                "    than either main effect. Read these as 'this axis can move the\n"
                "    margin by at least X', not as its share of the total."
            )

    # ---- 3. the two-level budget -------------------------------------------
    print("\n== two-level budget, per task ==")
    by_task: dict[str, dict[int, list[float]]] = defaultdict(dict)
    for rec in records:
        by_task[rec["task"]][rec["seed"]] = rec["margins"]

    print(f"{'task':28}{'n_seeds':>8}{'A(t)':>10}{'W_med':>10}{'W/A':>7}  reading")
    for task, margins_by_seed in sorted(by_task.items()):
        budget = two_level_budget(margins_by_seed)
        a = "--" if budget.seed_range is None else f"{budget.seed_range:.4f}"
        w = "--" if budget.fitting_range is None else f"{budget.fitting_range:.4f}"

        # Report the RATIO, not `fitting_dominates`. That boolean thresholds a
        # continuum at W >= A, so W=0.0144 against A=0.0157 returned False and
        # read as "seed spread dominates" when the two are in fact the same size.
        # A knife-edge rendered as a verdict is how a reassuring conclusion gets
        # drawn from a number that does not support it.
        if budget.fitting_range is None or budget.seed_range is None:
            ratio, reading = "--", "not measurable yet"
        elif budget.seed_range == 0.0:
            ratio, reading = "inf", "no across-seed spread at all to compare against"
        else:
            r = budget.fitting_range / budget.seed_range
            ratio = f"{r:.2f}"
            if r < 0.33:
                reading = "seed spread dominates -- replication is the constraint"
            elif r < 0.67:
                reading = "comparable -- n=3 ranges are partly refit noise"
            else:
                reading = "CONTAMINATED -- refit noise is the size of seed spread"
        print(f"{task:28}{len(margins_by_seed):>8}{a:>10}{w:>10}{ratio:>7}  {reading}")

    print(
        "\nA tight fitting interval is not evidence the headline is robust. It is a\n"
        "precondition for attributing spread to anything else."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
