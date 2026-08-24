"""Copy each run dir's `rescored.json` into the repo's `results/` mirror.

The mirrors in `results/` are what `compare.py`, `headroom.py` and
`stability_report.py`'s N4b check all read -- the run dirs themselves live on
`/scratch` and are never committed. So rescoring a run dir does **not** update
anything the repo can see, and the two can silently drift: every `_s1`/`_s2`
mirror carried seven detectors and no `supervised_lead` for weeks after the
learned detectors existed, because only the `_s0` files were re-copied. The seed
aggregate then reported `n_seeds=1` for the project's headline detector while
three runs sat on disk.

**Dry run by default.** This overwrites committed data, so it reports what would
change and requires `--write` to do it.
"""

import argparse
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

#: Run-dir prefixes that have a mirror. `gate_` is the DMC arm, `pixel_` the
#: ViZDoom arm; both are mirrored today and both are kept in step here.
PREFIXES = ("gate_", "pixel_")


def _detectors(path: Path) -> set[str]:
    """Detector names in a sweep file, or an empty set if it is unreadable."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {row["detector"] for row in payload["results"]}
    except (OSError, ValueError, KeyError, TypeError):
        return set()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_root", type=Path, help="directory holding the run dirs")
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO / "results",
        help="mirror directory to update (default: the repo's results/)",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="actually copy; without this the script only reports",
    )
    args = parser.parse_args(argv)

    if not args.runs_root.is_dir():
        print(f"no such directory: {args.runs_root}")
        return 2

    sources = sorted(
        p for prefix in PREFIXES for p in args.runs_root.glob(f"{prefix}*/rescored.json")
    )
    if not sources:
        print(f"no */rescored.json under {args.runs_root}")
        return 1

    changed, unchanged, gained = [], [], []
    for source in sources:
        name = source.parent.name
        target = args.results / f"{name}.json"

        source_detectors = _detectors(source)
        if not source_detectors:
            print(f"  SKIP {name}: rescored.json is unreadable or has no results")
            continue

        target_detectors = _detectors(target) if target.exists() else set()
        new = sorted(source_detectors - target_detectors)

        if target.exists() and source.read_bytes() == target.read_bytes():
            unchanged.append(name)
            continue

        changed.append(name)
        if new:
            gained.append((name, new))
        if args.write:
            args.results.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    verb = "copied" if args.write else "would copy"
    print(f"\n{verb} {len(changed)}, already current {len(unchanged)}")
    for name in changed:
        print(f"  {verb[:6]:>6} {name}")
    if gained:
        print("\ndetectors the mirror did not previously have:")
        for name, new in gained:
            print(f"  {name:34} + {', '.join(new)}")
    if not args.write and changed:
        print("\ndry run -- rerun with --write to apply, then commit results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
