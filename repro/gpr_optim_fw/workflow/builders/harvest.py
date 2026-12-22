"""Write the tables of all suites from the metrics that are there.

The last firework of a suite writes the same table, but only when every
search has ended. This reads the run directories instead of the LaunchPad, so
that it also works while a suite is running or after some searches fizzled.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from workflow.firetasks.harvest import table_row, write_table
from workflow.settings import METRICS_FILES, RUNS_ROOT


def harvest_suite(suite: Path) -> tuple[Path, int, int]:
    """Write the table of a suite; give its path, its rows and the empty ones."""
    rows = []
    for rundir in sorted(suite.iterdir()):
        if rundir.is_dir() and rundir.name != "data":
            paths = {kind: rundir / name for kind, name in METRICS_FILES.items()}
            found = {kind: path for kind, path in paths.items() if path.is_file()}
            rows.append(table_row(rundir.name, found))
    out_csv = suite / "data" / f"{suite.name}.csv"
    write_table(rows, out_csv)
    return out_csv, len(rows), sum(len(row) == 1 for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=RUNS_ROOT,
        help="Directory with one directory per suite (default: %(default)s)",
    )
    args = parser.parse_args()

    # A run directory holds the metrics of its system.
    metrics = [
        p for name in METRICS_FILES.values() for p in args.runs.glob(f"*/*/{name}")
    ]
    if not metrics:
        raise SystemExit(f"no metrics of any suite under {args.runs}")
    for suite in sorted({path.parents[1] for path in metrics}):
        out_csv, n_systems, n_empty = harvest_suite(suite)
        print(f"{out_csv}: {n_systems} systems, {n_empty} without results")


if __name__ == "__main__":
    main()
