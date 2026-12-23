"""Harvest firetasks: aggregate per-system metrics into one CSV per suite."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from fireworks import FiretaskBase, FWAction
from fireworks.utilities.fw_utilities import explicit_serialize

from workflow.firetasks._run import spec_key


def table_row(system_id: str, metrics_paths: dict) -> dict:
    """Metrics of a system; each name starts with the kind of the search.

    A search without metrics leaves its columns empty.
    """
    row = {"system_id": system_id}
    for kind, path in metrics_paths.items():
        metrics = json.loads(Path(path).read_text())
        row |= {f"{kind}_{name}": value for name, value in metrics.items()}
        row[f"{kind}_returncode"] = metrics["firetask_returncode"]
    return row


def write_table(rows: list[dict], out_csv: Path) -> None:
    """Write the rows of a suite, in the order of the system ids."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, sorted({name for row in rows for name in row}))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["system_id"]))


def _harvest(task, fw_spec, kinds) -> FWAction:
    rows = []
    for system_id in task["system_ids"]:
        paths = {k: fw_spec.get(f"{spec_key(k, system_id)}_metrics") for k in kinds}
        rows.append(table_row(system_id, {k: p for k, p in paths.items() if p}))
    write_table(rows, Path(task["out_csv"]))
    return FWAction(stored_data={"n_rows": len(rows), "out_csv": task["out_csv"]})


@explicit_serialize
class HarvestDimerFiretask(FiretaskBase):
    required_params = ["suite_name", "out_csv", "system_ids"]

    def run_task(self, fw_spec):
        return _harvest(self, fw_spec, ("gprd", "eon"))


@explicit_serialize
class HarvestNebFiretask(FiretaskBase):
    required_params = ["suite_name", "out_csv", "system_ids"]

    def run_task(self, fw_spec):
        return _harvest(self, fw_spec, ("neb",))
