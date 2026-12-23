"""The tables of the suites, from the workflows and from the command."""

import csv
import sys

import pytest

from workflow.builders import harvest
from workflow.firetasks import HarvestDimerFiretask, HarvestNebFiretask
from workflow.firetasks._run import report


@pytest.fixture
def finished(tmp_path):
    """Writes the metrics of a search; gives its entries in the spec."""

    def write(suite, system_id, kind, **metrics):
        rundir = tmp_path / "runs" / suite / system_id
        rundir.mkdir(parents=True, exist_ok=True)
        metrics.setdefault("firetask_returncode", 0)
        return report(kind, system_id, rundir, metrics).update_spec

    return write


def run_command(monkeypatch, runs):
    monkeypatch.setattr(sys, "argv", ["harvest", "--runs", str(runs)])
    harvest.main()


def read_table(path):
    with path.open(newline="") as f:
        return {row.pop("system_id"): row for row in csv.DictReader(f)}


def test_command_writes_the_tables_of_the_workflows(finished, tmp_path, monkeypatch):
    dimers = {
        **finished("dimers", "singlet_000", "gprd", converged=True, oracle_calls=30),
        **finished("dimers", "singlet_000", "eon", converged=True, oracle_calls=563),
        **finished("dimers", "doublet_000", "gprd", firetask_returncode=1),
        **finished("dimers", "doublet_000", "eon", converged=False, oracle_calls=9),
    }
    bands = finished("bands", "01_hcn", "neb", barrier_eV=2.15)
    suites = {
        "dimers": (HarvestDimerFiretask, ["singlet_000", "doublet_000"], dimers),
        "bands": (HarvestNebFiretask, ["01_hcn"], bands),
    }
    for name, (firetask, system_ids, spec) in suites.items():
        out_csv = tmp_path / f"{name}.csv"
        firetask(suite_name=name, out_csv=str(out_csv), system_ids=system_ids).run_task(
            spec
        )

    run_command(monkeypatch, tmp_path / "runs")
    for name in suites:
        table = tmp_path / "runs" / name / "data" / f"{name}.csv"
        assert table.read_text() == (tmp_path / f"{name}.csv").read_text()

    table = read_table(tmp_path / "dimers.csv")
    assert list(table) == ["doublet_000", "singlet_000"]
    assert table["singlet_000"]["gprd_oracle_calls"] == "30"
    assert table["singlet_000"]["eon_oracle_calls"] == "563"
    assert table["doublet_000"]["gprd_returncode"] == "1"
    assert table["doublet_000"]["gprd_converged"] == ""
    assert table["doublet_000"]["eon_converged"] == "False"
    assert read_table(tmp_path / "bands.csv")["01_hcn"]["neb_barrier_eV"] == "2.15"


def test_command_during_a_suite(finished, tmp_path, monkeypatch, capsys):
    """Systems that have not run yet stay visible, and a new table replaces it."""
    finished("dimers", "singlet_000", "eon", oracle_calls=563)
    (tmp_path / "runs" / "dimers" / "singlet_001").mkdir()
    (tmp_path / "runs" / "planned" / "singlet_000").mkdir(parents=True)
    run_command(monkeypatch, tmp_path / "runs")
    path = tmp_path / "runs" / "dimers" / "data" / "dimers.csv"
    assert capsys.readouterr().out == f"{path}: 2 systems, 1 without results\n"
    assert set(read_table(path)["singlet_001"].values()) == {""}

    finished("dimers", "singlet_001", "gprd", oracle_calls=30)
    run_command(monkeypatch, tmp_path / "runs")
    assert capsys.readouterr().out == f"{path}: 2 systems, 0 without results\n"
    assert read_table(path)["singlet_001"]["gprd_oracle_calls"] == "30"


def test_command_without_runs(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match=str(tmp_path)):
        run_command(monkeypatch, tmp_path)
