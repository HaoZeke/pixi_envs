"""The plain dimer baseline, with a stand-in for eOn and with eOn itself."""

import json
import shutil
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.io import read, write
from eon_schema.config import read_ini
from scipy.optimize import minimize

from workflow.firetasks import EonDimerBaselineFiretask
from workflow.settings import DIMER_LIMITS

RESULTS = """\
0 termination_reason
Success termination_reason_text
saddle_search job_type
42 random_seed
METATOMIC potential_type
855 total_force_calls
854 force_calls_saddle
395 iterations
-79.189606 potential_energy_saddle
-5.661123 final_eigenvalue
-71.980194 potential_energy_reactant
2.109925221900e+01 time_seconds
"""

CLIENT = f"""#!{sys.executable}
import os, pathlib, sys

print("output of eOn")
if "EON_RESULTS" not in os.environ:
    sys.exit(134)
pathlib.Path("results.dat").write_text(os.environ["EON_RESULTS"])
pathlib.Path("saddle.con").touch()
"""


def make_client(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(CLIENT)
    path.chmod(0o755)
    return path


@pytest.fixture
def client(tmp_path, monkeypatch):
    """An ``eonclient`` on PATH that writes the results it is given."""
    path = make_client(tmp_path / "bin" / "eonclient")
    monkeypatch.setenv("PATH", str(path.parent))
    monkeypatch.delenv("EON_BIN", raising=False)
    monkeypatch.setenv("EON_RESULTS", RESULTS)
    return path


@pytest.fixture
def task(tmp_path):
    """The baseline of a system whose start has been prepared."""
    rundir = tmp_path / "run"
    rundir.mkdir()
    (rundir / "pos.con").write_text("start geometry")
    (rundir / "direction.dat").write_text("start axis")
    model = tmp_path / "model.pt"
    model.touch()
    return EonDimerBaselineFiretask(
        system_id="a", rundir=str(rundir), model_path=str(model)
    )


def metrics_of(tmp_path):
    return json.loads((tmp_path / "run" / "metrics.eon_baseline.json").read_text())


def test_start_and_limits_are_those_of_the_gp_dimer(client, task, tmp_path):
    task.run_task({})
    workdir = tmp_path / "run" / "eon"
    assert (workdir / "pos.con").read_text() == "start geometry"
    assert (workdir / "displacement.con").read_text() == "start geometry"
    assert (workdir / "direction.dat").read_text() == "start axis"

    config = read_ini(workdir / "config.ini")
    assert config["Main"]["job"] == "saddle_search"
    assert config["Potential"]["potential"] == "metatomic"
    assert config["Metatomic"]["model_path"] == str(tmp_path / "model.pt")
    assert config["Saddle Search"]["min_mode_method"] == "dimer"
    assert int(config["Main"]["random_seed"]) == DIMER_LIMITS["seed"]
    assert float(config["Optimizer"]["converged_force"]) == DIMER_LIMITS["fmax"]
    assert int(config["Optimizer"]["max_iterations"]) == DIMER_LIMITS["steps"]
    assert config["Optimizer"]["convergence_metric"] == "norm"


def test_limits_and_settings_can_be_set(client, task, tmp_path):
    task.update(
        fmax=0.01, steps=7, seed=0, config_overrides={"Dimer": {"improved": False}}
    )
    task.run_task({})
    config = read_ini(tmp_path / "run" / "eon" / "config.ini")
    assert float(config["Optimizer"]["converged_force"]) == 0.01
    assert int(config["Optimizer"]["max_iterations"]) == 7
    assert int(config["Main"]["random_seed"]) == 0
    assert config["Dimer"]["improved"] == "false"
    assert config["Dimer"]["opt_method"] == "cg"
    assert metrics_of(tmp_path)["fmax"] == 0.01


def test_metrics(client, task, tmp_path):
    action = task.run_task({})
    metrics = metrics_of(tmp_path)
    assert metrics.pop("firetask_wall_s") > 0
    assert metrics == {
        "converged": True,
        "termination_reason": "Success",
        "oracle_calls": 855,
        "search_calls": 854,
        "outer_iterations": 395,
        "energy_eV": pytest.approx(-7.209412),
        "absolute_energy_eV": -79.189606,
        "curvature": -5.661123,
        "fmax": 0.005,
        "client": str(client),
        "saddle_con": str(tmp_path / "run" / "eon" / "saddle.con"),
        "firetask_returncode": 0,
        "log_path": str(tmp_path / "run" / "eon.log"),
    }
    assert (tmp_path / "run" / "eon.log").read_text() == "output of eOn\n"
    assert action.update_spec == {
        "system_a_eon_metrics": str(tmp_path / "run" / "metrics.eon_baseline.json"),
        "system_a_eon_returncode": 0,
    }


def test_search_without_saddle_is_a_result(client, task, tmp_path, monkeypatch):
    failed = "\n".join(
        [
            "11 termination_reason",
            "Potential evaluation failed termination_reason_text",
            "7 total_force_calls",
            "6 force_calls_saddle",
            "2 iterations",
            "-71.980194 potential_energy_reactant",
        ]
    )
    monkeypatch.setenv("EON_RESULTS", failed)
    task.run_task({})
    metrics = metrics_of(tmp_path)
    assert metrics["converged"] is False
    assert metrics["termination_reason"] == "Potential evaluation failed"
    assert metrics["oracle_calls"] == 7
    assert "energy_eV" not in metrics


def test_crash_does_not_report_the_previous_run(client, task, tmp_path, monkeypatch):
    task.run_task({})
    monkeypatch.delenv("EON_RESULTS")
    action = task.run_task({})
    assert action.update_spec["system_a_eon_returncode"] == 134
    metrics = metrics_of(tmp_path)
    assert metrics["firetask_returncode"] == 134
    assert "converged" not in metrics
    assert "saddle_con" not in metrics


def test_worker_settings_name_the_client(client, task, tmp_path, monkeypatch):
    """FireWorks hands the env block of my_fworker.yaml over in the spec."""
    other = make_client(tmp_path / "other" / "eonclient")
    monkeypatch.setenv("HOME", str(tmp_path))
    task.run_task({"_fw_env": {"EON_BIN": "~/other/eonclient"}})
    assert metrics_of(tmp_path)["client"] == str(other)


@pytest.mark.parametrize(
    "missing", ["run/pos.con", "run/direction.dat", "model.pt", "bin/eonclient"]
)
def test_missing_input_is_an_error(missing, client, task, tmp_path):
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing.rsplit("/", 1)[-1]):
        task.run_task({})
    assert not (tmp_path / "run" / "metrics.eon_baseline.json").exists()


def square_pyramid(side, height):
    """Four Lennard-Jones atoms in a square and one above its centre."""
    half = side / 2
    atoms = Atoms(
        "H5",
        positions=[
            (half, half, 0),
            (-half, half, 0),
            (-half, -half, 0),
            (half, -half, 0),
            (0, 0, height),
        ],
        cell=[25, 25, 25],
    )
    atoms.center()
    # The potential of eOn: cut at 15 sigma and shifted to zero there.
    atoms.calc = LennardJones(epsilon=1, sigma=1, rc=15)
    return atoms


@pytest.mark.skipif(shutil.which("eonclient") is None, reason="needs eonclient")
def test_eon_finds_the_saddle_of_five_lennard_jones_atoms(tmp_path):
    """The square pyramid is the saddle between two trigonal bipyramids.

    Its energy follows without a search: by symmetry the forces vanish where
    the energy is lowest as a function of side and height.
    """
    lowest = minimize(
        lambda x: square_pyramid(*x).get_potential_energy(), (1.12, 0.79), tol=1e-10
    )
    start = square_pyramid(1.12, 0.79)
    start.rattle(0.02, seed=1)
    rundir = tmp_path / "run"
    rundir.mkdir()
    write(rundir / "pos.con", start, format="eon")
    axis = np.random.default_rng(1).standard_normal((5, 3))
    np.savetxt(rundir / "direction.dat", axis)
    model = tmp_path / "unused.pt"
    model.touch()

    EonDimerBaselineFiretask(
        system_id="lj5",
        rundir=str(rundir),
        model_path=str(model),
        config_overrides={"Potential": {"potential": "lj"}},
    ).run_task({})

    metrics = metrics_of(tmp_path)
    assert metrics["converged"], metrics["termination_reason"]
    assert metrics["oracle_calls"] == metrics["search_calls"] + 1

    saddle = read(metrics["saddle_con"])
    saddle.calc = start.calc
    assert np.linalg.norm(saddle.get_forces()) < DIMER_LIMITS["fmax"]
    assert np.sum(np.linalg.eigvalsh(hessian(saddle)) < -0.1) == 1
    # The force that is left changes the energy by up to fmax**2 / (2 * 5.2),
    # 5.2 being the smallest curvature, and results.dat has six decimals.
    energy = saddle.get_potential_energy()
    assert energy == pytest.approx(lowest.fun, abs=2.4e-6)
    assert metrics["absolute_energy_eV"] == pytest.approx(energy, abs=6e-7)
    assert metrics["energy_eV"] == pytest.approx(
        energy - start.get_potential_energy(), abs=1.1e-6
    )


def hessian(atoms, step=1e-4):
    """Second derivatives of the energy by central differences of the forces."""
    columns = []
    for i in range(3 * len(atoms)):
        forces = []
        for sign in (1, -1):
            moved = atoms.copy()
            moved.calc = atoms.calc
            moved.positions.flat[i] += sign * step
            forces.append(moved.get_forces().ravel())
        columns.append((forces[1] - forces[0]) / (2 * step))
    matrix = np.array(columns)
    return (matrix + matrix.T) / 2
