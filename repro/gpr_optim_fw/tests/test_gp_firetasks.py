"""The firetasks that run the GP driver, with a stand-in for ``pixi``."""

import json
import sys
from pathlib import Path

import pytest

from workflow.firetasks import EonNebFiretask, GprdDimerFiretask

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PIXI = f"""#!{sys.executable}
import json, os, pathlib, sys

args = sys.argv[1:]
rundir = pathlib.Path(args[args.index("--rundir") + 1])
call = {{"args": args, "cwd": os.getcwd(), "pythonpath": os.environ["PYTHONPATH"]}}
(rundir / "call.json").write_text(json.dumps(call))
print("output of the driver")
if "DRIVER_CRASHES" in os.environ:
    sys.exit(3)
name = "gprd" if "workflow.runners.dimer_runner" in args else "gpneb"
metrics = {{"converged": True, "oracle_calls": 12}}
(rundir / f"metrics.{{name}}.json").write_text(json.dumps(metrics))
"""


@pytest.fixture
def driver_repo(tmp_path, monkeypatch):
    """A checkout of the GP driver, and a ``pixi`` that records its call."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pixi = bin_dir / "pixi"
    pixi.write_text(PIXI)
    pixi.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=":")
    repo = tmp_path / "driver"
    repo.mkdir()
    monkeypatch.setenv("GPR_OPTIM_REPO", str(repo))
    return repo


def options(call):
    """The ``--name value`` pairs of a recorded call."""
    args = call["args"][call["args"].index("-m") + 2 :]
    return dict(zip(args[::2], args[1::2], strict=True))


def test_dimer_runs_in_the_environment_of_the_driver(driver_repo, tmp_path):
    rundir = tmp_path / "run"
    action = GprdDimerFiretask(
        system_id="a", rundir=str(rundir), model_path="m.pt"
    ).run_task({})

    call = json.loads((rundir / "call.json").read_text())
    assert call["args"][:6] == [
        "run",
        "-e",
        "scalapack",
        "python",
        "-m",
        "workflow.runners.dimer_runner",
    ]
    assert options(call) == {
        "--rundir": str(rundir),
        "--model-path": "m.pt",
        "--hyperparameter-mode": "inla",
        "--surrogate": "laplace_slice_delta",
        "--fmax": "0.005",
        "--steps": "2000",
        "--seed": "42",
    }
    assert call["cwd"] == str(driver_repo)
    assert call["pythonpath"].split(":")[0] == str(PROJECT_ROOT)

    metrics_path = rundir / "metrics.gprd.json"
    metrics = json.loads(metrics_path.read_text())
    assert metrics["oracle_calls"] == 12
    assert metrics["firetask_returncode"] == 0
    assert metrics["firetask_wall_s"] > 0
    assert Path(metrics["log_path"]).read_text() == "output of the driver\n"
    assert action.stored_data == {"metrics": metrics}
    assert action.update_spec == {
        "system_a_gprd_metrics": str(metrics_path),
        "system_a_gprd_returncode": 0,
    }


def test_neb_runs_in_the_environment_of_the_driver(driver_repo, tmp_path):
    rundir = tmp_path / "run"
    action = EonNebFiretask(system_id="a", rundir=str(rundir)).run_task(
        {"petmad_model_path": "m.pt"}
    )

    call = json.loads((rundir / "call.json").read_text())
    assert call["args"][5] == "workflow.runners.neb_runner"
    assert options(call) == {
        "--rundir": str(rundir),
        "--model-path": "m.pt",
        "--n-intermediate": "8",
        "--fmax": "0.05",
        "--steps": "500",
        "--spring-constant": "0.1",
        "--seed": "42",
        "--surrogate": "laplace_slice_delta",
    }
    assert call["cwd"] == str(driver_repo)
    assert action.update_spec == {
        "neb_a_metrics": str(rundir / "metrics.gpneb.json"),
        "neb_a_returncode": 0,
    }


def test_neb_without_climbing_image(driver_repo, tmp_path):
    rundir = tmp_path / "run"
    EonNebFiretask(
        system_id="a", rundir=str(rundir), model_path="m.pt", no_climb=True
    ).run_task({})
    call = json.loads((rundir / "call.json").read_text())
    assert call["args"][-1] == "--no-climb"


def test_worker_settings_name_the_checkout(driver_repo, tmp_path):
    """FireWorks hands the env block of my_fworker.yaml over in the spec."""
    other = tmp_path / "other"
    other.mkdir()
    rundir = tmp_path / "run"
    GprdDimerFiretask(system_id="a", rundir=str(rundir), model_path="m.pt").run_task(
        {"_fw_env": {"GPR_OPTIM_REPO": str(other)}}
    )
    assert json.loads((rundir / "call.json").read_text())["cwd"] == str(other)


def test_crash_does_not_report_the_previous_run(driver_repo, tmp_path, monkeypatch):
    task = GprdDimerFiretask(
        system_id="a", rundir=str(tmp_path / "run"), model_path="m.pt"
    )
    task.run_task({})
    monkeypatch.setenv("DRIVER_CRASHES", "1")
    action = task.run_task({})
    assert action.update_spec["system_a_gprd_returncode"] == 3
    metrics = json.loads((tmp_path / "run" / "metrics.gprd.json").read_text())
    assert metrics["firetask_returncode"] == 3
    assert "converged" not in metrics


def test_seed_zero_is_a_seed(driver_repo, tmp_path):
    rundir = tmp_path / "run"
    GprdDimerFiretask(
        system_id="a", rundir=str(rundir), model_path="m.pt", seed=0
    ).run_task({})
    call = json.loads((rundir / "call.json").read_text())
    assert options(call)["--seed"] == "0"
