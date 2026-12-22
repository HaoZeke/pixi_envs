"""Running a program from a firetask and reporting its metrics."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from fireworks import FWAction
from rgpycrumbs.eon.helpers import write_eon_config

from workflow.settings import METRICS_FILES

#: Directory that holds the ``workflow`` package.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def worker_env(fw_spec, name: str) -> str | None:
    """Value of *name* on this worker, with a leading ``~`` expanded.

    FireWorks puts the ``env`` block of ``my_fworker.yaml`` into the spec as
    ``_fw_env`` and does not export it, so the block is read first.
    """
    value = (fw_spec.get("_fw_env") or {}).get(name) or os.environ.get(name)
    return value and os.path.expanduser(value)


def write_eon_input(workdir: Path, settings: dict, overrides: dict | None) -> None:
    """Write ``config.ini`` with *settings*, some of them replaced."""
    for section, items in (overrides or {}).items():
        settings.setdefault(section, {}).update(items)
    write_eon_config(workdir, settings)


def spec_key(kind: str, system_id: str) -> str:
    """Prefix of the spec entries that take a result to the harvest firetask."""
    return f"neb_{system_id}" if kind == "neb" else f"system_{system_id}_{kind}"


def run_logged(cmd, *, cwd, log_path: Path, env=None) -> dict:
    """Run *cmd* with its output in *log_path*; give wall time and exit code."""
    start = time.monotonic()
    with log_path.open("w") as log:
        proc = subprocess.run(
            cmd, cwd=str(cwd), env=env, stdout=log, stderr=subprocess.STDOUT
        )
    return {
        "firetask_wall_s": time.monotonic() - start,
        "firetask_returncode": proc.returncode,
        "log_path": str(log_path),
    }


def report(kind: str, system_id: str, rundir: Path, metrics: dict) -> FWAction:
    """Write the metrics of a search and tell the harvest firetask of them."""
    metrics_path = rundir / METRICS_FILES[kind]
    metrics_path.write_text(json.dumps(metrics, indent=2))
    key = spec_key(kind, system_id)
    return FWAction(
        stored_data={"metrics": metrics},
        update_spec={
            f"{key}_metrics": str(metrics_path),
            f"{key}_returncode": metrics["firetask_returncode"],
        },
    )


def run_gp_driver(task, fw_spec, kind: str, runner: str, options) -> FWAction:
    """Run a module of ``workflow.runners`` in the pixi env of the GP driver.

    The heavy env (metatomic, libtorch, the C++ extension) belongs to the
    checkout in ``GPR_OPTIM_REPO``. This project need not be installed there:
    its root goes on ``PYTHONPATH``.
    """
    rundir = Path(task["rundir"])
    rundir.mkdir(parents=True, exist_ok=True)
    repo = (
        task.get("gpr_optim_repo")
        or worker_env(fw_spec, "GPR_OPTIM_REPO")
        or Path.home() / "gpr_optim"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")

    # The runner writes the metrics. A file from an earlier launch would pass
    # for the result of a run that crashes.
    metrics_path = rundir / METRICS_FILES[kind]
    metrics_path.unlink(missing_ok=True)
    run = run_logged(
        [
            "pixi", "run", "-e", "scalapack",
            "python", "-m", f"workflow.runners.{runner}",
            "--rundir", str(rundir),
            *options,
        ],
        cwd=repo,
        log_path=rundir / f"{kind}.log",
        env=env,
    )
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    return report(kind, task["system_id"], rundir, metrics | run)
