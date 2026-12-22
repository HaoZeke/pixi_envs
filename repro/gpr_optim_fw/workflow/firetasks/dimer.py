"""GP-accelerated dimer firetask.

Subprocesses into the gpr_optim project's pixi env (the one with the
nanobind C++ extension already built and metatomic libs on
LD_LIBRARY_PATH) and runs the GPDimer driver via
``workflow.runners.dimer_runner``. Reading the firetask in isolation:

  1. Worker pulls a READY firework off the LaunchPad.
  2. Pre-rocket has already cd'd into ~/gpr_optim_fw and activated the
     light gpr_optim_fw pixi env (fireworks + ase + rgpycrumbs).
  3. This firetask invokes ``pixi run -e scalapack python -m
     workflow.runners.dimer_runner ...`` from ``$GPR_OPTIM_REPO`` so the
     heavy env (metatomic, libtorch, vesin, capnp, scalapack) is picked
     up at the worker.
  4. The runner writes ``metrics.gprd.json`` + ``saddle.con`` to the
     rundir; the firetask reads those back, returns FWAction with the
     metrics path in update_spec for the harvest firetask to read.
"""

from __future__ import annotations

import json
from pathlib import Path

from fireworks import FiretaskBase, FWAction
from fireworks.utilities.fw_utilities import explicit_serialize

from workflow.firetasks._run import run_gp_driver
from workflow.settings import DIMER_LIMITS


@explicit_serialize
class GprdDimerFiretask(FiretaskBase):
    required_params = ["system_id", "rundir", "model_path"]
    optional_params = [
        "hyperparameter_mode",
        "surrogate",
        "fmax",
        "steps",
        "seed",
        "gpr_optim_repo",
    ]

    def run_task(self, fw_spec):
        limits = {name: self.get(name, value) for name, value in DIMER_LIMITS.items()}
        return run_gp_driver(
            self,
            fw_spec,
            "gprd",
            "dimer_runner",
            [
                "--model-path", str(self["model_path"]),
                "--hyperparameter-mode", self.get("hyperparameter_mode") or "inla",
                "--surrogate", self.get("surrogate") or "laplace_slice_delta",
                "--fmax", str(limits["fmax"]),
                "--steps", str(limits["steps"]),
                "--seed", str(limits["seed"]),
            ],
        )


@explicit_serialize
class EonDimerBaselineFiretask(FiretaskBase):
    """Plain eOn dimer baseline (every step calls the oracle).

    Currently a stub: the eonclient binary on elja is built without
    metatomic support, so the baseline branch is parked behind this
    firetask but not invoked from the production builders. When a
    metatomic-enabled eonclient is available, this firetask runs the
    same rundir through plain eOn dimer and writes
    ``metrics.eon_baseline.json``.
    """

    required_params = ["system_id", "rundir"]

    def run_task(self, fw_spec):
        rundir = Path(self["rundir"])
        metrics = {
            "skipped": True,
            "reason": "eonclient on elja lacks metatomic support; "
                      "build a metatomic-enabled eonclient to enable this branch",
        }
        metrics_path = rundir.parent / f"{rundir.name}__baseline_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2))
        return FWAction(
            stored_data={"metrics": metrics},
            update_spec={
                f"system_{self['system_id']}_eon_metrics": str(metrics_path),
                f"system_{self['system_id']}_eon_returncode": 0,
            },
        )
