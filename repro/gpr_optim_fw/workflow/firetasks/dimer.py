"""Dimer firetasks: the GP-accelerated search and its plain baseline.

``GprdDimerFiretask`` subprocesses into the gpr_optim project's pixi env
(the one with the nanobind C++ extension already built and metatomic libs
on LD_LIBRARY_PATH) and runs the GPDimer driver via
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

``EonDimerBaselineFiretask`` runs ``eonclient`` on the same start and
writes ``metrics.eon_baseline.json`` with the same names.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from eon_schema.jobs import results_dat_to_dict
from fireworks import FiretaskBase
from fireworks.utilities.fw_utilities import explicit_serialize

from workflow.firetasks._run import (
    report,
    run_gp_driver,
    run_logged,
    worker_env,
    write_eon_input,
)
from workflow.settings import DIMER_LIMITS


def _limits(task) -> dict:
    """The limits of a search: those of the firetask, else the shared ones."""
    return {name: task.get(name, value) for name, value in DIMER_LIMITS.items()}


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
        limits = _limits(self)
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


def _eon_settings(model_path: str, fmax: float, steps: int, seed: int) -> dict:
    """Input of eOn for a dimer search that the GP dimer is compared with.

    This is the improved dimer (Henkelman and Jónsson, J. Chem. Phys. 111,
    7010, 1999, doi:10.1063/1.480097; Heyden, Bell and Keil, J. Chem. Phys.
    123, 224101, 2005, doi:10.1063/1.2104507; Kästner and Sherwood, J. Chem.
    Phys. 128, 014106, 2008, doi:10.1063/1.2815812) with the settings of the
    published comparison with the GP dimer (Goswami et al., J. Chem. Theory
    Comput., 2025, doi:10.1021/acs.jctc.5c00866). It rotates by conjugate
    gradients and keeps rigid rotations, because on the same structures
    L-BFGS rotations converge less often and the removal of rigid rotations
    costs 44 % more calls (Goswami, AIP Adv. 15, 085210, 2025,
    doi:10.1063/5.0283639).

    ``finite_difference`` is the distance of the dimer images from the
    midpoint, which is 0.01 Å in the GP dimer too. The saddle search takes
    its limits from ``[Optimizer]``.
    """
    return {
        "Main": {
            "job": "saddle_search",
            "random_seed": seed,
            "finite_difference": 0.01,
        },
        "Potential": {"potential": "metatomic"},
        "Metatomic": {"model_path": model_path, "device": "cpu"},
        "Saddle Search": {"min_mode_method": "dimer", "max_energy": 10.0},
        "Dimer": {
            "improved": True,
            "opt_method": "cg",
            "converged_angle": 5.0,
            "rotations_max": 10,
            "remove_rotation": False,
        },
        "Optimizer": {
            "opt_method": "lbfgs",
            "converged_force": fmax,
            "convergence_metric": "norm",
            "max_iterations": steps,
            "max_move": 0.05,
        },
        "LBFGS": {
            "lbfgs_memory": 25,
            "lbfgs_inverse_curvature": 0.01,
            "lbfgs_auto_scale": True,
        },
    }


def _eon_metrics(results_dat: Path) -> dict:
    """Result of a saddle search of eOn under the names of the GP driver."""
    text = results_dat.read_text()
    results = results_dat_to_dict(text)
    # The parser takes one word for the value, this one can have several.
    reason = re.search(r"^(.+) termination_reason_text$", text, re.MULTILINE)
    metrics = {
        "converged": results["termination_reason"] == 0,
        "termination_reason": reason[1],
        "oracle_calls": int(results["total_force_calls"]),
        "search_calls": int(results["force_calls_saddle"]),
        "outer_iterations": int(results["iterations"]),
    }
    # Missing when the potential failed.
    if "potential_energy_saddle" in results:
        energy = results["potential_energy_saddle"]
        metrics["energy_eV"] = energy - results["potential_energy_reactant"]
        metrics["absolute_energy_eV"] = energy
        metrics["curvature"] = results["final_eigenvalue"]
    return metrics


@explicit_serialize
class EonDimerBaselineFiretask(FiretaskBase):
    """Plain dimer search with eOn: every step calls the potential.

    The search starts from the ``pos.con`` and ``direction.dat`` of the GP
    dimer and has the same limits. ``oracle_calls`` counts each evaluation
    of the potential once, as the GP driver does. It includes one call for
    the energy of the start, which ``search_calls`` leaves out.

    eOn runs in ``<rundir>/eon``, so that its files do not replace those of
    the GP driver. A search that does not converge is a result, not an
    error: the harvest shows it with its reason.
    """

    required_params = ["system_id", "rundir", "model_path"]
    optional_params = ["fmax", "steps", "seed", "config_overrides"]

    def run_task(self, fw_spec):
        rundir = Path(self["rundir"])
        model_path = Path(self["model_path"]).resolve(strict=True)
        name = worker_env(fw_spec, "EON_BIN") or "eonclient"
        client = shutil.which(name)
        if client is None:
            raise FileNotFoundError(f"eOn client not found: {name}")

        # Files of an earlier launch would pass for results of this one.
        workdir = rundir / "eon"
        shutil.rmtree(workdir, ignore_errors=True)
        workdir.mkdir(parents=True)
        # The search starts at displacement.con; pos.con gives the energy
        # that the barrier is measured from.
        shutil.copy2(rundir / "pos.con", workdir)
        shutil.copy2(rundir / "pos.con", workdir / "displacement.con")
        shutil.copy2(rundir / "direction.dat", workdir)
        settings = _eon_settings(str(model_path), **_limits(self))
        write_eon_input(workdir, settings, self.get("config_overrides"))

        run = run_logged([client], cwd=workdir, log_path=rundir / "eon.log")
        metrics = {"fmax": settings["Optimizer"]["converged_force"], "client": client}
        if (workdir / "results.dat").is_file():
            metrics |= _eon_metrics(workdir / "results.dat")
        if (workdir / "saddle.con").is_file():
            metrics["saddle_con"] = str(workdir / "saddle.con")
        return report("eon", self["system_id"], rundir, metrics | run)
