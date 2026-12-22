"""Input-prep firetasks shared across the Baker NEB and dimer suites.

They are I/O-bound: model export, ASE-side endpoint alignment, configuration
template materialisation. The compute-heavy follow-ons live in ``dimer.py`` /
``neb.py``.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from fireworks import FiretaskBase, FWAction
from fireworks.utilities.fw_utilities import explicit_serialize

from workflow.firetasks._run import write_eon_input
from workflow.settings import petmad_model_path

#: Release of metatrain that exports the model. The GP driver and eOn read the
#: same file: metatensor-torch 0.8, which the checkout of the GP driver locks,
#: cannot load an export of 2026.3 or later; eOn 3.7 loads all of them.
METATRAIN = "2026.2.1"


@explicit_serialize
class FetchPetMadFiretask(FiretaskBase):
    """Provide the PET-MAD model that all searches of a workflow read.

    The builders pass the directory of the model file as ``model_dir``. A
    file that is already there stays, so it can also be put there by hand.
    Otherwise metatrain downloads the checkpoint from lab-cosmo/upet and
    exports it, in an environment that ``pixi exec`` makes for the purpose.
    """

    required_params = ["model_name"]
    optional_params = ["model_dir"]

    def run_task(self, fw_spec):
        name = self["model_name"]
        target = petmad_model_path(name)
        if self.get("model_dir"):
            target = Path(self["model_dir"]) / target.name
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            _export_model(name, target)
        return FWAction(update_spec={"petmad_model_path": str(target)})


def _export_model(name: str, target: Path) -> None:
    # The file gets its name when it is complete: the next workflow would take
    # a part of it for the model.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        exported = Path(tmp) / target.name
        subprocess.run(
            [
                "pixi", "exec", "--spec", f"metatrain={METATRAIN}", "--spec", "python=3.12",
                "mtt", "export", "lab-cosmo/upet", f"models/{name}.ckpt", "-o", str(exported),
            ],
            check=True,
        )
        exported.replace(target)


@explicit_serialize
class PrepareDimerInputsFiretask(FiretaskBase):
    """Put the start of the dimer searches of a system into its rundir.

    The GP driver and eOn both read ``pos.con`` (start geometry) and
    ``direction.dat`` (start axis of the dimer) from there.
    """

    required_params = ["system_id", "reactant_con", "initial_direction", "out_dir"]

    def run_task(self, fw_spec):
        out_dir = Path(self["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self["reactant_con"], out_dir / "pos.con")
        shutil.copy2(self["initial_direction"], out_dir / "direction.dat")
        return FWAction(update_spec={f"system_{self['system_id']}_dir": str(out_dir)})


@explicit_serialize
class PrepareNebInputsFiretask(FiretaskBase):
    """Materialise per-system NEB rundir (reactant + product + IDPP path)."""

    required_params = [
        "system_id",
        "reactant_con",
        "product_con",
        "out_dir",
        "model_path",
    ]
    optional_params = ["n_images", "use_ira", "config_overrides"]

    def run_task(self, fw_spec):
        out_dir = Path(self["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(self["reactant_con"], out_dir / "reactant.con")
        shutil.copy2(self["product_con"], out_dir / "product.con")

        n_images = int(self.get("n_images", 8))
        use_ira = bool(self.get("use_ira", True))

        if use_ira:
            # IRA alignment via the same rgpycrumbs.geom.api.alignment
            # entry point eon_orchestrator's align_endpoints rule uses.
            # Standardise the cell to [25, 25, 25] + center first so the
            # potential evaluator (PET-MAD via metatomic) sees the same
            # box geometry every system.
            import ase.io
            from rgpycrumbs.geom.api.alignment import (
                IRAConfig,
                align_structure_robust,
            )

            reactant_atm = ase.io.read(str(out_dir / "reactant.con"))
            product_atm = ase.io.read(str(out_dir / "product.con"))
            for atm in (reactant_atm, product_atm):
                atm.set_cell([25, 25, 25])
                atm.center()

            cfg = IRAConfig(enabled=True, kmax=1.8)
            aligned = align_structure_robust(reactant_atm, product_atm, cfg)
            ase.io.write(str(out_dir / "reactant.con"), reactant_atm)
            ase.io.write(str(out_dir / "product.con"), aligned.atoms)

        settings = {
            "Main": {"job": "nudged_elastic_band"},
            "Potential": {"potential": "metatomic"},
            "Metatomic": {"model_path": self["model_path"], "device": "cpu"},
            "Nudged Elastic Band": {
                "images": n_images,
                "spring": 5.0,
                "max_iterations": 1000,
                "converged_force": 0.005,
                "climbing_image_method": True,
            },
            "Optimizer": {
                "opt_method": "cg",
                "max_iterations": 2000,
                "converged_force": 0.005,
            },
        }
        write_eon_input(out_dir, settings, self.get("config_overrides"))

        return FWAction(
            update_spec={f"neb_{self['system_id']}_dir": str(out_dir)}
        )
