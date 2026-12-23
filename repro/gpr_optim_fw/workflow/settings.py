"""Names, paths and limits shared by the builders, firetasks and runners.

The runners read this module in the environment of the GP driver, which
has no FireWorks, so it imports the standard library only.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Each suite has a directory of its own below this one.
RUNS_ROOT = Path.home() / "gpr-optim-fw" / "runs"

#: Limits of a dimer search: ``fmax`` (eV/Å) is compared with the norm of the
#: whole force vector at the midpoint of the dimer, ``steps`` bounds its moves.
DIMER_LIMITS = {"fmax": 0.005, "steps": 2000, "seed": 42}

#: File with the metrics of each kind of search in the rundir of a system.
METRICS_FILES = {
    "gprd": "metrics.gprd.json",
    "eon": "metrics.eon_baseline.json",
    "neb": "metrics.gpneb.json",
}


def petmad_model_path(model_name: str) -> Path:
    """Model file that the fetch firetask checks and the searches read.

    The builders resolve it, so that the firetasks carry the path itself:
    FireWorks does not fill in firetask fields from the spec.
    """
    model_dir = os.environ.get("PETMAD_MODEL_DIR") or RUNS_ROOT.parent / "models"
    return Path(model_dir) / f"{model_name}.pt"
