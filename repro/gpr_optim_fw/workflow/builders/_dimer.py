"""Fireworks of one system in the dimer suites."""

from __future__ import annotations

from pathlib import Path

from fireworks import Firework

from workflow.firetasks import (
    EonDimerBaselineFiretask,
    GprdDimerFiretask,
    PrepareDimerInputsFiretask,
)


def dimer_fireworks(
    system_id: str,
    pos: Path,
    direction: Path,
    rundir: Path,
    model_path: Path,
    *,
    parents: list[Firework],
    gprd: bool = True,
    baseline: bool = True,
) -> tuple[Firework, list[Firework]]:
    """Input preparation of a system and the searches that start from it."""
    prep = Firework(
        PrepareDimerInputsFiretask(
            system_id=system_id,
            reactant_con=str(pos),
            initial_direction=str(direction),
            out_dir=str(rundir),
            model_path=str(model_path),
        ),
        parents=parents,
        name=f"prep-dimer-{system_id}",
    )
    searches = []
    if gprd:
        searches.append(
            Firework(
                GprdDimerFiretask(
                    system_id=system_id,
                    rundir=str(rundir),
                    model_path=str(model_path),
                ),
                parents=[prep],
                name=f"dimer-gprd-{system_id}",
            )
        )
    if baseline:
        searches.append(
            Firework(
                EonDimerBaselineFiretask(system_id=system_id, rundir=str(rundir)),
                parents=[prep],
                name=f"dimer-eon-{system_id}",
            )
        )
    return prep, searches
