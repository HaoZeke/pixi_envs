"""Smoke-test workflow: one dimer search on d016 cyclopentadienyl.

Quickest way to validate the FW pipeline end-to-end before queueing the
full Baker / Hermes suites. Reuses gpr_optim's bench_data/petmad/d016_*
structures so the inputs match the wall numbers in the JCIM paper draft.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fireworks import Firework, LaunchPad, Workflow

from workflow.firetasks import (
    EonDimerBaselineFiretask,
    FetchPetMadFiretask,
    GprdDimerFiretask,
    HarvestDimerFiretask,
    PrepareDimerInputsFiretask,
)


DEFAULT_SOURCE = (
    Path.home() / "gpr_optim" / "bench_data" / "petmad"
)
DEFAULT_OUT_ROOT = Path.home() / "gpr-optim-fw" / "runs" / "d016_smoke"
SYSTEM_ID = "d016"


def _resolve_model_path(model_name: str) -> Path:
    import os as _os
    model_dir = Path(
        _os.environ.get(
            "PETMAD_MODEL_DIR", str(Path.home() / "gpr-optim-fw" / "models")
        )
    )
    return model_dir / f"{model_name}.pt"


def build(
    source_dir: Path = DEFAULT_SOURCE,
    out_root: Path = DEFAULT_OUT_ROOT,
    model_name: str = "pet-mad-s-v1.5.0",
    include_baseline: bool = True,
) -> Workflow:
    pos = source_dir / "d016_pos.con"
    direction = source_dir / "d016_direction.dat"
    if not pos.is_file() or not direction.is_file():
        raise FileNotFoundError(
            f"d016 inputs missing under {source_dir}; expected d016_pos.con + "
            "d016_direction.dat"
        )

    fetch_fw = Firework(
        FetchPetMadFiretask(model_name=model_name),
        name="fetch-petmad",
    )

    rundir = out_root / SYSTEM_ID
    prep = Firework(
        PrepareDimerInputsFiretask(
            system_id=SYSTEM_ID,
            reactant_con=str(pos),
            initial_direction=str(direction),
            out_dir=str(rundir),
            model_path=str(_resolve_model_path(model_name)),
        ),
        parents=[fetch_fw],
        name=f"prep-{SYSTEM_ID}",
    )
    searches = [
        Firework(
            GprdDimerFiretask(
                system_id=SYSTEM_ID,
                rundir=str(rundir),
                model_path=str(_resolve_model_path(model_name)),
            ),
            parents=[prep],
            name=f"dimer-gprd-{SYSTEM_ID}",
        )
    ]
    if include_baseline:
        searches.append(
            Firework(
                EonDimerBaselineFiretask(system_id=SYSTEM_ID, rundir=str(rundir)),
                parents=[prep],
                name=f"dimer-eon-{SYSTEM_ID}",
            )
        )

    harvest = Firework(
        HarvestDimerFiretask(
            suite_name="d016_smoke",
            out_csv=str(out_root / "data" / "d016_smoke.csv"),
            system_ids=[SYSTEM_ID],
        ),
        parents=searches,
        name="harvest-d016",
    )

    return Workflow([fetch_fw, prep, *searches, harvest], name="d016_smoke")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--model-name", default="pet-mad-s-v1.5.0")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    wf = build(
        source_dir=args.source,
        out_root=args.out,
        model_name=args.model_name,
        include_baseline=not args.no_baseline,
    )
    if args.dry_run:
        print(f"Built workflow: {wf.name}, {len(wf.fws)} fireworks")
        return
    lpad = LaunchPad.auto_load()
    fw_ids = lpad.add_wf(wf)
    print(f"Added d016 smoke workflow; root fw_id={list(fw_ids.values())[0]}")


if __name__ == "__main__":
    main()
