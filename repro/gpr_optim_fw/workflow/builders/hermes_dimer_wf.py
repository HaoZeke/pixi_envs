"""Hermes 500-system dimer workflow: GP-accelerated (gprd) vs eOn baseline.

Per system:
  1. fetch-petmad (shared root fw)
  2. prep-{system_id}: copy pos.con / direction.dat into the per-system
     rundir, write metatomic-flavoured config.ini
  3. dimer-gprd-{system_id}: GP-accelerated dimer, INLA-mode hyperparams
  4. dimer-eon-{system_id}: plain eonclient on the same rundir
  5. harvest-hermes: csv with per-system gprd vs baseline metrics

Source: gprd_zbl/runs/automated/<rundir>/<spin>/<index>/{pos.con,direction.dat}
which is the materialised Hermes/Sella benchmark (singlets 000..264 +
doublets 000..234 = 500 systems). For PET-MAD-only (this paper), spin
is single-tier; we bench the singlet set unless --include-doublet is set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fireworks import Firework, LaunchPad, Workflow

from workflow.builders._dimer import dimer_fireworks
from workflow.firetasks import FetchPetMadFiretask, HarvestDimerFiretask
from workflow.settings import RUNS_ROOT, petmad_model_path


DEFAULT_SOURCE = (
    # On elja: scripts/prepare_sella_si_inputs.py drops per-system
    # rundirs under ~/gpr-optim-fw/inputs/hermes/{singlet,doublet}/<NNN>/
    # with pos.con + direction.dat + displacement.con. Builder reads
    # from there directly; no gprd_zbl/snake_runs dependency.
    Path.home() / "gpr-optim-fw" / "inputs" / "hermes"
)
DEFAULT_OUT_ROOT = RUNS_ROOT / "hermes_dimer"


def _discover_systems(
    source_root: Path,
    include_doublet: bool,
    limit: int | None,
) -> list[tuple[str, Path, Path]]:
    """Return (system_id, pos.con, direction.dat) tuples."""
    if not source_root.is_dir():
        raise FileNotFoundError(f"Hermes source root not found: {source_root}")

    out = []
    spins = ["singlet"]
    if include_doublet:
        spins.append("doublet")
    for spin in spins:
        spin_dir = source_root / spin
        if not spin_dir.is_dir():
            continue
        for sys_dir in sorted(spin_dir.iterdir()):
            if not sys_dir.is_dir():
                continue
            pos = sys_dir / "pos.con"
            direction = sys_dir / "direction.dat"
            if pos.is_file() and direction.is_file():
                out.append((f"{spin}_{sys_dir.name}", pos, direction))
    if limit:
        out = out[:limit]
    return out


def build(
    source_root: Path = DEFAULT_SOURCE,
    out_root: Path = DEFAULT_OUT_ROOT,
    model_name: str = "pet-mad-s-v1.5.0",
    include_doublet: bool = False,
    limit: int | None = None,
    skip_baseline: bool = True,
    skip_gprd: bool = False,
) -> Workflow:
    systems = _discover_systems(source_root, include_doublet, limit)
    if not systems:
        raise FileNotFoundError(
            f"No Hermes systems under {source_root}; "
            "run scripts/prepare_sella_si_inputs.py first"
        )

    model_path = petmad_model_path(model_name)
    fetch_fw = Firework(
        FetchPetMadFiretask(model_name=model_name, model_dir=str(model_path.parent)),
        name="fetch-petmad",
    )
    prep_fws: list[Firework] = []
    search_fws: list[Firework] = []
    for sys_id, pos, direction in systems:
        prep, searches = dimer_fireworks(
            sys_id,
            pos,
            direction,
            out_root / sys_id,
            model_path,
            parents=[fetch_fw],
            gprd=not skip_gprd,
            baseline=not skip_baseline,
        )
        prep_fws.append(prep)
        search_fws.extend(searches)

    harvest = Firework(
        HarvestDimerFiretask(
            suite_name="hermes_dimer",
            out_csv=str(out_root / "data" / "hermes_dimer.csv"),
            system_ids=[s[0] for s in systems],
        ),
        parents=search_fws,
        name="harvest-hermes-dimer",
    )

    return Workflow([fetch_fw, *prep_fws, *search_fws, harvest], name="hermes_dimer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--model-name", default="pet-mad-s-v1.5.0")
    parser.add_argument("--include-doublet", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--skip-baseline", action="store_true", default=True,
        help="Default true: eonclient on elja lacks metatomic. The "
             "baseline branch is parked until that ships.",
    )
    parser.add_argument("--skip-gprd", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    wf = build(
        source_root=args.source,
        out_root=args.out,
        model_name=args.model_name,
        include_doublet=args.include_doublet,
        limit=args.limit,
        skip_baseline=args.skip_baseline,
        skip_gprd=args.skip_gprd,
    )
    if args.dry_run:
        print(f"Built workflow: {wf.name}, {len(wf.fws)} fireworks")
        return
    lpad = LaunchPad.auto_load()
    fw_ids = lpad.add_wf(wf)
    print(f"Added hermes_dimer workflow; root fw_id={list(fw_ids.values())[0]}")


if __name__ == "__main__":
    main()
