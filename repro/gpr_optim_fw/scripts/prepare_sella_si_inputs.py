"""Convert the Hermes/Sella `sella_si_data.zip` payload into per-system
input dirs the gpr_optim_fw Hermes dimer firetask expects.

Source: https://github.com/TheochemUI/gpr_sella_repro, data/sella_si_data.zip
   sella_si/{singlets,doublets}/<NNN>.xyz
Target: $OUT_ROOT/{singlet,doublet}/<NNN>/
   pos.con          (initial geometry in a cell of 25 Å, for eOn)
   direction.dat    (unit dimer axis, one `x y z` per atom)

The axis is a random direction of all coordinates, seeded by the system id,
so different runs reproduce the same starting axis. The search rotates it
to the lowest-curvature mode. It cannot start from one vector for all atoms:
that is a rigid translation, along which the forces do not change, so that
nothing turns the dimer.

Usage:
  python -m scripts.prepare_sella_si_inputs \
      --zip /path/to/sella_si_data.zip --out ~/gpr-optim-fw/inputs/hermes
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from ase.io import read, write


def _axis_for_system(spin: str, idx: str, n_atoms: int) -> np.ndarray:
    seed = int(hashlib.sha256(f"{spin}_{idx}".encode()).hexdigest()[:8], 16)
    axis = np.random.default_rng(seed).standard_normal((n_atoms, 3))
    return axis / np.linalg.norm(axis)


def convert(zip_path: Path, out_root: Path) -> int:
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    out_root.mkdir(parents=True, exist_ok=True)

    n_systems = 0
    with zipfile.ZipFile(zip_path) as zf:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            zf.extractall(tmp)
            for spin_in, spin_out in (("singlets", "singlet"), ("doublets", "doublet")):
                src = tmp / "sella_si" / spin_in
                if not src.is_dir():
                    continue
                for xyz in sorted(src.glob("*.xyz")):
                    idx = xyz.stem
                    sys_dir = out_root / spin_out / idx
                    sys_dir.mkdir(parents=True, exist_ok=True)
                    atoms = read(str(xyz))
                    atoms.set_cell([25, 25, 25])
                    atoms.center()
                    write(str(sys_dir / "pos.con"), atoms, format="eon")
                    axis = _axis_for_system(spin_out, idx, len(atoms))
                    np.savetxt(sys_dir / "direction.dat", axis, fmt="%.16e")
                    n_systems += 1

    return n_systems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zip",
        type=Path,
        required=True,
        help="Path to sella_si_data.zip",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / "gpr-optim-fw" / "inputs" / "hermes",
    )
    args = parser.parse_args()
    n = convert(args.zip, args.out)
    print(f"prepared {n} Hermes systems under {args.out}")


if __name__ == "__main__":
    main()
