"""The script that makes the starts of the Hermes suite."""

import io
import zipfile

import numpy as np
import pytest
from ase.build import molecule
from ase.io import read, write

from scripts.prepare_sella_si_inputs import convert

SYSTEMS = {
    "singlet/000": ("singlets/000", "CH3OH"),
    "singlet/001": ("singlets/001", "CH3OH"),
    "doublet/000": ("doublets/000", "CH3O"),
}


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "sella_si_data.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for name, formula in SYSTEMS.values():
            text = io.StringIO()
            write(text, molecule(formula), format="xyz")
            zf.writestr(f"sella_si/{name}.xyz", text.getvalue())
    return path


@pytest.fixture
def inputs(archive, tmp_path):
    assert convert(archive, tmp_path / "inputs") == len(SYSTEMS)
    return tmp_path / "inputs"


def test_geometry_is_centred_in_a_cell(inputs):
    for system, (_, formula) in SYSTEMS.items():
        atoms = read(inputs / system / "pos.con")
        source = molecule(formula)
        assert atoms.get_chemical_symbols() == source.get_chemical_symbols()
        np.testing.assert_allclose(
            atoms.get_all_distances(), source.get_all_distances(), atol=1e-6
        )
        np.testing.assert_allclose(atoms.cell.cellpar(), [25] * 3 + [90] * 3)
        centre = (atoms.positions.min(axis=0) + atoms.positions.max(axis=0)) / 2
        np.testing.assert_allclose(centre, 12.5, atol=1e-6)


def test_axis_is_not_a_translation(inputs):
    for system in SYSTEMS:
        n_atoms = len(read(inputs / system / "pos.con"))
        axis = np.loadtxt(inputs / system / "direction.dat")
        assert axis.shape == (n_atoms, 3)
        assert np.linalg.norm(axis) == pytest.approx(1)
        # Length of the part that moves all atoms alike.
        assert np.linalg.norm(axis.sum(axis=0)) / n_atoms**0.5 < 0.9


def test_axis_belongs_to_the_system(inputs, archive, tmp_path):
    convert(archive, tmp_path / "again")
    axes = {}
    for system in SYSTEMS:
        axes[system] = (inputs / system / "direction.dat").read_text()
        again = tmp_path / "again" / system / "direction.dat"
        assert again.read_text() == axes[system]
    assert axes["singlet/000"] != axes["singlet/001"]
