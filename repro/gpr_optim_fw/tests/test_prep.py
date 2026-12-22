"""The firetasks that prepare the inputs."""

import subprocess
import sys

import pytest
from eon_schema.config import read_ini

from workflow.firetasks import (
    FetchPetMadFiretask,
    PrepareDimerInputsFiretask,
    PrepareNebInputsFiretask,
)

EXPORTER = f"""#!{sys.executable}
import pathlib, sys

args = sys.argv[1:]
pathlib.Path(args[args.index("-o") + 1]).write_text(" ".join(args))
sys.exit("models/broken.ckpt" in args)
"""


@pytest.fixture
def models(tmp_path, monkeypatch):
    """Directory of the models, with a ``pixi`` that writes its arguments."""
    pixi = tmp_path / "bin" / "pixi"
    pixi.parent.mkdir()
    pixi.write_text(EXPORTER)
    pixi.chmod(0o755)
    monkeypatch.setenv("PATH", str(pixi.parent), prepend=":")
    return tmp_path / "models"


def fetch(name, models):
    return FetchPetMadFiretask(model_name=name, model_dir=str(models)).run_task({})


def test_missing_model_is_exported_from_its_checkpoint(models):
    action = fetch("pet-mad-s-v1.5.0", models)
    model = models / "pet-mad-s-v1.5.0.pt"
    assert action.update_spec == {"petmad_model_path": str(model)}
    call = model.read_text()
    assert call.startswith("exec --spec metatrain=")
    assert "mtt export lab-cosmo/upet models/pet-mad-s-v1.5.0.ckpt -o " in call
    assert list(models.iterdir()) == [model]


def test_model_that_is_there_stays(models):
    models.mkdir()
    model = models / "pet-mad-s-v1.5.0.pt"
    model.write_text("put here by hand")
    action = fetch("pet-mad-s-v1.5.0", models)
    assert action.update_spec == {"petmad_model_path": str(model)}
    assert model.read_text() == "put here by hand"


def test_failed_export_leaves_no_model(models):
    """A part of the file would pass for the model in the next workflow."""
    with pytest.raises(subprocess.CalledProcessError):
        fetch("broken", models)
    assert list(models.iterdir()) == []


def test_dimer_inputs(tmp_path):
    (tmp_path / "start.con").write_text("geometry")
    (tmp_path / "axis.dat").write_text("axis")
    PrepareDimerInputsFiretask(
        system_id="a",
        reactant_con=str(tmp_path / "start.con"),
        initial_direction=str(tmp_path / "axis.dat"),
        out_dir=str(tmp_path / "run"),
    ).run_task({})
    assert (tmp_path / "run" / "pos.con").read_text() == "geometry"
    assert (tmp_path / "run" / "direction.dat").read_text() == "axis"


def test_neb_input_names_the_potential_where_eon_reads_it(tmp_path):
    for name in ("reactant.con", "product.con"):
        (tmp_path / name).write_text(name)
    PrepareNebInputsFiretask(
        system_id="a",
        reactant_con=str(tmp_path / "reactant.con"),
        product_con=str(tmp_path / "product.con"),
        out_dir=str(tmp_path / "run"),
        model_path="m.pt",
        n_images=6,
        use_ira=False,
        config_overrides={"Optimizer": {"opt_method": "lbfgs"}},
    ).run_task({})
    assert (tmp_path / "run" / "product.con").read_text() == "product.con"

    config = read_ini(tmp_path / "run" / "config.ini")
    assert config["Main"]["job"] == "nudged_elastic_band"
    assert config["Potential"]["potential"] == "metatomic"
    assert config["Metatomic"]["model_path"] == "m.pt"
    assert config["Nudged Elastic Band"]["images"] == "6"
    assert config["Nudged Elastic Band"]["climbing_image_method"] == "true"
    assert config["Optimizer"]["opt_method"] == "lbfgs"
