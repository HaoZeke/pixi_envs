"""The firetasks that prepare the inputs."""

from eon_schema.config import read_ini

from workflow.firetasks import PrepareDimerInputsFiretask, PrepareNebInputsFiretask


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
