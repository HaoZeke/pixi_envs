"""The firetasks that prepare the inputs."""

from workflow.firetasks import PrepareDimerInputsFiretask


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
