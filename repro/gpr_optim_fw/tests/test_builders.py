"""The builders give workflows whose firetasks accept their parameters."""

import sys

import pytest

from workflow.builders import baker_neb_wf, d016_bench_wf, hermes_dimer_wf


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


@pytest.fixture
def sources(tmp_path):
    """The structures each builder looks for."""
    for name in ("d016_pos.con", "d016_direction.dat"):
        touch(tmp_path / "d016" / name)
    for system in ("singlet/000", "singlet/001", "doublet/000"):
        for name in ("pos.con", "direction.dat"):
            touch(tmp_path / "hermes" / system / name)
    for name in ("ipath_000.con", "ipath_001.con"):
        touch(tmp_path / "baker" / "01_hcn" / "initial" / name)
    return tmp_path


def graph(workflow):
    """Name of each firework with the names of its parents."""
    names = {fw.fw_id: fw.name for fw in workflow.fws}
    parents = {name: set() for name in names.values()}
    for parent, children in workflow.links.items():
        for child in children:
            parents[names[child]].add(names[parent])
    return parents


def test_d016_runs_both_dimers(sources, tmp_path):
    workflow = d016_bench_wf.build(sources / "d016", tmp_path / "runs")
    assert graph(workflow) == {
        "fetch-petmad": set(),
        "prep-dimer-d016": {"fetch-petmad"},
        "dimer-gprd-d016": {"prep-dimer-d016"},
        "dimer-eon-d016": {"prep-dimer-d016"},
        "harvest-d016": {"dimer-gprd-d016", "dimer-eon-d016"},
    }


def test_d016_without_baseline(sources, tmp_path):
    workflow = d016_bench_wf.build(
        sources / "d016", tmp_path / "runs", include_baseline=False
    )
    assert "dimer-eon-d016" not in graph(workflow)
    assert graph(workflow)["harvest-d016"] == {"dimer-gprd-d016"}


def test_hermes_harvest_waits_for_every_search(sources, tmp_path):
    workflow = hermes_dimer_wf.build(
        sources / "hermes",
        tmp_path / "runs",
        include_doublet=True,
    )
    systems = ("singlet_000", "singlet_001", "doublet_000")
    searches = {f"dimer-{kind}-{s}" for s in systems for kind in ("gprd", "eon")}
    parents = graph(workflow)
    assert len(parents) == 1 + 3 * len(systems) + 1
    assert parents["harvest-hermes-dimer"] == searches
    for system in systems:
        assert parents[f"prep-dimer-{system}"] == {"fetch-petmad"}
        assert parents[f"dimer-gprd-{system}"] == {f"prep-dimer-{system}"}
        assert parents[f"dimer-eon-{system}"] == {f"prep-dimer-{system}"}


@pytest.mark.parametrize(
    ("builder", "source", "options", "fireworks"),
    [
        (d016_bench_wf, "d016", [], 5),
        (d016_bench_wf, "d016", ["--no-baseline"], 4),
        (hermes_dimer_wf, "hermes", [], 8),
        (hermes_dimer_wf, "hermes", ["--skip-baseline"], 6),
        (hermes_dimer_wf, "hermes", ["--skip-gprd"], 6),
        (baker_neb_wf, "baker", [], 4),
    ],
)
def test_dry_run(
    builder, source, options, fireworks, sources, tmp_path, monkeypatch, capsys
):
    paths = ["--source", str(sources / source), "--out", str(tmp_path / "runs")]
    monkeypatch.setattr(sys, "argv", ["builder", *paths, "--dry-run", *options])
    builder.main()
    assert f"{fireworks} fireworks" in capsys.readouterr().out
