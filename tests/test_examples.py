"""The example project under examples/ is documentation; keep it working."""

from pathlib import Path

import pytest
import yaml
from conftest import OfflineConnection

from soberana_toolkit.grid import load_grid
from soberana_toolkit.openeo import dem_glo30_processing, s1_grd_processing
from soberana_toolkit.openeo import s2_l2a_processing
from soberana_toolkit.openeo.s2_l2a_processing import _requested_output_bands
from soberana_toolkit.project import load_project
from soberana_toolkit.verify import check_dataset_config, check_project, load_dataset_configs, main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
BUILDERS = {
    "dem_glo30": dem_glo30_processing,
    "s1_grd_monthly": s1_grd_processing,
}


@pytest.fixture
def example_project(monkeypatch):
    monkeypatch.chdir(EXAMPLES)
    monkeypatch.delenv("SOBERANA_TOOLKIT_GRIDS", raising=False)
    return EXAMPLES


def test_example_grids_load(example_project):
    for path in sorted((example_project / "config" / "grids").glob("*.yaml")):
        grid = load_grid(path.stem)
        assert grid.name == path.stem


def _openeo_example_configs():
    return [
        path
        for path in load_dataset_configs(EXAMPLES / "config" / "datasets")
        if (yaml.safe_load(path.read_text()) or {}).get("source", {}).get("kind") != "earth-engine"
    ]


@pytest.mark.parametrize("config", _openeo_example_configs(), ids=lambda p: p.stem)
def test_example_dataset_builds_offline(example_project, config):
    cfg = yaml.safe_load(config.read_text())
    module = BUILDERS.get(config.stem, s2_l2a_processing)
    cube = module.build_cube(cfg, OfflineConnection(), load_grid(cfg["grid"]))
    assert cube.flat_graph()
    if module is s2_l2a_processing:
        assert _requested_output_bands(cfg)[-2:] == ["n_valid", "n_images"]


def test_example_dataset_passes_verifier_before_any_run(example_project, capsys):
    configs = load_dataset_configs()
    assert configs
    for config in configs:
        findings = check_dataset_config(config)
        assert [f.level for f in findings] == ["warning"]  # outputs not produced yet
    assert main([]) == 0
    assert "0 error(s)" in capsys.readouterr().out


def test_example_project_manifest_lists_matching_datasets(example_project):
    project = load_project(example_project / "config" / "project.yaml")
    errors = [f for f in check_project(project) if f.level == "error"]
    assert errors == []


def test_example_earth_engine_config_loads_without_credentials(example_project, monkeypatch):
    from soberana_toolkit.gee.dynamic_world import load_config

    monkeypatch.setenv("EE_PROJECT", "example-project")
    cfg = load_config(EXAMPLES / "config" / "datasets" / "dynamic_world.yaml")
    assert cfg["collection"] == "GOOGLE/DYNAMICWORLD/V1"
    assert cfg["ee_project"] == "example-project"
    assert cfg["bands"][0] == "water"
    assert len(cfg["bands"]) == 9
