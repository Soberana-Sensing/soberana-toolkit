import pytest

from soberana_toolkit.project import find_manifest, load_project
from soberana_toolkit.verify import check_project, load_dataset_configs, main

GRID = "name: utm28_30m\ncrs: EPSG:32628\nresolution: 30\nresolution_policy: native_or_grid\nalign: upper-left\n"
TIMELINE = "name: monthly_2024\nperiod: month\nstart: 2024-01-01\nend: 2024-12-31\n"
DATASET = (
    "name: {name}\n"
    "grid: {grid}\n"
    "timeline: {timeline}\n"
    "source: {{native_resolution: 10}}\n"
    "processing: {{temporal: {{aggregate: {{period: month, reducer: median}}}}}}\n"
    "output: {{dir: data/derived/{name}}}\n"
)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def project_tree(tmp_path, datasets=("s2",), grid="utm28_30m", timeline="monthly_2024"):
    write(tmp_path / "config" / "grids" / "utm28_30m.yaml", GRID)
    write(tmp_path / "config" / "timelines" / "monthly_2024.yaml", TIMELINE)
    for name in datasets:
        write(
            tmp_path / "config" / "datasets" / f"{name}.yaml",
            DATASET.format(name=name, grid=grid, timeline=timeline),
        )
    manifest = write(
        tmp_path / "config" / "project.yaml",
        "name: test\n"
        f"grid: utm28_30m\ntimeline: monthly_2024\n"
        f"datasets: [{', '.join(datasets)}]\n",
    )
    return load_project(manifest)


def errors(findings):
    return [f for f in findings if f.level == "error"]


def test_load_project_reads_manifest(tmp_path):
    project = project_tree(tmp_path)
    assert project.name == "test"
    assert project.grid == "utm28_30m"
    assert project.timeline == "monthly_2024"
    assert project.datasets == ("s2",)


def test_find_manifest_walks_up_from_a_subdirectory(tmp_path):
    manifest = project_tree(tmp_path).path
    nested = tmp_path / "data" / "derived" / "s2"
    nested.mkdir(parents=True)
    assert find_manifest(nested) == manifest


def test_find_manifest_returns_none_without_one(tmp_path):
    assert find_manifest(tmp_path) is None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("name: x\ngrid: g\ntimeline: t\n", "missing keys ['datasets']"),
        ("name: x\ngrid: g\ntimeline: t\ndatasets: []\n", "non-empty list"),
        ("name: x\ngrid: g\ntimeline: t\ndatasets: [a, a]\n", "duplicate datasets ['a']"),
        ("name: x\ngrid: g\ntimeline: t\ndatasets: [1]\n", "non-empty string"),
    ],
)
def test_load_project_rejects_invalid_manifests(tmp_path, text, message):
    path = write(tmp_path / "project.yaml", text)
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        load_project(path)


def test_load_project_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="project manifest not found"):
        load_project(tmp_path / "project.yaml")


def test_check_project_passes_when_datasets_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert errors(check_project(project_tree(tmp_path))) == []


def test_check_project_rejects_a_different_grid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path / "config" / "grids" / "other_grid.yaml", GRID)
    project = project_tree(tmp_path, grid="other_grid")
    matches = [f.message for f in errors(check_project(project))]
    assert any("does not match project grid 'utm28_30m'" in message for message in matches)


def test_check_project_rejects_a_different_timeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = project_tree(tmp_path, timeline="weekly")
    matches = [f.message for f in errors(check_project(project))]
    assert any("does not match project timeline 'monthly_2024'" in message for message in matches)


def test_check_project_rejects_a_missing_dataset_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = project_tree(tmp_path)
    (tmp_path / "config" / "datasets" / "s2.yaml").unlink()
    matches = [f.message for f in errors(check_project(project))]
    assert any("dataset 's2' not found" in message for message in matches)


def test_check_project_warns_about_unlisted_dataset_configs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = project_tree(tmp_path)
    write(
        tmp_path / "config" / "datasets" / "extra.yaml",
        DATASET.format(name="extra", grid="utm28_30m", timeline="monthly_2024"),
    )
    warnings = [f for f in check_project(project) if f.level == "warning"]
    assert any("not listed in the manifest" in f.message for f in warnings)


def test_cli_uses_the_project_manifest(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    project_tree(tmp_path)
    assert main([]) == 0
    assert "0 error(s)" in capsys.readouterr().out


def test_cli_dataset_config_flag_skips_the_manifest(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    project = project_tree(tmp_path)
    project.path.write_text(
        "name: test\ngrid: other_grid\ntimeline: monthly_2024\ndatasets: [s2]\n"
    )
    config = tmp_path / "config" / "datasets" / "s2.yaml"
    assert main(["--dataset-config", str(config)]) == 0
    assert [path.name for path in load_dataset_configs()] == [config.name]
