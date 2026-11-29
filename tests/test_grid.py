import pytest

from soberana_toolkit.grid import grids_dir, load_grid, parse_crs


def test_load_grid_reads_epsg_as_int(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(
        "name: g\ncrs: EPSG:32628\nresolution: 30\n"
        "resolution_policy: native_or_grid\nalign: upper-left\n"
    )
    grid = load_grid(path)
    assert grid.crs == 32628
    assert grid.crs_label == "EPSG:32628"
    assert grid.resolution == 30
    assert grid.expected_pixel_size(None) == 30


def test_expected_pixel_size_never_shrinks(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(
        "name: g\ncrs: EPSG:32628\nresolution: 30\n"
        "resolution_policy: native_or_grid\nalign: upper-left\n"
    )
    grid = load_grid(path)
    assert grid.expected_pixel_size(10) == 30   # finer source is coarsened to the grid
    assert grid.expected_pixel_size(20) == 30
    assert grid.expected_pixel_size(100) == 100  # coarser source keeps native resolution


def test_locked_grid_file_hashes(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(
        "name: g\ncrs: EPSG:32628\nresolution: 30\n"
        "resolution_policy: native_or_grid\nalign: upper-left\n"
    )
    assert len(load_grid(path).sha256()) == 64


@pytest.mark.parametrize("crs,expected", [("EPSG:4326", 4326), (32628, 32628), ("PROJCS[...]", "PROJCS[...]")])
def test_parse_crs(crs, expected):
    assert parse_crs(crs) == expected


def test_bad_grid_rejected(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text("name: g\ncrs: EPSG:32628\nresolution: 0\n")
    with pytest.raises(ValueError):
        load_grid(path)


def test_unknown_grid_name_raises():
    with pytest.raises(FileNotFoundError):
        load_grid("no_such_grid")


@pytest.mark.parametrize("crs", ["", None])
def test_parse_crs_requires_a_value(crs):
    with pytest.raises(ValueError, match="required"):
        parse_crs(crs)


def test_parse_crs_rejects_non_numeric_epsg():
    with pytest.raises(ValueError, match="not a valid EPSG code"):
        parse_crs("EPSG:utm28")


def test_parse_crs_accepts_lowercase_epsg_prefix():
    assert parse_crs("epsg:32628") == 32628


def test_wkt_crs_is_labelled_verbatim(write_grid):
    wkt = 'PROJCS["custom"]'
    grid = load_grid(write_grid(crs=f"'{wkt}'"))
    assert grid.crs == wkt
    assert grid.crs_label == wkt


def test_missing_keys_are_named(write_grid):
    path = write_grid(text="name: g\ncrs: EPSG:32628\n")
    expected = r"missing keys \['align', 'resolution', 'resolution_policy'\]"
    with pytest.raises(ValueError, match=expected):
        load_grid(path)


def test_empty_grid_file_reports_missing_keys(write_grid):
    with pytest.raises(ValueError, match="missing keys"):
        load_grid(write_grid(text=""))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"resolution_policy": "grid_only"}, "resolution_policy 'grid_only'"),
        ({"align": "centre"}, "align 'centre'"),
        ({"resolution": -30}, "resolution must be positive"),
    ],
)
def test_invalid_values_rejected(write_grid, override, message):
    with pytest.raises(ValueError, match=message):
        load_grid(write_grid(**override))


def test_load_grid_by_name_from_directory(write_grid, tmp_path):
    directory = tmp_path / "grids"
    write_grid("utm28_30m", directory=directory)
    grid = load_grid("utm28_30m", directory=directory)
    assert grid.name == "utm28_30m"
    assert grid.path == directory / "utm28_30m.yaml"


def test_load_grid_by_name_uses_project_config_dir(write_grid, tmp_path, monkeypatch):
    write_grid("utm28_30m", directory=tmp_path / "config" / "grids")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SOBERANA_TOOLKIT_GRIDS", raising=False)
    assert load_grid("utm28_30m").resolution == 30


def test_grids_dir_can_be_overridden_by_environment(write_grid, tmp_path, monkeypatch):
    directory = tmp_path / "elsewhere"
    write_grid("utm28_30m", directory=directory)
    monkeypatch.setenv("SOBERANA_TOOLKIT_GRIDS", str(directory))
    assert grids_dir() == directory
    assert load_grid("utm28_30m").path == directory / "utm28_30m.yaml"


def test_load_grid_accepts_yml_suffix(tmp_path):
    path = tmp_path / "g.yml"
    path.write_text(
        "name: g\ncrs: EPSG:4326\nresolution: 0.001\n"
        "resolution_policy: native_or_grid\nalign: lower-right\n"
    )
    grid = load_grid(path)
    assert grid.crs == 4326
    assert grid.align == "lower-right"


def test_sha256_changes_with_grid_definition(write_grid):
    path = write_grid()
    before = load_grid(path).sha256()
    path.write_text(path.read_text().replace("resolution: 30", "resolution: 60"))
    after = load_grid(path).sha256()
    assert before != after


def test_grid_is_immutable(grid):
    with pytest.raises(AttributeError):
        grid.resolution = 10  # type: ignore[misc]
