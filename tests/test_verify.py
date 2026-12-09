import json
import subprocess
import sys

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from affine import Affine

from soberana_toolkit.grid import load_grid
from soberana_toolkit.timeline import load_timeline
from soberana_toolkit.verify import (
    Finding,
    check_dataset,
    check_dataset_config,
    load_dataset_configs,
    main,
    verify_file,
    verify_path,
    verify_tree,
)

CRS = "EPSG:32628"


@pytest.fixture
def grid(tmp_path):
    path = tmp_path / "utm28_30m.yaml"
    path.write_text(
        "name: utm28_30m\ncrs: EPSG:32628\nresolution: 30\n"
        "resolution_policy: native_or_grid\nalign: upper-left\n"
    )
    return load_grid(path)


def write_cube(path, res=30, crs: str | None = CRS, nx=8, ny=8, times=None):
    """Write a small CF NetCDF. crs=None writes a file without a CRS."""
    x0, y0 = 500000, 1000000
    x = x0 + res / 2 + np.arange(nx) * res
    y = y0 - res / 2 - np.arange(ny) * res
    data = np.ones((ny, nx), dtype="float32")
    da = xr.DataArray(data, dims=("y", "x"), coords={"y": y, "x": x}, name="ndvi")
    if crs is not None:
        da = da.rio.write_crs(crs)
        da = da.rio.write_transform(Affine(res, 0, x0, 0, -res, y0))
    if times is None:
        ds = da.to_dataset()
    else:
        ds = da.expand_dims(t=times).to_dataset()
    ds.to_netcdf(path)
    return path


def levels(findings, level="error"):
    return [f for f in findings if f.level == level]


def test_aligned_cube_passes(grid, tmp_path):
    path = write_cube(tmp_path / "ok.nc")
    findings = verify_file(path, grid, native_resolution=10)
    assert levels(findings) == []


def fixed_grid(tmp_path, policy="grid_only"):
    path = tmp_path / "fixed.yaml"
    path.write_text(
        "name: fixed\ncrs: EPSG:32628\nresolution: 30\n"
        f"resolution_policy: {policy}\nalign: upper-left\n"
        "extent: {west: 351840, south: 1425360, east: 362460, north: 1434570}\n"
    )
    return load_grid(path)


def write_fixed_cube(path, *, x_shift=0, reverse_y=False, attrs=None):
    x = 351855 + np.arange(354) * 30 + x_shift
    y = 1425375 + np.arange(307) * 30
    if reverse_y:
        y = y[::-1]
    data = np.ones((y.size, x.size), dtype="float32")
    da = xr.DataArray(data, dims=("y", "x"), coords={"y": y, "x": x}, name="v")
    da.rio.write_crs(CRS, inplace=True)
    ds = da.to_dataset()
    if attrs:
        ds = ds.assign_attrs(attrs)
    ds.to_netcdf(path)
    return path


def test_fixed_grid_checks_exact_coordinates_and_extent(tmp_path):
    grid = fixed_grid(tmp_path)
    good = write_fixed_cube(tmp_path / "good.nc")
    assert levels(verify_file(good, grid, native_resolution=30)) == []

    shifted = write_fixed_cube(tmp_path / "shifted.nc", x_shift=30)
    findings = levels(verify_file(shifted, grid, native_resolution=30))
    assert any(f.check == "grid_extent" for f in findings)

    reversed_y = write_fixed_cube(tmp_path / "reversed.nc", reverse_y=True)
    findings = levels(verify_file(reversed_y, grid, native_resolution=30))
    assert any(f.check == "grid_extent" for f in findings)


def test_buffer_grid_checks_lattice_but_allows_larger_extent(tmp_path):
    grid = fixed_grid(tmp_path)
    x = 351825 + np.arange(5) * 30
    y = 1425345 + np.arange(5) * 30
    data = xr.DataArray(
        np.ones((5, 5)), dims=("y", "x"), coords={"y": y, "x": x}, name="v"
    ).rio.write_crs(CRS)
    path = tmp_path / "buffer.nc"
    data.to_dataset().to_netcdf(path)
    assert levels(verify_file(path, grid, native_resolution=30, exact_extent=False)) == []


def test_verify_tree_checks_unconfigured_rasters_and_skips_summaries(tmp_path):
    grid = fixed_grid(tmp_path)
    root = tmp_path / "derived"
    root.mkdir()
    write_fixed_cube(root / "good.nc")
    write_fixed_cube(root / "shifted.nc", x_shift=30)
    xr.Dataset({"series": ("t", [1.0, 2.0])},
               coords={"t": np.array(["2020-01-01", "2020-02-01"], dtype="datetime64[ns]")}) \
        .to_netcdf(root / "summary.nc")

    findings = verify_tree(root, grid)

    assert any(f.check == "grid_extent" and "shifted.nc" in f.message for f in findings)
    assert any(f.check == "spatial" and "summary.nc" in f.message for f in findings)


def test_upsampled_source_is_rejected_unless_visualization_only(tmp_path):
    grid = fixed_grid(tmp_path)
    path = write_fixed_cube(tmp_path / "upsampled.nc")

    findings = verify_file(path, grid, native_resolution=1000)
    assert any(f.check == "upsampling" for f in levels(findings))

    findings = verify_file(path, grid, native_resolution=1000, allow_upsampling=True)
    assert levels(findings) == []
    assert any(f.check == "upsampling" for f in levels(findings, "warning"))


def test_verify_tree_respects_visualization_only_marker(tmp_path):
    grid = fixed_grid(tmp_path)
    root = tmp_path / "derived"
    root.mkdir()
    write_fixed_cube(
        root / "viz.nc",
        attrs={"native_resolution": 1000.0, "usage": "visualization_only"},
    )
    write_fixed_cube(root / "analysis.nc", attrs={"native_resolution": 1000.0})

    findings = verify_tree(root, grid)

    errors = levels(findings)
    warnings = levels(findings, "warning")
    assert not any(f.check == "upsampling" and "viz.nc" in f.message for f in errors)
    assert any(f.check == "upsampling" and "analysis.nc" in f.message for f in errors)
    assert any(f.check == "upsampling" and "visualization-only" in f.message for f in warnings)


def test_dataset_config_rejects_undeclared_upsampling(tmp_path, grid, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)
    text = config.read_text().replace("native_resolution: 10", "native_resolution: 1000")
    config.write_text(text)
    output_dir = tmp_path / "data" / "derived" / "s2"
    output_dir.mkdir(parents=True)
    write_cube(output_dir / "NDVI.nc")

    assert any(f.check == "upsampling" for f in levels(check_dataset_config(config)))


def test_dataset_config_accepts_declared_visualization_only(tmp_path, grid, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)
    text = config.read_text().replace(
        "native_resolution: 10", "native_resolution: 1000"
    ) + "  visualization_only: true\n"
    config.write_text(text)
    output_dir = tmp_path / "data" / "derived" / "s2"
    output_dir.mkdir(parents=True)
    write_cube(output_dir / "NDVI.nc")

    findings = check_dataset_config(config)

    assert levels(findings) == []
    assert any(f.check == "upsampling" for f in levels(findings, "warning"))


def test_wrong_pixel_size_fails(grid, tmp_path):
    path = write_cube(tmp_path / "res20.nc", res=20)
    findings = verify_file(path, grid, native_resolution=10)
    assert any(f.check == "pixel_size" for f in levels(findings))


def test_upsampling_rejected(grid, tmp_path):
    path = write_cube(tmp_path / "fine.nc", res=15)
    findings = verify_file(path, grid, native_resolution=20)
    assert any(f.check == "upsampling" for f in levels(findings))


def test_wrong_crs_fails(grid, tmp_path):
    path = write_cube(tmp_path / "crs.nc", crs="EPSG:4326")
    findings = verify_file(path, grid, native_resolution=10)
    assert any(f.check == "crs" for f in levels(findings))


def test_missing_crs_fails(grid, tmp_path):
    path = write_cube(tmp_path / "nocrs.nc", crs=None)
    findings = verify_file(path, grid, native_resolution=10)
    assert any(f.check == "crs" for f in levels(findings))


def test_time_axis_checked(grid, tmp_path):
    good = write_cube(tmp_path / "t.nc", times=np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]"))
    assert levels(verify_file(good, grid, 10)) == []

    bad = write_cube(tmp_path / "tbad.nc",
                     times=np.array(["2024-02-01", "2024-01-01"], dtype="datetime64[ns]"))
    assert any(f.check == "time" for f in levels(verify_file(bad, grid, 10)))


def test_missing_file_is_error(grid, tmp_path):
    findings = verify_file(tmp_path / "nope.nc", grid, 10)
    assert any(f.check == "file" for f in levels(findings))


def test_check_dataset_detects_non_uniform_axis(grid, tmp_path):
    path = write_cube(tmp_path / "irregular.nc")
    with xr.open_dataset(path, decode_coords="all") as ds:
        ds = ds.assign_coords(x=ds["x"].values + np.arange(ds.sizes["x"]) ** 2)
        findings = check_dataset(ds, grid, native_resolution=10)
    assert any(f.check == "axes" for f in levels(findings))


def create_dataset_config(tmp_path, grid, output_dir="data/derived/s2"):
    grid_dir = tmp_path / "config" / "grids"
    grid_dir.mkdir(parents=True)
    (grid_dir / "utm28_30m.yaml").write_text(grid.path.read_text())
    timeline_dir = tmp_path / "config" / "timelines"
    timeline_dir.mkdir(parents=True)
    (timeline_dir / "monthly_test.yaml").write_text(
        "name: monthly_test\nperiod: month\nstart: 2024-01-01\nend: 2024-12-31\n"
    )
    config_dir = tmp_path / "config" / "datasets"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "s2.yaml"
    config_path.write_text(
        "name: s2\n"
        "grid: utm28_30m\n"
        "timeline: monthly_test\n"
        "source:\n"
        "  native_resolution: 10\n"
        "processing:\n"
        "  temporal:\n"
        "    aggregate: {period: month, reducer: median}\n"
        "output:\n"
        f"  dir: {output_dir}\n"
    )
    return config_path


def test_dataset_config_requires_timeline_with_matching_period(tmp_path, grid, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)

    assert "timeline" not in config.read_text().split("grid:")[0]
    text = config.read_text()
    config.write_text(text.replace("timeline: monthly_test\n", ""))
    assert any("missing or invalid field 'timeline'" in f.message for f in check_dataset_config(config))

    config.write_text(text.replace("period: month", "period: week"))
    findings = check_dataset_config(config)
    assert [f.check for f in findings] == ["dataset_config"]
    assert "does not match timeline 'monthly_test' period 'month'" in findings[0].message

    config.write_text(text.replace("timeline: monthly_test", "timeline: missing_timeline"))
    assert "timeline 'missing_timeline'" in check_dataset_config(config)[0].message


def test_static_dataset_config_needs_no_timeline(tmp_path, grid, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)
    text = config.read_text()
    config.write_text(
        text.replace("timeline: monthly_test\n", "static: true\n").split("processing:")[0]
        + "output:\n  dir: data/derived/s2\n"
    )
    assert levels(check_dataset_config(config)) == []


def test_dataset_config_checks_each_netcdf(tmp_path, grid, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)
    output_dir = tmp_path / "data" / "derived" / "s2"
    output_dir.mkdir(parents=True)
    write_cube(output_dir / "NDVI.nc")
    write_cube(output_dir / "SI1.nc", res=20)

    findings = check_dataset_config(config)

    assert any(f.check == "pixel_size" and "SI1.nc" in f.message for f in levels(findings))
    assert not any("NDVI.nc" in f.message for f in levels(findings))


@pytest.mark.parametrize(
    ("config_text", "missing_field"),
    [
        ("name: incomplete\noutput: {}\n", "grid"),
        ("name: incomplete\ngrid: utm28_30m\noutput: {}\n", "source.native_resolution"),
        (
            (
                "name: incomplete\ngrid: utm28_30m\n"
                "source:\n  native_resolution: 10\noutput: {}\n"
            ),
            "output.dir",
        ),
    ],
)
def test_dataset_config_requires_verification_fields(
    tmp_path, grid, monkeypatch, config_text, missing_field
):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)
    config.write_text(config_text)

    findings = check_dataset_config(config)

    assert any(missing_field in f.message for f in findings)


def test_cli_scans_dataset_configs_by_default(tmp_path, grid, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)
    (tmp_path / "data" / "derived" / "s2").mkdir(parents=True)

    assert main([]) == 0
    assert "no NetCDF files found" in capsys.readouterr().out

    assert main(["--dataset-config", str(config)]) == 0
    assert "no NetCDF files found" in capsys.readouterr().out


# ---------------------------------------------------------------- check_dataset details


def regular_dataset(nx=4, ny=4, res=30.0, times=None, crs=CRS):
    x = 500000 + res / 2 + np.arange(nx) * res
    y = 1000000 - res / 2 - np.arange(ny) * res
    da = xr.DataArray(np.ones((ny, nx)), dims=("y", "x"), coords={"y": y, "x": x}, name="v")
    if times is not None:
        da = da.expand_dims(t=times)
    ds = da.to_dataset()
    return ds.rio.write_crs(crs) if crs else ds


def test_finding_renders_level_check_and_message():
    finding = Finding("error", "crs", "bad.nc: wrong")
    assert str(finding) == "ERROR   crs: bad.nc: wrong"


def test_anisotropic_pixels_rejected(grid):
    ds = regular_dataset().assign_coords(y=1000000 - 15 - np.arange(4) * 60.0)
    messages = [f.message for f in levels(check_dataset(ds, grid, 10))]
    assert any("anisotropic" in m for m in messages)


def test_coarser_native_resolution_is_kept(grid):
    ds = regular_dataset(res=100)
    assert levels(check_dataset(ds, grid, native_resolution=100)) == []
    findings = levels(check_dataset(ds, grid, native_resolution=10))
    assert any(f.check == "pixel_size" for f in findings)


def test_pixel_size_within_relative_tolerance_passes(grid):
    ds = regular_dataset(res=30.00001)
    assert levels(check_dataset(ds, grid, 10)) == []


@pytest.mark.parametrize(
    ("dataset", "message"),
    [
        (xr.Dataset({"v": (("a", "b"), np.ones((2, 2)))}), "no 1D x/y coordinates"),
        (regular_dataset(nx=1), "at least 2 cells"),
    ],
)
def test_unusable_spatial_axes_stop_further_checks(grid, dataset, message):
    findings = check_dataset(dataset, grid, 10)
    axes = [f for f in findings if f.check == "axes"]
    assert len(axes) == 1 and message in axes[0].message
    assert not any(f.check in {"pixel_size", "time"} for f in findings)


def test_two_dimensional_coordinates_rejected(grid):
    ds = xr.Dataset(
        {"v": (("j", "i"), np.ones((2, 2)))},
        coords={"x": (("j", "i"), np.ones((2, 2))), "y": (("j", "i"), np.ones((2, 2)))},
    )
    assert any("must be 1D" in f.message for f in check_dataset(ds, grid, 10))


def test_non_monotonic_y_axis_rejected(grid):
    ds = regular_dataset().assign_coords(y=[1000, 970, 1000, 970])
    messages = [f.message for f in levels(check_dataset(ds, grid, 10))]
    assert any("y coordinate not monotonic" in m for m in messages)


def test_lon_lat_coordinates_are_recognised(write_grid):
    geographic = load_grid(write_grid("wgs84", crs="EPSG:4326", resolution=0.5))
    ds = xr.Dataset(
        {"v": (("lat", "lon"), np.ones((3, 3)))},
        coords={"lat": [1.0, 0.5, 0.0], "lon": [0.0, 0.5, 1.0]},
    ).rio.write_crs("EPSG:4326")
    assert levels(check_dataset(ds, geographic)) == []


def test_static_layer_only_warns_about_time(grid):
    findings = check_dataset(regular_dataset(), grid, 10)
    assert levels(findings) == []
    assert [f.check for f in levels(findings, "warning")] == ["time"]


def test_single_time_step_warns(grid):
    ds = regular_dataset(times=np.array(["2024-01-01"], dtype="datetime64[ns]"))
    warnings = levels(check_dataset(ds, grid, 10), "warning")
    assert any("single time step" in f.message for f in warnings)


def test_undecoded_time_axis_rejected(grid):
    ds = regular_dataset(times=np.array([0, 31]))
    assert any("not datetime64" in f.message for f in levels(check_dataset(ds, grid, 10)))


def test_duplicate_time_steps_rejected(grid):
    ds = regular_dataset(times=np.array(["2024-01-01", "2024-01-01"], dtype="datetime64[ns]"))
    assert any("duplicates" in f.message for f in levels(check_dataset(ds, grid, 10)))


def test_nat_in_time_axis_rejected(grid):
    ds = regular_dataset(times=np.array(["2024-01-01", "NaT"], dtype="datetime64[ns]"))
    assert any("NaT" in f.message for f in levels(check_dataset(ds, grid, 10)))


def test_time_coordinate_named_time_is_checked(grid):
    ds = regular_dataset(times=np.array(["2024-02-01", "2024-01-01"], dtype="datetime64[ns]"))
    ds = ds.rename({"t": "time"})
    assert any(f.check == "time" for f in levels(check_dataset(ds, grid, 10)))


def test_source_label_appears_in_messages(grid):
    findings = check_dataset(regular_dataset(crs=None), grid, 10, source="mine.nc")
    assert all(f.message.startswith("mine.nc:") for f in findings)


# ---------------------------------------------------------------- verify_path


def test_verify_path_accepts_a_single_file(grid, tmp_path):
    path = write_cube(tmp_path / "one.nc", res=20)
    findings = verify_path(path, grid, 10, "s2")
    assert any(f.check == "pixel_size" for f in levels(findings))


def test_verify_path_excludes_declared_non_spatial_products(grid, tmp_path):
    root = tmp_path / "outputs"
    root.mkdir()
    write_cube(root / "raster.nc")
    xr.Dataset(
        {"series": ("t", [1.0, 2.0])},
        coords={"t": np.array(["2020-01-01", "2020-02-01"], dtype="datetime64[ns]")},
    ).to_netcdf(root / "aoi_daily.nc")

    findings = verify_path(
        root, grid, 10, "example", exclude={"aoi/aoi_daily.nc"}
    )

    assert levels(findings) == []


def test_verify_path_warns_when_output_is_not_produced_yet(grid, tmp_path):
    findings = verify_path(tmp_path / "missing.nc", grid, 10, "s2")
    assert [f.level for f in findings] == ["warning"]
    assert "not present yet" in findings[0].message


def test_verify_path_only_checks_top_level_netcdf(grid, tmp_path):
    (tmp_path / "nested").mkdir()
    write_cube(tmp_path / "nested" / "bad.nc", res=20)
    write_cube(tmp_path / "good.nc")
    (tmp_path / "notes.txt").write_text("ignored")
    assert levels(verify_path(tmp_path, grid, 10, "s2")) == []


# ---------------------------------------------------------------- dataset configs


def test_load_dataset_configs_finds_yaml_and_yml(tmp_path):
    (tmp_path / "b.yml").touch()
    (tmp_path / "a.yaml").touch()
    (tmp_path / "c.json").touch()
    assert [p.name for p in load_dataset_configs(tmp_path)] == ["a.yaml", "b.yml"]


@pytest.mark.parametrize(
    ("config_text", "message"),
    [
        ("- a list\n", "expected a YAML mapping"),
        ("name: x\ngrid: utm28_30m\nsource: 10\noutput: {dir: out}\n", "source.native_resolution"),
        ("name: x\ngrid: utm28_30m\nsource: {native_resolution: 10}\noutput: out\n", "output.dir"),
        (
            "name: x\ngrid: utm28_30m\nsource: {native_resolution: ten}\noutput: {dir: out}\n",
            "must be numeric",
        ),
        (
            "name: x\ngrid: utm28_30m\nsource: {native_resolution: 0}\noutput: {dir: out}\n",
            "must be positive",
        ),
    ],
)
def test_dataset_config_rejects_invalid_fields(tmp_path, grid, monkeypatch, config_text, message):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)
    config.write_text(config_text)
    findings = check_dataset_config(config)
    assert len(findings) == 1
    assert findings[0].check == "dataset_config"
    assert message in findings[0].message


def test_dataset_name_defaults_to_file_stem(tmp_path, grid, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)
    config.write_text("grid: utm28_30m\nsource: {native_resolution: 10}\noutput: {dir: nowhere}\n")
    assert check_dataset_config(config)[0].message.startswith("s2:")


def test_dataset_config_with_unknown_grid_raises(tmp_path, grid, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = create_dataset_config(tmp_path, grid)
    config.write_text(
        "name: x\ngrid: missing\ntimeline: monthly_test\nsource: {native_resolution: 10}\n"
        "processing: {temporal: {aggregate: {period: month}}}\noutput: {dir: out}\n"
    )
    with pytest.raises(FileNotFoundError):
        check_dataset_config(config)


# ---------------------------------------------------------------- CLI


def test_cli_checks_files_against_named_grid(tmp_path, grid, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    create_dataset_config(tmp_path, grid)
    good = write_cube(tmp_path / "good.nc")
    bad = write_cube(tmp_path / "bad.nc", res=20)

    assert main(["--grid", "utm28_30m", str(good)]) == 0
    assert "0 error(s)" in capsys.readouterr().out

    assert main(["--grid", "utm28_30m", str(good), str(bad)]) == 1
    out = capsys.readouterr().out
    assert "pixel_size" in out and "bad.nc" in out


def test_cli_strict_fails_on_warnings(tmp_path, grid, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    create_dataset_config(tmp_path, grid)
    static = write_cube(tmp_path / "static.nc")

    assert main(["--grid", "utm28_30m", str(static)]) == 0
    assert main(["--strict", "--grid", "utm28_30m", str(static)]) == 1
    assert "0 error(s), 1 warning(s)" in capsys.readouterr().out


def test_cli_writes_json_findings(tmp_path, grid, monkeypatch):
    monkeypatch.chdir(tmp_path)
    create_dataset_config(tmp_path, grid)
    bad = write_cube(tmp_path / "bad.nc", res=20)
    report = tmp_path / "findings.json"

    main(["--grid", "utm28_30m", "--json", str(report), str(bad)])

    findings = json.loads(report.read_text())
    assert {"level", "check", "message"} <= findings[0].keys()
    assert any(f["check"] == "pixel_size" for f in findings)


def test_cli_reports_when_no_dataset_configs_exist(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main([]) == 0
    assert "no dataset YAML files found" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["some.nc"], "--grid is required"),
        (["--grid", "utm28_30m"], "--grid is only used"),
        (["--dataset-config", "x.yaml", "some.nc"], "cannot be combined"),
    ],
)
def test_cli_rejects_inconsistent_arguments(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_module_runs_as_script(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "soberana_toolkit.verify"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert "no dataset YAML files found" in result.stdout


def monthly_timeline(tmp_path, period="month", start="2024-01-01", end="2024-12-31"):
    path = tmp_path / "timeline.yaml"
    path.write_text(f"name: test\nperiod: {period}\nstart: {start}\nend: {end}\n")
    return load_timeline(path)


def test_time_axis_matches_timeline(grid, tmp_path):
    timeline = monthly_timeline(tmp_path)
    times = np.arange("2024-01", "2025-01", dtype="datetime64[M]")
    path = write_cube(tmp_path / "ok.nc", times=times)
    assert levels(verify_file(path, grid, 10, timeline=timeline)) == []


def test_time_axis_off_by_one_period_fails(grid, tmp_path):
    timeline = monthly_timeline(tmp_path)
    times = np.arange("2024-02", "2025-02", dtype="datetime64[M]")
    path = write_cube(tmp_path / "shifted.nc", times=times)
    findings = levels(verify_file(path, grid, 10, timeline=timeline))
    assert [f.check for f in findings] == ["timeline"]
    assert "time step 0 is 2024-02-01" in findings[0].message


def test_time_axis_missing_period_fails(grid, tmp_path):
    timeline = monthly_timeline(tmp_path)
    times = np.arange("2024-01", "2024-12", dtype="datetime64[M]")
    path = write_cube(tmp_path / "short.nc", times=times)
    findings = levels(verify_file(path, grid, 10, timeline=timeline))
    assert [f.check for f in findings] == ["timeline"]
    assert "11 time steps" in findings[0].message


def test_time_axis_skipped_for_unchecked_period(grid, tmp_path):
    timeline = monthly_timeline(tmp_path, period="season")
    times = np.arange("2024-02", "2025-02", dtype="datetime64[M]")
    path = write_cube(tmp_path / "season.nc", times=times)
    assert levels(verify_file(path, grid, 10, timeline=timeline)) == []
