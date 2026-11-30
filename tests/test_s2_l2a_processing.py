import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
import yaml
from conftest import OfflineConnection
from openeo.rest import BandMathException

from soberana_toolkit.openeo import s2_l2a_processing as s2
from soberana_toolkit.openeo.s2_l2a_processing import (
    N_IMAGES_DESCRIPTION,
    N_VALID_DESCRIPTION,
    PERIODS,
    _check,
    _output_descriptions,
    _requested_output_bands,
    apply_spatial,
    band_resolutions,
    build_cube,
    build_mask,
    eval_formula,
    formula_names,
    get_aoi,
    mask_cube,
    split_netcdf_by_band,
    temporal_aggregate,
    used_processes,
    write_metadata,
)


def test_temporal_composites_include_valid_observation_count_by_default():
    config = {
        "output": {"bands": ["NDVI"]},
        "processing": {"temporal": {"aggregate": {"period": "month"}}},
    }

    assert _requested_output_bands(config) == ["NDVI", "n_valid", "n_images"]
    assert _output_descriptions(config)["n_valid"] == N_VALID_DESCRIPTION
    assert _output_descriptions(config)["n_images"] == N_IMAGES_DESCRIPTION


def test_valid_observation_count_can_be_disabled_or_is_omitted_without_aggregation():
    temporal_config = {
        "output": {"bands": ["NDVI"], "n_valid": False},
        "processing": {"temporal": {"aggregate": {"period": "month"}}},
    }
    without_aggregation = {
        "output": {"bands": ["NDVI"]},
        "processing": {},
    }

    assert _requested_output_bands(temporal_config) == ["NDVI", "n_images"]
    assert _requested_output_bands(without_aggregation) == ["NDVI"]


def test_split_netcdf_by_band_writes_only_requested_bands(tmp_path):
    source = tmp_path / "openEO.nc"
    out_dir = tmp_path / "outputs"
    data = np.arange(2 * 3 * 2 * 2).reshape(2, 3, 2, 2)
    cube = xr.DataArray(
        data,
        dims=("t", "bands", "y", "x"),
        coords={
            "t": np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]"),
            "bands": ["NDVI", "SI1", "unused"],
            "y": [15, -15],
            "x": [15, 45],
        },
        name="openEO",
    )
    cube.attrs["grid_mapping"] = "crs"
    cube.to_dataset().to_netcdf(source)

    outputs = split_netcdf_by_band(
        source, ["NDVI", "SI1"], out_dir, 32628, {"NDVI": "vegetation index"}
    )

    assert [path.name for path in outputs] == ["NDVI.nc", "SI1.nc"]
    with xr.open_dataset(out_dir / "NDVI.nc", decode_coords="all") as ndvi:
        assert list(ndvi.data_vars) == ["NDVI"]
        assert "bands" not in ndvi.dims
        assert "crs" in ndvi.coords
        assert ndvi.attrs["description"] == "vegetation index"
        assert ndvi["NDVI"].attrs["description"] == "vegetation index"
        np.testing.assert_array_equal(ndvi["NDVI"].values, data[:, 0])
        assert str(ndvi["NDVI"].rio.crs) == "EPSG:32628"
    with xr.open_dataset(out_dir / "SI1.nc") as si1:
        assert "description" not in si1["SI1"].attrs


# ---------------------------------------------------------------- helpers


def processes(cube) -> set[str]:
    return used_processes(cube.flat_graph())


def nodes(cube, process_id: str) -> list[dict]:
    return [node for node in cube.flat_graph().values() if node["process_id"] == process_id]


def upstream_processes(graph: dict, value) -> set[str]:
    """Process ids feeding a node argument, following from_node references."""
    found: set[str] = set()
    if isinstance(value, dict):
        if "from_node" in value:
            node = graph.get(value["from_node"])
            if node is None:
                return found
            found.add(node["process_id"])
            found |= upstream_processes(graph, node.get("arguments", {}))
        else:
            if "process_id" in value:
                found.add(value["process_id"])
            for item in value.values():
                found |= upstream_processes(graph, item)
    elif isinstance(value, list):
        for item in value:
            found |= upstream_processes(graph, item)
    return found


def added_labels(cube) -> set[str]:
    """Band labels of the merged outputs (renamed index/role bands, added count bands)."""
    labels = {node["arguments"]["label"] for node in nodes(cube, "add_dimension")}
    labels |= {
        label
        for node in nodes(cube, "rename_labels")
        for label in node["arguments"]["target"]
        if node["arguments"]["dimension"] == "bands" and label != "value"
    }
    return labels


def band_cubes(connection, *bands):
    cube = connection.load_collection("SENTINEL2_L2A", bands=list(bands))
    return {band: cube.band(band) for band in bands}


# ---------------------------------------------------------------- formulas


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(a - b) / (a + b)", (5 - 3) / (5 + 3)),
        ("a ** 2 - -b", 28),
        ("safe_div(a, 2)", 2.5),
    ],
)
def test_eval_formula_with_plain_numbers(expr, expected):
    assert eval_formula(expr, {"a": 5, "b": 3}) == pytest.approx(expected)


def test_eval_formula_builds_band_math(offline_connection):
    env = band_cubes(offline_connection, "B04", "B08")
    ndvi = eval_formula("(B08 - B04) / (B08 + B04)", env)
    assert {"subtract", "add", "divide", "reduce_dimension"} <= processes(ndvi)


@pytest.mark.parametrize(
    ("function", "process"),
    [
        ("sqrt", "power"),
        ("abs", "power"),
        ("ln", "ln"),
        ("log10", "log"),
        ("exp", "power"),
        ("sqrt_clip", "power"),
    ],
)
def test_eval_formula_functions_stay_in_band_math(offline_connection, function, process):
    env = band_cubes(offline_connection, "B04", "B08")
    cube = eval_formula(f"{function}(B04) + B08", env)
    assert process in processes(cube)


def plain_band_cubes(connection, **roles):
    """Role cubes built the way build_cube builds them: plain, not band-math mode."""
    cube = connection.load_collection("SENTINEL2_L2A", bands=list(roles.values()))
    return {
        role: cube.filter_bands([code]).rename_labels("bands", ["value"])
        for role, code in roles.items()
    }


@pytest.mark.parametrize(
    "formula",
    [
        "sqrt(red ** 2 + red ** 2)",
        "sqrt(green ** 2 + red ** 2 + nir ** 2)",
        "sqrt(green ** 2 + red ** 2)",
        "safe_div(2 * nir + 1 - sqrt((2 * nir + 1) ** 2 - 8 * (nir - red)), 2)",
        "sqrt_clip(safe_div(nir * red - green * blue, nir * red + green * blue))",
        "1.5 * safe_div(nir - red, nir + red + 0.5)",
        "nir - 1.0 * red",
    ],
)
def test_formulas_from_example_build_on_plain_cubes(offline_connection, formula):
    env = plain_band_cubes(offline_connection, red="B04", green="B03", blue="B02", nir="B08")
    cube = eval_formula(formula, env)
    assert cube.flat_graph()


def test_power_on_plain_cube_uses_power_process(offline_connection):
    env = plain_band_cubes(offline_connection, red="B04")
    assert "power" in processes(eval_formula("red ** 2", env))


def test_power_on_band_math_cube_stays_in_band_math(offline_connection):
    env = band_cubes(offline_connection, "B04")
    cube = eval_formula("B04 ** 2", env)
    assert "power" in processes(cube)


def test_power_with_constant_base_is_a_number():
    assert eval_formula("2 ** 3", {}) == 8


def test_build_cube_accepts_power_indices(s2_config, offline_connection, grid):
    s2_config["indices"] = {
        "SI2": {"formula": "sqrt(blue ** 2 + red ** 2 + nir ** 2)"},
        "MSAVI2": {"formula": "safe_div(2 * nir + 1 - sqrt((2 * nir + 1) ** 2 - 8 * (nir - red)), 2)"},
    }
    s2_config["output"]["bands"] = ["SI2", "MSAVI2"]
    cube = build_cube(s2_config, offline_connection, grid)
    assert {"SI2", "MSAVI2"} <= added_labels(cube)


def test_safe_div_masks_zero_denominators(offline_connection):
    env = band_cubes(offline_connection, "B04", "B08")
    cube = eval_formula("safe_div(B08 - B04, B08 + B04)", env)
    assert {"mask", "eq", "divide"} <= processes(cube)


def test_safe_div_result_only_combines_with_numbers(offline_connection):
    """Documented limit (docs/configuration.md): safe_div leaves band-math mode."""
    env = band_cubes(offline_connection, "B04", "B08")
    scaled = eval_formula("safe_div(B08, B04) * 2", env)
    assert "merge_cubes" not in processes(scaled)
    with pytest.raises(BandMathException):
        eval_formula("B08 + safe_div(B08, B04)", env)


@pytest.mark.parametrize(
    ("expr", "error", "message"),
    [
        ("unknown + 1", KeyError, "Unknown name 'unknown'"),
        ("sqrt(a, a)", ValueError, r"sqrt\(\) takes 1 argument"),
        ("safe_div(a)", ValueError, r"safe_div\(\) takes 2 argument"),
        ("max(a, 1)", ValueError, "Unsupported syntax"),
        ("a // 2", ValueError, "Unsupported syntax"),
        ("a if a else 1", ValueError, "Unsupported syntax"),
        ("'text'", ValueError, "Unsupported syntax"),
        ("__import__('os')", ValueError, "Unsupported syntax"),
        ("a.real", ValueError, "Unsupported syntax"),
    ],
)
def test_eval_formula_rejects_unknown_names_and_syntax(expr, error, message):
    with pytest.raises(error, match=message):
        eval_formula(expr, {"a": 1.0})


def test_eval_formula_rejects_invalid_python():
    with pytest.raises(SyntaxError):
        eval_formula("a +", {"a": 1})


# ---------------------------------------------------------------- validation helpers


def test_check_lists_allowed_values():
    with pytest.raises(ValueError, match="period: 'fortnight' not valid. Use one of: day, "):
        _check("fortnight", PERIODS, "period")


def test_build_mask_is_off_without_scl_config(offline_connection):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04", "SCL"])
    assert build_mask(cube, {}) is None


def test_build_mask_requires_dilation(offline_connection):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04", "SCL"])
    with pytest.raises(KeyError, match="dilation is required"):
        build_mask(cube, {"classes": [3, 8, 9]})


def test_build_mask_passes_dilation_options(offline_connection):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04", "SCL"])
    mask = build_mask(cube, {"dilation": {"kernel1_size": 17, "kernel2_size": 77}})
    (node,) = nodes(mask, "to_scl_dilation_mask")
    assert node["arguments"]["kernel1_size"] == 17
    assert node["arguments"]["kernel2_size"] == 77
    assert nodes(mask, "filter_bands")[0]["arguments"]["bands"] == ["SCL"]


def test_get_aoi_reads_geojson(aoi_path):
    assert get_aoi({"geojson": str(aoi_path)})["type"] == "Polygon"


def test_get_aoi_requires_geojson():
    with pytest.raises(KeyError, match="aoi.geojson is required"):
        get_aoi({"bbox": [0, 0, 1, 1]})


def test_apply_spatial_uses_grid_and_defaults(offline_connection, grid):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04"])
    result = apply_spatial(cube, {}, "method", grid)
    (node,) = nodes(result, "resample_spatial")
    assert node["arguments"]["resolution"] == 30
    assert node["arguments"]["projection"] == 32628
    assert node["arguments"]["align"] == "upper-left"
    assert node["arguments"]["method"] == "bilinear"

    scl = apply_spatial(cube, {}, "scl_method", grid)
    assert nodes(scl, "resample_spatial")[0]["arguments"]["method"] == "average"


def test_apply_spatial_rejects_unknown_method(offline_connection, grid):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04"])
    with pytest.raises(ValueError, match="spatial.resample.method: 'nearest'"):
        apply_spatial(cube, {"resample": {"method": "nearest"}}, "method", grid)


def test_band_resolutions_reads_metadata_gsd(offline_connection):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B02", "B11", "SCL", "X"])
    assert band_resolutions(cube, 10) == {"B02": 10, "B11": 20, "SCL": 20, "X": 10}


def test_band_resolutions_falls_back_without_metadata():
    class Bare:
        metadata = None

    assert band_resolutions(Bare(), 20) == {}


def test_band_gsd_accepts_numbers_and_rejects_bad_units():
    assert s2._band_gsd({"value": 20, "unit": "m"}, 10) == 20
    assert s2._band_gsd({"value": 20, "unit": "km"}, 10) == 10
    assert s2._band_gsd(20, 10) == 20
    assert s2._band_gsd(None, 10) == 10


def test_formula_names_includes_functions():
    assert formula_names("safe_div(nir - red, nir + red)") == {"safe_div", "nir", "red"}


def test_mask_cube_resamples_mask_when_grids_differ(offline_connection):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04"])
    mask = cube.filter_bands(["B04"]) * 0
    result = mask_cube(cube, mask, 10, 20)
    assert "resample_cube_spatial" in processes(result)
    assert nodes(result, "resample_cube_spatial")[0]["arguments"]["method"] == "near"

    same_grid = mask_cube(cube, mask, 20, 20)
    assert "resample_cube_spatial" not in processes(same_grid)


def test_mask_cube_is_a_no_op_without_a_mask(offline_connection):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04"])
    assert mask_cube(cube, None, 10, 20) is cube


def test_temporal_aggregate_by_period(offline_connection):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04"])
    result = temporal_aggregate(cube, {"period": "month"}, "median")
    (node,) = nodes(result, "aggregate_temporal_period")
    assert node["arguments"]["period"] == "month"


def test_temporal_aggregate_intervals_take_precedence(offline_connection):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04"])
    agg = {
        "period": "not-checked",
        "intervals": [["2024-01-01", "2024-07-01"], ["2024-07-01", "2025-01-01"]],
        "labels": ["H1", "H2"],
    }
    result = temporal_aggregate(cube, agg, "mean")
    (node,) = nodes(result, "aggregate_temporal")
    assert node["arguments"]["labels"] == ["H1", "H2"]
    assert "aggregate_temporal_period" not in processes(result)


def test_temporal_aggregate_validates_inputs(offline_connection):
    cube = offline_connection.load_collection("SENTINEL2_L2A", bands=["B04"])
    with pytest.raises(ValueError, match="temporal reducer: 'mode'"):
        temporal_aggregate(cube, {"period": "month"}, "mode")
    with pytest.raises(ValueError, match="temporal.aggregate.period: 'fortnight'"):
        temporal_aggregate(cube, {"period": "fortnight"}, "median")
    with pytest.raises(ValueError, match="labels has 1 entries, intervals has 2"):
        temporal_aggregate(
            cube, {"intervals": [["2024-01-01", "2024-02-01"]] * 2, "labels": ["a"]}, "mean"
        )


def test_used_processes_walks_nested_graphs():
    graph = {
        "a": {"process_id": "load_collection", "arguments": {}},
        "b": {
            "process_id": "reduce_dimension",
            "arguments": {"reducer": {"process_graph": {"c": {"process_id": "median"}}}},
        },
        "d": [{"process_id": "mean"}],
    }
    assert used_processes(graph) == {"load_collection", "reduce_dimension", "median", "mean"}


# ---------------------------------------------------------------- build_cube


def test_build_cube_loads_only_needed_bands(s2_config, offline_connection, grid):
    build_cube(s2_config, offline_connection, grid)
    (call,) = offline_connection.load_calls
    assert call["collection_id"] == "SENTINEL2_L2A"
    assert call["bands"] == ["B02", "B04", "B08", "B11", "SCL"]
    assert call["max_cloud_cover"] == 15
    assert call["temporal_extent"] == ["2024-01-01", "2025-01-01"]  # end made exclusive


def test_build_cube_graph_contains_each_pipeline_stage(s2_config, offline_connection, grid):
    cube = build_cube(s2_config, offline_connection, grid)
    used = processes(cube)
    assert {
        "load_collection",
        "to_scl_dilation_mask",
        "mask",
        "resample_spatial",
        "mask_polygon",
        "aggregate_temporal_period",
        "rename_labels",
        "merge_cubes",
    } <= used
    assert "replace_nodata" not in used  # backend does not support it
    assert "apply_dimension" not in used  # no gap fill configured
    assert "aggregate_spatial_window" not in used

    labels = added_labels(cube)
    assert {"NDVI", "SI1", "n_valid", "n_images"} <= labels
    renamed = sorted(
        node["arguments"]["target"][0]
        for node in nodes(cube, "rename_labels")
        if node["arguments"]["target"][0].startswith("scl_")
    )
    assert renamed == ["scl_soil", "scl_vegetation", "scl_water"]


def test_build_cube_reducers_per_output(s2_config, offline_connection, grid):
    cube = build_cube(s2_config, offline_connection, grid)
    reducers = [
        next(iter(node["arguments"]["reducer"]["process_graph"].values()))["process_id"]
        for node in nodes(cube, "aggregate_temporal_period")
    ]
    assert reducers.count("median") == 2  # NDVI, SI1
    assert reducers.count("mean") == 3  # SCL fractions
    assert reducers.count("count") == 2  # n_valid, n_images


def test_n_images_counts_null_observations_without_replace_nodata(
    s2_config, offline_connection, grid
):
    cube = build_cube(s2_config, offline_connection, grid)
    assert "replace_nodata" not in processes(cube)
    counts = [
        node for node in nodes(cube, "aggregate_temporal_period")
        if next(iter(node["arguments"]["reducer"]["process_graph"].values()))["process_id"] == "count"
    ]
    assert len(counts) == 2
    flags = sorted(
        next(iter(node["arguments"]["reducer"]["process_graph"].values())).get("arguments", {}).get("condition")
        is True
        for node in counts
    )
    assert flags == [False, True]  # n_valid: valid only; n_images: all observations


def test_build_cube_scale_and_mask_are_optional(s2_config, offline_connection, grid):
    s2_config["source"]["scale"] = 1.0
    s2_config["processing"]["mask"] = {}
    s2_config["processing"]["spatial"]["clip_to_aoi"] = False
    cube = build_cube(s2_config, offline_connection, grid)
    used = processes(cube)
    assert "to_scl_dilation_mask" not in used
    assert "mask_polygon" not in used
    assert "mask" in used  # safe_div still masks zero denominators


def test_build_cube_without_temporal_aggregation(s2_config, offline_connection, grid):
    s2_config["processing"]["temporal"] = {}
    s2_config["output"]["bands"] = ["NDVI"]
    cube = build_cube(s2_config, offline_connection, grid)
    used = processes(cube)
    assert "aggregate_temporal_period" not in used
    assert added_labels(cube) == {"NDVI"}


def test_build_cube_gap_fill_skips_count_bands(s2_config, offline_connection, grid):
    s2_config["processing"]["temporal"]["gap_fill"] = "linear"
    s2_config["output"]["bands"] = ["NDVI"]
    cube = build_cube(s2_config, offline_connection, grid)
    assert len(nodes(cube, "apply_dimension")) == 1


def test_build_cube_rejects_unknown_gap_fill(s2_config, offline_connection, grid):
    s2_config["processing"]["temporal"]["gap_fill"] = "spline"
    with pytest.raises(ValueError, match="temporal.gap_fill: 'spline'"):
        build_cube(s2_config, offline_connection, grid)


def test_build_cube_spatial_window(s2_config, offline_connection, grid):
    s2_config["processing"]["spatial"]["aggregate_window"] = {"size": [3, 3], "reducer": "max"}
    s2_config["output"]["bands"] = ["NDVI"]
    s2_config["output"]["n_valid"] = False
    s2_config["processing"]["temporal"] = {}
    cube = build_cube(s2_config, offline_connection, grid)
    (node,) = nodes(cube, "aggregate_spatial_window")
    assert node["arguments"]["size"] == [3, 3]
    assert node["arguments"]["boundary"] == "pad"


def test_build_cube_rejects_bad_window_reducer(s2_config, offline_connection, grid):
    s2_config["processing"]["spatial"]["aggregate_window"] = {"size": [3, 3], "reducer": "mode"}
    with pytest.raises(ValueError, match="aggregate_window.reducer"):
        build_cube(s2_config, offline_connection, grid)


def test_build_cube_can_output_a_raw_role(s2_config, offline_connection, grid):
    s2_config["output"]["bands"] = ["nir"]
    cube = build_cube(s2_config, offline_connection, grid)
    assert "nir" in added_labels(cube)


def test_build_cube_rejects_unknown_output_band(s2_config, offline_connection, grid):
    s2_config["output"]["bands"] = ["EVI"]
    with pytest.raises(KeyError, match="output.bands has unknown 'EVI'"):
        build_cube(s2_config, offline_connection, grid)


def test_build_cube_rejects_scl_class_name_clash(s2_config, offline_connection, grid):
    s2_config["scl_classes"] = {"NDVI": 4}
    with pytest.raises(KeyError, match="clashes with a role/index"):
        build_cube(s2_config, offline_connection, grid)


def test_indices_can_reference_earlier_indices(s2_config, offline_connection, grid):
    s2_config["indices"]["NDVI2"] = {"formula": "NDVI * 2"}
    s2_config["output"]["bands"] = ["NDVI2"]
    cube = build_cube(s2_config, offline_connection, grid)
    assert "NDVI2" in added_labels(cube)


def test_build_cube_computes_mixed_resolution_indices_at_the_coarsest_band(
    s2_config, offline_connection, grid
):
    s2_config["indices"]["NDMI"] = {"formula": "safe_div(nir - swir1, nir + swir1)"}
    s2_config["output"]["bands"] = ["NDMI"]
    cube = build_cube(s2_config, offline_connection, grid)

    methods = [node["arguments"]["method"] for node in nodes(cube, "resample_cube_spatial")]
    assert "average" in methods  # nir 10 m -> swir1 20 m, no invented detail
    assert "near" in methods  # the 20 m mask onto the 10 m NDVI grid


def test_build_cube_reprojects_only_after_temporal_aggregation(
    s2_config, offline_connection, grid
):
    cube = build_cube(s2_config, offline_connection, grid)
    resamples = nodes(cube, "resample_spatial")
    assert resamples
    for node in resamples:
        assert "aggregate_temporal_period" in upstream_processes(
            cube.flat_graph(), node["arguments"]["data"]
        )


def test_build_cube_rejects_an_index_formula_without_roles(s2_config, offline_connection, grid):
    s2_config["indices"] = {"CONST": {"formula": "1.5 * 2"}}
    s2_config["output"]["bands"] = ["CONST"]
    with pytest.raises(ValueError, match="references no role"):
        build_cube(s2_config, offline_connection, grid)


# ---------------------------------------------------------------- outputs and metadata


def test_output_descriptions_merge_indices_config_and_defaults(s2_config):
    s2_config["output"]["descriptions"] = {"SI1": "Salinity index 1.", "n_valid": "custom"}
    descriptions = _output_descriptions(s2_config)
    assert descriptions["NDVI"] == "Normalized difference vegetation index."
    assert descriptions["SI1"] == "Salinity index 1."
    assert descriptions["n_valid"] == "custom"
    assert descriptions["n_images"] == N_IMAGES_DESCRIPTION


def test_output_descriptions_validate_types(s2_config):
    s2_config["output"]["descriptions"] = ["not", "a", "mapping"]
    with pytest.raises(TypeError, match="must be a mapping"):
        _output_descriptions(s2_config)
    s2_config["output"]["descriptions"] = {"SI1": "   "}
    with pytest.raises(ValueError, match="non-empty strings"):
        _output_descriptions(s2_config)


def test_write_metadata_records_grid_and_inputs(s2_config, grid, tmp_path):
    s2_config["_path"] = "config/datasets/s2_l2a_monthly.yaml"
    path = write_metadata(s2_config, tmp_path, grid, job_id="j-123")
    meta = json.loads(path.read_text())
    assert path.name == "run_metadata.json"
    assert meta["grid"] == "utm28_30m"
    assert meta["grid_sha256"] == grid.sha256()
    assert meta["crs"] == "EPSG:32628"
    assert meta["resolution"] == 30
    assert meta["time_start"] == "2024-01-01"
    assert meta["temporal"] == {"period": "month", "reducer": "median"}
    assert meta["n_valid"] is True and meta["n_images"] is True
    assert meta["format"] == "NetCDF"
    assert meta["config"] == "config/datasets/s2_l2a_monthly.yaml"
    assert meta["job_id"] == "j-123"
    datetime.fromisoformat(meta["generated"])


def test_write_metadata_without_job_or_config(s2_config, grid, tmp_path):
    meta = json.loads(write_metadata(s2_config, tmp_path, grid).read_text())
    assert "job_id" not in meta
    assert meta["config"] is None


def make_band_netcdf(path, bands=("NDVI", "SI1")):
    cube = xr.DataArray(
        np.ones((1, len(bands), 2, 2)),
        dims=("t", "bands", "y", "x"),
        coords={
            "t": np.array(["2024-01-01"], dtype="datetime64[ns]"),
            "bands": list(bands),
            "y": [15, -15],
            "x": [15, 45],
        },
        name="openEO",
    )
    cube.to_dataset().to_netcdf(path)
    return path


def test_split_netcdf_rejects_missing_bands(tmp_path):
    source = make_band_netcdf(tmp_path / "openEO.nc")
    with pytest.raises(ValueError, match=r"requested bands not present: \['NDWI'\]"):
        split_netcdf_by_band(source, ["NDVI", "NDWI"], tmp_path / "out", 32628)


@pytest.mark.parametrize("band", ["../NDVI", "a/b", ".", ".."])
def test_split_netcdf_rejects_unsafe_filenames(tmp_path, band):
    source = make_band_netcdf(tmp_path / "openEO.nc", bands=("NDVI", band))
    with pytest.raises(ValueError, match="invalid output band name"):
        split_netcdf_by_band(source, [band], tmp_path / "out", 32628)


def test_split_netcdf_without_band_dimension_uses_variables(tmp_path):
    source = tmp_path / "vars.nc"
    xr.Dataset(
        {
            "NDVI": (("y", "x"), np.full((2, 2), 0.5)),
            "SI1": (("y", "x"), np.full((2, 2), 0.1)),
        },
        coords={"y": [15, -15], "x": [15, 45]},
    ).to_netcdf(source)

    (path,) = split_netcdf_by_band(source, ["SI1"], tmp_path / "out", "EPSG:32628", {"SI1": "s"})

    with xr.open_dataset(path, decode_coords="all") as ds:
        assert list(ds.data_vars) == ["SI1"]
        assert ds["SI1"].attrs["description"] == "s"
        assert str(ds.rio.crs) == "EPSG:32628"
    with pytest.raises(ValueError, match="no 'bands' dimension"):
        split_netcdf_by_band(source, ["NDWI"], tmp_path / "out", 32628)


def test_split_netcdf_renames_a_single_unnamed_variable(tmp_path):
    source = tmp_path / "single.nc"
    xr.DataArray(
        np.ones((1, 2, 2)),
        dims=("bands", "y", "x"),
        coords={"bands": ["NDVI"], "y": [15, -15], "x": [15, 45]},
        name="var",
    ).to_dataset().to_netcdf(source)
    (path,) = split_netcdf_by_band(source, ["NDVI"], tmp_path / "out", 32628)
    with xr.open_dataset(path, decode_coords="all") as ds:
        assert list(ds.data_vars) == ["NDVI"]


# ---------------------------------------------------------------- CLI entry point


def test_main_writes_graph_and_metadata_without_running(
    s2_config, write_grid, tmp_path, monkeypatch, capsys
):
    write_grid(directory=tmp_path / "config" / "grids")
    config_path = tmp_path / "s2.yaml"
    config_path.write_text(yaml.safe_dump(s2_config))
    connection = OfflineConnection(processes=["load_collection"])
    connect_calls = []

    def fake_connect(url):
        connect_calls.append(url)
        return connection

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(s2.openeo, "connect", fake_connect)

    s2.main(str(config_path), run=False, check=True)

    out_dir = tmp_path / "data" / "derived" / "s2_l2a_monthly"
    graph = json.loads((out_dir / "process_graph.json").read_text())
    assert any(node["process_id"] == "save_result" for node in graph["process_graph"].values())
    meta = json.loads((out_dir / "run_metadata.json").read_text())
    assert meta["config"] == str(config_path)
    assert connect_calls == ["openeo.dataspace.copernicus.eu"]
    out = capsys.readouterr().out
    assert "grid: utm28_30m EPSG:32628 30 m (native_or_grid)" in out
    assert "NOT supported by backend" in out and "to_scl_dilation_mask" in out


def test_module_without_arguments_prints_usage():
    result = subprocess.run(
        [sys.executable, "-m", "soberana_toolkit.openeo.s2_l2a_processing"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "Usage:" in result.stderr


class FakeJob:
    """Batch job that 'downloads' pre-made files instead of contacting a backend."""

    job_id = "job-42"

    def __init__(self, files):
        self.files = files
        self.started = False

    def start_and_wait(self):
        self.started = True

    def get_results(self):
        return self

    def download_files(self, target):
        target = Path(target)
        target.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, writer in self.files.items():
            path = target / name
            writer(path)
            paths.append(path)
        return paths


class FakeResult:
    def __init__(self, job):
        self.job = job
        self.job_kwargs = None

    def to_json(self):
        return json.dumps({"process_graph": {"save1": {"process_id": "save_result"}}})

    def create_job(self, **kwargs):
        self.job_kwargs = kwargs
        return self.job


@pytest.fixture
def run_project(s2_config, write_grid, tmp_path, monkeypatch):
    """Project root with a config, and build_cube replaced by a fake result."""
    write_grid(directory=tmp_path / "config" / "grids")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(s2.openeo, "connect", lambda url: OfflineConnection())

    def setup(files, **output):
        s2_config["output"].update(output)
        config_path = tmp_path / "s2.yaml"
        config_path.write_text(yaml.safe_dump(s2_config))
        result = FakeResult(FakeJob(files))

        class FakeCube:
            def save_result(self, **kwargs):
                return result

        monkeypatch.setattr(s2, "build_cube", lambda cfg, conn, grid: FakeCube())
        return config_path, result

    return setup


def all_output_bands(path):
    bands = ("NDVI", "SI1", "scl_water", "scl_vegetation", "scl_soil", "n_valid", "n_images")
    make_band_netcdf(path, bands=bands)


def test_main_run_splits_netcdf_and_records_job(run_project, tmp_path, capsys):
    config_path, result = run_project(
        {"openEO.nc": all_output_bands, "job.json": lambda p: p.write_text("{}")}
    )

    s2.main(str(config_path), run=True, check=False)

    out_dir = tmp_path / "data" / "derived" / "s2_l2a_monthly"
    assert result.job.started
    assert result.job_kwargs["title"] == "s2_l2a_monthly"
    assert sorted(p.name for p in out_dir.glob("*.nc")) == [
        "NDVI.nc", "SI1.nc", "n_images.nc", "n_valid.nc",
        "scl_soil.nc", "scl_vegetation.nc", "scl_water.nc",
    ]
    assert not (out_dir / "job.json").exists()  # only split bands land in the output dir
    with xr.open_dataset(out_dir / "n_valid.nc") as ds:
        assert ds["n_valid"].attrs["description"] == N_VALID_DESCRIPTION
    assert json.loads((out_dir / "run_metadata.json").read_text())["job_id"] == "job-42"
    assert "output written to" in capsys.readouterr().out


def test_main_run_requires_exactly_one_netcdf(run_project):
    config_path, _ = run_project({"a.nc": all_output_bands, "b.nc": all_output_bands})
    with pytest.raises(ValueError, match="expected one NetCDF result to split, found 2"):
        s2.main(str(config_path), run=True, check=False)


def test_main_run_downloads_other_formats_unchanged(run_project, tmp_path):
    config_path, _ = run_project({"result.tif": lambda p: p.write_bytes(b"II*")}, format="GTiff")

    s2.main(str(config_path), run=True, check=False)

    out_dir = tmp_path / "data" / "derived" / "s2_l2a_monthly"
    assert (out_dir / "result.tif").read_bytes() == b"II*"
    assert json.loads((out_dir / "run_metadata.json").read_text())["format"] == "GTiff"
