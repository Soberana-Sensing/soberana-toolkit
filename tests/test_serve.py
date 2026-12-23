import numpy as np
import pytest
import xarray as xr

from soberana_toolkit.serve.catalog import (
    date_options,
    time_index,
    categorical_variables,
    count_range,
    discover_dataset_variables,
    discover_datasets,
    discover_products,
    find_scene_count_product,
    find_valid_count_product,
    load_dataset_timeline,
    load_variable_description,
    load_variable_formula,
    matching_count_slice,
    parse_legend,
    spatial_coordinates,
    spatial_variables,
)
from soberana_toolkit.serve.statistics import (
    _histogram_edges,
    _weighted_median,
    categorical_class_fractions,
    cluster_class_statistics,
    fractional_class_statistics,
)


def test_discover_products_recursively_and_in_order(tmp_path):
    root = tmp_path / "derived"
    (root / "nested").mkdir(parents=True)
    (root / "z.nc").touch()
    (root / "nested" / "a.nc").touch()
    (root / "nested" / "ignore.json").touch()

    products = discover_products(root)

    assert [path.relative_to(root).as_posix() for path in products] == [
        "nested/a.nc",
        "z.nc",
    ]


def test_discover_datasets_groups_products_by_parent_directory(tmp_path):
    root = tmp_path / "derived"
    (root / "s2_l2a_monthly").mkdir(parents=True)
    (root / "dem").mkdir()
    (root / "s2_l2a_monthly" / "BSI.nc").touch()
    (root / "s2_l2a_monthly" / "NDVI.nc").touch()
    (root / "dem" / "elevation.nc").touch()

    assert [path.name for path in discover_datasets(root)] == ["dem", "s2_l2a_monthly"]


def test_discover_dataset_variables_maps_names_to_files(tmp_path):
    dataset_dir = tmp_path / "s2_l2a_monthly"
    dataset_dir.mkdir()
    for name in ("BSI", "NDVI"):
        xr.Dataset(
            {name: (("y", "x"), np.ones((2, 2)))},
            coords={"y": [2, 1], "x": [1, 2]},
        ).to_netcdf(dataset_dir / f"{name}.nc")

    assert discover_dataset_variables(dataset_dir) == {
        "BSI": dataset_dir / "BSI.nc",
        "NDVI": dataset_dir / "NDVI.nc",
    }


def test_load_variable_formula_from_dataset_configuration(tmp_path):
    config_dir = tmp_path / "config" / "datasets"
    config_dir.mkdir(parents=True)
    (config_dir / "s2_l2a_monthly.yaml").write_text(
        "indices:\n  NDMI:\n    formula: safe_div(nir - swir1, nir + swir1)\n"
    )

    assert load_variable_formula(
        "s2_l2a_monthly", "NDMI", config_dir
    ) == "safe_div(nir - swir1, nir + swir1)"
    assert load_variable_formula("s2_l2a_monthly", "scl_water", config_dir) is None
    assert load_variable_formula("missing_dataset", "NDMI", config_dir) is None


def test_spatial_variables_include_static_and_time_series_rasters():
    dataset = xr.Dataset(
        {
            "ndvi": (("t", "y", "x"), np.ones((2, 2, 3))),
            "dem": (("y", "x"), np.ones((2, 3))),
            "metadata": (("band",), np.ones(1)),
            "crs": ((), 0),
        },
        coords={
            "t": np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]"),
            "y": [2, 1],
            "x": [1, 2, 3],
        },
    )

    assert spatial_variables(dataset) == ["ndvi", "dem"]


def test_find_valid_count_product_in_same_directory(tmp_path):
    product = tmp_path / "NDVI.nc"
    count_product = tmp_path / "n_valid.nc"
    product.touch()
    count_product.touch()

    assert find_valid_count_product(product) == count_product
    assert find_valid_count_product(count_product) is None


def test_find_scene_count_product_in_same_directory(tmp_path):
    product = tmp_path / "NDVI.nc"
    count_product = tmp_path / "n_images.nc"
    product.touch()
    count_product.touch()

    assert find_scene_count_product(product) == count_product
    assert find_scene_count_product(count_product) is None


def test_matching_count_slice_uses_the_selected_time():
    times = np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]")
    dataset = xr.Dataset(
        {"n_images": (("t", "y", "x"), np.array([[[1, 2]], [[3, 4]]]))},
        coords={"t": times, "y": [1], "x": [1, 2]},
    )

    selected = matching_count_slice(dataset, "n_images", times[1])

    assert selected is not None
    np.testing.assert_array_equal(selected.values, [[3, 4]])
    assert matching_count_slice(dataset, "n_images", np.datetime64("2024-03-01")) is None


def test_count_range_spans_finite_pixel_counts():
    assert count_range(np.array([[4, 4], [4, np.nan]])) == (4.0, 4.0)
    assert count_range(np.array([[2, 4]])) == (2.0, 4.0)
    assert count_range(np.array([np.nan])) is None


def test_fractional_class_statistics_use_soft_membership_weights():
    times = np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]")
    coords = {"t": times, "y": [1], "x": [1, 2]}
    values = xr.DataArray(
        [[[0.0, 10.0]], [[2.0, 8.0]]],
        dims=("t", "y", "x"),
        coords=coords,
        name="NDVI",
    )
    fractions = {
        "scl_water": xr.DataArray(
            [[[0.25, 0.75]], [[0.5, 0.5]]],
            dims=("t", "y", "x"),
            coords=coords,
            name="scl_water",
        ),
        "scl_soil": xr.DataArray(
            [[[0.75, 0.25]], [[0.5, 0.5]]],
            dims=("t", "y", "x"),
            coords=coords,
            name="scl_soil",
        ),
        "scl_vegetation": xr.DataArray(
            np.zeros((2, 1, 2)),
            dims=("t", "y", "x"),
            coords=coords,
            name="scl_vegetation",
        ),
    }

    stats = fractional_class_statistics(values, fractions)

    assert stats["classes"]["scl_water"]["medians"] == [7.5, 5.0]
    assert stats["classes"]["scl_soil"]["medians"] == [2.5, 5.0]
    assert stats["classes"]["scl_vegetation"]["medians"] == [None, None]
    assert sum(stats["classes"]["scl_water"]["histograms"][0]["probability"]) == pytest.approx(1)

    selected_month = fractional_class_statistics(values, fractions, time_index=1)
    assert selected_month["times"] == ["2024-02-01"]
    assert selected_month["classes"]["scl_water"]["medians"] == [5.0]
    assert selected_month["classes"]["scl_water"]["histograms"][0] is not None

    time_series = fractional_class_statistics(
        values, fractions, include_histograms=False
    )
    assert time_series["classes"]["scl_water"]["medians"] == [7.5, 5.0]
    assert time_series["classes"]["scl_water"]["histograms"] == [None, None]


def test_fractional_class_statistics_accept_other_class_sources():
    times = np.array(["2024-01-01"], dtype="datetime64[ns]")
    coords = {"t": times, "y": [1], "x": [1, 2]}
    values = xr.DataArray([[[0.0, 10.0]]], dims=("t", "y", "x"), coords=coords, name="BSI")
    fractions = {
        "1": xr.DataArray([[[1.0, 0.0]]], dims=("t", "y", "x"), coords=coords),
        "2": xr.DataArray([[[0.0, 1.0]]], dims=("t", "y", "x"), coords=coords),
    }
    styles = {str(code): (f"class {code}", f"#00000{code}") for code in (1, 2)}

    stats = fractional_class_statistics(values, fractions, class_styles=styles)

    assert list(stats["classes"]) == ["1", "2"]
    assert stats["classes"]["1"]["label"] == "class 1"
    assert stats["classes"]["2"]["color"] == "#000002"
    assert stats["classes"]["1"]["medians"] == [0.0]
    assert stats["classes"]["2"]["medians"] == [10.0]


def test_categorical_class_fractions_split_a_hard_map():
    data = xr.DataArray(
        [[1.0, 2.0, np.nan]], dims=("y", "x"), coords={"y": [0], "x": [0, 1, 2]},
        name="occsol",
    )

    fractions = categorical_class_fractions(data, {1: "savanna", 2: "forest", 3: "mangrove"})

    assert list(fractions) == ["1", "2", "3"]
    assert fractions["1"].values[0, 0] == 1
    assert fractions["1"].values[0, 1] == 0
    assert np.isnan(fractions["1"].values[0, 2])
    assert fractions["3"].values[0, 0] == 0


def test_parse_legend_and_categorical_variables(tmp_path):
    assert parse_legend(None) is None
    assert parse_legend("1=Savane (savanna);2=Forêt (forest)") == {
        1: "Savane (savanna)", 2: "Forêt (forest)",
    }
    directory = tmp_path / "landcover"
    directory.mkdir()
    xr.DataArray(
        np.ones((1, 2)), dims=("y", "x"), coords={"y": [0], "x": [0, 1]}, name="occsol",
        attrs={"legend": "1=Savane (savanna)"},
    ).to_dataset().to_netcdf(directory / "occsol.nc")

    found = categorical_variables(directory)

    assert list(found) == ["occsol"]
    assert found["occsol"][1] == {1: "Savane (savanna)"}


def test_cluster_class_statistics_use_hard_labels_without_fractional_weights():
    coords = {"y": [1], "x": [1, 2, 3, 4]}
    values = xr.DataArray(
        [[0.0, 2.0, 10.0, np.nan]],
        dims=("y", "x"),
        coords=coords,
        name="NDVI",
    )
    labels = xr.DataArray(
        [[0, 0, 1, 1]],
        dims=("y", "x"),
        coords=coords,
        name="kmeans_cluster",
    )

    stats = cluster_class_statistics(values, labels)["classes"]

    assert stats[0]["support"] == 2
    assert stats[0]["median"] == 1
    assert stats[1]["support"] == 1
    assert stats[1]["median"] == 10
    assert sum(stats[0]["probability"]) == pytest.approx(1)
    assert sum(stats[1]["probability"]) == pytest.approx(1)

    misaligned = labels.assign_coords(x=[1, 2, 3, 5])
    with pytest.raises(ValueError, match="align"):
        cluster_class_statistics(values, misaligned)


def test_fractional_histogram_groups_outliers_and_median_resists_them():
    times = np.array(["2024-01-01"], dtype="datetime64[ns]")
    coords = {"t": times, "y": [1], "x": np.arange(101)}
    data = np.append(np.arange(100, dtype=float), 1e9).reshape(1, 1, 101)
    values = xr.DataArray(data, dims=("t", "y", "x"), coords=coords, name="BSI")
    fractions = xr.DataArray(
        np.ones_like(data),
        dims=("t", "y", "x"),
        coords=coords,
        name="scl_water",
    )

    stats = fractional_class_statistics(values, {"scl_water": fractions})
    water = stats["classes"]["scl_water"]
    histogram = water["histograms"][0]

    assert water["medians"] == [50]
    assert histogram["lower_tail_fraction"] == pytest.approx(1 / 101)
    assert histogram["upper_tail_fraction"] == pytest.approx(1 / 101)
    assert histogram["probability"][0] > 0
    assert histogram["probability"][-1] > 0
    assert sum(histogram["probability"]) == pytest.approx(1)


def test_fractional_class_statistics_reject_values_outside_zero_to_one():
    times = np.array(["2024-01-01"], dtype="datetime64[ns]")
    values = xr.DataArray(
        [[[1.0]]], dims=("t", "y", "x"), coords={"t": times, "y": [1], "x": [1]}
    )
    fraction = xr.DataArray(
        [[[1.5]]], dims=("t", "y", "x"), coords={"t": times, "y": [1], "x": [1]}
    )

    with pytest.raises(ValueError, match="between 0 and 1"):
        fractional_class_statistics(values, {"scl_water": fraction})


def test_histogram_bins_are_capped_before_allocation_for_outlier_heavy_values():
    edges = _histogram_edges(np.array([0.0, 1e-9, 2e-9, 3e-9, 1e9]))

    assert edges.size <= 51
    assert edges[0] == 0
    assert edges[-1] == 1e9


# ---------------------------------------------------------------- catalog edge cases


def test_discover_products_on_missing_directory(tmp_path):
    assert discover_products(tmp_path / "absent") == []
    assert discover_datasets(tmp_path / "absent") == []


def test_discover_dataset_variables_prefers_dedicated_file_over_container(tmp_path):
    # a raw multi-band container next to the per-band products (openEO.nc case)
    xr.Dataset(
        {"NDVI": (("y", "x"), np.ones((2, 2))), "BSI": (("y", "x"), np.ones((2, 2)))},
        coords={"y": [2, 1], "x": [1, 2]},
    ).to_netcdf(tmp_path / "openEO.nc")
    xr.Dataset(
        {"NDVI": (("y", "x"), np.ones((2, 2)))}, coords={"y": [2, 1], "x": [1, 2]}
    ).to_netcdf(tmp_path / "NDVI.nc")
    assert discover_dataset_variables(tmp_path) == {"NDVI": tmp_path / "NDVI.nc", "BSI": tmp_path / "openEO.nc"}


def test_discover_dataset_variables_duplicates_are_deterministic(tmp_path):
    for filename in ("a.nc", "b.nc"):
        xr.Dataset(
            {"NDVI": (("y", "x"), np.ones((2, 2)))}, coords={"y": [2, 1], "x": [1, 2]}
        ).to_netcdf(tmp_path / filename)
    # neither file is named after the variable and both hold one variable -> lexicographic
    assert discover_dataset_variables(tmp_path) == {"NDVI": tmp_path / "a.nc"}


def test_discover_dataset_variables_skips_non_spatial_variables(tmp_path):
    xr.Dataset(
        {"NDVI": (("y", "x"), np.ones((2, 2))), "count": (("n",), np.ones(3))},
        coords={"y": [2, 1], "x": [1, 2]},
    ).to_netcdf(tmp_path / "NDVI.nc")
    assert list(discover_dataset_variables(tmp_path)) == ["NDVI"]


def test_spatial_coordinates_recognise_lon_lat_and_reject_2d():
    geographic = xr.DataArray(
        np.ones((2, 2)), dims=("lat", "lon"), coords={"lat": [1, 0], "lon": [0, 1]}
    )
    assert spatial_coordinates(geographic) == ("lon", "lat")

    curvilinear = xr.DataArray(
        np.ones((2, 2)),
        dims=("j", "i"),
        coords={"x": (("j", "i"), np.ones((2, 2))), "y": (("j", "i"), np.ones((2, 2)))},
    )
    assert spatial_coordinates(curvilinear) is None


def test_spatial_coordinates_require_coordinate_values():
    assert spatial_coordinates(xr.DataArray(np.ones((2, 2)), dims=("y", "x"))) is None


def test_matching_count_slice_edge_cases():
    times = np.array(["2024-01-01", "2024-01-01"], dtype="datetime64[ns]")
    duplicated = xr.Dataset(
        {"n_valid": (("t", "y", "x"), np.ones((2, 1, 1)))},
        coords={"t": times, "y": [1], "x": [1]},
    )
    with pytest.raises(ValueError, match="multiple valid-observation slices"):
        matching_count_slice(duplicated, "n_valid", times[0])
    with pytest.raises(ValueError, match="no 'n_images' data variable"):
        matching_count_slice(duplicated, "n_images", times[0])

    static = xr.Dataset({"n_valid": (("y", "x"), np.ones((1, 1)))}, coords={"y": [1], "x": [1]})
    assert matching_count_slice(static, "n_valid", times[0]) is None


def test_find_count_products_are_none_without_siblings(tmp_path):
    product = tmp_path / "NDVI.nc"
    product.touch()
    assert find_valid_count_product(product) is None
    assert find_scene_count_product(product) is None


# ---------------------------------------------------------------- statistics edge cases


def monthly(values, name="NDVI", times=("2024-01-01",)):
    values = np.asarray(values, dtype=float)
    return xr.DataArray(
        values,
        dims=("t", "y", "x"),
        coords={
            "t": np.array(times, dtype="datetime64[ns]"),
            "y": np.arange(values.shape[1]),
            "x": np.arange(values.shape[2]),
        },
        name=name,
    )


def test_statistics_require_time_and_class_rasters():
    static = xr.DataArray(np.ones((1, 1)), dims=("y", "x"), coords={"y": [0], "x": [0]})
    with pytest.raises(ValueError, match="require a temporal variable"):
        fractional_class_statistics(static, {"scl_water": static})
    with pytest.raises(ValueError, match="no class-fraction rasters"):
        fractional_class_statistics(monthly([[[1.0]]]), {})


@pytest.mark.parametrize("index", [-1, 1])
def test_statistics_reject_out_of_range_time_index(index):
    values = monthly([[[1.0]]])
    with pytest.raises(IndexError, match="out of range"):
        fractional_class_statistics(values, {"scl_water": values * 0}, time_index=index)


def test_statistics_ignore_unknown_class_names():
    values = monthly([[[1.0]]])
    stats = fractional_class_statistics(
        values, {"scl_water": values * 0 + 1, "scl_cloud": values * 0 + 1}
    )
    assert list(stats["classes"]) == ["scl_water"]
    assert stats["classes"]["scl_water"]["label"] == "Water"


def test_statistics_handle_missing_month_in_class_raster():
    values = monthly([[[1.0]], [[2.0]]], times=("2024-01-01", "2024-02-01"))
    fractions = monthly([[[1.0]]], name="scl_water", times=("2024-01-01",))
    stats = fractional_class_statistics(values, {"scl_water": fractions})
    water = stats["classes"]["scl_water"]
    assert water["medians"] == [1.0, None]
    assert water["support"] == [1.0, 0.0]
    assert water["histograms"][1] is None


def test_static_class_raster_applies_to_every_month():
    values = monthly([[[1.0, 3.0]], [[5.0, 7.0]]], times=("2024-01-01", "2024-02-01"))
    fractions = xr.DataArray(
        [[1.0, 1.0]], dims=("y", "x"), coords={"y": [0], "x": [0, 1]}, name="scl_soil"
    )
    stats = fractional_class_statistics(values, {"scl_soil": fractions})
    assert stats["classes"]["scl_soil"]["medians"] == [2.0, 6.0]


def test_statistics_skip_nan_values_and_fractions():
    values = monthly([[[np.nan, 2.0, 4.0]]])
    fractions = monthly([[[1.0, np.nan, 1.0]]], name="scl_water")
    stats = fractional_class_statistics(values, {"scl_water": fractions})
    assert stats["classes"]["scl_water"]["medians"] == [4.0]
    assert stats["classes"]["scl_water"]["support"] == [1.0]


def test_statistics_require_matching_grids():
    values = monthly([[[1.0, 2.0]]])
    shifted = monthly([[[1.0, 1.0]]], name="scl_water").assign_coords(x=[5, 6])
    with pytest.raises(ValueError):
        fractional_class_statistics(values, {"scl_water": shifted})


def test_statistics_reject_extra_dimensions():
    values = monthly([[[1.0]]]).expand_dims(band=2)
    with pytest.raises(ValueError, match="unsupported non-spatial dimension 'band'"):
        fractional_class_statistics(values, {"scl_water": monthly([[[1.0]]], name="scl_water")})


def test_statistics_drop_singleton_dimensions():
    values = monthly([[[1.0, 3.0]]]).expand_dims(band=1)
    fractions = monthly([[[1.0, 1.0]]], name="scl_water")
    stats = fractional_class_statistics(values, {"scl_water": fractions})
    assert stats["classes"]["scl_water"]["medians"] == [2.0]


def test_statistics_accept_time_dimension_named_time():
    values = monthly([[[1.0, 3.0]]]).rename(t="time")
    fractions = monthly([[[1.0, 1.0]]], name="scl_water").rename(t="time")
    stats = fractional_class_statistics(values, {"scl_water": fractions})
    assert stats["times"] == ["2024-01-01"]
    assert stats["classes"]["scl_water"]["medians"] == [2.0]


def test_weighted_median_matches_unweighted_median_for_equal_weights():
    values = np.array([5.0, 1.0, 3.0, 9.0, 7.0])
    assert _weighted_median(values, np.ones(5)) == pytest.approx(np.median(values))


def test_weighted_median_ignores_zero_weights():
    values = np.array([1.0, 2.0, 100.0])
    assert _weighted_median(values, np.array([1.0, 1.0, 0.0])) == pytest.approx(1.5)


def test_weighted_median_follows_the_heavier_weight():
    values = np.array([0.0, 10.0])
    assert _weighted_median(values, np.array([0.9, 0.1])) < 5


def test_histogram_edges_for_constant_values():
    edges = _histogram_edges(np.full(10, 3.0))
    assert edges.size == 21
    assert edges[0] == 2.5 and edges[-1] == 3.5


def test_histogram_edges_when_iqr_is_zero():
    values = np.array([0.0] * 50 + [1.0])
    edges = _histogram_edges(values)
    assert edges.size == 21
    assert edges[0] == 0 and edges[-1] == 1


def test_histogram_edges_use_percentiles_for_large_samples():
    values = np.concatenate([np.linspace(0, 1, 1000), [1e6]])
    edges = _histogram_edges(values)
    assert edges[-1] < 2
    assert 2 <= edges.size <= 51


def write_timeline_config(root, dataset="s2_l2a_monthly", timeline_key="monthly_2024"):
    (root / "config" / "timelines").mkdir(parents=True)
    (root / "config" / "timelines" / "monthly_2024.yaml").write_text(
        "name: monthly_2024\nperiod: month\nstart: 2024-01-01\nend: 2024-12-31\n"
    )
    (root / "config" / "datasets").mkdir(parents=True)
    (root / "config" / "datasets" / f"{dataset}.yaml").write_text(
        f"name: {dataset}\ntimeline: {timeline_key}\n"
    )


def test_load_dataset_timeline_reads_named_timeline(tmp_path, monkeypatch):
    write_timeline_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    timeline = load_dataset_timeline("s2_l2a_monthly")
    assert timeline.period == "month"
    assert timeline.name == "monthly_2024"


def test_load_dataset_timeline_returns_none_without_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_dataset_timeline("absent") is None


def test_load_dataset_timeline_returns_none_without_timeline_key(tmp_path, monkeypatch):
    configs = tmp_path / "config" / "datasets"
    configs.mkdir(parents=True)
    (configs / "s2_l2a_monthly.yaml").write_text("name: s2_l2a_monthly\n")
    monkeypatch.chdir(tmp_path)
    assert load_dataset_timeline("s2_l2a_monthly") is None


def test_load_variable_description_precedence(tmp_path):
    config = tmp_path / "dem.yaml"
    config.write_text(
        "name: dem\n"
        "indices:\n  elevation:\n    formula: nir - red\n    description: 'Index description.'\n"
        "output:\n  descriptions:\n    slope: 'Output description.'\n"
    )
    assert load_variable_description("dem", "elevation", tmp_path) == "Index description."
    assert load_variable_description("dem", "slope", tmp_path) == "Output description."
    assert load_variable_description("dem", "missing", tmp_path) is None
    assert load_variable_description("absent", "slope", tmp_path) is None


def test_time_index_matches_period_start_labels():
    weekly = np.array(["2015-12-27", "2016-01-03", "2016-01-10"], dtype="datetime64[D]")
    # 2016-01-01 belongs to the week starting 2015-12-27 even though it is closer to 2016-01-03
    assert time_index(weekly, "2016-01-01") == 0
    monthly = np.array(["2016-01-01", "2016-02-01", "2016-03-01"], dtype="datetime64[D]")
    assert time_index(monthly, "2016-02-15") == 1
    with pytest.raises(ValueError, match="no slice"):
        time_index(monthly, "2020-01-01")


def test_date_options_prefer_the_products_own_time_axis(tmp_path):
    dataset_dir = tmp_path / "s2_l2a_weekly"
    dataset_dir.mkdir()
    t = np.array(["2015-12-27", "2016-01-03"], dtype="datetime64[ns]")
    xr.Dataset(
        {"NDVI": (("t", "y", "x"), np.ones((2, 2, 2)))},
        coords={"t": t, "y": [2, 1], "x": [1, 2]},
    ).to_netcdf(dataset_dir / "NDVI.nc")
    assert date_options(dataset_dir) == [np.datetime64("2015-12-27"), np.datetime64("2016-01-03")]


def test_date_options_skip_empty_time_steps(tmp_path):
    dataset_dir = tmp_path / "s2_l2a_weekly"
    dataset_dir.mkdir()
    t = np.array(["2024-01-01", "2024-01-08", "2024-01-15"], dtype="datetime64[ns]")
    values = np.ones((3, 2, 2)); values[1] = np.nan  # the middle week has no observation
    xr.Dataset(
        {"NDVI": (("t", "y", "x"), values)}, coords={"t": t, "y": [2, 1], "x": [1, 2]}
    ).to_netcdf(dataset_dir / "NDVI.nc")
    assert [str(d) for d in date_options(dataset_dir)] == ["2024-01-01", "2024-01-15"]
