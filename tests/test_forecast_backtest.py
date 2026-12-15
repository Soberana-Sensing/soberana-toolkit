import numpy as np
import pytest
import xarray as xr

from soberana_toolkit.forecast.backtest import (
    bootstrap_month_diff,
    innovation_maps,
    innovation_stats,
    interval_coverage,
    metric_sums,
    metrics_from_sums,
    monthly_mae,
    origin_innovation_summary,
    p0_sensitivity,
    stratified_summary,
    summarise_metrics,
)


def test_metric_sums_and_summarise_pool_origins():
    origins = [
        {
            "method": metric_sums(np.array([1.0, 2.0]), np.array([1.5, 1.0])),
            "other": metric_sums(np.array([0.0]), np.array([0.0])),
        },
        {
            "method": metric_sums(np.array([3.0]), np.array([2.0])),
            "other": metric_sums(np.array([0.0]), np.array([0.0])),
        },
    ]

    summary = summarise_metrics(origins, "method")
    monthly = monthly_mae(origins, "method")

    assert summary["pixel_months"] == 3
    assert summary["mae"] == pytest.approx(2.5 / 3)
    assert summary["rmse"] == pytest.approx(np.sqrt(2.25 / 3))
    np.testing.assert_allclose(monthly, [0.75, 1.0])
    assert metrics_from_sums(origins[0]["method"])["mae"] == pytest.approx(0.75)


def test_bootstrap_month_diff_constant_negative_difference():
    result = bootstrap_month_diff([0.4, 0.5, 0.45], [0.5, 0.6, 0.55])

    assert result["mean_diff"] == pytest.approx(-0.1)
    assert result["ci_high"] < 0
    assert result["prob_diff_nonnegative"] == 0.0


def test_interval_coverage_and_innovation_stats():
    coverage = interval_coverage(np.array([0.5, 2.0, np.nan]), np.array([1.0, 1.0, 1.0]), 1.281552)
    assert coverage == pytest.approx(0.5)

    rng = np.random.default_rng(0)
    stats = innovation_stats(rng.normal(size=(24, 50)))
    assert stats["count"] == 1200
    assert stats["variance"] == pytest.approx(1.0, abs=0.15)
    assert abs(stats["lag1_autocorrelation"]) < 0.15


def test_origin_innovation_summary_counts_tails():
    summary = origin_innovation_summary(np.array([0.0, 1.0, -1.0, 2.5, np.nan]))

    assert summary["count"] == 4
    assert summary["mean"] == pytest.approx(0.625)
    assert summary["frac_abs_gt_2"] == pytest.approx(0.25)
    assert summary["frac_abs_gt_3"] == 0.0


def test_innovation_maps_variance_and_lag1_per_pixel():
    rng = np.random.default_rng(1)
    series = np.full((120, 1, 3), np.nan)
    series[:, 0, 0] = rng.normal(size=120)
    series[::2, 0, 1] = 1.0
    series[1::2, 0, 1] = -1.0
    series[:, 0, 2] = 0.5
    innovation = xr.DataArray(
        series,
        dims=("t", "y", "x"),
        coords={
            "t": np.arange("2020-01", "2030-01", dtype="datetime64[M]"),
            "y": [0.0],
            "x": [0.0, 30.0, 60.0],
        },
        name="innovation_zscore",
    )

    maps = innovation_maps(innovation)

    assert maps["innovation_variance"].values[0, 0] == pytest.approx(1.0, abs=0.35)
    assert maps["innovation_lag1"].values[0, 1] == pytest.approx(-1.0, abs=0.01)
    assert np.isnan(maps["innovation_lag1"].values[0, 2])


def test_stratified_summary_bins_by_stratum_quantiles():
    stratum = np.array([0.0] * 5 + [10.0] * 5 + [20.0] * 5)
    values = np.array([1.0] * 5 + [2.0] * 5 + [4.0] * 5)

    rows = stratified_summary(values, stratum, bins=3)

    assert [row["count"] for row in rows] == [5, 5, 5]
    assert [row["median"] for row in rows] == [1.0, 2.0, 4.0]
    assert rows[0]["lo"] == 0.0 and rows[-1]["hi"] == 20.0


def test_p0_sensitivity_scales_against_baseline():
    result = p0_sensitivity(lambda scale: np.array([float(scale), 2.0]))

    assert result["scale_0.1"]["max_abs_change"] == pytest.approx(0.9)
    assert result["scale_10"]["rms_change"] == pytest.approx(9.0 / np.sqrt(2))
