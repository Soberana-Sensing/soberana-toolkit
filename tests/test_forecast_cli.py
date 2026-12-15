import json
from pathlib import Path

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
import yaml

from soberana_toolkit.forecast.backtest_run import run as backtest_run
from soberana_toolkit.forecast.observed import build as build_observed
from soberana_toolkit.forecast.run import build as build_forecast
from soberana_toolkit.forecast.steps import build as build_steps
from soberana_toolkit.forecast.tune import run as tune_run

TIMES = np.arange("2020-01", "2025-01", dtype="datetime64[M]")


def _write_series(path: Path, name: str, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.DataArray(
        values.astype("float32"),
        dims=("t", "y", "x"),
        coords={
            "t": TIMES[: values.shape[0]],
            "y": [0.0, 30.0],
            "x": [0.0, 30.0],
        },
        name=name,
    ).rio.write_crs("EPSG:32628").to_dataset().to_netcdf(path)


def _project(tmp_path: Path) -> Path:
    months = np.arange(TIMES.size, dtype=float)
    seasonal = np.sin(2 * np.pi * (TIMES.astype(int) % 12) / 12)
    var_a = np.broadcast_to((0.5 + 0.3 * seasonal)[:, None, None], (TIMES.size, 2, 2)).copy()
    var_a += (0.001 * months)[:, None, None]
    var_b = np.broadcast_to((0.5 - 0.2 * seasonal)[:, None, None], (TIMES.size, 2, 2)).copy()
    _write_series(tmp_path / "data/p1/varA.nc", "varA", var_a)
    _write_series(tmp_path / "data/p1/varB.nc", "varB", var_b)
    rain = np.where((TIMES.astype(int) % 12) >= 5, 100.0, 10.0)
    _write_series(
        tmp_path / "data/precip.nc",
        "precipitation",
        np.broadcast_to(rain[:, None, None], (TIMES.size, 2, 2)),
    )
    xr.DataArray(
        np.array([[0.0, 5.0], [10.0, 20.0]], dtype="float32"),
        dims=("y", "x"),
        coords={"y": [0.0, 30.0], "x": [0.0, 30.0]},
        name="HAND",
    ).rio.write_crs("EPSG:32628").to_dataset().to_netcdf(tmp_path / "data/hand.nc")
    config = {
        "name": "synthetic_risk",
        "description": "Synthetic CLI test config.",
        "inputs": {
            "A": {"path": "data/p1/varA.nc", "variable": "varA"},
            "B": {"path": "data/p1/varB.nc", "variable": "varB"},
        },
        "risk": {
            "components": {"A": 1, "B": -1},
            "weights": {"A": 0.5, "B": 0.5},
            "lower_percentile": 2.0,
            "upper_percentile": 98.0,
        },
        "model": {
            "transform": "logit",
            "min_observations": 12,
            "level_variance": 0.02,
            "trend_variance": 0.001,
            "seasonal_variance": 0.01,
            "observation_variance": 0.25,
            "harmonics": 1,
            "trend": True,
        },
        "selected_forecast": "climatology",
        "anomaly": {"stratum_variable": "HAND", "bins": 2},
        "static_inputs": [
            {
                "key": "HAND",
                "path": "data/hand.nc",
                "variable": "HAND",
                "source_date": "synthetic",
            }
        ],
        "precipitation": {"path": "data/precip.nc", "variable": "precipitation"},
        "steps": {
            "wet_month_count": 6,
            "min_observations_per_year": 3,
            "min_years": 3,
            "risk_score_path": "out/risk_score.nc",
            "diagnostics_path": "out/diagnostics.nc",
            "seasonal_features_path": "out/features.nc",
            "innovation_maps_path": "out/innovation_maps.nc",
        },
        "tuning": {
            "train_end": "2023-12-01",
            "validation_months": 12,
            "pixel_stride": 1,
            "fit_r": False,
        },
        "observed": {
            "validation_dir": "validation",
            "output": "out/risk_observed.nc",
            "forecast": "out/forecast.nc",
        },
        "output": {"path": "out/forecast.nc"},
    }
    config_path = tmp_path / "risk.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return config_path


def test_forecast_run_builds_forecast_product(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _project(tmp_path)

    output = build_forecast(config)

    assert output.is_file()
    with xr.open_dataset(output, decode_coords="all") as dataset:
        assert str(dataset.t.values[0])[:10] == "2025-01-01"
        assert {
            "risk_forecast",
            "risk_forecast_kalman",
            "risk_forecast_climatology",
            "risk_climatology_variance",
            "risk_forecast_anomaly_ar1",
        } <= set(dataset.data_vars)


def test_forecast_run_anomaly_method_selectable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _project(tmp_path)
    data = yaml.safe_load(config.read_text())
    data["selected_forecast"] = "anomaly_ar1"
    config.write_text(yaml.safe_dump(data))

    output = build_forecast(config)

    with xr.open_dataset(output, decode_coords="all") as dataset:
        np.testing.assert_allclose(
            dataset["risk_forecast"].values,
            dataset["risk_forecast_anomaly_ar1"].values,
        )


def test_forecast_run_requires_risk_components(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _project(tmp_path)
    data = yaml.safe_load(config.read_text())
    del data["risk"]["components"]
    config.write_text(yaml.safe_dump(data))

    with pytest.raises(ValueError, match="components"):
        build_forecast(config)


def test_steps_build_score_diagnostics_and_seasonal_features(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _project(tmp_path)

    written = build_steps(config)

    assert len(written) == 4
    assert all(path.is_file() for path in written)
    with xr.open_dataset(written[2], decode_coords="all") as features:
        assert features.attrs["wet_months"] == "(6, 7, 8, 9, 10, 11)"
    assert written[-1].name == "innovation_maps.nc"


def test_backtest_run_and_tune_run_on_synthetic_series(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _project(tmp_path)

    backtest_out = backtest_run(
        config,
        tmp_path / "backtest.json",
        validation_months=6,
        pixel_stride=1,
    )
    tune_out = tune_run(
        config,
        tmp_path / "tuning.json",
        pixel_stride=1,
        train_end="2023-12-01",
        validation_months=12,
    )

    backtest = json.loads(backtest_out.read_text())
    assert backtest["summary"]["climatology"]["mae"] is not None
    assert backtest["summary"]["anomaly_ar1"]["mae"] is not None
    assert backtest["origins"][0]["anomaly_ar1"]["pixels"] > 0
    assert backtest["summary"]["direct_innovation_pooled"]["count"] > 0
    assert backtest["origins"][0]["direct_innovation"]["frac_abs_gt_2"] is not None
    tuning = json.loads(tune_out.read_text())
    assert tuning["fit"]["n_pixels"] == 4
    assert "tuned_minus_climatology" in tuning["bootstrap"]


def test_observed_build_compares_against_forecast(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _project(tmp_path)
    forecast_path = build_forecast(config)
    validation_dir = tmp_path / "validation"
    validation_dir.mkdir()
    for name in ("varA", "varB"):
        _write_series(
            validation_dir / f"{name}.nc",
            name,
            np.full((1, 2, 2), 0.6),
        )

    output = build_observed(config, validation_dir, None, forecast_path)

    assert output.is_file()
    metadata = json.loads((output.parent / "run_metadata.json").read_text())
    assert metadata["forecast_comparison"]["risk_forecast"]["pixels"] == 4
