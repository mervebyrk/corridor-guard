"""Deterministic tests for Mondrian Split Conformal ETA prediction and calibration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corridor_guard.ml.conformal_eta import (
    DEFAULT_FEATURE_COLUMNS,
    ConformalETAPredictor,
    evaluate_conformal_metrics,
    finite_sample_conformal_quantile,
)
from corridor_guard.ml.split import voyage_level_split


def _make_exchangeable_trip_dataset(seed: int = 123) -> pd.DataFrame:
    """Deterministic trip dataset with heavier right-tail noise in dead zones."""
    rng = np.random.default_rng(seed)
    rows = []
    n_trips = 60
    points_per_trip = 20
    base_ts = pd.Timestamp("2026-06-01T00:00:00Z")

    for t in range(n_trips):
        trip_start = base_ts + pd.Timedelta(hours=t * 3)
        for p in range(points_per_trip):
            rem_km = float(rng.uniform(5.0, 120.0))
            speed = float(rng.uniform(55.0, 85.0))
            in_dz = float(1.0 if p % 3 == 0 else 0.0)
            dz_len = float(rng.uniform(8.0, 30.0)) if in_dz > 0 else 0.0
            grade = float(rng.uniform(0.0, 6.0))
            wx = float(rng.uniform(0.0, 0.7))
            ts = trip_start + pd.Timedelta(minutes=p * 4)
            hr = ts.hour + ts.minute / 60.0

            base_eta = (rem_km / speed) * 60.0 + grade * 1.2 + wx * 6.0
            # Higher uncertainty inside dead zones to verify Mondrian regime differentiation.
            noise = rng.normal(2.5, 4.5) if in_dz > 0 else rng.normal(0.5, 1.8)
            true_eta = max(1.0, base_eta + noise)
            rows.append(
                {
                    "trip_id": f"TRIP_{t:03d}",
                    "timestamp": ts,
                    "remaining_km": rem_km,
                    "rolling_speed_kmh": speed,
                    "in_deadzone": in_dz,
                    "deadzone_length_km": dz_len,
                    "grade_pct": grade,
                    "weather_severity": wx,
                    "hour_sin": float(np.sin(2.0 * np.pi * hr / 24.0)),
                    "hour_cos": float(np.cos(2.0 * np.pi * hr / 24.0)),
                    "is_weekend": float(1.0 if ts.dayofweek >= 5 else 0.0),
                    "remaining_eta_min": true_eta,
                }
            )
    return pd.DataFrame(rows)


def test_finite_sample_conformal_quantile_exact_order_statistic() -> None:
    scores = np.arange(1.0, 21.0)  # n = 20
    # ceil((20 + 1) * 0.90) / 20 = ceil(18.9) / 20 = 19/20 -> 19th order statistic = 19.0
    q = finite_sample_conformal_quantile(scores, alpha=0.10)
    assert q == pytest.approx(19.0)


def test_conformal_eta_achieves_target_coverage_and_mondrian_separation() -> None:
    df = _make_exchangeable_trip_dataset(seed=7)
    splits = voyage_level_split(df, temporal=True)

    predictor = ConformalETAPredictor(
        alpha=0.10,  # 90% target coverage
        mode="asymmetric",
        feature_columns=DEFAULT_FEATURE_COLUMNS,
        min_regime_samples=20,
    )
    predictor.fit(splits.train)
    calib = predictor.calibrate(splits.calib)

    assert "global" in calib.quantiles
    assert "dead_zone" in calib.quantiles
    assert "open_road" in calib.quantiles

    # Dead-zone uncertainty quantile should be wider than open-road quantile.
    dz_width = calib.quantiles["dead_zone"]["q_low"] + calib.quantiles["dead_zone"]["q_high"]
    open_width = calib.quantiles["open_road"]["q_low"] + calib.quantiles["open_road"]["q_high"]
    assert dz_width > open_width

    preds = predictor.predict_intervals(splits.test)
    metrics = evaluate_conformal_metrics(
        y_true=splits.test["remaining_eta_min"].to_numpy(),
        lower=preds["lower_min"].to_numpy(),
        upper=preds["upper_min"].to_numpy(),
        y_pred=preds["point_estimate_min"].to_numpy(),
        alpha=0.10,
    )
    # Finite-sample empirical coverage on held-out trips should be close to or above 90%.
    assert metrics.empirical_coverage >= 0.85
    assert metrics.mean_interval_width_min > 0.0
    assert metrics.mae_min > 0.0


def test_conformal_eta_save_load_and_window_formatting(tmp_path: Path) -> None:
    df = _make_exchangeable_trip_dataset(seed=19)
    splits = voyage_level_split(df, temporal=True)

    predictor = ConformalETAPredictor(alpha=0.05, mode="symmetric", min_regime_samples=15)
    predictor.fit(splits.train)
    predictor.calibrate(splits.calib)

    model_file = tmp_path / "eta_model.json"
    calib_file = tmp_path / "conformal_calib.json"
    predictor.save(model_file, calib_file)

    reloaded = ConformalETAPredictor.load(model_file, calib_file)
    ref_time = datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc)
    features = {
        "remaining_km": 22.0,
        "rolling_speed_kmh": 66.0,
        "in_deadzone": 1.0,
        "deadzone_length_km": 22.0,
        "grade_pct": 4.0,
        "weather_severity": 0.2,
        "hour_sin": 0.0,
        "hour_cos": -1.0,
        "is_weekend": 0.0,
    }
    w1 = predictor.predict_exit_window(features, reference_time_utc=ref_time)
    w2 = reloaded.predict_exit_window(features, reference_time_utc=ref_time)

    assert w1.point_estimate_min == pytest.approx(w2.point_estimate_min)
    assert w1.lower_min == pytest.approx(w2.lower_min)
    assert w1.upper_min == pytest.approx(w2.upper_min)
    assert w2.regime == "dead_zone"
    assert "%95 güven" in w2.format_summary(lang="tr", zone_length_km=22.0)
    assert "95% confidence" in w2.format_summary(lang="en", zone_length_km=22.0)
