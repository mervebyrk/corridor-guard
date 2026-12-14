"""Zero-leakage validation tests for voyage-level and temporal dataset splits."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from corridor_guard.ml.split import (
    DataLeakageError,
    assert_no_trip_leakage,
    voyage_level_split,
)


def _build_multi_trip_df(n_trips: int = 20, points_per_trip: int = 10) -> pd.DataFrame:
    rows = []
    base_time = datetime(2026, 1, 1, 6, 0, tzinfo=timezone.utc)
    for t_idx in range(n_trips):
        trip_start = base_time + timedelta(hours=t_idx * 4)
        for p_idx in range(points_per_trip):
            rows.append(
                {
                    "trip_id": f"TRIP_{t_idx:03d}",
                    "timestamp": trip_start + timedelta(minutes=p_idx * 5),
                    "remaining_km": float((points_per_trip - p_idx) * 5.0),
                    "remaining_eta_min": float((points_per_trip - p_idx) * 4.2),
                }
            )
    return pd.DataFrame(rows)


def test_voyage_level_split_has_zero_trip_overlap_and_temporal_order() -> None:
    df = _build_multi_trip_df(n_trips=25, points_per_trip=8)
    result = voyage_level_split(
        df,
        trip_col="trip_id",
        time_col="timestamp",
        train_frac=0.6,
        calib_frac=0.2,
        test_frac=0.2,
        temporal=True,
    )

    assert len(result.train_trips) == 15
    assert len(result.calib_trips) == 5
    assert len(result.test_trips) == 5
    assert set(result.train_trips).isdisjoint(result.calib_trips)
    assert set(result.train_trips).isdisjoint(result.test_trips)
    assert set(result.calib_trips).isdisjoint(result.test_trips)

    # All rows preserved with zero dropped or duplicated records.
    assert len(result.train) + len(result.calib) + len(result.test) == len(df)

    # Strict temporal ordering between splits.
    assert result.train["timestamp"].min() < result.calib["timestamp"].min()
    assert result.calib["timestamp"].min() < result.test["timestamp"].min()


def test_assert_no_trip_leakage_catches_row_level_random_split_leakage() -> None:
    df = _build_multi_trip_df(n_trips=10, points_per_trip=10)
    # Simulate a forbidden random row-level split where the same trip appears in train & test.
    train_df = df.iloc[::2].copy()
    calib_df = df.iloc[1::4].copy()
    test_df = df.iloc[3::4].copy()

    with pytest.raises(DataLeakageError, match="Trip leakage"):
        assert_no_trip_leakage(train_df, calib_df, test_df, enforce_temporal=False)


def test_assert_no_trip_leakage_catches_temporal_inversion() -> None:
    df = _build_multi_trip_df(n_trips=15, points_per_trip=6)
    result = voyage_level_split(df, temporal=True)

    # Swap test (future) and train (past) to simulate future-to-past temporal leakage.
    with pytest.raises(DataLeakageError, match="Temporal leakage"):
        assert_no_trip_leakage(
            result.test,
            result.calib,
            result.train,
            enforce_temporal=True,
        )


def test_voyage_level_split_rejects_insufficient_trips() -> None:
    df = _build_multi_trip_df(n_trips=2, points_per_trip=5)
    with pytest.raises(ValueError, match="at least 3 distinct trips"):
        voyage_level_split(df)
