"""Zero-leakage voyage-level and temporal dataset splitting for ML & Conformal Prediction.

Engineering Rule #1 (PROJECT_BLUEPRINT.md):
All ML training, conformal calibration, and evaluation splits MUST be performed strictly
at the voyage/trip level (and optionally chronologically by trip start time). Random
row-level splitting is forbidden because consecutive GPS points from the same trip are
strongly autocorrelated and would leak target ETA information across splits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


class DataLeakageError(ValueError):
    """Raised when trip-level or temporal leakage is detected between ML splits."""


@dataclass(frozen=True)
class VoyageSplitResult:
    """Container holding strictly disjoint train, calibration, and test DataFrames."""

    train: pd.DataFrame
    calib: pd.DataFrame
    test: pd.DataFrame
    train_trips: tuple[str, ...]
    calib_trips: tuple[str, ...]
    test_trips: tuple[str, ...]


def assert_no_trip_leakage(
    train_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    trip_col: str = "trip_id",
    time_col: Optional[str] = "timestamp",
    enforce_temporal: bool = True,
) -> None:
    """Validate that train, calibration, and test sets have zero trip overlap and valid ordering."""
    for name, frame in (("train", train_df), ("calib", calib_df), ("test", test_df)):
        if trip_col not in frame.columns:
            raise DataLeakageError(f"Split {name!r} is missing trip column {trip_col!r}.")

    train_trips = set(train_df[trip_col].astype(str).unique())
    calib_trips = set(calib_df[trip_col].astype(str).unique())
    test_trips = set(test_df[trip_col].astype(str).unique())

    tc_overlap = train_trips & calib_trips
    if tc_overlap:
        raise DataLeakageError(
            f"Trip leakage between train and calib: {sorted(tc_overlap)[:5]} "
            f"({len(tc_overlap)} overlapping trips)."
        )

    tt_overlap = train_trips & test_trips
    if tt_overlap:
        raise DataLeakageError(
            f"Trip leakage between train and test: {sorted(tt_overlap)[:5]} "
            f"({len(tt_overlap)} overlapping trips)."
        )

    ct_overlap = calib_trips & test_trips
    if ct_overlap:
        raise DataLeakageError(
            f"Trip leakage between calib and test: {sorted(ct_overlap)[:5]} "
            f"({len(ct_overlap)} overlapping trips)."
        )

    if enforce_temporal and time_col is not None:
        if not all(time_col in frame.columns for frame in (train_df, calib_df, test_df)):
            raise DataLeakageError(
                f"Temporal check requested but column {time_col!r} is missing in one or more splits."
            )
        if not train_df.empty and not calib_df.empty:
            train_trip_starts = (
                pd.to_datetime(train_df[time_col], utc=True)
                .groupby(train_df[trip_col].astype(str))
                .min()
            )
            calib_trip_starts = (
                pd.to_datetime(calib_df[time_col], utc=True)
                .groupby(calib_df[trip_col].astype(str))
                .min()
            )
            if train_trip_starts.max() > calib_trip_starts.min():
                raise DataLeakageError(
                    "Temporal leakage: a calibration trip starts earlier than the latest "
                    f"training trip start ({calib_trip_starts.min()} < {train_trip_starts.max()})."
                )
        if not calib_df.empty and not test_df.empty:
            calib_trip_starts = (
                pd.to_datetime(calib_df[time_col], utc=True)
                .groupby(calib_df[trip_col].astype(str))
                .min()
            )
            test_trip_starts = (
                pd.to_datetime(test_df[time_col], utc=True)
                .groupby(test_df[trip_col].astype(str))
                .min()
            )
            if calib_trip_starts.max() > test_trip_starts.min():
                raise DataLeakageError(
                    "Temporal leakage: a test trip starts earlier than the latest "
                    f"calibration trip start ({test_trip_starts.min()} < {calib_trip_starts.max()})."
                )


def voyage_level_split(
    df: pd.DataFrame,
    *,
    trip_col: str = "trip_id",
    time_col: Optional[str] = "timestamp",
    train_frac: float = 0.6,
    calib_frac: float = 0.2,
    test_frac: float = 0.2,
    temporal: bool = True,
    random_state: int = 42,
) -> VoyageSplitResult:
    """Split a trajectory DataFrame into disjoint Train / Calibration / Test sets by trip_id."""
    if trip_col not in df.columns:
        raise ValueError(f"Column {trip_col!r} not found in DataFrame.")
    if not math.isclose(train_frac + calib_frac + test_frac, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("train_frac + calib_frac + test_frac must equal 1.0.")
    if min(train_frac, calib_frac, test_frac) <= 0.0:
        raise ValueError("All split fractions must be strictly positive.")

    work = df.copy()
    work[trip_col] = work[trip_col].astype(str)

    if temporal:
        if time_col is None or time_col not in work.columns:
            raise ValueError(
                f"temporal=True requires a valid time column, but {time_col!r} was not found."
            )
        work[time_col] = pd.to_datetime(work[time_col], utc=True)
        trip_order_df = (
            work.groupby(trip_col, as_index=False)[time_col].min().sort_values([time_col, trip_col])
        )
        ordered_trips = trip_order_df[trip_col].tolist()
    else:
        unique_trips = sorted(work[trip_col].unique().tolist())
        rng = np.random.default_rng(random_state)
        ordered_trips = rng.permutation(unique_trips).tolist()

    n_trips = len(ordered_trips)
    if n_trips < 3:
        raise ValueError(
            f"Need at least 3 distinct trips for train/calib/test split, got {n_trips}."
        )

    n_train = max(1, int(round(n_trips * train_frac)))
    n_calib = max(1, int(round(n_trips * calib_frac)))
    if n_train + n_calib >= n_trips:
        n_train = max(1, n_trips - 2)
        n_calib = 1

    train_trips = tuple(ordered_trips[:n_train])
    calib_trips = tuple(ordered_trips[n_train : n_train + n_calib])
    test_trips = tuple(ordered_trips[n_train + n_calib :])

    train_df = work[work[trip_col].isin(train_trips)].reset_index(drop=True)
    calib_df = work[work[trip_col].isin(calib_trips)].reset_index(drop=True)
    test_df = work[work[trip_col].isin(test_trips)].reset_index(drop=True)

    assert_no_trip_leakage(
        train_df,
        calib_df,
        test_df,
        trip_col=trip_col,
        time_col=time_col,
        enforce_temporal=temporal,
    )

    return VoyageSplitResult(
        train=train_df,
        calib=calib_df,
        test=test_df,
        train_trips=train_trips,
        calib_trips=calib_trips,
        test_trips=test_trips,
    )
