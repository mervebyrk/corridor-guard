"""Dead-zone-aware Split Conformal Prediction for calibrated heavy-vehicle ETA windows.

Supports:
- CatBoostRegressor (primary model, serialized to `artifacts/eta_model.cbm`)
- LightGBM / scikit-learn regressors (duck-typed `.fit()` / `.predict()`)
- Zero-dependency NumPy Ridge fallback estimator for minimal/offline environments
- Mondrian (regime-stratified) finite-sample Split Conformal calibration with separate
  quantiles for `dead_zone` vs `open_road`, in asymmetric or symmetric interval modes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

DEFAULT_FEATURE_COLUMNS: tuple[str, ...] = (
    "remaining_km",
    "rolling_speed_kmh",
    "in_deadzone",
    "deadzone_length_km",
    "grade_pct",
    "weather_severity",
    "hour_sin",
    "hour_cos",
    "is_weekend",
)


class ETAWindow(BaseModel):
    """Calibrated conformal arrival or dead-zone exit window."""

    point_estimate_min: float = Field(..., ge=0.0)
    lower_min: float = Field(..., ge=0.0)
    upper_min: float = Field(..., ge=0.0)
    confidence_level: float = Field(..., gt=0.0, lt=1.0)
    regime: Literal["dead_zone", "open_road", "global"] = "global"
    reference_time_utc: datetime
    earliest_eta_utc: datetime
    expected_eta_utc: datetime
    latest_eta_utc: datetime

    @property
    def width_min(self) -> float:
        return round(self.upper_min - self.lower_min, 3)

    def format_summary(
        self,
        *,
        lang: str = "tr",
        zone_length_km: Optional[float] = None,
    ) -> str:
        """Render a concise operator-facing ETA/exit window summary."""
        start_hhmm = self.earliest_eta_utc.strftime("%H:%M")
        end_hhmm = self.latest_eta_utc.strftime("%H:%M")
        conf_pct = int(round(self.confidence_level * 100))
        if lang == "tr":
            if self.regime == "dead_zone" and zone_length_km is not None:
                return (
                    f"{zone_length_km:.1f} km'lik kör bölgede; çıkış penceresi "
                    f"{start_hhmm}–{end_hhmm} UTC, %{conf_pct} güven"
                )
            return f"Tahmini varış penceresi {start_hhmm}–{end_hhmm} UTC (%{conf_pct} güven)"
        if self.regime == "dead_zone" and zone_length_km is not None:
            return (
                f"In {zone_length_km:.1f} km dead zone; exit window "
                f"{start_hhmm}–{end_hhmm} UTC, {conf_pct}% confidence"
            )
        return f"Calibrated ETA window {start_hhmm}–{end_hhmm} UTC ({conf_pct}% confidence)"


class ConformalMetrics(BaseModel):
    """Evaluation metrics for point accuracy and conformal calibration quality."""

    n_samples: int
    mae_min: float
    rmse_min: float
    target_coverage: float
    empirical_coverage: float
    mean_interval_width_min: float
    winkler_score: float


class ConformalCalibration(BaseModel):
    """Serializable conformal quantile calibration artifact (`conformal_calib.json`)."""

    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    mode: Literal["asymmetric", "symmetric"] = "asymmetric"
    feature_columns: list[str] = Field(default_factory=lambda: list(DEFAULT_FEATURE_COLUMNS))
    model_type: str = "numpy_ridge"
    n_calib_global: int = 0
    n_calib_dead_zone: int = 0
    n_calib_open_road: int = 0
    quantiles: dict[str, dict[str, float]] = Field(default_factory=dict)
    min_regime_samples: int = 20
    calibrated_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample split conformal quantile ceil((n+1)*(1-alpha))/n."""
    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on an empty calibration set.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    # Use order-statistic ceiling ('higher') to preserve finite-sample coverage guarantee.
    sorted_scores = np.sort(arr)
    index = min(n - 1, max(0, math.ceil(level * n) - 1))
    return float(sorted_scores[index])


def evaluate_conformal_metrics(
    y_true: Sequence[float] | np.ndarray,
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
) -> ConformalMetrics:
    """Evaluate point accuracy (MAE/RMSE) and conformal interval quality (coverage, width, Winkler)."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        raise ValueError("Cannot evaluate metrics on empty arrays.")

    errors = yt - yp
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    covered = (yt >= lo) & (yt <= hi)
    coverage = float(np.mean(covered))
    widths = hi - lo
    mean_width = float(np.mean(widths))

    # Winkler interval score (lower is better; penalizes width and out-of-interval misses).
    below_penalty = np.where(yt < lo, (2.0 / alpha) * (lo - yt), 0.0)
    above_penalty = np.where(yt > hi, (2.0 / alpha) * (yt - hi), 0.0)
    winkler = float(np.mean(widths + below_penalty + above_penalty))

    return ConformalMetrics(
        n_samples=int(len(yt)),
        mae_min=round(mae, 4),
        rmse_min=round(rmse, 4),
        target_coverage=round(1.0 - alpha, 4),
        empirical_coverage=round(coverage, 4),
        mean_interval_width_min=round(mean_width, 4),
        winkler_score=round(winkler, 4),
    )


class _NumpyRidgeRegressor:
    """Zero-dependency L2-regularized linear regressor for minimal/test environments."""

    def __init__(self, l2_alpha: float = 1.0) -> None:
        self.l2_alpha = l2_alpha
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> _NumpyRidgeRegressor:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.mean_ = x_arr.mean(axis=0)
        scale = x_arr.std(axis=0)
        self.scale_ = np.where(scale < 1e-8, 1.0, scale)
        x_norm = (x_arr - self.mean_) / self.scale_

        n_features = x_norm.shape[1]
        x_aug = np.hstack([np.ones((x_norm.shape[0], 1)), x_norm])
        reg = np.eye(n_features + 1) * self.l2_alpha
        reg[0, 0] = 0.0  # Do not regularize intercept.
        weights = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_arr)
        self.intercept_ = float(weights[0])
        self.coef_ = weights[1:]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Regressor has not been fitted yet.")
        x_arr = np.asarray(x, dtype=float)
        x_norm = (x_arr - self.mean_) / self.scale_
        return np.maximum(0.0, self.intercept_ + x_norm @ self.coef_)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "numpy_ridge",
            "l2_alpha": self.l2_alpha,
            "intercept": self.intercept_,
            "coef": self.coef_.tolist() if self.coef_ is not None else [],
            "mean": self.mean_.tolist() if self.mean_ is not None else [],
            "scale": self.scale_.tolist() if self.scale_ is not None else [],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _NumpyRidgeRegressor:
        est = cls(l2_alpha=float(data.get("l2_alpha", 1.0)))
        est.intercept_ = float(data["intercept"])
        est.coef_ = np.asarray(data["coef"], dtype=float)
        est.mean_ = np.asarray(data["mean"], dtype=float)
        est.scale_ = np.asarray(data["scale"], dtype=float)
        return est


class ConformalETAPredictor:
    """Point ETA regressor wrapped with Mondrian dead-zone-aware Split Conformal Prediction."""

    def __init__(
        self,
        estimator: Optional[Any] = None,
        *,
        alpha: float = 0.05,
        mode: Literal["asymmetric", "symmetric"] = "asymmetric",
        feature_columns: Optional[Sequence[str]] = None,
        min_regime_samples: int = 20,
    ) -> None:
        self.estimator = estimator if estimator is not None else _NumpyRidgeRegressor(l2_alpha=1.0)
        self.alpha = alpha
        self.mode = mode
        self.feature_columns = list(feature_columns or DEFAULT_FEATURE_COLUMNS)
        self.min_regime_samples = min_regime_samples
        self.calibration: Optional[ConformalCalibration] = None

    def _extract_matrix(self, features: pd.DataFrame | dict[str, Any]) -> np.ndarray:
        if isinstance(features, dict):
            row = [float(features.get(col, 0.0)) for col in self.feature_columns]
            return np.asarray([row], dtype=float)
        missing = [col for col in self.feature_columns if col not in features.columns]
        if missing:
            raise ValueError(f"Input DataFrame is missing required feature columns: {missing}")
        return features[self.feature_columns].astype(float).to_numpy()

    def fit(
        self, train_df: pd.DataFrame, target_col: str = "remaining_eta_min"
    ) -> ConformalETAPredictor:
        """Fit the underlying point ETA model strictly on training trips."""
        x_train = self._extract_matrix(train_df)
        y_train = train_df[target_col].astype(float).to_numpy()
        self.estimator.fit(x_train, y_train)
        return self

    def calibrate(
        self,
        calib_df: pd.DataFrame,
        target_col: str = "remaining_eta_min",
        deadzone_col: str = "in_deadzone",
    ) -> ConformalCalibration:
        """Calibrate Mondrian split conformal quantiles on held-out calibration trips."""
        x_calib = self._extract_matrix(calib_df)
        y_true = calib_df[target_col].astype(float).to_numpy()
        y_pred = np.maximum(0.0, np.asarray(self.estimator.predict(x_calib), dtype=float))

        in_dz_mask = (
            calib_df[deadzone_col].astype(bool).to_numpy()
            if deadzone_col in calib_df.columns
            else np.zeros(len(calib_df), dtype=bool)
        )

        quantiles: dict[str, dict[str, float]] = {
            "global": self._compute_regime_quantiles(y_true, y_pred),
        }
        dz_count = int(np.sum(in_dz_mask))
        open_count = int(np.sum(~in_dz_mask))

        if dz_count >= self.min_regime_samples:
            quantiles["dead_zone"] = self._compute_regime_quantiles(
                y_true[in_dz_mask], y_pred[in_dz_mask]
            )
        if open_count >= self.min_regime_samples:
            quantiles["open_road"] = self._compute_regime_quantiles(
                y_true[~in_dz_mask], y_pred[~in_dz_mask]
            )

        model_type = self._detect_model_type()
        self.calibration = ConformalCalibration(
            alpha=self.alpha,
            mode=self.mode,
            feature_columns=list(self.feature_columns),
            model_type=model_type,
            n_calib_global=len(calib_df),
            n_calib_dead_zone=dz_count,
            n_calib_open_road=open_count,
            quantiles=quantiles,
            min_regime_samples=self.min_regime_samples,
        )
        return self.calibration

    def _compute_regime_quantiles(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        if self.mode == "symmetric":
            q = finite_sample_conformal_quantile(np.abs(y_true - y_pred), self.alpha)
            return {"q_low": q, "q_high": q}
        # Asymmetric split conformal: separate upper/lower bounds at alpha/2 each.
        half_alpha = self.alpha / 2.0
        q_low = finite_sample_conformal_quantile(y_pred - y_true, half_alpha)
        q_high = finite_sample_conformal_quantile(y_true - y_pred, half_alpha)
        return {"q_low": max(0.0, q_low), "q_high": max(0.0, q_high)}

    def _detect_model_type(self) -> str:
        cls_name = type(self.estimator).__name__.lower()
        if "catboost" in cls_name:
            return "catboost"
        if "lgbm" in cls_name or "lightgbm" in cls_name:
            return "lightgbm"
        if isinstance(self.estimator, _NumpyRidgeRegressor):
            return "numpy_ridge"
        return cls_name

    def _resolve_quantile(self, in_deadzone: bool) -> tuple[str, dict[str, float]]:
        if self.calibration is None:
            raise RuntimeError("Predictor must be calibrated via calibrate() before prediction.")
        regime_key = "dead_zone" if in_deadzone else "open_road"
        if regime_key in self.calibration.quantiles:
            return regime_key, self.calibration.quantiles[regime_key]
        return "global", self.calibration.quantiles["global"]

    def predict_intervals(
        self,
        df: pd.DataFrame,
        *,
        deadzone_col: str = "in_deadzone",
    ) -> pd.DataFrame:
        """Predict point estimates and calibrated [lower_min, upper_min] intervals for a DataFrame."""
        if self.calibration is None:
            raise RuntimeError("Predictor must be calibrated before calling predict_intervals().")
        x_mat = self._extract_matrix(df)
        y_pred = np.maximum(0.0, np.asarray(self.estimator.predict(x_mat), dtype=float))
        in_dz = (
            df[deadzone_col].astype(bool).to_numpy()
            if deadzone_col in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        lowers = np.zeros(len(df), dtype=float)
        uppers = np.zeros(len(df), dtype=float)
        regimes: list[str] = []

        for idx, (pred, dz_flag) in enumerate(zip(y_pred, in_dz)):
            regime, q = self._resolve_quantile(bool(dz_flag))
            lowers[idx] = max(0.0, float(pred) - q["q_low"])
            uppers[idx] = max(lowers[idx], float(pred) + q["q_high"])
            regimes.append(regime)

        return pd.DataFrame(
            {
                "point_estimate_min": y_pred,
                "lower_min": lowers,
                "upper_min": uppers,
                "regime": regimes,
            },
            index=df.index,
        )

    def predict_exit_window(
        self,
        features: dict[str, Any],
        *,
        reference_time_utc: Optional[datetime] = None,
    ) -> ETAWindow:
        """Predict a calibrated dead-zone exit or destination arrival window for one vehicle."""
        if self.calibration is None:
            raise RuntimeError("Predictor must be calibrated before calling predict_exit_window().")
        ref_time = reference_time_utc or datetime.now(timezone.utc)
        if ref_time.tzinfo is None:
            ref_time = ref_time.replace(tzinfo=timezone.utc)

        x_mat = self._extract_matrix(features)
        pred_min = float(max(0.0, self.estimator.predict(x_mat)[0]))
        in_dz = bool(features.get("in_deadzone", False))
        regime, q = self._resolve_quantile(in_dz)

        lower_min = round(max(0.0, pred_min - q["q_low"]), 3)
        upper_min = round(max(lower_min, pred_min + q["q_high"]), 3)
        point_min = round(pred_min, 3)

        return ETAWindow(
            point_estimate_min=point_min,
            lower_min=lower_min,
            upper_min=upper_min,
            confidence_level=round(1.0 - self.calibration.alpha, 4),
            regime=regime,  # type: ignore[arg-type]
            reference_time_utc=ref_time,
            earliest_eta_utc=ref_time + timedelta(minutes=lower_min),
            expected_eta_utc=ref_time + timedelta(minutes=point_min),
            latest_eta_utc=ref_time + timedelta(minutes=upper_min),
        )

    def save(self, model_path: str | Path, calib_path: str | Path) -> None:
        """Persist trained estimator (`eta_model.cbm` or `.json`) and `conformal_calib.json`."""
        if self.calibration is None:
            raise RuntimeError("Cannot save an uncalibrated ConformalETAPredictor.")
        m_path = Path(model_path)
        c_path = Path(calib_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        c_path.parent.mkdir(parents=True, exist_ok=True)

        if self.calibration.model_type == "catboost" and hasattr(self.estimator, "save_model"):
            self.estimator.save_model(str(m_path))
        elif isinstance(self.estimator, _NumpyRidgeRegressor):
            m_path.write_text(json.dumps(self.estimator.to_dict(), indent=2), encoding="utf-8")
        else:
            raise NotImplementedError(
                f"Serialization for estimator type {self.calibration.model_type!r} is not supported; "
                "use CatBoostRegressor or the built-in NumPy ridge estimator."
            )

        c_path.write_text(self.calibration.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_path: str | Path, calib_path: str | Path) -> ConformalETAPredictor:
        """Load trained estimator and conformal calibration artifacts from disk."""
        m_path = Path(model_path)
        c_path = Path(calib_path)
        calib = ConformalCalibration.model_validate_json(c_path.read_text(encoding="utf-8"))

        if calib.model_type == "catboost":
            try:
                from catboost import CatBoostRegressor
            except ImportError as exc:
                raise ImportError(
                    "catboost is required to load a .cbm model. Install with `pip install corridor-guard[ml]`."
                ) from exc
            estimator: Any = CatBoostRegressor()
            estimator.load_model(str(m_path))
        elif calib.model_type == "numpy_ridge":
            estimator = _NumpyRidgeRegressor.from_dict(
                json.loads(m_path.read_text(encoding="utf-8"))
            )
        else:
            raise ValueError(f"Unsupported serialized model_type: {calib.model_type!r}")

        predictor = cls(
            estimator=estimator,
            alpha=calib.alpha,
            mode=calib.mode,
            feature_columns=calib.feature_columns,
            min_regime_samples=calib.min_regime_samples,
        )
        predictor.calibration = calib
        return predictor
