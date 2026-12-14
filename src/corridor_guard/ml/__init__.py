"""Machine learning core: zero-leakage voyage splitting, Conformal ETA, and anomaly detection."""

from corridor_guard.ml.anomaly import (
    AnomalyDecision,
    AnomalyDetector,
    AnomalyDetectorConfig,
    AnomalyReason,
    CheckCallSavingsReport,
    VehicleObservation,
    summarize_check_call_savings,
)
from corridor_guard.ml.conformal_eta import (
    DEFAULT_FEATURE_COLUMNS,
    ConformalCalibration,
    ConformalETAPredictor,
    ConformalMetrics,
    ETAWindow,
    evaluate_conformal_metrics,
    finite_sample_conformal_quantile,
)
from corridor_guard.ml.split import (
    DataLeakageError,
    VoyageSplitResult,
    assert_no_trip_leakage,
    voyage_level_split,
)

__all__ = [
    "DEFAULT_FEATURE_COLUMNS",
    "AnomalyDecision",
    "AnomalyDetector",
    "AnomalyDetectorConfig",
    "AnomalyReason",
    "CheckCallSavingsReport",
    "ConformalCalibration",
    "ConformalETAPredictor",
    "ConformalMetrics",
    "DataLeakageError",
    "ETAWindow",
    "VehicleObservation",
    "VoyageSplitResult",
    "assert_no_trip_leakage",
    "evaluate_conformal_metrics",
    "finite_sample_conformal_quantile",
    "summarize_check_call_savings",
    "voyage_level_split",
]
