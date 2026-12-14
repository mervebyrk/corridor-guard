"""CorridorGuard: Dead-zone visibility, Conformal ETA, SMS telemetry, and AI Check-Call automation."""

from corridor_guard.agent.check_call_agent import CheckCallAgent, CheckCallExtraction
from corridor_guard.comms.sms_codec import (
    LocalTelemetryBuffer,
    TelemetrySMSPacket,
    decode_sms,
    encode_sms,
)
from corridor_guard.ml.anomaly import AnomalyDecision, AnomalyDetector
from corridor_guard.ml.conformal_eta import ConformalETAPredictor, ETAWindow
from corridor_guard.ml.split import DataLeakageError, assert_no_trip_leakage, voyage_level_split

__version__ = "0.1.0"

__all__ = [
    "AnomalyDecision",
    "AnomalyDetector",
    "CheckCallAgent",
    "CheckCallExtraction",
    "ConformalETAPredictor",
    "DataLeakageError",
    "ETAWindow",
    "LocalTelemetryBuffer",
    "TelemetrySMSPacket",
    "__version__",
    "assert_no_trip_leakage",
    "decode_sms",
    "encode_sms",
    "voyage_level_split",
]
