"""Telematics data adapters for existing fleet systems and future hardware transports."""

from corridor_guard.adapters.base import TelemetryAdapter, TelemetryRecord
from corridor_guard.adapters.csv_telematics import (
    VENDOR_COLUMN_PROFILES,
    CSVTelematicsAdapter,
)

__all__ = [
    "VENDOR_COLUMN_PROFILES",
    "CSVTelematicsAdapter",
    "TelemetryAdapter",
    "TelemetryRecord",
]
