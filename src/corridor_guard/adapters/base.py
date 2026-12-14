"""Abstract TelemetryAdapter interface and canonical telemetry record schema.

This abstraction allows CorridorGuard to ingest GPS/telematics streams from existing
Turkish SME fleet platforms (Arvento, Mobiliz, Filoturk, Traccar) without replacing
vehicle hardware, while preserving a clean extension hook for future LoRa/Meshtastic
or 3GPP NTN satellite adapters in closed mining/construction corridors.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class TelemetryRecord(BaseModel):
    """Canonical normalized vehicle telemetry observation."""

    trip_id: str = Field(..., min_length=1)
    vehicle_id: str = Field(..., min_length=1)
    timestamp: datetime
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    speed_kmh: float = Field(0.0, ge=0.0, le=250.0)
    heading_deg: float = Field(0.0, ge=0.0, lt=360.0)
    signal_dbm: Optional[float] = Field(None, description="Cellular RSSI/RSRP in dBm if available.")
    odometer_km: Optional[float] = Field(None, ge=0.0)
    source: str = Field("unknown", description="Originating adapter/vendor name.")
    raw_status: Optional[str] = None

    @field_validator("timestamp")
    @classmethod
    def _normalize_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class TelemetryAdapter(ABC):
    """Base interface for all telematics ingestion and uplink transport adapters."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable adapter identifier (e.g., 'arvento_csv', 'traccar', 'lora_v2v')."""

    @property
    def supports_offline_uplink(self) -> bool:
        """Whether this adapter can transmit packets without cellular data (e.g., SMS/LoRa/NTN)."""
        return False

    @abstractmethod
    def iter_records(self) -> Iterator[TelemetryRecord]:
        """Yield canonical TelemetryRecord entries in chronological order."""

    def load_dataframe(self) -> pd.DataFrame:
        """Materialize normalized records as a canonical pandas DataFrame."""
        rows = [rec.model_dump() for rec in self.iter_records()]
        if not rows:
            return pd.DataFrame(
                columns=[
                    "trip_id",
                    "vehicle_id",
                    "timestamp",
                    "latitude",
                    "longitude",
                    "speed_kmh",
                    "heading_deg",
                    "signal_dbm",
                    "odometer_km",
                    "source",
                    "raw_status",
                ]
            )
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.sort_values(["trip_id", "timestamp"]).reset_index(drop=True)
