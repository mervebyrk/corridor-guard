"""CSV telematics adapter normalizing Arvento, Mobiliz, Traccar, and standard fleet logs."""

from __future__ import annotations

from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from corridor_guard.adapters.base import TelemetryAdapter, TelemetryRecord

# Column alias profiles mapping canonical field names -> candidate CSV column headers.
VENDOR_COLUMN_PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "standard": {
        "trip_id": ("trip_id", "voyage_id", "sefer_id"),
        "vehicle_id": ("vehicle_id", "plate", "plaka", "device_id"),
        "timestamp": ("timestamp", "datetime", "time", "utc_time"),
        "latitude": ("latitude", "lat"),
        "longitude": ("longitude", "lon", "lng"),
        "speed_kmh": ("speed_kmh", "speed", "hiz"),
        "heading_deg": ("heading_deg", "heading", "course", "bearing"),
        "signal_dbm": ("signal_dbm", "rssi", "rsrp"),
        "odometer_km": ("odometer_km", "odometer", "km"),
        "raw_status": ("raw_status", "status", "durum"),
    },
    "arvento": {
        "trip_id": ("Sefer No", "Sefer ID", "trip_id"),
        "vehicle_id": ("Plaka", "Araç Plakası", "Arac Plakasi", "Cihaz No"),
        "timestamp": ("Tarih/Saat", "Tarih Saat", "Zaman", "Tarih"),
        "latitude": ("Enlem", "Lat", "Latitude"),
        "longitude": ("Boylam", "Lon", "Longitude"),
        "speed_kmh": ("Hız", "Hiz", "Hız (km/s)", "Speed"),
        "heading_deg": ("Yön", "Yon", "Açı", "Course"),
        "signal_dbm": ("GSM Sinyal", "Sinyal", "RSSI"),
        "odometer_km": ("Kilometre", "Km", "Mesafe (km)"),
        "raw_status": ("Durum", "Kontak", "Olay"),
    },
    "mobiliz": {
        "trip_id": ("Sefer", "TripId", "trip_id"),
        "vehicle_id": ("Plaka", "Arac", "Araç", "VehiclePlate"),
        "timestamp": ("Tarih", "GpsTime", "Tarih/Saat"),
        "latitude": ("Enlem", "Latitude"),
        "longitude": ("Boylam", "Longitude"),
        "speed_kmh": ("Hiz", "Hız", "Speed"),
        "heading_deg": ("Yon", "Yön", "Heading"),
        "signal_dbm": ("SinyalSeviyesi", "Signal"),
        "odometer_km": ("Odometre", "TotalKm"),
        "raw_status": ("Bilgi", "Durum", "Event"),
    },
    "traccar": {
        "trip_id": ("tripId", "trip_id"),
        "vehicle_id": ("deviceId", "deviceName", "uniqueId", "name"),
        "timestamp": ("fixTime", "deviceTime", "serverTime", "timestamp"),
        "latitude": ("latitude", "lat"),
        "longitude": ("longitude", "lon"),
        "speed_kmh": ("speed", "speedKmh", "speed_kmh"),
        "heading_deg": ("course", "heading"),
        "signal_dbm": ("rssi", "signal"),
        "odometer_km": ("totalDistance", "odometer"),
        "raw_status": ("attributes", "status"),
    },
}


def _parse_locale_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Parse floats formatted with either dot or Turkish comma decimals."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(" ", "")
    if not text or text.lower() in {"nan", "none", "null", "-"}:
        return default
    # Handle Turkish decimal comma (e.g., "40,73512") while avoiding thousands ambiguity.
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    return float(text)


class CSVTelematicsAdapter(TelemetryAdapter):
    """Normalize SME fleet CSV exports (Arvento, Mobiliz, Traccar, custom) into canonical schema."""

    def __init__(
        self,
        source: Union[str, Path, StringIO],
        *,
        vendor: str = "standard",
        column_map: Optional[dict[str, str]] = None,
        delimiter: Optional[str] = None,
        trip_gap_minutes: float = 45.0,
        default_vehicle_id: str = "TR-FLEET-01",
        speed_unit: str = "kmh",
    ) -> None:
        if vendor not in VENDOR_COLUMN_PROFILES and column_map is None:
            raise ValueError(
                f"Unknown vendor profile {vendor!r}. Choose from {sorted(VENDOR_COLUMN_PROFILES)} "
                "or pass an explicit column_map."
            )
        self._source = source
        self._vendor = vendor
        self._column_map = column_map or {}
        self._delimiter = delimiter
        self._trip_gap_minutes = trip_gap_minutes
        self._default_vehicle_id = default_vehicle_id
        self._speed_unit = speed_unit

    @property
    def name(self) -> str:
        return f"csv_{self._vendor}"

    def _read_raw_csv(self) -> pd.DataFrame:
        read_kwargs: dict[str, Any] = {}
        if self._delimiter is not None:
            read_kwargs["sep"] = self._delimiter
        else:
            # Automatically sniff comma vs semicolon (common in Turkish Excel CSV exports).
            read_kwargs["sep"] = None
            read_kwargs["engine"] = "python"

        if isinstance(self._source, StringIO):
            self._source.seek(0)
            return pd.read_csv(self._source, **read_kwargs)
        return pd.read_csv(Path(self._source), **read_kwargs)

    def _resolve_columns(self, columns: list[str]) -> dict[str, Optional[str]]:
        lower_lookup = {col.strip().lower(): col for col in columns}
        profile = VENDOR_COLUMN_PROFILES.get(self._vendor, VENDOR_COLUMN_PROFILES["standard"])
        resolved: dict[str, Optional[str]] = {}

        for canonical, candidates in profile.items():
            if canonical in self._column_map:
                resolved[canonical] = self._column_map[canonical]
                continue
            found: Optional[str] = None
            for cand in candidates:
                if cand in columns:
                    found = cand
                    break
                if cand.strip().lower() in lower_lookup:
                    found = lower_lookup[cand.strip().lower()]
                    break
            resolved[canonical] = found
        return resolved

    def _convert_speed(self, raw_speed: float) -> float:
        if self._speed_unit == "knots":
            return raw_speed * 1.852
        if self._speed_unit == "mps":
            return raw_speed * 3.6
        return raw_speed

    def iter_records(self) -> Iterator[TelemetryRecord]:
        raw_df = self._read_raw_csv()
        if raw_df.empty:
            return

        col_map = self._resolve_columns(list(raw_df.columns))
        required = ("timestamp", "latitude", "longitude")
        missing = [field for field in required if not col_map.get(field)]
        if missing:
            raise ValueError(
                f"CSV is missing required fields {missing} for vendor={self._vendor!r}. "
                f"Found columns: {list(raw_df.columns)}"
            )

        parsed_rows: list[dict[str, Any]] = []
        for _, row in raw_df.iterrows():
            ts = pd.to_datetime(row[col_map["timestamp"]], utc=True, errors="coerce")
            lat = _parse_locale_float(row[col_map["latitude"]])
            lon = _parse_locale_float(row[col_map["longitude"]])
            if pd.isna(ts) or lat is None or lon is None:
                continue

            vid_col = col_map.get("vehicle_id")
            vehicle_id = (
                str(row[vid_col]).strip()
                if vid_col and pd.notna(row[vid_col]) and str(row[vid_col]).strip()
                else self._default_vehicle_id
            )

            trip_col = col_map.get("trip_id")
            explicit_trip = (
                str(row[trip_col]).strip()
                if trip_col and pd.notna(row[trip_col]) and str(row[trip_col]).strip()
                else None
            )

            spd_col = col_map.get("speed_kmh")
            speed_raw = _parse_locale_float(row[spd_col], 0.0) if spd_col else 0.0
            speed_kmh = max(0.0, min(250.0, self._convert_speed(speed_raw or 0.0)))

            hdg_col = col_map.get("heading_deg")
            heading_deg = (_parse_locale_float(row[hdg_col], 0.0) if hdg_col else 0.0) or 0.0
            heading_deg = heading_deg % 360.0

            sig_col = col_map.get("signal_dbm")
            signal_dbm = _parse_locale_float(row[sig_col]) if sig_col else None

            odo_col = col_map.get("odometer_km")
            odometer_km = _parse_locale_float(row[odo_col]) if odo_col else None
            if odometer_km is not None and odometer_km < 0:
                odometer_km = None

            status_col = col_map.get("raw_status")
            raw_status = (
                str(row[status_col]).strip() if status_col and pd.notna(row[status_col]) else None
            )

            parsed_rows.append(
                {
                    "explicit_trip": explicit_trip,
                    "vehicle_id": vehicle_id,
                    "timestamp": ts.to_pydatetime(),
                    "latitude": lat,
                    "longitude": lon,
                    "speed_kmh": speed_kmh,
                    "heading_deg": heading_deg,
                    "signal_dbm": signal_dbm,
                    "odometer_km": odometer_km,
                    "raw_status": raw_status,
                }
            )

        if not parsed_rows:
            return

        # Sort by vehicle and timestamp to deduplicate and segment trips deterministically.
        parsed_rows.sort(key=lambda r: (r["vehicle_id"], r["timestamp"]))
        trip_counters: dict[str, int] = {}
        last_ts_by_vehicle: dict[str, Any] = {}
        seen_keys: set[tuple[str, Any]] = set()

        for item in parsed_rows:
            dedup_key = (item["vehicle_id"], item["timestamp"])
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            vid = item["vehicle_id"]
            if item["explicit_trip"] is not None:
                trip_id = item["explicit_trip"]
            else:
                prev_ts = last_ts_by_vehicle.get(vid)
                if prev_ts is None:
                    trip_counters[vid] = 1
                else:
                    gap_min = (item["timestamp"] - prev_ts).total_seconds() / 60.0
                    if gap_min > self._trip_gap_minutes:
                        trip_counters[vid] = trip_counters.get(vid, 0) + 1
                trip_id = f"{vid}_T{trip_counters[vid]:03d}"
            last_ts_by_vehicle[vid] = item["timestamp"]

            yield TelemetryRecord(
                trip_id=trip_id,
                vehicle_id=vid,
                timestamp=item["timestamp"],
                latitude=item["latitude"],
                longitude=item["longitude"],
                speed_kmh=item["speed_kmh"],
                heading_deg=item["heading_deg"],
                signal_dbm=item["signal_dbm"],
                odometer_km=item["odometer_km"],
                source=self.name,
                raw_status=item["raw_status"],
            )
