"""Open-Meteo Archive & Forecast API client for corridor weather risk scoring.

Uses only the Python standard library for HTTP transport so it works without extra
runtime dependencies, and supports offline/cached weather snapshots cleanly.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Any, Callable, Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field

ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"

HOURLY_VARIABLES = (
    "temperature_2m",
    "precipitation",
    "snowfall",
    "wind_speed_10m",
    "weather_code",
)


class WeatherSnapshot(BaseModel):
    """Hourly weather conditions at a corridor waypoint."""

    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    timestamp: datetime
    temperature_c: float
    precipitation_mm: float = Field(0.0, ge=0.0)
    snowfall_cm: float = Field(0.0, ge=0.0)
    wind_speed_kmh: float = Field(0.0, ge=0.0)
    weather_code: int = 0
    severity_score: float = Field(0.0, ge=0.0, le=1.0)
    hazard_flags: list[str] = Field(default_factory=list)


def compute_weather_severity(
    *,
    temperature_c: float,
    precipitation_mm: float,
    snowfall_cm: float,
    wind_speed_kmh: float,
    weather_code: int = 0,
) -> tuple[float, list[str]]:
    """Compute a deterministic [0.0, 1.0] road-freight weather risk score and hazard flags."""
    score = 0.0
    flags: list[str] = []

    if snowfall_cm >= 1.5:
        score += 0.45
        flags.append("heavy_snow")
    elif snowfall_cm > 0.0:
        score += 0.25
        flags.append("snow")

    if temperature_c <= 0.0 and (precipitation_mm > 0.0 or snowfall_cm > 0.0):
        score += 0.30
        flags.append("black_ice_risk")
    elif temperature_c <= -5.0:
        score += 0.10
        flags.append("freezing_temp")

    if precipitation_mm >= 8.0:
        score += 0.30
        flags.append("heavy_rain")
    elif precipitation_mm >= 2.0:
        score += 0.15
        flags.append("rain")

    if wind_speed_kmh >= 60.0:
        score += 0.30
        flags.append("high_crosswind")
    elif wind_speed_kmh >= 40.0:
        score += 0.15
        flags.append("moderate_wind")

    # WMO codes 45/48 = fog; 95-99 = thunderstorm/hail.
    if weather_code in (45, 48):
        score += 0.20
        flags.append("dense_fog")
    elif weather_code >= 95:
        score += 0.30
        flags.append("thunderstorm")

    return round(min(1.0, score), 3), flags


def _default_http_get_json(url: str, timeout: float = 15.0) -> dict[str, Any]:
    req = Request(url, headers={"User-Agent": "CorridorGuard/0.1"})
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


class OpenMeteoClient:
    """Client for Open-Meteo Archive and Forecast hourly road weather data."""

    def __init__(
        self,
        *,
        timeout: float = 15.0,
        http_get_json: Optional[Callable[[str, float], dict[str, Any]]] = None,
    ) -> None:
        self._timeout = timeout
        self._http_get_json = http_get_json or _default_http_get_json

    def fetch_archive(
        self,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
    ) -> list[WeatherSnapshot]:
        """Fetch historical hourly weather matching real trip timestamps."""
        params = urlencode(
            {
                "latitude": round(latitude, 5),
                "longitude": round(longitude, 5),
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "hourly": ",".join(HOURLY_VARIABLES),
                "timezone": "UTC",
            }
        )
        payload = self._http_get_json(f"{ARCHIVE_API_URL}?{params}", self._timeout)
        return self._parse_hourly_response(latitude, longitude, payload)

    def fetch_forecast(
        self,
        latitude: float,
        longitude: float,
        *,
        forecast_hours: int = 12,
    ) -> list[WeatherSnapshot]:
        """Fetch near-term forecast for predictive edge caching along the upcoming corridor."""
        params = urlencode(
            {
                "latitude": round(latitude, 5),
                "longitude": round(longitude, 5),
                "hourly": ",".join(HOURLY_VARIABLES),
                "forecast_hours": max(1, min(168, forecast_hours)),
                "timezone": "UTC",
            }
        )
        payload = self._http_get_json(f"{FORECAST_API_URL}?{params}", self._timeout)
        return self._parse_hourly_response(latitude, longitude, payload)

    @staticmethod
    def _parse_hourly_response(
        latitude: float,
        longitude: float,
        payload: dict[str, Any],
    ) -> list[WeatherSnapshot]:
        hourly = payload.get("hourly") or {}
        times = hourly.get("time") or []
        temps = hourly.get("temperature_2m") or []
        precips = hourly.get("precipitation") or []
        snows = hourly.get("snowfall") or []
        winds = hourly.get("wind_speed_10m") or []
        codes = hourly.get("weather_code") or []

        snapshots: list[WeatherSnapshot] = []
        for idx, time_str in enumerate(times):
            ts = datetime.fromisoformat(time_str)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            temp = float(temps[idx]) if idx < len(temps) and temps[idx] is not None else 10.0
            precip = float(precips[idx]) if idx < len(precips) and precips[idx] is not None else 0.0
            snow = float(snows[idx]) if idx < len(snows) and snows[idx] is not None else 0.0
            wind = float(winds[idx]) if idx < len(winds) and winds[idx] is not None else 0.0
            code = int(codes[idx]) if idx < len(codes) and codes[idx] is not None else 0

            severity, flags = compute_weather_severity(
                temperature_c=temp,
                precipitation_mm=precip,
                snowfall_cm=snow,
                wind_speed_kmh=wind,
                weather_code=code,
            )
            snapshots.append(
                WeatherSnapshot(
                    latitude=latitude,
                    longitude=longitude,
                    timestamp=ts,
                    temperature_c=temp,
                    precipitation_mm=max(0.0, precip),
                    snowfall_cm=max(0.0, snow),
                    wind_speed_kmh=max(0.0, wind),
                    weather_code=code,
                    severity_score=severity,
                    hazard_flags=flags,
                )
            )
        return snapshots
