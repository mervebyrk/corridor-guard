"""Predictive Edge Caching: bundle upcoming corridor dead zones, weather, and truck restrictions.

While the vehicle has 4G connectivity, CorridorGuard pre-caches the next 200-300 km of
corridor intelligence (dead zones, tunnel/bridge height/weight/ADR limits, grade hotspots,
and Open-Meteo forecasts) into a lightweight offline JSON package for the driver client.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from corridor_guard.corridor.deadzone_map import DeadZoneMap, DeadZoneSegment
from corridor_guard.corridor.weather import WeatherSnapshot


class TruckRestriction(BaseModel):
    """Heavy-vehicle corridor restriction metadata (Valhalla/OSM compatible)."""

    restriction_id: str
    name: str
    corridor_km: float = Field(..., ge=0.0)
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    max_height_m: Optional[float] = Field(None, gt=0.0)
    max_weight_tons: Optional[float] = Field(None, gt=0.0)
    max_axle_load_tons: Optional[float] = Field(None, gt=0.0)
    adr_restricted: bool = False
    is_tunnel: bool = False
    max_grade_pct: Optional[float] = None


class EdgeCachePackage(BaseModel):
    """Self-contained offline corridor package cached on the driver device."""

    package_id: str
    corridor_name: str
    generated_at: datetime
    expires_at: datetime
    start_km: float = Field(..., ge=0.0)
    lookahead_km: float = Field(250.0, gt=0.0)
    dead_zones: list[DeadZoneSegment] = Field(default_factory=list)
    weather_snapshots: list[WeatherSnapshot] = Field(default_factory=list)
    truck_restrictions: list[TruckRestriction] = Field(default_factory=list)

    @property
    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) > self.expires_at

    def max_weather_severity(self) -> float:
        if not self.weather_snapshots:
            return 0.0
        return max(item.severity_score for item in self.weather_snapshots)

    def driver_alerts(self, *, lang: str = "tr") -> list[str]:
        """Generate offline driver advisories for the upcoming corridor horizon."""
        alerts: list[str] = []
        for dz in self.dead_zones:
            if lang == "tr":
                tunnel_txt = " (tünel içerir)" if dz.has_tunnel else ""
                alerts.append(
                    f"Kör bölge yaklaşıyor: {dz.name} — {dz.length_km:.1f} km{tunnel_txt}. "
                    f"4G kesilebilir; kritik durumda 160-byte SMS otomatik devrede."
                )
            else:
                tunnel_txt = " (includes tunnel)" if dz.has_tunnel else ""
                alerts.append(
                    f"Upcoming dead zone: {dz.name} — {dz.length_km:.1f} km{tunnel_txt}. "
                    f"4G may drop; 160-byte SMS fallback armed for anomalies."
                )

        for tr in self.truck_restrictions:
            if tr.adr_restricted or (tr.max_height_m is not None and tr.max_height_m < 4.5):
                if lang == "tr":
                    alerts.append(
                        f"Ağır vasıta kısıtı ({tr.name}): yükseklik={tr.max_height_m or '-'}m, "
                        f"ADR kısıtlı={'Evet' if tr.adr_restricted else 'Hayır'}."
                    )
                else:
                    alerts.append(
                        f"Truck restriction ({tr.name}): max_height={tr.max_height_m or '-'}m, "
                        f"ADR restricted={'Yes' if tr.adr_restricted else 'No'}."
                    )

        max_wx = self.max_weather_severity()
        if max_wx >= 0.4:
            flags = sorted({flag for snap in self.weather_snapshots for flag in snap.hazard_flags})
            if lang == "tr":
                alerts.append(
                    f"Hava riski uyarısı (skor {max_wx:.2f}): {', '.join(flags) or 'olumsuz hava'}."
                )
            else:
                alerts.append(
                    f"Weather hazard alert (score {max_wx:.2f}): {', '.join(flags) or 'adverse weather'}."
                )
        return alerts


class CorridorEdgeCache:
    """Builds, persists, and queries offline corridor edge-cache packages."""

    def __init__(self, cache_dir: Optional[str | Path] = None) -> None:
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def build_package(
        self,
        *,
        corridor_name: str,
        current_corridor_km: float,
        deadzone_map: DeadZoneMap,
        weather_snapshots: Optional[Sequence[WeatherSnapshot]] = None,
        truck_restrictions: Optional[Sequence[TruckRestriction]] = None,
        lookahead_km: float = 250.0,
        ttl_hours: int = 6,
    ) -> EdgeCachePackage:
        """Assemble a predictive offline cache for the next 200-300 km of highway."""
        now = datetime.now(timezone.utc)
        upcoming_dz = deadzone_map.upcoming_deadzones(
            current_corridor_km, lookahead_km=lookahead_km
        )
        horizon_km = current_corridor_km + lookahead_km
        upcoming_restrictions = [
            item
            for item in (truck_restrictions or [])
            if current_corridor_km <= item.corridor_km <= horizon_km
        ]
        package_id = f"ec_{now.strftime('%Y%m%dT%H%M%SZ')}_{int(current_corridor_km)}km"
        return EdgeCachePackage(
            package_id=package_id,
            corridor_name=corridor_name,
            generated_at=now,
            expires_at=now + timedelta(hours=ttl_hours),
            start_km=current_corridor_km,
            lookahead_km=lookahead_km,
            dead_zones=upcoming_dz,
            weather_snapshots=list(weather_snapshots or []),
            truck_restrictions=upcoming_restrictions,
        )

    def save(self, package: EdgeCachePackage, path: Optional[str | Path] = None) -> Path:
        """Persist an EdgeCachePackage as compact UTF-8 JSON for offline consumption."""
        if path is not None:
            target = Path(path)
        elif self._cache_dir is not None:
            target = self._cache_dir / f"{package.package_id}.json"
        else:
            raise ValueError("Either path or cache_dir must be provided to save an edge cache.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(package.model_dump_json(indent=2), encoding="utf-8")
        return target

    @staticmethod
    def load(path: str | Path) -> EdgeCachePackage:
        """Load an offline EdgeCachePackage from disk."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return EdgeCachePackage.model_validate(raw)
