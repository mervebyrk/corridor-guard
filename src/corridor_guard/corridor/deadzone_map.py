"""Dead-zone geospatial polygon lookup, exit distance estimation, and corridor deviation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field
from shapely import wkt
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance between two WGS-84 coordinates in kilometers."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


class DeadZoneSegment(BaseModel):
    """A known cellular dead-zone polygon along a highway corridor."""

    zone_id: str
    name: str
    corridor_name: str = "O-4 Istanbul-Bolu-Ankara"
    start_km: float = Field(0.0, ge=0.0)
    end_km: float = Field(0.0, ge=0.0)
    length_km: float = Field(..., ge=0.0)
    entry_lat: float = Field(..., ge=-90.0, le=90.0)
    entry_lon: float = Field(..., ge=-180.0, le=180.0)
    exit_lat: float = Field(..., ge=-90.0, le=90.0)
    exit_lon: float = Field(..., ge=-180.0, le=180.0)
    mean_download_kbps: Optional[float] = Field(None, ge=0.0)
    tower_count: int = Field(0, ge=0)
    has_tunnel: bool = False
    max_grade_pct: float = Field(0.0, ge=0.0)
    risk_level: Literal["low", "medium", "high"] = "high"
    geometry_wkt: str = Field(..., description="WGS-84 Polygon/MultiPolygon WKT (lon lat order).")


class DeadZoneMatch(BaseModel):
    """Result of checking a vehicle coordinate against known dead-zone polygons."""

    in_deadzone: bool
    segment: Optional[DeadZoneSegment] = None
    distance_to_exit_km: float = Field(0.0, ge=0.0)
    distance_to_nearest_zone_km: float = Field(0.0, ge=0.0)


class DeadZoneMap:
    """Spatial index over highway cellular dead-zone polygons and optional corridor polyline."""

    def __init__(
        self,
        segments: Sequence[DeadZoneSegment],
        *,
        corridor_polyline: Optional[Sequence[tuple[float, float]]] = None,
    ) -> None:
        self._segments = list(segments)
        self._geometries: list[BaseGeometry] = [
            wkt.loads(seg.geometry_wkt) for seg in self._segments
        ]
        self._corridor_line: Optional[LineString] = None
        if corridor_polyline and len(corridor_polyline) >= 2:
            # Store as (lon, lat) in Shapely.
            self._corridor_line = LineString([(lon, lat) for lat, lon in corridor_polyline])

    @property
    def segments(self) -> list[DeadZoneSegment]:
        return list(self._segments)

    @classmethod
    def from_parquet(
        cls,
        parquet_path: str | Path,
        *,
        corridor_parquet_path: Optional[str | Path] = None,
    ) -> DeadZoneMap:
        """Load dead-zone polygons from a Parquet artifact produced by 01_corridor_etl_colab."""
        df = pd.read_parquet(parquet_path)
        segments: list[DeadZoneSegment] = []
        for idx, row in df.iterrows():
            geom_wkt = str(row["geometry_wkt"])
            geom = wkt.loads(geom_wkt)
            centroid = geom.centroid
            minx, miny, maxx, maxy = geom.bounds
            entry_lat = (
                float(row["entry_lat"])
                if "entry_lat" in row and pd.notna(row["entry_lat"])
                else miny
            )
            entry_lon = (
                float(row["entry_lon"])
                if "entry_lon" in row and pd.notna(row["entry_lon"])
                else minx
            )
            exit_lat = (
                float(row["exit_lat"]) if "exit_lat" in row and pd.notna(row["exit_lat"]) else maxy
            )
            exit_lon = (
                float(row["exit_lon"]) if "exit_lon" in row and pd.notna(row["exit_lon"]) else maxx
            )
            length_km = (
                float(row["length_km"])
                if "length_km" in row and pd.notna(row["length_km"])
                else max(0.5, haversine_km(entry_lat, entry_lon, exit_lat, exit_lon))
            )
            segments.append(
                DeadZoneSegment(
                    zone_id=str(row.get("zone_id", f"DZ-{idx + 1:03d}")),
                    name=str(row.get("name", f"Dead Zone {idx + 1}")),
                    corridor_name=str(row.get("corridor_name", "O-4 Istanbul-Bolu-Ankara")),
                    start_km=float(row.get("start_km", 0.0)),
                    end_km=float(row.get("end_km", length_km)),
                    length_km=length_km,
                    entry_lat=entry_lat,
                    entry_lon=entry_lon,
                    exit_lat=exit_lat,
                    exit_lon=exit_lon,
                    mean_download_kbps=(
                        float(row["mean_download_kbps"])
                        if "mean_download_kbps" in row and pd.notna(row["mean_download_kbps"])
                        else None
                    ),
                    tower_count=int(row.get("tower_count", 0)),
                    has_tunnel=bool(row.get("has_tunnel", False)),
                    max_grade_pct=float(row.get("max_grade_pct", 0.0)),
                    risk_level=str(row.get("risk_level", "high")),
                    geometry_wkt=geom_wkt
                    if geom.is_valid
                    else Polygon.from_bounds(minx, miny, maxx, maxy).wkt,
                )
            )
            _ = centroid  # validated geometry centroid

        corridor_polyline: Optional[list[tuple[float, float]]] = None
        if corridor_parquet_path is not None and Path(corridor_parquet_path).exists():
            corridor_df = pd.read_parquet(corridor_parquet_path)
            if {"latitude", "longitude"}.issubset(corridor_df.columns):
                corridor_polyline = [
                    (float(r.latitude), float(r.longitude))
                    for r in corridor_df.itertuples(index=False)
                ]
        return cls(segments, corridor_polyline=corridor_polyline)

    def lookup(self, latitude: float, longitude: float) -> DeadZoneMatch:
        """Check whether (latitude, longitude) lies inside a known cellular dead zone."""
        point = Point(longitude, latitude)
        nearest_km = float("inf")

        for seg, geom in zip(self._segments, self._geometries):
            if geom.covers(point):
                dist_exit = haversine_km(latitude, longitude, seg.exit_lat, seg.exit_lon)
                return DeadZoneMatch(
                    in_deadzone=True,
                    segment=seg,
                    distance_to_exit_km=round(min(seg.length_km, max(0.0, dist_exit)), 3),
                    distance_to_nearest_zone_km=0.0,
                )
            dist_to_entry = haversine_km(latitude, longitude, seg.entry_lat, seg.entry_lon)
            nearest_km = min(nearest_km, dist_to_entry)

        return DeadZoneMatch(
            in_deadzone=False,
            segment=None,
            distance_to_exit_km=0.0,
            distance_to_nearest_zone_km=0.0 if nearest_km == float("inf") else round(nearest_km, 3),
        )

    def upcoming_deadzones(
        self,
        current_corridor_km: float,
        *,
        lookahead_km: float = 250.0,
    ) -> list[DeadZoneSegment]:
        """Return dead-zone segments ahead within [current_corridor_km, current_corridor_km + lookahead_km]."""
        horizon_km = current_corridor_km + lookahead_km
        upcoming = [
            seg
            for seg in self._segments
            if seg.end_km >= current_corridor_km and seg.start_km <= horizon_km
        ]
        upcoming.sort(key=lambda s: s.start_km)
        return upcoming

    def distance_from_corridor_km(self, latitude: float, longitude: float) -> Optional[float]:
        """Estimate lateral deviation in km from the reference corridor polyline."""
        if self._corridor_line is None:
            return None
        point = Point(longitude, latitude)
        nearest_pt = self._corridor_line.interpolate(self._corridor_line.project(point))
        return round(haversine_km(latitude, longitude, nearest_pt.y, nearest_pt.x), 3)
