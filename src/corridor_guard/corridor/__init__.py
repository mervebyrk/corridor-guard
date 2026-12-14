"""Geospatial corridor intelligence: dead-zone mapping, Open-Meteo weather, and edge caching."""

from corridor_guard.corridor.deadzone_map import (
    DeadZoneMap,
    DeadZoneMatch,
    DeadZoneSegment,
    haversine_km,
)
from corridor_guard.corridor.edge_cache import (
    CorridorEdgeCache,
    EdgeCachePackage,
    TruckRestriction,
)
from corridor_guard.corridor.weather import (
    OpenMeteoClient,
    WeatherSnapshot,
    compute_weather_severity,
)

__all__ = [
    "CorridorEdgeCache",
    "DeadZoneMap",
    "DeadZoneMatch",
    "DeadZoneSegment",
    "EdgeCachePackage",
    "OpenMeteoClient",
    "TruckRestriction",
    "WeatherSnapshot",
    "compute_weather_severity",
    "haversine_km",
]
