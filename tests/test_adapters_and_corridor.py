"""Unit tests for CSVTelematicsAdapter, DeadZoneMap, OpenMeteoClient, and CorridorEdgeCache."""

from __future__ import annotations

from datetime import date
from io import StringIO
from pathlib import Path

import pytest
from shapely.geometry import Polygon

from corridor_guard.adapters.csv_telematics import CSVTelematicsAdapter
from corridor_guard.corridor.deadzone_map import DeadZoneMap, DeadZoneSegment, haversine_km
from corridor_guard.corridor.edge_cache import CorridorEdgeCache, TruckRestriction
from corridor_guard.corridor.weather import OpenMeteoClient, compute_weather_severity


def test_arvento_csv_adapter_parses_turkish_semicolons_and_decimal_commas() -> None:
    arvento_csv = StringIO(
        "Plaka;Tarih/Saat;Enlem;Boylam;Hız;Yön;Kilometre;Durum\n"
        "34 ABC 123;2026-12-14 08:00:00;40,73512;31,45000;74,5;95;120500,2;Hareketli\n"
        "34 ABC 123;2026-12-14 08:05:00;40,73600;31,52000;68,0;92;120506,1;Hareketli\n"
        "34 ABC 123;2026-12-14 10:30:00;40,74000;31,61000;72,0;90;120515,0;Hareketli\n"
    )
    adapter = CSVTelematicsAdapter(arvento_csv, vendor="arvento", trip_gap_minutes=45.0)
    df = adapter.load_dataframe()

    assert len(df) == 3
    assert df["latitude"].iloc[0] == pytest.approx(40.73512)
    assert df["longitude"].iloc[0] == pytest.approx(31.45000)
    assert df["speed_kmh"].iloc[0] == pytest.approx(74.5)
    # 2h25m gap should automatically segment into a second trip_id.
    assert df["trip_id"].nunique() == 2


def test_deadzone_map_lookup_exit_distance_and_corridor_deviation() -> None:
    poly = Polygon.from_bounds(31.40, 40.70, 31.65, 40.78)
    seg = DeadZoneSegment(
        zone_id="DZ-BOLU-01",
        name="Bolu Dağı Tüneli",
        start_km=180.0,
        end_km=202.0,
        length_km=22.0,
        entry_lat=40.735,
        entry_lon=31.42,
        exit_lat=40.745,
        exit_lon=31.64,
        has_tunnel=True,
        geometry_wkt=poly.wkt,
    )
    corridor = [(40.735, 31.30), (40.740, 31.50), (40.745, 31.70)]
    dz_map = DeadZoneMap([seg], corridor_polyline=corridor)

    inside = dz_map.lookup(40.74, 31.50)
    assert inside.in_deadzone is True
    assert inside.segment is not None
    assert inside.segment.zone_id == "DZ-BOLU-01"
    assert 0.0 < inside.distance_to_exit_km <= 22.0

    outside = dz_map.lookup(40.90, 31.50)
    assert outside.in_deadzone is False
    assert outside.distance_to_nearest_zone_km > 10.0

    dev_on_route = dz_map.distance_from_corridor_km(40.740, 31.50)
    dev_off_route = dz_map.distance_from_corridor_km(40.800, 31.50)
    assert dev_on_route is not None and dev_on_route < 0.2
    assert dev_off_route is not None and dev_off_route > 5.0
    assert haversine_km(41.0082, 28.9784, 39.9334, 32.8597) == pytest.approx(350.0, abs=15.0)


def test_open_meteo_client_and_edge_cache_round_trip(tmp_path: Path) -> None:
    fake_payload = {
        "hourly": {
            "time": ["2026-12-14T12:00", "2026-12-14T13:00"],
            "temperature_2m": [-1.5, 2.0],
            "precipitation": [3.0, 0.0],
            "snowfall": [2.0, 0.0],
            "wind_speed_10m": [55.0, 18.0],
            "weather_code": [75, 1],
        }
    }
    client = OpenMeteoClient(http_get_json=lambda _url, _timeout: fake_payload)
    snaps = client.fetch_archive(40.74, 31.50, date(2026, 12, 14), date(2026, 12, 14))
    assert len(snaps) == 2
    assert snaps[0].severity_score >= 0.7
    assert "black_ice_risk" in snaps[0].hazard_flags
    assert snaps[1].severity_score == 0.0

    sev, flags = compute_weather_severity(
        temperature_c=-2.0,
        precipitation_mm=1.0,
        snowfall_cm=2.0,
        wind_speed_kmh=65.0,
        weather_code=45,
    )
    assert sev == 1.0
    assert {"heavy_snow", "black_ice_risk", "high_crosswind", "dense_fog"}.issubset(flags)

    poly = Polygon.from_bounds(31.40, 40.70, 31.65, 40.78)
    dz_map = DeadZoneMap(
        [
            DeadZoneSegment(
                zone_id="DZ-1",
                name="Bolu Tüneli",
                start_km=180.0,
                end_km=202.0,
                length_km=22.0,
                entry_lat=40.735,
                entry_lon=31.42,
                exit_lat=40.745,
                exit_lon=31.64,
                has_tunnel=True,
                geometry_wkt=poly.wkt,
            )
        ]
    )
    cache = CorridorEdgeCache(tmp_path)
    pkg = cache.build_package(
        corridor_name="O-4 Istanbul-Bolu-Ankara",
        current_corridor_km=100.0,
        deadzone_map=dz_map,
        weather_snapshots=snaps,
        truck_restrictions=[
            TruckRestriction(
                restriction_id="TR-BOLU",
                name="Bolu Tunnel ADR",
                corridor_km=185.0,
                latitude=40.74,
                longitude=31.50,
                max_height_m=4.2,
                adr_restricted=True,
                is_tunnel=True,
            )
        ],
        lookahead_km=250.0,
    )
    saved_path = cache.save(pkg)
    loaded = cache.load(saved_path)
    assert loaded.package_id == pkg.package_id
    assert len(loaded.dead_zones) == 1
    assert len(loaded.driver_alerts(lang="tr")) >= 3
