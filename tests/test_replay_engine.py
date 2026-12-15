"""End-to-end tests for ReplayEngine with and without controlled fault injection."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
from shapely.geometry import Polygon

from corridor_guard.corridor.deadzone_map import DeadZoneMap, DeadZoneSegment
from corridor_guard.ml.anomaly import AnomalyReason
from corridor_guard.replay.engine import FaultInjection, ReplayEngine
from corridor_guard.replay.live_session import (
    LiveHazard,
    evaluate_live_frame,
    generate_dispatch_report_markdown,
)


def _corridor_and_trip() -> tuple[DeadZoneMap, pd.DataFrame]:
    dz_poly = Polygon.from_bounds(31.40, 40.70, 31.65, 40.78)
    dz_map = DeadZoneMap(
        [
            DeadZoneSegment(
                zone_id="DZ-BOLU-01",
                name="Bolu Dağı Tüneli",
                start_km=10.0,
                end_km=32.0,
                length_km=22.0,
                entry_lat=40.735,
                entry_lon=31.42,
                exit_lat=40.745,
                exit_lon=31.64,
                has_tunnel=True,
                geometry_wkt=dz_poly.wkt,
            )
        ],
        corridor_polyline=[(40.735, 31.30), (40.740, 31.50), (40.745, 31.75)],
    )

    t0 = datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc)
    coords = [
        (40.735, 31.35, 75.0),  # 0 min - connected before dead zone
        (40.737, 31.45, 70.0),  # 5 min - enters dead zone
        (40.740, 31.52, 68.0),  # 11 min - inside dead zone (6 min silence -> suppressed)
        (40.742, 31.58, 68.0),  # 17 min - inside dead zone (12 min silence -> suppressed)
        (40.745, 31.70, 76.0),  # 23 min - exits dead zone normally
    ]
    rows = [
        {
            "trip_id": "O4_TEST_001",
            "vehicle_id": "34CG001",
            "timestamp": t0 + timedelta(minutes=i * 6),
            "latitude": lat,
            "longitude": lon,
            "speed_kmh": spd,
            "heading_deg": 95.0,
        }
        for i, (lat, lon, spd) in enumerate(coords)
    ]
    return dz_map, pd.DataFrame(rows)


def test_replay_normal_transit_suppresses_deadzone_check_calls() -> None:
    dz_map, trip_df = _corridor_and_trip()
    engine = ReplayEngine(deadzone_map=dz_map)
    summary = engine.run(trip_df, fault=FaultInjection(fault_type="none"))

    assert summary.total_steps == 5
    assert summary.deadzone_steps == 3
    assert summary.check_calls_triggered == 0
    assert summary.sms_sent_count == 0
    assert summary.savings_report.suppressed_calls >= 2
    assert summary.savings_report.suppression_rate_pct == 100.0


def test_replay_with_controlled_accident_triggers_sms_and_ai_check_call() -> None:
    dz_map, trip_df = _corridor_and_trip()
    engine = ReplayEngine(deadzone_map=dz_map)
    summary = engine.run(
        trip_df,
        fault=FaultInjection(
            fault_type="traffic_accident",
            inject_at_step=3,
            extra_silence_min=35.0,
            driver_reply_tr="Bolu tüneli çıkışında kaza var, yarım saat kitlendik.",
        ),
        lang="tr",
    )

    assert summary.check_calls_triggered >= 1
    assert summary.sms_sent_count >= 1
    fault_step = summary.steps[3]
    assert fault_step.decision.reason == AnomalyReason.DEADZONE_EXIT_OVERDUE
    assert fault_step.sms_packet_encoded is not None
    assert fault_step.sms_septets <= 160
    assert fault_step.check_call_result is not None
    assert fault_step.check_call_result.extraction.event_type == "trafik"
    assert fault_step.check_call_result.extraction.estimated_delay_min == 30


def test_live_session_evaluates_weather_upcoming_accident_offline_sms_and_report() -> None:
    dz_map, trip_df = _corridor_and_trip()
    trip_df["corridor_km"] = [0.0, 12.0, 20.0, 28.0, 40.0]

    hazards = [
        LiveHazard(
            hazard_id="HZ-01",
            kind="severe_weather",
            title_tr="Yoğun Kar & Buzlanma",
            title_en="Heavy Snow & Ice",
            corridor_km=20.0,
            radius_km=12.0,
            latitude=40.740,
            longitude=31.52,
            severity="high",
            weather_severity_override=0.85,
        ),
        LiveHazard(
            hazard_id="HZ-02",
            kind="accident",
            title_tr="Bolu Çıkışı Kaza",
            title_en="Bolu Exit Accident",
            corridor_km=36.0,
            radius_km=4.0,
            latitude=40.745,
            longitude=31.68,
            severity="critical",
        ),
        LiveHazard(
            hazard_id="HZ-03",
            kind="deadzone_delay",
            title_tr="Kör Bölge Süre Aşımı",
            title_en="Dead-Zone Overdue",
            corridor_km=20.0,
            radius_km=10.0,
            latitude=40.740,
            longitude=31.52,
            severity="critical",
            extra_silence_min=50.0,
        ),
    ]

    frame = evaluate_live_frame(
        trip_df=trip_df,
        step_index=2,
        deadzone_map=dz_map,
        hazards=hazards,
        elapsed_deadzone_min=10.0,
    )
    assert frame.in_deadzone is True
    assert frame.speed_limit_kmh <= 50.0
    assert frame.sms_encoded is not None and len(frame.sms_encoded) <= 160
    assert any(n.category == "weather" for n in frame.notifications)
    assert any(n.category == "accident" for n in frame.notifications)

    report_md = generate_dispatch_report_markdown(
        vehicle_id="34CG001",
        corridor_name="O-4 Istanbul-Bolu-Ankara",
        frame=frame,
        event_log=[{"time": "14:10:00 UTC", "km": "20.0", "source": "Test", "message": "Kaza"}],
        avoided_calls=3,
        triggered_calls=1,
        sms_history=[frame.sms_encoded],
        customer_messages=["Test müşteri mesajı"],
        lang="tr",
    )
    assert "CorridorGuard Operasyon & Sefer Raporu" in report_md
    assert "3 gereksiz arama önlendi" in report_md
    assert frame.sms_encoded in report_md
