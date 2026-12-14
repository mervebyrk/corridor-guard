"""Deterministic unit tests for AnomalyDetector and Check-Call suppression logic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from corridor_guard.comms.sms_codec import AnomalySeverity, VehicleStatusCode
from corridor_guard.ml.anomaly import (
    AnomalyDetector,
    AnomalyDetectorConfig,
    AnomalyReason,
    VehicleObservation,
    summarize_check_call_savings,
)
from corridor_guard.ml.conformal_eta import ETAWindow


def _window(upper_min: float = 20.0) -> ETAWindow:
    now = datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc)
    return ETAWindow(
        point_estimate_min=upper_min * 0.75,
        lower_min=upper_min * 0.55,
        upper_min=upper_min,
        confidence_level=0.95,
        regime="dead_zone",
        reference_time_utc=now,
        earliest_eta_utc=now + timedelta(minutes=upper_min * 0.55),
        expected_eta_utc=now + timedelta(minutes=upper_min * 0.75),
        latest_eta_utc=now + timedelta(minutes=upper_min),
    )


def test_normal_deadzone_transit_suppresses_check_call() -> None:
    detector = AnomalyDetector(AnomalyDetectorConfig(deadzone_grace_min=3.0))
    obs = VehicleObservation(
        vehicle_id="34CG001",
        is_connected=False,
        in_known_deadzone=True,
        deadzone_name="Bolu Dağı Tüneli",
        elapsed_silence_min=15.0,
        conformal_exit_window=_window(upper_min=20.0),
    )
    decision = detector.evaluate(obs)
    assert decision.reason == AnomalyReason.EXPECTED_DEADZONE
    assert decision.trigger_check_call is False
    assert decision.send_sms_fallback is False
    assert decision.suppressed_false_alarm is True


def test_overdue_deadzone_exit_triggers_check_call_and_sms() -> None:
    detector = AnomalyDetector(AnomalyDetectorConfig(deadzone_grace_min=3.0))
    obs = VehicleObservation(
        vehicle_id="34CG001",
        is_connected=False,
        in_known_deadzone=True,
        deadzone_name="Bolu Dağı Tüneli",
        elapsed_silence_min=28.0,  # > 20.0 + 3.0
        conformal_exit_window=_window(upper_min=20.0),
    )
    decision = detector.evaluate(obs)
    assert decision.reason == AnomalyReason.DEADZONE_EXIT_OVERDUE
    assert decision.trigger_check_call is True
    assert decision.send_sms_fallback is True
    assert decision.severity == AnomalySeverity.CRITICAL
    assert decision.overdue_minutes == 5.0


def test_unexpected_stop_triggers_check_call_unless_in_planned_area() -> None:
    detector = AnomalyDetector(AnomalyDetectorConfig(unexpected_stop_duration_min=12.0))

    unplanned = detector.evaluate(
        VehicleObservation(
            vehicle_id="34CG001",
            is_connected=True,
            speed_kmh=0.0,
            stopped_duration_min=15.0,
            in_planned_stop_area=False,
        )
    )
    assert unplanned.reason == AnomalyReason.UNEXPECTED_STOP
    assert unplanned.trigger_check_call is True
    assert unplanned.send_sms_fallback is False

    planned = detector.evaluate(
        VehicleObservation(
            vehicle_id="34CG001",
            is_connected=True,
            speed_kmh=0.0,
            stopped_duration_min=25.0,
            in_planned_stop_area=True,
        )
    )
    assert planned.reason == AnomalyReason.NORMAL_CONNECTED
    assert planned.trigger_check_call is False


def test_route_deviation_has_highest_priority() -> None:
    detector = AnomalyDetector(AnomalyDetectorConfig(max_corridor_deviation_km=2.5))
    decision = detector.evaluate(
        VehicleObservation(
            vehicle_id="34CG001",
            is_connected=False,
            in_known_deadzone=True,
            elapsed_silence_min=5.0,
            corridor_deviation_km=4.2,
            conformal_exit_window=_window(upper_min=20.0),
        )
    )
    assert decision.reason == AnomalyReason.ROUTE_DEVIATION
    assert decision.trigger_check_call is True
    assert decision.send_sms_fallback is True
    assert decision.recommended_status == VehicleStatusCode.ROUTE_DEVIATION


def test_check_call_savings_report_calculation() -> None:
    detector = AnomalyDetector()
    decisions = [
        detector.evaluate(
            VehicleObservation(
                vehicle_id="34CG001",
                is_connected=False,
                in_known_deadzone=True,
                elapsed_silence_min=m,
                conformal_exit_window=_window(upper_min=20.0),
            )
        )
        for m in (6.0, 10.0, 14.0, 26.0)
    ]
    report = summarize_check_call_savings(decisions)
    assert report.corridor_guard_calls == 1
    assert report.suppressed_calls == 3
    assert report.naive_baseline_calls == 4
    assert report.suppression_rate_pct == 75.0
