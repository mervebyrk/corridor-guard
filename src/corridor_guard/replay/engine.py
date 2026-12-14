"""Real-Data Replay engine with Controlled Fault Injection.

Replays real historical/uploaded GPS trajectories over known highway dead zones,
evaluating Conformal ETA windows, anomaly check-call suppression, 160-byte GSM-7 SMS
fallback generation, and AI Check-Call incident resolution. Faults are injected strictly
on top of real trajectory points only when explicitly configured for stress-testing.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from corridor_guard.agent.check_call_agent import CheckCallAgent, CheckCallResult
from corridor_guard.comms.sms_codec import (
    TelemetrySMSPacket,
    encode_sms,
)
from corridor_guard.corridor.deadzone_map import DeadZoneMap, haversine_km
from corridor_guard.ml.anomaly import (
    AnomalyDecision,
    AnomalyDetector,
    CheckCallSavingsReport,
    VehicleObservation,
    summarize_check_call_savings,
)
from corridor_guard.ml.conformal_eta import ConformalETAPredictor, ETAWindow

FaultType = Literal["none", "traffic_accident", "breakdown", "severe_weather", "route_deviation"]


class FaultInjection(BaseModel):
    """Controlled fault scenario injected onto a real trajectory for rare-event validation."""

    fault_type: FaultType = "none"
    inject_at_step: Optional[int] = Field(None, ge=0)
    extra_silence_min: float = Field(0.0, ge=0.0)
    extra_stop_min: float = Field(0.0, ge=0.0)
    deviation_km: float = Field(0.0, ge=0.0)
    driver_reply_tr: str = "Bolu tüneli çıkışında kaza var, yarım saat kitlendik."
    driver_reply_en: str = "Accident right after Bolu tunnel exit, stuck for half an hour."


class ReplayStep(BaseModel):
    """Single chronological replay frame combining geospatial, ML, comms, and agent state."""

    step_index: int
    trip_id: str
    vehicle_id: str
    timestamp: datetime
    latitude: float
    longitude: float
    speed_kmh: float
    heading_deg: float
    in_deadzone: bool
    deadzone_name: Optional[str] = None
    distance_to_exit_km: float = 0.0
    elapsed_silence_min: float = 0.0
    is_connected: bool = True
    conformal_exit_window: Optional[ETAWindow] = None
    decision: AnomalyDecision
    sms_packet_encoded: Optional[str] = None
    sms_septets: int = 0
    check_call_result: Optional[CheckCallResult] = None


class ReplaySummary(BaseModel):
    """Aggregated replay evaluation comparing CorridorGuard against naive check-call dispatch."""

    trip_id: str
    vehicle_id: str
    total_steps: int
    deadzone_steps: int
    sms_sent_count: int
    check_calls_triggered: int
    savings_report: CheckCallSavingsReport
    steps: list[ReplayStep]


def _physics_fallback_exit_window(
    *,
    distance_km: float,
    speed_kmh: float,
    reference_time_utc: datetime,
    in_deadzone: bool,
) -> ETAWindow:
    """Fallback calibrated-style window when no trained ConformalETAPredictor is loaded yet."""
    eff_speed = max(25.0, min(95.0, speed_kmh if speed_kmh > 10.0 else 65.0))
    point = round((max(0.5, distance_km) / eff_speed) * 60.0, 2)
    # Conservative wide margins when operating without Colab-calibrated conformal quantiles.
    margin_low = round(point * 0.15, 2)
    margin_high = round(max(4.0, point * 0.35), 2)
    lower = round(max(0.0, point - margin_low), 2)
    upper = round(point + margin_high, 2)
    return ETAWindow(
        point_estimate_min=point,
        lower_min=lower,
        upper_min=upper,
        confidence_level=0.95,
        regime="dead_zone" if in_deadzone else "open_road",
        reference_time_utc=reference_time_utc,
        earliest_eta_utc=reference_time_utc + timedelta(minutes=lower),
        expected_eta_utc=reference_time_utc + timedelta(minutes=point),
        latest_eta_utc=reference_time_utc + timedelta(minutes=upper),
    )


class ReplayEngine:
    """Replays real telemetry DataFrames through DeadZoneMap, Conformal ETA, SMS, and AI Agent."""

    def __init__(
        self,
        *,
        deadzone_map: DeadZoneMap,
        eta_predictor: Optional[ConformalETAPredictor] = None,
        anomaly_detector: Optional[AnomalyDetector] = None,
        check_call_agent: Optional[CheckCallAgent] = None,
    ) -> None:
        self.deadzone_map = deadzone_map
        self.eta_predictor = eta_predictor
        self.anomaly_detector = anomaly_detector or AnomalyDetector()
        self.check_call_agent = check_call_agent or CheckCallAgent()

    def run(
        self,
        trajectory_df: pd.DataFrame,
        *,
        fault: Optional[FaultInjection] = None,
        lang: str = "tr",
    ) -> ReplaySummary:
        """Execute deterministic step-by-step replay over a single trip DataFrame."""
        if trajectory_df.empty:
            raise ValueError("trajectory_df cannot be empty.")

        df = trajectory_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)

        fault_cfg = fault or FaultInjection()
        inject_idx = fault_cfg.inject_at_step
        if fault_cfg.fault_type != "none" and inject_idx is None:
            inject_idx = len(df) // 2

        steps: list[ReplayStep] = []
        decisions: list[AnomalyDecision] = []
        deadzone_entry_ts: Optional[datetime] = None
        deadzone_entry_window: Optional[ETAWindow] = None
        stopped_since_ts: Optional[datetime] = None
        last_moving_speed = 70.0
        agent_resolved_fault = False

        trip_id = str(df["trip_id"].iloc[0]) if "trip_id" in df.columns else "TRIP-001"
        vehicle_id = str(df["vehicle_id"].iloc[0]) if "vehicle_id" in df.columns else "TR-001"

        for idx, row in df.iterrows():
            ts = row["timestamp"].to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            speed_kmh = float(row.get("speed_kmh", 0.0) or 0.0)
            heading_deg = float(row.get("heading_deg", 0.0) or 0.0) % 360.0
            grade_pct = float(row.get("grade_pct", 0.0) or 0.0)
            weather_sev = float(row.get("weather_severity", 0.0) or 0.0)

            if speed_kmh > 10.0:
                last_moving_speed = speed_kmh

            dz_match = self.deadzone_map.lookup(lat, lon)
            in_deadzone = dz_match.in_deadzone
            is_connected = not in_deadzone

            # Apply controlled fault injection strictly at/after the configured step.
            fault_active = (
                fault_cfg.fault_type != "none" and inject_idx is not None and idx >= inject_idx
            )
            extra_silence = fault_cfg.extra_silence_min if fault_active else 0.0
            extra_stop = fault_cfg.extra_stop_min if fault_active else 0.0
            injected_dev = (
                fault_cfg.deviation_km
                if (fault_active and fault_cfg.fault_type == "route_deviation")
                else 0.0
            )
            if fault_active and fault_cfg.fault_type in (
                "traffic_accident",
                "breakdown",
                "severe_weather",
            ):
                speed_kmh = 0.0

            # Compute silence & conformal exit window anchored at dead-zone entry.
            if in_deadzone:
                if deadzone_entry_ts is None:
                    deadzone_entry_ts = ts
                    zone_len = (
                        dz_match.segment.length_km
                        if dz_match.segment
                        else max(1.0, dz_match.distance_to_exit_km)
                    )
                    deadzone_entry_window = self._estimate_exit_window(
                        remaining_km=zone_len,
                        speed_kmh=last_moving_speed,
                        in_deadzone=True,
                        deadzone_length_km=zone_len,
                        grade_pct=grade_pct,
                        weather_severity=weather_sev,
                        timestamp=ts,
                    )
                elapsed_silence = (
                    max(0.0, (ts - deadzone_entry_ts).total_seconds() / 60.0) + extra_silence
                )
            else:
                deadzone_entry_ts = None
                deadzone_entry_window = None
                elapsed_silence = extra_silence

            # Track stationary duration.
            if speed_kmh <= self.anomaly_detector.config.unexpected_stop_speed_kmh:
                if stopped_since_ts is None:
                    stopped_since_ts = ts
                stopped_min = max(0.0, (ts - stopped_since_ts).total_seconds() / 60.0) + extra_stop
            else:
                stopped_since_ts = None
                stopped_min = extra_stop

            corridor_dev = self.deadzone_map.distance_from_corridor_km(lat, lon) or 0.0
            corridor_dev = max(corridor_dev, injected_dev)

            obs = VehicleObservation(
                vehicle_id=vehicle_id,
                timestamp=ts,
                is_connected=is_connected,
                in_known_deadzone=in_deadzone,
                deadzone_name=dz_match.segment.name if dz_match.segment else None,
                elapsed_silence_min=round(elapsed_silence, 2),
                speed_kmh=speed_kmh,
                stopped_duration_min=round(stopped_min, 2),
                corridor_deviation_km=round(corridor_dev, 2),
                conformal_exit_window=deadzone_entry_window,
            )
            decision = self.anomaly_detector.evaluate(obs)
            decisions.append(decision)

            sms_encoded: Optional[str] = None
            sms_septets = 0
            if decision.send_sms_fallback:
                packet = TelemetrySMSPacket(
                    vehicle_id=vehicle_id,
                    timestamp=ts,
                    latitude=lat,
                    longitude=lon,
                    speed_kmh=speed_kmh,
                    heading_deg=heading_deg,
                    status=decision.recommended_status,
                    severity=decision.severity,
                    signal_bars=1 if in_deadzone else 0,
                    note=f"{decision.reason.value}:{dz_match.segment.name if dz_match.segment else 'corridor'}",
                )
                sms_encoded = encode_sms(packet)
                sms_septets = len(sms_encoded)

            check_call_res: Optional[CheckCallResult] = None
            if decision.trigger_check_call and not agent_resolved_fault:
                driver_reply = (
                    fault_cfg.driver_reply_tr if lang == "tr" else fault_cfg.driver_reply_en
                )
                check_call_res = self.check_call_agent.process_driver_response(
                    driver_reply,
                    current_eta_window=deadzone_entry_window,
                    vehicle_context={
                        "vehicle_id": vehicle_id,
                        "deadzone_name": dz_match.segment.name if dz_match.segment else None,
                        "reason": decision.reason.value,
                    },
                )
                agent_resolved_fault = True

            steps.append(
                ReplayStep(
                    step_index=int(idx),
                    trip_id=trip_id,
                    vehicle_id=vehicle_id,
                    timestamp=ts,
                    latitude=lat,
                    longitude=lon,
                    speed_kmh=speed_kmh,
                    heading_deg=heading_deg,
                    in_deadzone=in_deadzone,
                    deadzone_name=dz_match.segment.name if dz_match.segment else None,
                    distance_to_exit_km=dz_match.distance_to_exit_km,
                    elapsed_silence_min=round(elapsed_silence, 2),
                    is_connected=is_connected,
                    conformal_exit_window=deadzone_entry_window,
                    decision=decision,
                    sms_packet_encoded=sms_encoded,
                    sms_septets=sms_septets,
                    check_call_result=check_call_res,
                )
            )

        savings = summarize_check_call_savings(decisions)
        return ReplaySummary(
            trip_id=trip_id,
            vehicle_id=vehicle_id,
            total_steps=len(steps),
            deadzone_steps=sum(1 for s in steps if s.in_deadzone),
            sms_sent_count=sum(1 for s in steps if s.sms_packet_encoded is not None),
            check_calls_triggered=savings.corridor_guard_calls,
            savings_report=savings,
            steps=steps,
        )

    def _estimate_exit_window(
        self,
        *,
        remaining_km: float,
        speed_kmh: float,
        in_deadzone: bool,
        deadzone_length_km: float,
        grade_pct: float,
        weather_severity: float,
        timestamp: datetime,
    ) -> ETAWindow:
        if self.eta_predictor is not None and self.eta_predictor.calibration is not None:
            hour_rad = 2.0 * math.pi * (timestamp.hour + timestamp.minute / 60.0) / 24.0
            features = {
                "remaining_km": remaining_km,
                "rolling_speed_kmh": speed_kmh,
                "in_deadzone": 1.0 if in_deadzone else 0.0,
                "deadzone_length_km": deadzone_length_km,
                "grade_pct": grade_pct,
                "weather_severity": weather_severity,
                "hour_sin": math.sin(hour_rad),
                "hour_cos": math.cos(hour_rad),
                "is_weekend": 1.0 if timestamp.weekday() >= 5 else 0.0,
            }
            return self.eta_predictor.predict_exit_window(features, reference_time_utc=timestamp)
        return _physics_fallback_exit_window(
            distance_km=remaining_km,
            speed_kmh=speed_kmh,
            reference_time_utc=timestamp,
            in_deadzone=in_deadzone,
        )


def compute_cumulative_distance_km(df: pd.DataFrame) -> pd.Series:
    """Helper to compute cumulative Haversine distance along an ordered trajectory DataFrame."""
    if df.empty:
        return pd.Series(dtype=float)
    lats = df["latitude"].astype(float).to_numpy()
    lons = df["longitude"].astype(float).to_numpy()
    cum = [0.0]
    for idx in range(1, len(lats)):
        cum.append(cum[-1] + haversine_km(lats[idx - 1], lons[idx - 1], lats[idx], lons[idx]))
    return pd.Series(cum, index=df.index, dtype=float)
