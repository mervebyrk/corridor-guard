"""Anomaly decision engine: distinguish expected dead-zone silence from actionable delays.

Core product thesis:
- When a truck enters a known cellular dead zone and goes silent, CorridorGuard does NOT
  trigger a check-call as long as elapsed silence stays within the calibrated Conformal
  exit window.
- A check-call (and 160-byte SMS fallback if offline) is triggered ONLY when:
  1. Elapsed dead-zone silence exceeds the conformal exit upper bound (+ grace period),
  2. An unexpected prolonged stop occurs outside a planned rest/loading area,
  3. The truck deviates beyond the lateral corridor tolerance, or
  4. Signal drops unexpectedly outside any known dead zone beyond tolerance.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from corridor_guard.comms.sms_codec import AnomalySeverity, VehicleStatusCode
from corridor_guard.ml.conformal_eta import ETAWindow


class AnomalyReason(str, Enum):
    """Classification of current vehicle visibility and exception state."""

    NORMAL_CONNECTED = "normal_connected"
    EXPECTED_DEADZONE = "expected_deadzone"
    DEADZONE_EXIT_OVERDUE = "deadzone_exit_overdue"
    UNEXPECTED_STOP = "unexpected_stop"
    ROUTE_DEVIATION = "route_deviation"
    UNEXPECTED_SIGNAL_LOSS = "unexpected_signal_loss"


class AnomalyDetectorConfig(BaseModel):
    """Tunable operational thresholds for check-call triggering."""

    deadzone_grace_min: float = Field(
        3.0, ge=0.0, description="Grace minutes past conformal upper bound."
    )
    max_open_road_silence_min: float = Field(10.0, gt=0.0)
    unexpected_stop_speed_kmh: float = Field(3.0, ge=0.0)
    unexpected_stop_duration_min: float = Field(12.0, gt=0.0)
    max_corridor_deviation_km: float = Field(2.5, gt=0.0)
    naive_baseline_silence_min: float = Field(
        5.0,
        gt=0.0,
        description="Baseline dispatch rule that triggers a check-call whenever signal drops > N min.",
    )


class VehicleObservation(BaseModel):
    """Snapshot of vehicle state evaluated by the AnomalyDetector."""

    vehicle_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_connected: bool = True
    in_known_deadzone: bool = False
    deadzone_name: Optional[str] = None
    elapsed_silence_min: float = Field(0.0, ge=0.0)
    speed_kmh: float = Field(0.0, ge=0.0)
    stopped_duration_min: float = Field(0.0, ge=0.0)
    in_planned_stop_area: bool = False
    corridor_deviation_km: float = Field(0.0, ge=0.0)
    conformal_exit_window: Optional[ETAWindow] = None


class AnomalyDecision(BaseModel):
    """Actionable output emitted by the AnomalyDetector for control tower and driver device."""

    vehicle_id: str
    reason: AnomalyReason
    trigger_check_call: bool
    send_sms_fallback: bool
    suppressed_false_alarm: bool = False
    severity: AnomalySeverity
    recommended_status: VehicleStatusCode
    overdue_minutes: float = Field(0.0, ge=0.0)
    explanation_tr: str
    explanation_en: str


class CheckCallSavingsReport(BaseModel):
    """Comparison of CorridorGuard check-calls vs a naive silence-based dispatch baseline."""

    total_observations: int
    naive_baseline_calls: int
    corridor_guard_calls: int
    suppressed_calls: int
    suppression_rate_pct: float


class AnomalyDetector:
    """Deterministic decision engine governing check-call triggers and SMS fallback."""

    def __init__(self, config: Optional[AnomalyDetectorConfig] = None) -> None:
        self.config = config or AnomalyDetectorConfig()

    def evaluate(self, obs: VehicleObservation) -> AnomalyDecision:
        """Evaluate a vehicle observation and decide whether to suppress or trigger Check-Call."""
        # Priority 1: Severe route deviation (even if connected).
        if obs.corridor_deviation_km > self.config.max_corridor_deviation_km:
            return AnomalyDecision(
                vehicle_id=obs.vehicle_id,
                reason=AnomalyReason.ROUTE_DEVIATION,
                trigger_check_call=True,
                send_sms_fallback=not obs.is_connected,
                severity=AnomalySeverity.CRITICAL,
                recommended_status=VehicleStatusCode.ROUTE_DEVIATION,
                explanation_tr=(
                    f"Rota sapması tespit edildi ({obs.corridor_deviation_km:.1f} km > "
                    f"{self.config.max_corridor_deviation_km:.1f} km). AI Check-Call tetiklendi."
                ),
                explanation_en=(
                    f"Route deviation detected ({obs.corridor_deviation_km:.1f} km > "
                    f"{self.config.max_corridor_deviation_km:.1f} km). AI Check-Call triggered."
                ),
            )

        # Priority 2: Offline inside a known cellular dead zone.
        if not obs.is_connected and obs.in_known_deadzone:
            zone_label = obs.deadzone_name or "bilinen kör bölge"
            upper_bound = (
                obs.conformal_exit_window.upper_min
                if obs.conformal_exit_window is not None
                else self.config.max_open_road_silence_min
            )
            allowed_silence = upper_bound + self.config.deadzone_grace_min

            if obs.elapsed_silence_min <= allowed_silence:
                naive_would_call = obs.elapsed_silence_min >= self.config.naive_baseline_silence_min
                return AnomalyDecision(
                    vehicle_id=obs.vehicle_id,
                    reason=AnomalyReason.EXPECTED_DEADZONE,
                    trigger_check_call=False,
                    send_sms_fallback=False,
                    suppressed_false_alarm=naive_would_call,
                    severity=AnomalySeverity.ADVISORY,
                    recommended_status=VehicleStatusCode.DEAD_ZONE,
                    explanation_tr=(
                        f"Araç bilinen kör bölgede ({zone_label}); sessizlik {obs.elapsed_silence_min:.1f} dk "
                        f"<= kalibre çıkış üst sınırı {allowed_silence:.1f} dk. Şoför aranmadı."
                    ),
                    explanation_en=(
                        f"Vehicle inside known dead zone ({zone_label}); silence {obs.elapsed_silence_min:.1f} min "
                        f"<= calibrated exit upper bound {allowed_silence:.1f} min. Check-call suppressed."
                    ),
                )

            overdue = round(obs.elapsed_silence_min - allowed_silence, 2)
            return AnomalyDecision(
                vehicle_id=obs.vehicle_id,
                reason=AnomalyReason.DEADZONE_EXIT_OVERDUE,
                trigger_check_call=True,
                send_sms_fallback=True,
                severity=AnomalySeverity.CRITICAL,
                recommended_status=VehicleStatusCode.UNEXPECTED_STOP,
                overdue_minutes=overdue,
                explanation_tr=(
                    f"Kör bölge ({zone_label}) çıkış penceresi {overdue:.1f} dk aşıldı! "
                    "160-byte SMS fallback ve AI Check-Call tetiklendi."
                ),
                explanation_en=(
                    f"Dead-zone ({zone_label}) conformal exit window exceeded by {overdue:.1f} min! "
                    "160-byte SMS fallback and AI Check-Call triggered."
                ),
            )

        # Priority 3: Offline outside any known dead zone.
        if not obs.is_connected and not obs.in_known_deadzone:
            if obs.elapsed_silence_min > self.config.max_open_road_silence_min:
                overdue = round(obs.elapsed_silence_min - self.config.max_open_road_silence_min, 2)
                return AnomalyDecision(
                    vehicle_id=obs.vehicle_id,
                    reason=AnomalyReason.UNEXPECTED_SIGNAL_LOSS,
                    trigger_check_call=True,
                    send_sms_fallback=True,
                    severity=AnomalySeverity.WARNING,
                    recommended_status=VehicleStatusCode.DEAD_ZONE,
                    overdue_minutes=overdue,
                    explanation_tr=(
                        f"Kör bölge dışında beklenmedik bağlantı kaybı ({obs.elapsed_silence_min:.1f} dk). "
                        "SMS fallback ve AI Check-Call tetiklendi."
                    ),
                    explanation_en=(
                        f"Unexpected signal loss outside known dead zones ({obs.elapsed_silence_min:.1f} min). "
                        "SMS fallback and AI Check-Call triggered."
                    ),
                )
            return AnomalyDecision(
                vehicle_id=obs.vehicle_id,
                reason=AnomalyReason.NORMAL_CONNECTED,
                trigger_check_call=False,
                send_sms_fallback=False,
                severity=AnomalySeverity.NONE,
                recommended_status=VehicleStatusCode.NORMAL,
                explanation_tr="Kısa süreli sinyal dalgalanması; eşik altında, izleniyor.",
                explanation_en="Brief signal fluctuation below threshold; monitoring.",
            )

        # Priority 4: Unexpected prolonged stop while connected (outside planned rest/loading).
        if (
            obs.speed_kmh <= self.config.unexpected_stop_speed_kmh
            and obs.stopped_duration_min >= self.config.unexpected_stop_duration_min
            and not obs.in_planned_stop_area
        ):
            return AnomalyDecision(
                vehicle_id=obs.vehicle_id,
                reason=AnomalyReason.UNEXPECTED_STOP,
                trigger_check_call=True,
                send_sms_fallback=False,
                severity=AnomalySeverity.WARNING,
                recommended_status=VehicleStatusCode.UNEXPECTED_STOP,
                overdue_minutes=round(
                    obs.stopped_duration_min - self.config.unexpected_stop_duration_min, 2
                ),
                explanation_tr=(
                    f"Plan dışı duruş tespit edildi ({obs.stopped_duration_min:.1f} dk, "
                    f"hız {obs.speed_kmh:.1f} km/s). AI Check-Call tetiklendi."
                ),
                explanation_en=(
                    f"Unexpected stop detected ({obs.stopped_duration_min:.1f} min, "
                    f"speed {obs.speed_kmh:.1f} km/h). AI Check-Call triggered."
                ),
            )

        return AnomalyDecision(
            vehicle_id=obs.vehicle_id,
            reason=AnomalyReason.NORMAL_CONNECTED,
            trigger_check_call=False,
            send_sms_fallback=False,
            severity=AnomalySeverity.NONE,
            recommended_status=VehicleStatusCode.NORMAL,
            explanation_tr="Araç kapsama alanında ve normal seyirde.",
            explanation_en="Vehicle connected and operating normally.",
        )


def summarize_check_call_savings(
    decisions: Sequence[AnomalyDecision],
) -> CheckCallSavingsReport:
    """Compute how many unnecessary check-calls CorridorGuard suppressed vs a naive baseline."""
    total = len(decisions)
    cg_calls = sum(1 for d in decisions if d.trigger_check_call)
    suppressed = sum(1 for d in decisions if d.suppressed_false_alarm)
    naive_calls = cg_calls + suppressed
    rate = round((suppressed / naive_calls) * 100.0, 2) if naive_calls > 0 else 0.0
    return CheckCallSavingsReport(
        total_observations=total,
        naive_baseline_calls=naive_calls,
        corridor_guard_calls=cg_calls,
        suppressed_calls=suppressed,
        suppression_rate_pct=rate,
    )
