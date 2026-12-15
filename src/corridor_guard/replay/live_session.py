"""Live interactive corridor simulation state, hazard routing, and dispatch reporting.

Powers the end-to-end Driver Navigation HUD + Coordination Center experience where users
inject live road hazards (accidents, snow/ice storms, cellular outages, breakdowns, route
deviations) at any kilometer along the highway and immediately observe:
- Proactive warnings delivered to BOTH the driver (visual + TTS voice) and coordination team
- Calibrated Conformal ETA updates and check-call suppression vs. emergency triggers
- Offline 160-byte GSM-7 SMS generation & decoding when 4G connectivity is absent
- Downloadable operational dispatch reports (Markdown / JSON)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from corridor_guard.comms.sms_codec import (
    AnomalySeverity,
    TelemetrySMSPacket,
    VehicleStatusCode,
    decode_sms,
    encode_sms,
)
from corridor_guard.corridor.deadzone_map import DeadZoneMap
from corridor_guard.corridor.weather import WeatherSnapshot
from corridor_guard.ml.anomaly import AnomalyDecision, AnomalyDetector, VehicleObservation
from corridor_guard.ml.conformal_eta import ConformalETAPredictor, ETAWindow

HazardKind = Literal[
    "accident",
    "severe_weather",
    "signal_outage",
    "breakdown",
    "route_deviation",
    "deadzone_delay",
]


class LiveHazard(BaseModel):
    """A road/vehicle event injected live by the operator or detected on the corridor."""

    hazard_id: str
    kind: HazardKind
    title_tr: str
    title_en: str
    corridor_km: float = Field(..., ge=0.0)
    radius_km: float = Field(12.0, gt=0.0)
    latitude: float
    longitude: float
    severity: Literal["medium", "high", "critical"] = "high"
    extra_silence_min: float = Field(0.0, ge=0.0)
    extra_delay_min: float = Field(0.0, ge=0.0)
    deviation_km: float = Field(0.0, ge=0.0)
    weather_severity_override: float = Field(0.0, ge=0.0, le=1.0)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DualNotification(BaseModel):
    """Alert routed simultaneously to Driver Navigation HUD and/or Coordination Center."""

    category: Literal["weather", "accident", "deadzone", "vehicle", "comms", "ai_check_call"]
    level: Literal["info", "warning", "critical"]
    audience: Literal["both", "driver", "dispatch"] = "both"
    corridor_km: float
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    message_tr: str
    message_en: str
    voice_prompt_tr: Optional[str] = None
    voice_prompt_en: Optional[str] = None


class LiveFrameEvaluation(BaseModel):
    """Complete live state at the truck's current kilometer for Driver HUD and Dispatch Tower."""

    step_index: int
    corridor_km: float
    total_km: float
    remaining_km: float
    latitude: float
    longitude: float
    elevation_m: float
    grade_pct: float
    effective_speed_kmh: float
    speed_limit_kmh: float
    next_landmark: str
    upcoming_deadzone_name: Optional[str] = None
    upcoming_deadzone_in_km: Optional[float] = None
    is_connected: bool
    in_deadzone: bool
    deadzone_name: Optional[str] = None
    elapsed_silence_min: float
    weather_severity: float
    weather_summary_tr: str
    weather_summary_en: str
    eta_window: ETAWindow
    decision: AnomalyDecision
    sms_encoded: Optional[str] = None
    sms_decoded_summary: Optional[str] = None
    notifications: list[DualNotification] = Field(default_factory=list)
    active_hazards: list[LiveHazard] = Field(default_factory=list)


O4_LANDMARKS: tuple[tuple[float, str], ...] = (
    (0.0, "İstanbul (TEM / Kurtköy)"),
    (55.0, "Gebze – İzmit Doğu"),
    (115.0, "Sakarya / Hendek"),
    (175.0, "Düzce – Kaynaşlı"),
    (215.0, "Bolu Dağı Tüneli"),
    (255.0, "Bolu Doğu"),
    (305.0, "Gerede Ayrımı"),
    (355.0, "Kızılcahamam / Kazan"),
    (409.5, "Ankara (Akıncı Gişeleri)"),
)


def nearest_next_landmark(corridor_km: float) -> str:
    """Return the next named highway landmark ahead of current corridor_km."""
    for lm_km, name in O4_LANDMARKS:
        if lm_km >= corridor_km + 2.0:
            return f"{name} ({lm_km - corridor_km:.0f} km)"
    return "Ankara Varış Noktası"


def evaluate_live_frame(
    *,
    trip_df: pd.DataFrame,
    step_index: int,
    deadzone_map: DeadZoneMap,
    hazards: Sequence[LiveHazard],
    eta_predictor: Optional[ConformalETAPredictor] = None,
    anomaly_detector: Optional[AnomalyDetector] = None,
    weather_snapshot: Optional[WeatherSnapshot] = None,
    elapsed_deadzone_min: float = 0.0,
) -> LiveFrameEvaluation:
    """Evaluate truck navigation, weather, hazards, Conformal ETA, anomaly & SMS at a live step."""
    detector = anomaly_detector or AnomalyDetector()
    idx = max(0, min(len(trip_df) - 1, step_index))
    row = trip_df.iloc[idx]

    lat = float(row["latitude"])
    lon = float(row["longitude"])
    corridor_km = float(row.get("corridor_km", idx))
    total_km = (
        float(trip_df["corridor_km"].iloc[-1])
        if "corridor_km" in trip_df.columns
        else float(len(trip_df))
    )
    remaining_km = max(0.0, total_km - corridor_km)
    base_speed = float(row.get("speed_kmh", 74.0) or 74.0)
    elev_m = float(row.get("elevation_m", 0.0) or 0.0)
    grade_pct = float(row.get("grade_pct", 0.0) or 0.0)
    vehicle_id = str(row.get("vehicle_id", "34CG001"))
    now_utc = datetime.now(timezone.utc)

    dz_match = deadzone_map.lookup(lat, lon)
    upcoming_dz = deadzone_map.upcoming_deadzones(corridor_km, lookahead_km=60.0)
    next_dz = next((z for z in upcoming_dz if z.start_km > corridor_km), None)

    # Determine active and approaching user-injected hazards
    active_hazards: list[LiveHazard] = []
    approaching_hazards: list[LiveHazard] = []
    for hz in hazards:
        dist_ahead = hz.corridor_km - corridor_km
        if abs(dist_ahead) <= hz.radius_km:
            active_hazards.append(hz)
        elif 0.0 < dist_ahead <= 45.0:
            approaching_hazards.append(hz)

    manual_outage = any(h.kind in ("signal_outage", "deadzone_delay") for h in active_hazards)
    has_accident = any(h.kind == "accident" for h in active_hazards)
    has_breakdown = any(h.kind == "breakdown" for h in active_hazards)
    has_weather_hz = any(h.kind == "severe_weather" for h in active_hazards)
    deviation_km = max((h.deviation_km for h in active_hazards), default=0.0)
    extra_silence = sum(h.extra_silence_min for h in active_hazards)
    extra_delay = sum(h.extra_delay_min for h in active_hazards)

    in_deadzone = dz_match.in_deadzone or manual_outage
    is_connected = not in_deadzone
    dz_name = (
        dz_match.segment.name
        if dz_match.segment is not None
        else ("Manuel Kör Bölge / Sinyal Kesintisi" if manual_outage else None)
    )
    silence_min = (elapsed_deadzone_min if in_deadzone else 0.0) + extra_silence

    # Weather synthesis (real Open-Meteo snapshot + any active severe weather injection)
    base_wx_sev = (
        weather_snapshot.severity_score
        if weather_snapshot is not None
        else float(row.get("weather_severity", 0.0) or 0.0)
    )
    injected_wx_sev = max((h.weather_severity_override for h in active_hazards), default=0.0)
    weather_sev = max(base_wx_sev, injected_wx_sev)

    if has_weather_hz or weather_sev >= 0.65:
        wx_tr = "❄️ Yoğun Kar / Buzlanma & Tipi Riski (Görüş düşük, zincir/hız uyarısı)"
        wx_en = "❄️ Heavy Snow / Black-Ice & Blizzard Risk (Low visibility, reduce speed)"
    elif weather_snapshot is not None:
        flags_txt = (
            ", ".join(weather_snapshot.hazard_flags)
            if weather_snapshot.hazard_flags
            else "Açık / Normal"
        )
        wx_tr = (
            f"🌡️ {weather_snapshot.temperature_c:.1f}°C • Rüzgâr {weather_snapshot.wind_speed_kmh:.0f} km/s • "
            f"Yağış {weather_snapshot.precipitation_mm:.1f} mm ({flags_txt})"
        )
        wx_en = (
            f"🌡️ {weather_snapshot.temperature_c:.1f}°C • Wind {weather_snapshot.wind_speed_kmh:.0f} km/h • "
            f"Precip {weather_snapshot.precipitation_mm:.1f} mm ({flags_txt})"
        )
    else:
        wx_tr = "🌤️ Açık / Sürüşe Uygun (Open-Meteo Koridor Tahmini)"
        wx_en = "🌤️ Clear / Normal Driving Conditions (Open-Meteo Corridor Forecast)"

    # Speed limit and effective truck speed
    speed_limit = 80.0
    if dz_match.segment and dz_match.segment.has_tunnel:
        speed_limit = 70.0
    if weather_sev >= 0.6:
        speed_limit = min(speed_limit, 50.0)

    if has_breakdown or has_accident:
        eff_speed = 0.0
    elif has_weather_hz:
        eff_speed = min(base_speed, 45.0)
    else:
        eff_speed = min(base_speed, speed_limit)

    # Calibrated Conformal ETA:
    # - Open road (or long >=25 km horizon): full TUM DT-CARGO CatBoost + Mondrian Conformal window
    # - Short local dead-zone / tunnel exit (<25 km): proportional conformal margin around physical
    #   transit time so a 2 km tunnel shows a realistic 2-8 min exit window instead of a 100 km tour margin.
    horizon_km = (
        dz_match.segment.length_km
        if (in_deadzone and dz_match.segment is not None)
        else (12.0 if manual_outage else max(5.0, remaining_km))
    )
    ref_speed = max(35.0, eff_speed if eff_speed > 10 else base_speed)
    if (
        eta_predictor is not None
        and eta_predictor.calibration is not None
        and not (in_deadzone and horizon_km < 25.0)
    ):
        hr_rad = 2.0 * math.pi * (now_utc.hour + now_utc.minute / 60.0) / 24.0
        eta_window = eta_predictor.predict_exit_window(
            {
                "remaining_km": horizon_km,
                "rolling_speed_kmh": ref_speed,
                "in_deadzone": 1.0 if in_deadzone else 0.0,
                "deadzone_length_km": horizon_km if in_deadzone else 0.0,
                "grade_pct": grade_pct,
                "weather_severity": weather_sev,
                "hour_sin": math.sin(hr_rad),
                "hour_cos": math.cos(hr_rad),
                "is_weekend": 1.0 if now_utc.weekday() >= 5 else 0.0,
            },
            reference_time_utc=now_utc,
        )
    else:
        pt = round((horizon_km / ref_speed) * 60.0, 1)
        # Scale calibrated dead-zone quantile (~44 min per ~80 km tour) to short segment length
        q_high_scaled = max(4.5, round(44.0 * (horizon_km / 65.0) + weather_sev * 5.0, 1))
        lo = max(1.0, round(pt * 0.8, 1))
        hi = round(pt + q_high_scaled, 1)
        eta_window = ETAWindow(
            point_estimate_min=pt,
            lower_min=lo,
            upper_min=hi,
            confidence_level=0.95,
            regime="dead_zone" if in_deadzone else "open_road",
            reference_time_utc=now_utc,
            earliest_eta_utc=now_utc + timedelta(minutes=lo),
            expected_eta_utc=now_utc + timedelta(minutes=pt),
            latest_eta_utc=now_utc + timedelta(minutes=hi),
        )

    baseline_eta_window = eta_window
    if extra_delay > 0:
        eta_window = ETAWindow(
            point_estimate_min=round(eta_window.point_estimate_min + extra_delay, 1),
            lower_min=round(eta_window.lower_min + extra_delay * 0.8, 1),
            upper_min=round(eta_window.upper_min + extra_delay * 1.25, 1),
            confidence_level=eta_window.confidence_level,
            regime=eta_window.regime,
            reference_time_utc=now_utc,
            earliest_eta_utc=now_utc + timedelta(minutes=eta_window.lower_min + extra_delay * 0.8),
            expected_eta_utc=now_utc
            + timedelta(minutes=eta_window.point_estimate_min + extra_delay),
            latest_eta_utc=now_utc + timedelta(minutes=eta_window.upper_min + extra_delay * 1.25),
        )

    stopped_min = 18.0 if (has_breakdown or has_accident) else 0.0
    obs = VehicleObservation(
        vehicle_id=vehicle_id,
        timestamp=now_utc,
        is_connected=is_connected,
        in_known_deadzone=in_deadzone,
        deadzone_name=dz_name,
        elapsed_silence_min=round(silence_min, 1),
        speed_kmh=eff_speed,
        stopped_duration_min=stopped_min,
        corridor_deviation_km=deviation_km,
        conformal_exit_window=baseline_eta_window if in_deadzone else None,
    )
    decision = detector.evaluate(obs)

    # Encode 160-byte GSM-7 SMS fallback whenever offline + anomaly (or breakdown/accident offline)
    sms_encoded: Optional[str] = None
    sms_decoded_summary: Optional[str] = None
    if decision.send_sms_fallback or (not is_connected and (has_accident or has_breakdown)):
        status_code = (
            VehicleStatusCode.ACCIDENT
            if has_accident
            else (VehicleStatusCode.BREAKDOWN if has_breakdown else decision.recommended_status)
        )
        pkt = TelemetrySMSPacket(
            vehicle_id=vehicle_id,
            timestamp=now_utc,
            latitude=lat,
            longitude=lon,
            speed_kmh=eff_speed,
            heading_deg=float(row.get("heading_deg", 95.0) or 95.0) % 360.0,
            status=status_code,
            severity=AnomalySeverity.CRITICAL
            if (has_accident or has_breakdown)
            else decision.severity,
            signal_bars=1,
            battery_pct=84,
            note=f"{status_code.value} km{corridor_km:.0f} {dz_name or 'O-4'}",
        )
        sms_encoded = encode_sms(pkt)
        dec = decode_sms(sms_encoded)
        sms_decoded_summary = (
            f"Çözülen SMS: {dec.vehicle_id} | Durum={dec.status.value} | "
            f"Konum=({dec.latitude:.4f}, {dec.longitude:.4f}) | Hız={dec.speed_kmh:.0f} km/s | Not='{dec.note}'"
        )

    # Build dual-audience notifications (Driver Navigation HUD + Coordination Center)
    notifications: list[DualNotification] = []

    if weather_sev >= 0.45:
        notifications.append(
            DualNotification(
                category="weather",
                level="critical" if weather_sev >= 0.65 else "warning",
                audience="both",
                corridor_km=corridor_km,
                message_tr=f"Hava Uyarısı (km {corridor_km:.0f}): {wx_tr}. Güvenli hız sınırı {speed_limit:.0f} km/s.",
                message_en=f"Weather Alert (km {corridor_km:.0f}): {wx_en}. Safe speed limit {speed_limit:.0f} km/h.",
                voice_prompt_tr=f"Dikkat! Önünüzde olumsuz hava ve buzlanma riski var. Lütfen hızınızı {int(speed_limit)} kilometreye düşürün.",
                voice_prompt_en=f"Caution! Severe weather and ice risk ahead. Reduce speed to {int(speed_limit)} kilometers per hour.",
            )
        )

    for hz in approaching_hazards:
        dist_km = hz.corridor_km - corridor_km
        notifications.append(
            DualNotification(
                category="accident" if hz.kind == "accident" else "weather",
                level="warning",
                audience="both",
                corridor_km=hz.corridor_km,
                message_tr=f"İleride Olay ({dist_km:.0f} km sonra): {hz.title_tr}. Alternatif hız/rota hazırlığı önerilir.",
                message_en=f"Upcoming Incident ({dist_km:.0f} km ahead): {hz.title_en}. Prepare speed/route adjustment.",
                voice_prompt_tr=f"Uyarı! {int(dist_km)} kilometre ileride {hz.title_tr} bildirimi var. Dikkatli ilerleyin.",
                voice_prompt_en=f"Warning! {hz.title_en} reported {int(dist_km)} kilometers ahead.",
            )
        )

    for hz in active_hazards:
        notifications.append(
            DualNotification(
                category="accident"
                if hz.kind == "accident"
                else ("weather" if hz.kind == "severe_weather" else "vehicle"),
                level="critical" if hz.severity == "critical" else "warning",
                audience="both",
                corridor_km=corridor_km,
                message_tr=f"Aktif Olay (km {corridor_km:.0f}): {hz.title_tr}. Koordinasyon ekibi bilgilendirildi.",
                message_en=f"Active Event (km {corridor_km:.0f}): {hz.title_en}. Coordination team notified.",
                voice_prompt_tr=f"Acil durum: {hz.title_tr} tespit edildi. Koordinasyon merkezine bilgi iletildi. Güvenliyseniz sesli yanıt verin.",
                voice_prompt_en=f"Alert: {hz.title_en} detected. Dispatch has been notified. Please send a voice update when safe.",
            )
        )

    if next_dz is not None and (next_dz.start_km - corridor_km) <= 25.0 and not in_deadzone:
        dist_dz = next_dz.start_km - corridor_km
        notifications.append(
            DualNotification(
                category="deadzone",
                level="info",
                audience="both",
                corridor_km=next_dz.start_km,
                message_tr=(
                    f"Kör Bölge Yaklaşıyor ({dist_dz:.0f} km sonra): {next_dz.name} ({next_dz.length_km:.1f} km). "
                    "Çevrimdışı harita önbelleklendi; 160-byte SMS yedek kanalı hazır."
                ),
                message_en=(
                    f"Dead Zone Ahead ({dist_dz:.0f} km): {next_dz.name} ({next_dz.length_km:.1f} km). "
                    "Offline corridor cached; 160-byte SMS fallback armed."
                ),
                voice_prompt_tr=f"Bilgilendirme: {int(dist_dz)} kilometre sonra {next_dz.length_km:.0f} kilometrelik kör bölgeye gireceksiniz. İnternet kesilirse sesli veya tek tuşla SMS gönderebilirsiniz.",
                voice_prompt_en=f"Info: Entering a {next_dz.length_km:.0f} kilometer dead zone in {int(dist_dz)} kilometers. Offline SMS fallback is armed.",
            )
        )

    if sms_encoded is not None:
        notifications.append(
            DualNotification(
                category="comms",
                level="critical",
                audience="dispatch",
                corridor_km=corridor_km,
                message_tr=f"📡 160-Byte GSM-7 SMS Ulaştı ({len(sms_encoded)} karakter, CRC-8 doğrulandı): {sms_decoded_summary}",
                message_en=f"📡 160-Byte GSM-7 SMS Received ({len(sms_encoded)} septets, CRC-8 OK): {sms_decoded_summary}",
            )
        )

    return LiveFrameEvaluation(
        step_index=idx,
        corridor_km=round(corridor_km, 1),
        total_km=round(total_km, 1),
        remaining_km=round(remaining_km, 1),
        latitude=lat,
        longitude=lon,
        elevation_m=round(elev_m, 0),
        grade_pct=round(grade_pct, 1),
        effective_speed_kmh=round(eff_speed, 1),
        speed_limit_kmh=speed_limit,
        next_landmark=nearest_next_landmark(corridor_km),
        upcoming_deadzone_name=next_dz.name if next_dz else None,
        upcoming_deadzone_in_km=round(next_dz.start_km - corridor_km, 1) if next_dz else None,
        is_connected=is_connected,
        in_deadzone=in_deadzone,
        deadzone_name=dz_name,
        elapsed_silence_min=round(silence_min, 1),
        weather_severity=round(weather_sev, 2),
        weather_summary_tr=wx_tr,
        weather_summary_en=wx_en,
        eta_window=eta_window,
        decision=decision,
        sms_encoded=sms_encoded,
        sms_decoded_summary=sms_decoded_summary,
        notifications=notifications,
        active_hazards=active_hazards,
    )


def generate_dispatch_report_markdown(
    *,
    vehicle_id: str,
    corridor_name: str,
    frame: LiveFrameEvaluation,
    event_log: Sequence[dict[str, str]],
    avoided_calls: int,
    triggered_calls: int,
    sms_history: Sequence[str],
    customer_messages: Sequence[str],
    lang: str = "tr",
) -> str:
    """Generate a clean, downloadable Markdown operational report for the coordination team."""
    ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if lang == "tr":
        lines = [
            f"# CorridorGuard Operasyon & Sefer Raporu — {vehicle_id}",
            f"- **Rapor Zamanı:** {ts_str}",
            f"- **Koridor:** {corridor_name}",
            f"- **Anlık Konum:** km {frame.corridor_km:.1f} / {frame.total_km:.1f} (Kalan: {frame.remaining_km:.1f} km)",
            f"- **Bağlantı Durumu:** {'4G Aktif' if frame.is_connected else f'Kör Bölge ({frame.deadzone_name})'}",
            f"- **Hava Durumu:** {frame.weather_summary_tr}",
            f"- **Kalibre Conformal ETA Penceresi (%95 güven):** {frame.eta_window.lower_min:.0f}–{frame.eta_window.upper_min:.0f} dk",
            f"- **Check-Call Performansı:** {avoided_calls} gereksiz arama önlendi | {triggered_calls} gerçek anomali tetiklendi",
            f"- **Gönderilen 160-Byte SMS Sayısı:** {len(sms_history)}",
            "",
            "## Müşteri Bilgilendirme Mesajları",
        ]
        if customer_messages:
            lines.extend(f"- {m}" for m in customer_messages)
        else:
            lines.append("- Henüz gecikme kaynaklı müşteri bilgilendirmesi gerekmedi.")
        lines.append("")
        lines.append("## 160-Byte GSM-7 SMS Kayıtları")
        if sms_history:
            lines.extend(f"- `{s}` ({len(s)}/160 karakter)" for s in sms_history)
        else:
            lines.append("- Acil durum SMS’i gerekmedi.")
        lines.append("")
        lines.append("## Kronolojik Olay Günlüğü")
        if event_log:
            for item in event_log:
                lines.append(
                    f"- **[{item['time']}] km {item['km']} — {item['source']}:** {item['message']}"
                )
        else:
            lines.append("- Kayıtlı olay yok.")
        return "\n".join(lines) + "\n"

    lines = [
        f"# CorridorGuard Operational Dispatch Report — {vehicle_id}",
        f"- **Generated:** {ts_str}",
        f"- **Corridor:** {corridor_name}",
        f"- **Position:** km {frame.corridor_km:.1f} / {frame.total_km:.1f} ({frame.remaining_km:.1f} km remaining)",
        f"- **Connectivity:** {'4G Online' if frame.is_connected else f'Dead Zone ({frame.deadzone_name})'}",
        f"- **Weather:** {frame.weather_summary_en}",
        f"- **Calibrated Conformal ETA (95% confidence):** {frame.eta_window.lower_min:.0f}–{frame.eta_window.upper_min:.0f} min",
        f"- **Check-Call ROI:** {avoided_calls} false calls suppressed | {triggered_calls} real alerts triggered",
        f"- **160-Byte SMS Sent:** {len(sms_history)}",
        "",
        "## Customer Notifications",
    ]
    lines.extend(f"- {m}" for m in customer_messages) if customer_messages else lines.append(
        "- None required."
    )
    lines.append("")
    lines.append("## 160-Byte GSM-7 SMS Log")
    lines.extend(
        f"- `{s}` ({len(s)}/160 septets)" for s in sms_history
    ) if sms_history else lines.append("- None sent.")
    lines.append("")
    lines.append("## Chronological Event Log")
    for item in event_log:
        lines.append(
            f"- **[{item['time']}] km {item['km']} — {item['source']}:** {item['message']}"
        )
    return "\n".join(lines) + "\n"
