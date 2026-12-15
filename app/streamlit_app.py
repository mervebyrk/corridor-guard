"""CorridorGuard — User-Centric Driver Tablet & Fleet Coordination Simulator.

Designed for first-time non-technical logistics users as well as engineers:
- Clear onboarding header + 3 one-click realistic scenarios (no guesswork)
- Visual Istanbul -> Bolu -> Ankara highway milestone progress bar
- Human-language HUD (hours/minutes formatting, clear Dead-Zone Exit vs Ankara ETA labels)
- Smooth @st.fragment live playback (zero full-page/sidebar flicker)
- Geographic Carto basemap with stable regional camera, camera-follow toggle, and visual legend
- Distinct bordered Driver Tablet vs Coordination Desk cards, 1-click preset reports,
  plain-Turkish decoded SMS view, active sidebar hazard chips, and localized secondary pages.
"""

from __future__ import annotations

import html
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from corridor_guard.adapters.csv_telematics import CSVTelematicsAdapter
from corridor_guard.agent.check_call_agent import CheckCallAgent, CheckCallResult
from corridor_guard.agent.providers import ProviderConfig, load_local_env
from corridor_guard.comms.sms_codec import (
    MAX_SMS_SEPTETS,
    AnomalySeverity,
    SMSCodecError,
    TelemetrySMSPacket,
    VehicleStatusCode,
    decode_sms,
    encode_sms,
)
from corridor_guard.corridor.deadzone_map import DeadZoneMap
from corridor_guard.corridor.weather import OpenMeteoClient, WeatherSnapshot
from corridor_guard.ml.anomaly import AnomalyReason
from corridor_guard.ml.conformal_eta import ConformalETAPredictor
from corridor_guard.replay.engine import ReplayEngine
from corridor_guard.replay.live_session import (
    LiveFrameEvaluation,
    LiveHazard,
    evaluate_live_frame,
    generate_dispatch_report_markdown,
)
from corridor_guard.replay.showcase import (
    ShowcaseScenario,
    ShowcaseStep,
    build_showcase_scenarios,
    evaluate_showcase_ai_step,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

CORRIDOR_PARQUET = DATA_DIR / "ist_bolu_ank_corridor.parquet"
DEADZONES_PARQUET = DATA_DIR / "deadzones_tr.parquet"
REPLAY_TRIP_PARQUET = DATA_DIR / "sample_replay_trip.parquet"
ETA_MODEL_PATH = ARTIFACTS_DIR / "eta_model.cbm"
CONFORMAL_CALIB_PATH = ARTIFACTS_DIR / "conformal_calib.json"
EVAL_METRICS_PATH = ARTIFACTS_DIR / "eval_metrics.json"

CARTO_VOYAGER_STYLE = "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json"

STATUS_LABELS_TR: dict[str, str] = {
    "OK": "OK — Normal Seyir",
    "DZ": "DZ — Kör Bölge (4G Yok)",
    "ST": "ST — Beklenmedik Duruş",
    "DV": "DV — Rota Sapması",
    "AC": "AC — Trafik Kazası",
    "BD": "BD — Araç Arızası",
    "WX": "WX — Hava Muhalefeti",
    "BR": "BR — Planlı Mola",
    "LD": "LD — Yükleme / Boşaltma",
    "EM": "EM — Acil Durum",
}

SEVERITY_LABELS_TR: dict[int, str] = {
    0: "0 — Normal (Bilgi)",
    1: "1 — Düşük (Tavsiye)",
    2: "2 — Orta (Uyarı)",
    3: "3 — Yüksek (Kritik)",
}

EVENT_TYPE_BADGES_TR: dict[str, str] = {
    "trafik": "🚧 Trafik / Kaza",
    "ariza": "🔧 Araç Arızası",
    "hava": "❄️ Hava Muhalefeti",
    "mola": "☕ Sürüş Molası",
    "yukleme": "📦 Yükleme / Rampa",
    "diger": "ℹ️ Operasyonel Bildirim",
}

EVENT_TYPE_BADGES_EN: dict[str, str] = {
    "trafik": "🚧 Traffic / Accident",
    "ariza": "🔧 Mechanical Breakdown",
    "hava": "❄️ Severe Weather",
    "mola": "☕ Rest Break",
    "yukleme": "📦 Loading / Dock",
    "diger": "ℹ️ Operational Update",
}

SAMPLE_ARVENTO_CSV = """Plaka;Tarih/Saat;Enlem;Boylam;Hız;Yön;Kilometre;Durum
34 CG 001;2025-12-10 08:00:00;40,73510;31,41000;76,0;95;120100,0;Hareketli
34 CG 001;2025-12-10 08:06:00;40,73680;31,46500;68,0;94;120107,2;Hareketli
34 CG 001;2025-12-10 08:12:00;40,73920;31,52000;64,5;93;120113,8;Hareketli
34 CG 001;2025-12-10 08:18:00;40,74200;31,58500;66,0;95;120120,4;Hareketli
34 CG 001;2025-12-10 08:24:00;40,74550;31,66000;78,0;92;120128,1;Hareketli
"""

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.1rem !important;
    padding-bottom: 2rem !important;
    max-width: 1400px !important;
}
/* Top Hero Header */
.cg-hero {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
}
.cg-hero-title {
    font-size: 1.45rem;
    font-weight: 800;
    color: #0f172a;
    margin: 0;
    letter-spacing: -0.02em;
}
.cg-hero-sub {
    font-size: 0.88rem;
    color: #475569;
    margin: 2px 0 0 0;
}
/* Highway Milestone Progress Bar */
.cg-route-box {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 10px 16px 12px 16px;
    margin-bottom: 12px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.cg-route-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.80rem;
    color: #475569;
    margin-bottom: 6px;
    font-weight: 600;
}
.cg-progress-track {
    position: relative;
    height: 8px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 7px;
}
.cg-progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #10b981 0%, #2563eb 100%);
    border-radius: 999px;
    transition: width 0.35s ease;
}
.cg-stops {
    display: flex;
    justify-content: space-between;
    font-size: 0.74rem;
    color: #64748b;
}
.cg-stop-done {
    color: #0f172a;
    font-weight: 600;
}
/* Responsive Unified Telemetry Strip */
.cg-hud-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 14px;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 12px;
    color: #f8fafc;
}
.cg-hud-item {
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
}
.cg-hud-label {
    font-size: 0.70rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #94a3b8;
    font-weight: 700;
}
.cg-hud-value {
    font-size: 1.04rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.25;
}
.cg-hud-sub {
    font-size: 0.76rem;
    color: #cbd5e1;
    line-height: 1.3;
}
/* High-contrast status pills inside dark HUD */
.cg-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
}
.cg-pill-ok { background: rgba(16, 185, 129, 0.22); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.45); }
.cg-pill-warn { background: rgba(245, 158, 11, 0.22); color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.45); }
.cg-pill-err { background: rgba(239, 68, 68, 0.25); color: #fca5a5; border: 1px solid rgba(248, 113, 113, 0.5); }

/* Map Legend Strip */
.cg-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 7px 14px;
    margin-top: 6px;
    margin-bottom: 14px;
    font-size: 0.78rem;
    color: #334155;
}
.cg-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
}
/* Role Header Badges */
.cg-role-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid #e2e8f0;
}
.cg-role-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #0f172a;
}
.cg-role-badge {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
}
/* High-Contrast Alert Strips (WCAG AAA legible on light theme) */
.cg-alert-strip {
    border-radius: 10px;
    padding: 11px 14px;
    margin-bottom: 12px;
    font-size: 0.88rem;
    line-height: 1.45;
}
.cg-alert-ok { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; border-left: 4px solid #10b981; }
.cg-alert-warn { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; border-left: 4px solid #f59e0b; }
.cg-alert-err { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; border-left: 4px solid #ef4444; }
.cg-alert-info { background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; border-left: 4px solid #3b82f6; }

/* Cards & SMS Box */
.cg-card {
    background: #f8fafc;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 12px;
}
.cg-card-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 6px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
}
.cg-muted {
    font-size: 0.81rem;
    color: #475569;
}
.cg-sms-decoded {
    background: #f0f9ff;
    color: #0c4a6e;
    border: 1px solid #bae6fd;
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 0.82rem;
    margin-top: 8px;
}
.cg-sms-box {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.76rem;
    background: #0f172a;
    color: #38bdf8;
    border-radius: 8px;
    padding: 8px 10px;
    word-break: break-all;
    margin-top: 6px;
}
/* Guided Showcase Story Theatre */
.cg-stage {
    background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    border: 2px solid #2563eb;
    border-radius: 14px;
    padding: 14px 18px;
    margin-top: 6px;
    margin-bottom: 14px;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.08);
}
.cg-stepper {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
}
.cg-step-pill {
    font-size: 0.76rem;
    font-weight: 700;
    padding: 4px 11px;
    border-radius: 999px;
    background: #e2e8f0;
    color: #475569;
}
.cg-step-done {
    background: #dcfce7;
    color: #166534;
    border: 1px solid #86efac;
}
.cg-step-active {
    background: #2563eb;
    color: #ffffff;
    box-shadow: 0 2px 6px rgba(37, 99, 235, 0.35);
}
.cg-stage-headline {
    font-size: 1.02rem;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 10px;
}
.cg-actors-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
    margin-bottom: 6px;
}
.cg-actor-box {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 11px;
    padding: 11px 14px;
    font-size: 0.87rem;
    line-height: 1.45;
    color: #1e293b;
}
.cg-actor-driver { border-left: 4px solid #0ea5e9; }
.cg-actor-dispatch { border-left: 4px solid #8b5cf6; }
.cg-actor-label {
    font-size: 0.72rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b;
    margin-bottom: 4px;
}
</style>
"""


def _format_duration(minutes: float, is_tr: bool = True) -> str:
    """Format minutes into natural human hours/minutes (e.g., '2 sa 15 dk' instead of '135 dk')."""
    total = max(1, int(round(minutes)))
    if total < 60:
        return f"{total} dk" if is_tr else f"{total} min"
    hrs, mins = divmod(total, 60)
    if mins == 0:
        return f"{hrs} sa" if is_tr else f"{hrs} hr"
    return f"{hrs} sa {mins} dk" if is_tr else f"{hrs}h {mins}m"


def _format_duration_range(low_min: float, high_min: float, is_tr: bool = True) -> str:
    """Format a [lower, upper] duration window cleanly for operators."""
    if high_min < 60:
        unit = "dk" if is_tr else "min"
        return f"{max(1, int(round(low_min)))}–{max(1, int(round(high_min)))} {unit}"
    return f"{_format_duration(low_min, is_tr)} – {_format_duration(high_min, is_tr)}"


def _weather_risk_text(score: float, is_tr: bool) -> str:
    if score >= 0.65:
        return "Yüksek buzlanma / tipi riski" if is_tr else "High ice / blizzard risk"
    if score >= 0.35:
        return "Dikkat: Yağışlı / rüzgârlı" if is_tr else "Caution: Wet / windy"
    return "Sürüşe uygun • Risk yok" if is_tr else "Clear driving conditions"


@st.cache_resource
def _load_corridor_resources() -> tuple[
    Optional[DeadZoneMap],
    Optional[ConformalETAPredictor],
    Optional[pd.DataFrame],
    Optional[pd.DataFrame],
    Optional[dict[str, Any]],
]:
    dz_map: Optional[DeadZoneMap] = None
    if DEADZONES_PARQUET.exists():
        dz_map = DeadZoneMap.from_parquet(
            DEADZONES_PARQUET,
            corridor_parquet_path=CORRIDOR_PARQUET if CORRIDOR_PARQUET.exists() else None,
        )
    predictor: Optional[ConformalETAPredictor] = None
    if ETA_MODEL_PATH.exists() and CONFORMAL_CALIB_PATH.exists():
        try:
            predictor = ConformalETAPredictor.load(ETA_MODEL_PATH, CONFORMAL_CALIB_PATH)
        except Exception:
            predictor = None
    trip_df = pd.read_parquet(REPLAY_TRIP_PARQUET) if REPLAY_TRIP_PARQUET.exists() else None
    dz_df = pd.read_parquet(DEADZONES_PARQUET) if DEADZONES_PARQUET.exists() else None
    metrics = (
        json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
        if EVAL_METRICS_PATH.exists()
        else None
    )
    return dz_map, predictor, trip_df, dz_df, metrics


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_live_corridor_weather() -> dict[str, Optional[WeatherSnapshot]]:
    client = OpenMeteoClient(timeout=8.0)
    points = {
        "İstanbul": (40.92, 29.31),
        "Bolu Dağı": (40.735, 31.49),
        "Ankara": (40.06, 32.58),
    }
    out: dict[str, Optional[WeatherSnapshot]] = {}
    for label, (lat, lon) in points.items():
        try:
            snaps = client.fetch_forecast(lat, lon, forecast_hours=2)
            out[label] = snaps[0] if snaps else None
        except Exception:
            out[label] = None
    return out


def _speak_browser_tts(text: str, lang_code: str = "tr-TR") -> None:
    safe_json = json.dumps(text, ensure_ascii=False)
    components.html(
        f"""
        <script>
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            const utter = new SpeechSynthesisUtterance({safe_json});
            utter.lang = '{lang_code}';
            utter.rate = 1.02;
            window.speechSynthesis.speak(utter);
        }}
        </script>
        """,
        height=0,
    )


def _append_event_log(km: float, source: str, message: str) -> None:
    log: list[dict[str, str]] = st.session_state["event_log"]
    if log and log[0]["message"] == message and log[0]["km"] == f"{km:.1f}":
        return
    log.insert(
        0,
        {
            "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "km": f"{km:.1f}",
            "source": source,
            "message": message,
        },
    )
    st.session_state["event_log"] = log[:40]


def _step_for_km(trip_df: pd.DataFrame, target_km: float) -> int:
    if "corridor_km" not in trip_df.columns:
        return min(len(trip_df) - 1, max(0, int(target_km)))
    return int((trip_df["corridor_km"] - target_km).abs().idxmin())


def _inject_hazard(
    trip_df: pd.DataFrame,
    *,
    kind: str,
    title_tr: str,
    title_en: str,
    target_km: float,
    radius_km: float = 10.0,
    severity: str = "high",
    extra_silence_min: float = 0.0,
    extra_delay_min: float = 0.0,
    deviation_km: float = 0.0,
    weather_override: float = 0.0,
) -> LiveHazard:
    idx = _step_for_km(trip_df, target_km)
    row = trip_df.iloc[idx]
    hz = LiveHazard(
        hazard_id=f"HZ-{int(datetime.now(timezone.utc).timestamp() * 1000) % 100000}",
        kind=kind,  # type: ignore[arg-type]
        title_tr=title_tr,
        title_en=title_en,
        corridor_km=float(row.get("corridor_km", target_km)),
        radius_km=radius_km,
        latitude=float(row["latitude"]),
        longitude=float(row["longitude"]),
        severity=severity,  # type: ignore[arg-type]
        extra_silence_min=extra_silence_min,
        extra_delay_min=extra_delay_min,
        deviation_km=deviation_km,
        weather_severity_override=weather_override,
    )
    st.session_state["hazards"].append(hz)
    _append_event_log(hz.corridor_km, "Yol Olayı", title_tr)
    return hz


def _reset_simulation(step: int = 185) -> None:
    st.session_state["sim_step"] = step
    st.session_state["is_playing"] = False
    st.session_state["showcase_id"] = None
    st.session_state["showcase_step_idx"] = 0
    st.session_state["showcase_auto"] = False
    st.session_state["dispatch_to_driver_alert"] = None
    st.session_state["hazards"] = []
    st.session_state["acknowledged_hazard_ids"] = []
    st.session_state["elapsed_dz_min"] = 0.0
    st.session_state["avoided_calls"] = 0
    st.session_state["triggered_calls"] = 0
    st.session_state["event_log"] = []
    st.session_state["sms_history"] = []
    st.session_state["customer_messages"] = []
    st.session_state["last_ai_result"] = None


def _sync_showcase_step_state(
    trip_df: pd.DataFrame,
    scenario: ShowcaseScenario,
    step_idx: int,
    *,
    is_tr: bool,
    speak_tts: bool = False,
) -> ShowcaseStep:
    """Apply a choreographed showcase step onto the live map, Driver Tablet, and Dispatch Desk."""
    clamped = max(0, min(len(scenario.steps) - 1, step_idx))
    st.session_state["showcase_step_idx"] = clamped
    st.session_state["showcase_step_started_at"] = time.monotonic()
    sc_step = scenario.steps[clamped]

    st.session_state["sim_step"] = _step_for_km(trip_df, sc_step.corridor_km)
    st.session_state["hazards"] = list(sc_step.hazards)
    st.session_state["elapsed_dz_min"] = sc_step.elapsed_deadzone_min
    st.session_state["avoided_calls"] = sc_step.avoided_calls_count
    st.session_state["triggered_calls"] = sc_step.triggered_calls_count
    st.session_state["dispatch_to_driver_alert"] = sc_step.dispatch_alert_to_driver_tr

    if sc_step.sms_packet:
        if (
            not st.session_state["sms_history"]
            or st.session_state["sms_history"][0] != sc_step.sms_packet
        ):
            st.session_state["sms_history"].insert(0, sc_step.sms_packet)

    if sc_step.driver_transcript_for_ai:
        # Use deterministic fast Demo Rule evaluation during animated showcase playback
        res = evaluate_showcase_ai_step(sc_step.driver_transcript_for_ai, provider_name="demo")
        st.session_state["last_ai_result"] = res
        cust = res.extraction.customer_message_tr if is_tr else res.extraction.customer_message_en
        if (
            not st.session_state["customer_messages"]
            or st.session_state["customer_messages"][0] != cust
        ):
            st.session_state["customer_messages"].insert(0, cust)
    elif clamped == 0:
        st.session_state["last_ai_result"] = None

    _append_event_log(
        sc_step.corridor_km,
        f"Adım {sc_step.step_number}/{len(scenario.steps)}",
        sc_step.headline_tr if is_tr else sc_step.headline_en,
    )

    if speak_tts:
        _speak_browser_tts(
            sc_step.tts_voice_tr if is_tr else sc_step.tts_voice_en,
            "tr-TR" if is_tr else "en-US",
        )
    return sc_step


def _start_showcase(
    trip_df: pd.DataFrame,
    scenario_id: str,
    *,
    is_tr: bool,
    auto_play: bool = True,
    speak_tts: bool = True,
) -> None:
    scenarios = build_showcase_scenarios()
    scenario = scenarios[scenario_id]
    _reset_simulation()
    st.session_state["showcase_id"] = scenario_id
    st.session_state["showcase_auto"] = auto_play
    _sync_showcase_step_state(trip_df, scenario, 0, is_tr=is_tr, speak_tts=speak_tts)


def _send_dispatch_alert_to_driver(
    frame: LiveFrameEvaluation,
    alert_text: str,
    *,
    is_tr: bool,
) -> None:
    """Send a 160-char 2G SMS from Coordination Desk to Driver Tablet + speak aloud via TTS."""
    clean = alert_text.strip()
    if not clean:
        return
    sms_pkt = encode_sms(
        TelemetrySMSPacket(
            vehicle_id="34CG001",
            timestamp=datetime.now(timezone.utc),
            latitude=frame.latitude,
            longitude=frame.longitude,
            speed_kmh=frame.effective_speed_kmh,
            heading_deg=95.0,
            status=VehicleStatusCode.ACCIDENT,
            severity=AnomalySeverity.CRITICAL,
            signal_bars=1 if not frame.is_connected else 4,
            battery_pct=86,
            note=f"MERKEZ: {clean[:70]}",
        )
    )
    st.session_state["sms_history"].insert(0, sms_pkt)
    st.session_state["dispatch_to_driver_alert"] = f"📲 MERKEZDEN ACİL MESAJ: {clean}"
    _append_event_log(
        frame.corridor_km,
        "Merkez ➔ Şoför",
        f"Şoföre 2G SMS + Sesli Anons gönderildi: {clean}",
    )
    spoken = (
        f"Dikkat! Merkezden acil bildirim: {clean}"
        if is_tr
        else f"Urgent alert from dispatch: {clean}"
    )
    _speak_browser_tts(spoken, "tr-TR" if is_tr else "en-US")
    st.toast(
        "📲 Uyarı 160 karakterlik SMS ile şoför tabletine iletildi ve sesli okundu!"
        if is_tr
        else "📲 Alert sent to driver tablet via 160-char SMS and spoken aloud!"
    )


def _render_route_progress(frame: LiveFrameEvaluation, is_tr: bool) -> None:
    pct = min(100.0, max(1.0, (frame.corridor_km / max(1.0, frame.total_km)) * 100.0))
    stops = [
        (0, "İstanbul"),
        (115, "Sakarya"),
        (175, "Düzce"),
        (215, "Bolu Tüneli"),
        (305, "Gerede"),
        (410, "Ankara"),
    ]
    stops_html = "".join(
        f'<span class="{"cg-stop-done" if frame.corridor_km >= km else ""}">'
        f"{'●' if frame.corridor_km >= km else '○'} {name}</span>"
        for km, name in stops
    )
    left_lbl = f"🚛 34 CG 001 — O-4 Otoyolu ({frame.corridor_km:.0f}. km)"
    right_lbl = (
        f"Ankara’ya kalan: {frame.remaining_km:.0f} km (%{pct:.0f} tamamlandı)"
        if is_tr
        else f"Remaining to Ankara: {frame.remaining_km:.0f} km ({pct:.0f}%)"
    )
    st.markdown(
        f"""
        <div class="cg-route-box">
            <div class="cg-route-top">
                <span>{html.escape(left_lbl)}</span>
                <span>{html.escape(right_lbl)}</span>
            </div>
            <div class="cg-progress-track">
                <div class="cg-progress-fill" style="width:{pct:.1f}%;"></div>
            </div>
            <div class="cg-stops">{stops_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_telemetry_bar(frame: LiveFrameEvaluation, is_tr: bool) -> None:
    if frame.decision.trigger_check_call or frame.active_hazards:
        sig_html = (
            '<span class="cg-pill cg-pill-err">🚨 ACİL DURUM</span>'
            if is_tr
            else '<span class="cg-pill cg-pill-err">🚨 ALERT</span>'
        )
    elif not frame.is_connected:
        sig_html = (
            '<span class="cg-pill cg-pill-warn">📡 KÖR BÖLGE (4G YOK)</span>'
            if is_tr
            else '<span class="cg-pill cg-pill-warn">📡 DEAD ZONE (NO 4G)</span>'
        )
    else:
        sig_html = (
            '<span class="cg-pill cg-pill-ok">🟢 4G İNTERNET VAR</span>'
            if is_tr
            else '<span class="cg-pill cg-pill-ok">🟢 4G ONLINE</span>'
        )

    wx_short = (
        ("❄️ Kar & Buzlanma" if is_tr else "❄️ Snow & Black Ice")
        if frame.weather_severity >= 0.65
        else (
            frame.weather_summary_tr.split("•")[0].strip()
            if is_tr
            else frame.weather_summary_en.split("•")[0].strip()
        )
    )
    wx_sub = _weather_risk_text(frame.weather_severity, is_tr)

    # Clear distinction between Dead-Zone Exit Window vs Ankara Arrival ETA!
    eta_range_txt = _format_duration_range(
        frame.eta_window.lower_min, frame.eta_window.upper_min, is_tr
    )
    if frame.in_deadzone:
        eta_label = "KÖR BÖLGEDEN ÇIKIŞ" if is_tr else "DEAD-ZONE EXIT WINDOW"
        eta_sub = (
            "%95 olasılıkla bu sürede sinyal gelir"
            if is_tr
            else "95% confidence signal recovery window"
        )
    else:
        eta_label = "ANKARA VARIŞ SÜRESİ" if is_tr else "ESTIMATED ARRIVAL (ANKARA)"
        eta_sub = "%95 güven aralığı • Açık yol" if is_tr else "95% confidence range • Open road"

    dz_sub = frame.deadzone_name or ("Canlı GPS verisi akıyor" if is_tr else "Live GPS streaming")

    st.markdown(
        f"""
        <div class="cg-hud-bar">
            <div class="cg-hud-item">
                <span class="cg-hud-label">{"SONRAKİ NOKTA" if is_tr else "NEXT LANDMARK"}</span>
                <span class="cg-hud-value">{html.escape(frame.next_landmark)}</span>
                <span class="cg-hud-sub">Konum: {frame.corridor_km:.0f}. km / {frame.total_km:.0f} km</span>
            </div>
            <div class="cg-hud-item">
                <span class="cg-hud-label">{"ARAÇ HIZI & YOL" if is_tr else "SPEED & TERRAIN"}</span>
                <span class="cg-hud-value">{frame.effective_speed_kmh:.0f} km/s <span style="font-size:0.78rem;color:#94a3b8">(Sınır {frame.speed_limit_kmh:.0f})</span></span>
                <span class="cg-hud-sub">Rakım {frame.elevation_m:.0f} m • Eğim %{frame.grade_pct:.1f}</span>
            </div>
            <div class="cg-hud-item">
                <span class="cg-hud-label">{"İLETİŞİM DURUMU" if is_tr else "CONNECTIVITY"}</span>
                <span class="cg-hud-value">{sig_html}</span>
                <span class="cg-hud-sub">{html.escape(dz_sub)}</span>
            </div>
            <div class="cg-hud-item">
                <span class="cg-hud-label">{"HAVA & YOL RİSKİ" if is_tr else "WEATHER & ROAD"}</span>
                <span class="cg-hud-value">{html.escape(wx_short)}</span>
                <span class="cg-hud-sub">{html.escape(wx_sub)}</span>
            </div>
            <div class="cg-hud-item">
                <span class="cg-hud-label">{eta_label}</span>
                <span class="cg-hud-value">{html.escape(eta_range_txt)}</span>
                <span class="cg-hud-sub">{html.escape(eta_sub)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_live_map(
    trip_df: pd.DataFrame,
    deadzone_map: Optional[DeadZoneMap],
    frame: LiveFrameEvaluation,
    hazards: list[LiveHazard],
    *,
    follow_truck: bool,
    is_tr: bool,
    height: int = 330,
) -> None:
    try:
        import pydeck as pdk

        path_coords = [
            [float(r.longitude), float(r.latitude)] for r in trip_df.itertuples(index=False)
        ]
        traveled_coords = path_coords[: max(2, frame.step_index + 1)]

        layers: list[Any] = [
            pdk.Layer(
                "PathLayer",
                data=[{"name": "O-4 İstanbul–Ankara Rotası", "path": path_coords}],
                get_path="path",
                get_width=1300,
                width_min_pixels=4,
                get_color=[100, 116, 139, 145],
            ),
            pdk.Layer(
                "PathLayer",
                data=[{"name": "Gidilen Yol", "path": traveled_coords}],
                get_path="path",
                get_width=1900,
                width_min_pixels=5,
                get_color=[16, 185, 129, 240],
            ),
        ]

        if deadzone_map is not None and deadzone_map.segments:
            dz_points = pd.DataFrame(
                [
                    {
                        "name": f"📡 4G Çekmeyen Kör Bölge: {seg.name} ({seg.length_km:.1f} km)",
                        "latitude": (seg.entry_lat + seg.exit_lat) / 2.0,
                        "longitude": (seg.entry_lon + seg.exit_lon) / 2.0,
                        "radius": max(2000.0, seg.length_km * 470.0),
                    }
                    for seg in deadzone_map.segments
                ]
            )
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=dz_points,
                    get_position="[longitude, latitude]",
                    get_radius="radius",
                    get_fill_color="[239, 68, 68, 70]",
                    get_line_color="[220, 38, 38, 200]",
                    line_width_min_pixels=1.5,
                    stroked=True,
                    pickable=True,
                )
            )

        if hazards:
            hz_df = pd.DataFrame(
                [
                    {
                        "name": f"⚡ Yol Olayı ({h.corridor_km:.0f}. km): {h.title_tr}",
                        "latitude": h.latitude,
                        "longitude": h.longitude,
                        "radius": max(3000.0, h.radius_km * 340.0),
                    }
                    for h in hazards
                ]
            )
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=hz_df,
                    get_position="[longitude, latitude]",
                    get_radius="radius",
                    radius_min_pixels=12,
                    get_fill_color="[147, 51, 234, 155]",
                    get_line_color="[255, 255, 255, 245]",
                    line_width_min_pixels=2,
                    stroked=True,
                    pickable=True,
                )
            )

        if frame.decision.trigger_check_call or frame.active_hazards:
            truck_color, halo_color = [220, 38, 38, 255], [239, 68, 68, 120]
        elif frame.in_deadzone:
            truck_color, halo_color = [217, 119, 6, 255], [245, 158, 11, 120]
        else:
            truck_color, halo_color = [5, 150, 105, 255], [16, 185, 129, 105]

        truck_df = pd.DataFrame(
            [
                {
                    "name": f"🚛 Kamyon 34 CG 001 • {frame.corridor_km:.1f}. km • {frame.effective_speed_kmh:.0f} km/s",
                    "latitude": frame.latitude,
                    "longitude": frame.longitude,
                }
            ]
        )
        layers.extend(
            [
                pdk.Layer(
                    "ScatterplotLayer",
                    data=truck_df,
                    get_position="[longitude, latitude]",
                    get_radius=7500,
                    radius_min_pixels=18,
                    get_fill_color=halo_color,
                    pickable=False,
                ),
                pdk.Layer(
                    "ScatterplotLayer",
                    data=truck_df,
                    get_position="[longitude, latitude]",
                    get_radius=3400,
                    radius_min_pixels=10,
                    get_fill_color=truck_color,
                    get_line_color=[255, 255, 255, 255],
                    line_width_min_pixels=2.5,
                    stroked=True,
                    pickable=True,
                ),
            ]
        )

        # Stable regional camera by default so auto-play does not jump nauseatingly every tick!
        if follow_truck:
            view_state = pdk.ViewState(
                latitude=frame.latitude,
                longitude=frame.longitude,
                zoom=8.6,
                pitch=20,
            )
        else:
            view_state = pdk.ViewState(
                latitude=40.58,
                longitude=31.05,
                zoom=6.65,
                pitch=0,
            )

        st.pydeck_chart(
            pdk.Deck(
                map_style=CARTO_VOYAGER_STYLE,
                layers=layers,
                initial_view_state=view_state,
                tooltip={"text": "{name}"},
            ),
            use_container_width=True,
            height=height,
        )
    except ImportError:
        st.map(trip_df.iloc[[frame.step_index]][["latitude", "longitude"]])

    # Clear color-coded visual map legend
    if is_tr:
        st.markdown(
            """
            <div class="cg-legend">
                <span><strong>Harita İşaretleri:</strong></span>
                <span><span class="cg-dot" style="background:#059669;"></span>Kamyon (4G Var)</span>
                <span><span class="cg-dot" style="background:#d97706;"></span>Kamyon (Kör Bölgede Normal)</span>
                <span><span class="cg-dot" style="background:#dc2626;"></span>Kamyon (Acil Alarm)</span>
                <span><span class="cg-dot" style="background:rgba(239,68,68,0.45);border:1.5px solid #dc2626;"></span>4G Çekmeyen Kör Bölgeler (13 Nokta)</span>
                <span><span class="cg-dot" style="background:#9333ea;"></span>Çıkardığınız Yol Olayları</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="cg-legend">
                <span><strong>Map Legend:</strong></span>
                <span><span class="cg-dot" style="background:#059669;"></span>Truck (4G Online)</span>
                <span><span class="cg-dot" style="background:#d97706;"></span>Truck (Expected Dead Zone)</span>
                <span><span class="cg-dot" style="background:#dc2626;"></span>Truck (Alert)</span>
                <span><span class="cg-dot" style="background:rgba(239,68,68,0.45);border:1.5px solid #dc2626;"></span>Cellular Dead Zones (13 Real Zones)</span>
                <span><span class="cg-dot" style="background:#9333ea;"></span>Injected Road Events</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _process_driver_update(
    *,
    frame: LiveFrameEvaluation,
    provider_name: str,
    api_key: str,
    is_tr: bool,
    text_msg: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    audio_mime: str = "audio/wav",
) -> None:
    agent = CheckCallAgent(
        provider_config=ProviderConfig(
            provider=provider_name,  # type: ignore[arg-type]
            api_key=api_key or None,
        )
    )
    ctx = {
        "vehicle_id": "34CG001",
        "corridor_km": frame.corridor_km,
        "deadzone_name": frame.deadzone_name,
    }
    if audio_bytes is not None:
        res = agent.process_driver_audio(
            audio_bytes,
            mime_type=audio_mime,
            current_eta_window=frame.eta_window,
            vehicle_context=ctx,
        )
        source_lbl = "Sesli Bildirim"
    else:
        res = agent.process_driver_response(
            text_msg or "",
            current_eta_window=frame.eta_window,
            vehicle_context=ctx,
        )
        source_lbl = "Şoför Mesajı"

    st.session_state["last_ai_result"] = res
    ext = res.extraction
    st.session_state["customer_messages"].insert(
        0, ext.customer_message_tr if is_tr else ext.customer_message_en
    )
    sms_pkt = encode_sms(
        TelemetrySMSPacket(
            vehicle_id="34CG001",
            timestamp=datetime.now(timezone.utc),
            latitude=frame.latitude,
            longitude=frame.longitude,
            speed_kmh=frame.effective_speed_kmh,
            heading_deg=95.0,
            status=(
                VehicleStatusCode.ACCIDENT
                if ext.event_type == "trafik"
                else (
                    VehicleStatusCode.BREAKDOWN
                    if ext.event_type == "ariza"
                    else VehicleStatusCode.WEATHER_DELAY
                )
            ),
            severity=(
                AnomalySeverity.CRITICAL
                if ext.severity in ("high", "critical")
                else AnomalySeverity.WARNING
            ),
            signal_bars=1 if not frame.is_connected else 4,
            note=f"{ext.event_type} +{ext.estimated_delay_min}m: {ext.evidence_quote[:55]}",
        )
    )
    st.session_state["sms_history"].insert(0, sms_pkt)

    ack_ids: set[str] = set(st.session_state.get("acknowledged_hazard_ids", []))
    for hz in frame.active_hazards:
        ack_ids.add(hz.hazard_id)
    st.session_state["acknowledged_hazard_ids"] = list(ack_ids)
    st.session_state["sim_step"] = int(st.session_state["sim_step"]) + 2

    badge = EVENT_TYPE_BADGES_TR.get(ext.event_type, ext.event_type)
    _append_event_log(
        frame.corridor_km,
        source_lbl,
        f"{badge} (+{ext.estimated_delay_min} dk): {ext.evidence_quote}",
    )
    st.toast(
        "✅ Şoför bildirimi merkeze ulaştı ve müşteri mesajı hazırlandı!"
        if is_tr
        else "✅ Driver report delivered to dispatch & customer update drafted!"
    )


def _render_decoded_sms_card(sms_str: str, is_tr: bool) -> None:
    """Show a plain-Turkish human summary of the SMS packet first, with raw code optional."""
    try:
        dec = decode_sms(sms_str)
        st_lbl = STATUS_LABELS_TR.get(dec.status.value, dec.status.value)
        summary = (
            f"<strong>📡 Merkeze Ulaşan Acil SMS Özeti ({len(sms_str)}/{MAX_SMS_SEPTETS} karakter — Tek SMS):</strong><br>"
            f"Plaka: <code>{html.escape(dec.vehicle_id)}</code> • "
            f"Durum: <strong>{html.escape(st_lbl)}</strong> • "
            f"Hız: {dec.speed_kmh:.0f} km/s • "
            f"Konum: {dec.latitude:.4f}, {dec.longitude:.4f}"
        )
        if dec.note:
            summary += f"<br>Not: <em>“{html.escape(dec.note)}”</em>"
    except SMSCodecError:
        summary = (
            f"<strong>📡 Gönderilen Acil SMS ({len(sms_str)}/{MAX_SMS_SEPTETS} karakter)</strong>"
        )

    st.markdown(f'<div class="cg-sms-decoded">{summary}</div>', unsafe_allow_html=True)
    with st.expander(
        "Şifreli SMS Paketini Gör (Teknik)" if is_tr else "View Raw Encoded SMS Packet",
        expanded=False,
    ):
        st.markdown(
            f'<div class="cg-sms-box">{html.escape(sms_str)}</div>',
            unsafe_allow_html=True,
        )


def _render_driver_panel(
    frame: LiveFrameEvaluation,
    *,
    is_tr: bool,
    provider_name: str,
    api_key: str,
    has_gemini_env: bool,
    auto_tts: bool,
) -> None:
    with st.container(border=True):
        conn_badge = (
            ("4G Bağlı" if frame.is_connected else "Çevrimdışı • SMS Hazır")
            if is_tr
            else ("4G Online" if frame.is_connected else "Offline • SMS Armed")
        )
        st.markdown(
            f"""
            <div class="cg-role-head">
                <span class="cg-role-title">{"🚛 Araç İçi Şoför Tableti" if is_tr else "🚛 In-Cab Driver Tablet"}</span>
                <span class="cg-role-badge">34 CG 001 • {html.escape(conn_badge)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 0. Urgent Dispatch -> Driver Downlink SMS Banner (if dispatch sent an alert!)
        downlink_alert = st.session_state.get("dispatch_to_driver_alert")
        if downlink_alert:
            st.markdown(
                f'<div class="cg-alert-strip cg-alert-err"><strong>{html.escape(downlink_alert)}</strong></div>',
                unsafe_allow_html=True,
            )

        # 1. Road Advisory Banner + Audio Readout Button
        driver_notifs = [n for n in frame.notifications if n.audience in ("both", "driver")]
        voice_parts: list[str] = []
        if driver_notifs:
            top_notif = sorted(
                driver_notifs, key=lambda x: {"critical": 0, "warning": 1, "info": 2}[x.level]
            )[0]
            css_cls = {
                "critical": "cg-alert-err",
                "warning": "cg-alert-warn",
                "info": "cg-alert-info",
            }[top_notif.level]
            msg_html = html.escape(top_notif.message_tr if is_tr else top_notif.message_en)
            extra_cnt = f" (+{len(driver_notifs) - 1} ek uyarı)" if len(driver_notifs) > 1 else ""
            st.markdown(
                f'<div class="cg-alert-strip {css_cls}"><strong>{msg_html}</strong>{extra_cnt}</div>',
                unsafe_allow_html=True,
            )
            for n in driver_notifs:
                vp = n.voice_prompt_tr if is_tr else n.voice_prompt_en
                if vp:
                    voice_parts.append(vp)
        else:
            st.markdown(
                f'<div class="cg-alert-strip cg-alert-ok"><strong>{"✅ Yol açık — Önünüzde kaza veya buzlanma uyarısı yok." if is_tr else "✅ Road clear — No active hazards ahead."}</strong></div>',
                unsafe_allow_html=True,
            )

        spoken_text = (
            " ".join(voice_parts)
            if voice_parts
            else (
                f"O-4 Ankara yönünde ilerliyorsunuz. Kalan mesafe {int(frame.remaining_km)} kilometre."
                if is_tr
                else f"Cruising on O-4 toward Ankara. {int(frame.remaining_km)} km remaining."
            )
        )
        if auto_tts and voice_parts and spoken_text != st.session_state["last_spoken_text"]:
            st.session_state["last_spoken_text"] = spoken_text
            _speak_browser_tts(spoken_text, "tr-TR" if is_tr else "en-US")

        if st.button(
            "🔊 Yol Uyarısını Sesli Dinle" if is_tr else "🔊 Listen to Spoken Road Alert",
            use_container_width=True,
        ):
            _speak_browser_tts(spoken_text, "tr-TR" if is_tr else "en-US")

        # 2. Quick Message FIRST (zero mic friction!), Voice Mic SECOND
        drv_tab_msg, drv_tab_voice = st.tabs(
            [
                "💬 Tek Tıkla Durum Bildir" if is_tr else "💬 Quick Status Report",
                "🎙️ Konuşarak Bildir (Mikrofon)" if is_tr else "🎙️ Voice Report (Mic)",
            ]
        )

        with drv_tab_msg:
            st.caption(
                "Hazır butonlardan birine bastığınızda durum **anında** merkeze iletilir (4G yoksa otomatik tek SMS ile gider):"
                if is_tr
                else "Tap any preset below to send immediately to dispatch (uses 160-char SMS when offline):"
            )
            q1, q2, q3 = st.columns(3)
            presets = [
                ("🚗 Kaza (+30 dk)", "Bolu tüneli çıkışında kaza var, yarım saat kitlendik."),
                ("🔧 Arıza (+2 sa)", "Gerede rampasında lastik patladı, çekici 2 saat sürer."),
                (
                    "❄️ Kar (+45 dk)",
                    "Yoğun kar ve buzlanma başladı, zincir takıyoruz 45 dakika gecikme.",
                ),
            ]
            for col, (lbl, txt) in zip((q1, q2, q3), presets):
                with col:
                    if st.button(lbl, key=f"preset_{lbl}", use_container_width=True):
                        st.session_state["driver_msg_draft"] = txt
                        with st.spinner("Merkeze iletiliyor..."):
                            try:
                                _process_driver_update(
                                    frame=frame,
                                    provider_name=provider_name,
                                    api_key=api_key,
                                    is_tr=is_tr,
                                    text_msg=txt,
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Gönderim hatası: {exc}")

            with st.expander(
                "✍️ Kendi Özel Mesajınızı Yazın" if is_tr else "✍️ Write Custom Message",
                expanded=False,
            ):
                msg_in = st.text_input(
                    "Özel şoför mesajı",
                    value=st.session_state["driver_msg_draft"],
                    label_visibility="collapsed",
                )
                st.session_state["driver_msg_draft"] = msg_in
                if st.button(
                    "📤 Özel Mesajı Gönder" if is_tr else "📤 Send Custom Message",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner("Gönderiliyor..."):
                        try:
                            _process_driver_update(
                                frame=frame,
                                provider_name=provider_name,
                                api_key=api_key,
                                is_tr=is_tr,
                                text_msg=msg_in,
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Hata: {exc}")

        with drv_tab_voice:
            st.caption(
                "Sürüş sırasında yazmak yerine konuşun; Gemini sesinizi metne çevirip merkeze raporlar."
                if is_tr
                else "Speak hands-free; Gemini transcribes your voice and alerts dispatch."
            )
            audio_file = st.audio_input(
                "Mikrofona basıp durumu söyleyin" if is_tr else "Tap microphone and speak",
            )
            if audio_file is not None and st.button(
                "🚀 Ses Kaydını Merkeze Gönder" if is_tr else "🚀 Send Voice Report",
                type="primary",
                use_container_width=True,
            ):
                with st.spinner("Ses analiz ediliyor..."):
                    try:
                        _process_driver_update(
                            frame=frame,
                            provider_name="gemini"
                            if (provider_name == "gemini" or has_gemini_env)
                            else provider_name,
                            api_key=api_key,
                            is_tr=is_tr,
                            audio_bytes=audio_file.getvalue(),
                            audio_mime=audio_file.type or "audio/wav",
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Ses hatası: {exc}")

        latest_sms = frame.sms_encoded or (
            st.session_state["sms_history"][0] if st.session_state["sms_history"] else None
        )
        if latest_sms:
            _render_decoded_sms_card(latest_sms, is_tr)


def _render_dispatch_panel(
    frame: LiveFrameEvaluation,
    *,
    is_tr: bool,
    lang: str,
    live_weather: dict[str, Optional[WeatherSnapshot]],
) -> None:
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="cg-role-head">
                <span class="cg-role-title">{"🛰️ Merkez Operasyon Masası" if is_tr else "🛰️ Fleet Coordination Desk"}</span>
                <span class="cg-role-badge">{"Canlı Takip & Müşteri Bildirimi" if is_tr else "Live Tracking & Customer Updates"}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 1. Single Clear System Decision Card
        if frame.decision.reason == AnomalyReason.NORMAL_CONNECTED and not frame.active_hazards:
            st.markdown(
                f'<div class="cg-alert-strip cg-alert-ok"><strong>✅ Her Şey Normal</strong> — {"Araç 4G kapsama alanında ve planlanan hızda. Şoförü aramaya gerek yok." if is_tr else "Truck is online and on schedule. No driver call needed."}</div>',
                unsafe_allow_html=True,
            )
        elif frame.decision.reason == AnomalyReason.EXPECTED_DEADZONE and not frame.active_hazards:
            dz_lbl = html.escape(frame.deadzone_name or "Kör Bölge")
            st.markdown(
                f'<div class="cg-alert-strip cg-alert-warn"><strong>🛡️ Gereksiz Telefon Araması Önlendi ({dz_lbl})</strong><br>'
                f"4G bağlantısı {frame.elapsed_silence_min:.0f} dakikadır yok ancak araç bilinen bir kör bölgede. "
                f"Tahmini çıkış süresi ({_format_duration(frame.eta_window.upper_min, is_tr)}) dolmadığı için sistem panik yapmıyor.</div>",
                unsafe_allow_html=True,
            )
        else:
            expl = html.escape(
                frame.decision.explanation_tr if is_tr else frame.decision.explanation_en
            )
            st.markdown(
                f'<div class="cg-alert-strip cg-alert-err"><strong>🚨 Operasyon Müdahalesi Gerekiyor</strong><br>{expl}</div>',
                unsafe_allow_html=True,
            )

        # 2. Latest AI Check-Call & Customer Notification Card
        ai_res: Optional[CheckCallResult] = st.session_state.get("last_ai_result")
        if ai_res is not None:
            ext = ai_res.extraction
            badge_map = EVENT_TYPE_BADGES_TR if is_tr else EVENT_TYPE_BADGES_EN
            badge_txt = html.escape(badge_map.get(ext.event_type, ext.event_type))
            delay_txt = html.escape(_format_duration(ext.estimated_delay_min, is_tr))
            cust_msg = html.escape(ext.customer_message_tr if is_tr else ext.customer_message_en)
            quote_txt = html.escape(ext.evidence_quote)
            eta_line = (
                f"Yeni Tahmin: {_format_duration_range(ai_res.updated_eta_window.lower_min, ai_res.updated_eta_window.upper_min, is_tr)}"
                if ai_res.updated_eta_window
                else ""
            )
            st.markdown(
                f"""
                <div class="cg-card">
                    <div class="cg-card-title">
                        <span>{badge_txt} • +{delay_txt} gecikme</span>
                        <span class="cg-muted">{html.escape(eta_line)}</span>
                    </div>
                    <div class="cg-muted" style="margin-bottom:8px;">Şoför Bildirimi: <em>“{quote_txt}”</em></div>
                    <div class="cg-alert-strip cg-alert-ok" style="margin-bottom:0;">
                        <strong>📩 Müşteriye Gönderilmeye Hazır Mesaj:</strong><br>{cust_msg}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.caption(
                "💡 Soldaki şoför tabletinden tek tıkla durum gönderdiğinizde yapay zekânın hazırladığı müşteri bilgilendirme mesajı burada görünür."
                if is_tr
                else "💡 Send a status update from the Driver Tablet on the left to generate an automatic customer notification here."
            )

        # 3. Bidirectional Action: Dispatch -> Driver 2G SMS + Spoken Cab Alert!
        with st.expander(
            "📲 Kör Noktadaki Şoföre Acil Uyarı Gönder (2G SMS + Sesli Anons)"
            if is_tr
            else "📲 Send Urgent Alert to Offline Driver (2G SMS + Cab Voice)",
            expanded=not frame.is_connected,
        ):
            st.caption(
                "Merkeze ulaşan kaza, yol çalışması veya hava ihbarını interneti olmayan şoföre **160 karakterlik 2G SMS** ile gönderin; şoför tableti mesajı **otomatik sesli okur**:"
                if is_tr
                else "Push urgent alerts over 160-char 2G SMS; the cab tablet reads them aloud automatically:"
            )
            da1, da2, da3 = st.columns(3)
            dispatch_presets = [
                (
                    "🚧 İleride Kaza",
                    "İleride zincirleme kaza var, hızınızı 45 km/s'ye düşürün ve sağ şeritte kalın.",
                ),
                (
                    "🚧 Yol Çalışması",
                    "8 km ileride plansız yol çalışması nedeniyle iki şerit kapalı, dikkatli yaklaşın.",
                ),
                (
                    "❄️ Gizli Buzlanma",
                    "Bolu geçişinde gizli buzlanma ihbarı alındı, takip mesafesini artırın.",
                ),
            ]
            for d_col, (d_lbl, d_txt) in zip((da1, da2, da3), dispatch_presets):
                with d_col:
                    if st.button(d_lbl, key=f"disp_preset_{d_lbl}", use_container_width=True):
                        _send_dispatch_alert_to_driver(frame, d_txt, is_tr=is_tr)
                        st.rerun()

            custom_disp_msg = st.text_input(
                "Özel merkez uyarısı",
                value="",
                placeholder="Örn: Gişelerde yoğunluk var, alternatif çıkış kullanın...",
                label_visibility="collapsed",
            )
            if st.button(
                "📲 Özel Uyarıyı SMS + Sesli Anons Olarak Gönder"
                if is_tr
                else "📲 Send Custom 2G SMS + Voice Alert",
                use_container_width=True,
            ):
                if custom_disp_msg.strip():
                    _send_dispatch_alert_to_driver(frame, custom_disp_msg, is_tr=is_tr)
                    st.rerun()
                else:
                    st.warning("Lütfen şoföre iletilecek uyarı metnini yazın.")

        # 4. Clean 3-Metric Row + Report Download
        k1, k2, k3 = st.columns(3)
        k1.metric(
            "Önlenen Gereksiz Arama" if is_tr else "Avoided False Calls",
            f"{st.session_state['avoided_calls']}",
        )
        k2.metric(
            "Ulaşan Acil SMS" if is_tr else "Emergency SMS",
            f"{len(st.session_state['sms_history'])}",
        )
        k3.metric(
            "Yoldaki Aktif Olay" if is_tr else "Active Road Events",
            f"{len(st.session_state['hazards'])}",
        )

        report_md = generate_dispatch_report_markdown(
            vehicle_id="34CG001",
            corridor_name="O-4 İstanbul – Bolu Dağı – Ankara",
            frame=frame,
            event_log=st.session_state["event_log"],
            avoided_calls=int(st.session_state["avoided_calls"]),
            triggered_calls=int(st.session_state["triggered_calls"]),
            sms_history=st.session_state["sms_history"],
            customer_messages=st.session_state["customer_messages"],
            lang=lang,
        )
        b_rep, b_csv = st.columns(2)
        with b_rep:
            st.download_button(
                "⬇️ Sefer Raporunu İndir (.md)" if is_tr else "⬇️ Dispatch Report (.md)",
                data=report_md,
                file_name=f"corridorguard_rapor_km{int(frame.corridor_km)}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with b_csv:
            log_csv = (
                pd.DataFrame(st.session_state["event_log"]).to_csv(index=False)
                if st.session_state["event_log"]
                else "Saat,KM,Kaynak,Olay\n"
            )
            st.download_button(
                "⬇️ Olay Kayıtlarını İndir (.csv)" if is_tr else "⬇️ Event Log (.csv)",
                data=log_csv,
                file_name=f"corridorguard_log_km{int(frame.corridor_km)}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with st.expander(
            f"📋 Olay Geçmişi ({len(st.session_state['event_log'])})"
            if is_tr
            else f"📋 Event Timeline ({len(st.session_state['event_log'])})",
            expanded=False,
        ):
            if st.session_state["event_log"]:
                log_df = pd.DataFrame(st.session_state["event_log"][:15]).rename(
                    columns={"time": "Saat", "km": "KM", "source": "Tür", "message": "Açıklama"}
                )
                st.dataframe(log_df, use_container_width=True, hide_index=True)
            else:
                st.caption("Henüz olay kaydı oluşmadı.")

        with st.expander(
            "🌤️ Güzergâh Canlı Hava Durumu (İstanbul • Bolu • Ankara)"
            if is_tr
            else "🌤️ Live Corridor Weather",
            expanded=False,
        ):
            for city, snap in live_weather.items():
                if snap is not None:
                    risk_lbl = _weather_risk_text(snap.severity_score, is_tr)
                    st.write(
                        f"**{city}:** {snap.temperature_c:.1f}°C • Rüzgâr {snap.wind_speed_kmh:.0f} km/s • "
                        f"Yağış {snap.precipitation_mm:.1f} mm — *{risk_lbl}*"
                    )
                else:
                    st.write(f"**{city}:** Çevrimdışı önbellek verisi")


def _send_via_traccar_gateway(gateway_url: str, phone: str, message: str, token: str = "") -> str:
    headers = {"Content-Type": "application/json"}
    if token.strip():
        headers["Authorization"] = token.strip()
    payload = json.dumps({"to": phone.strip(), "message": message}).encode("utf-8")
    req = Request(gateway_url.strip(), data=payload, headers=headers, method="POST")
    with urlopen(req, timeout=15) as resp:  # noqa: S310
        return f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')[:200]}"


def main() -> None:
    load_local_env()

    st.set_page_config(
        page_title="CorridorGuard — Kör Bölge Lojistik Simülatörü",
        page_icon="🚛",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    defaults: dict[str, Any] = {
        "sim_step": 185,
        "is_playing": False,
        "showcase_id": None,
        "showcase_step_idx": 0,
        "showcase_auto": False,
        "dispatch_to_driver_alert": None,
        "follow_truck": False,
        "hazards": [],
        "acknowledged_hazard_ids": [],
        "elapsed_dz_min": 0.0,
        "avoided_calls": 0,
        "triggered_calls": 0,
        "event_log": [],
        "sms_history": [],
        "customer_messages": [],
        "last_ai_result": None,
        "last_spoken_text": "",
        "driver_msg_draft": "Bolu tüneli çıkışında kaza var, yarım saat kitlendik.",
        "sample_csv_active": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    dz_map, predictor, trip_df, dz_df, metrics_data = _load_corridor_resources()
    live_weather = _fetch_live_corridor_weather()

    # =========================================================================
    # LEFT SIDEBAR: CLEAN REMOTE CONTROL
    # =========================================================================
    with st.sidebar:
        st.markdown("## 🚛 CorridorGuard")
        st.caption("Kör Bölge Takip & İstisna Yönetimi")
        page = st.radio(
            "Menü",
            options=["sim", "metrics", "tools"],
            key="nav_page_radio",
            format_func=lambda x: {
                "sim": "🎮 Canlı Yolculuk Simülatörü",
                "metrics": "📊 Gerçek Veri & Model Karnesi",
                "tools": "📡 SMS & Filo CSV Araçları",
            }[x],
            label_visibility="collapsed",
        )

        st.divider()

        if page == "sim" and trip_df is not None:
            max_step = len(trip_df) - 1
            curr_idx = max(0, min(max_step, int(st.session_state["sim_step"])))
            curr_km = float(trip_df.iloc[curr_idx].get("corridor_km", curr_idx))

            st.markdown("#### ▶️ Sürüş Kontrolü")
            p1, p2 = st.columns(2)
            with p1:
                play_lbl = "⏸ Durdur" if st.session_state["is_playing"] else "▶ Başlat"
                if st.button(play_lbl, type="primary", use_container_width=True):
                    new_state = not st.session_state["is_playing"]
                    st.session_state["is_playing"] = new_state
                    if new_state:
                        ack_ids = set(st.session_state.get("acknowledged_hazard_ids", []))
                        for hz in st.session_state["hazards"]:
                            if abs(hz.corridor_km - curr_km) <= hz.radius_km:
                                ack_ids.add(hz.hazard_id)
                        st.session_state["acknowledged_hazard_ids"] = list(ack_ids)
                    st.rerun()
            with p2:
                if st.button("🔄 Sıfırla", use_container_width=True):
                    _reset_simulation(step=185)
                    st.toast("🔄 Simülasyon başlangıç noktasına sıfırlandı.")
                    st.rerun()

            slider_val = st.slider(
                f"Otoyol Konumu: {curr_km:.0f}. km / 410 km",
                min_value=0,
                max_value=max_step,
                value=curr_idx,
            )
            if slider_val != curr_idx and not st.session_state["is_playing"]:
                st.session_state["sim_step"] = slider_val
                st.rerun()

            st.session_state["follow_truck"] = st.toggle(
                "🎯 Haritayı kamyona odakla",
                value=bool(st.session_state["follow_truck"]),
            )

            st.divider()
            st.markdown("#### ⚡ Yolda Olay Çıkar")
            st.caption("Yolculuk sırasında istediğiniz an tıklayıp sistemin tepkisini test edin:")

            if st.button("🚧 İleride Kaza (+15 km)", use_container_width=True):
                hz = _inject_hazard(
                    trip_df,
                    kind="accident",
                    title_tr="O-4 Zincirleme Kaza",
                    title_en="O-4 Traffic Accident",
                    target_km=min(405.0, curr_km + 15.0),
                    radius_km=6.0,
                    severity="critical",
                    extra_delay_min=35.0,
                )
                st.toast(f"🚧 {hz.corridor_km:.0f}. km'de kaza oluşturuldu — erken uyarı aktif!")
                st.rerun()
            if st.button("❄️ Kar & Buzlanma Başlat", use_container_width=True):
                hz = _inject_hazard(
                    trip_df,
                    kind="severe_weather",
                    title_tr="Yoğun Kar & Buzlanma",
                    title_en="Heavy Snow & Ice",
                    target_km=curr_km + 4.0,
                    radius_km=28.0,
                    severity="high",
                    extra_delay_min=20.0,
                    weather_override=0.85,
                )
                st.toast(
                    f"❄️ {hz.corridor_km:.0f}. km bölgesinde kar ve buzlanma uyarısı başlatıldı!"
                )
                st.rerun()
            if st.button("📡 4G Sinyalini Kes", use_container_width=True):
                _inject_hazard(
                    trip_df,
                    kind="signal_outage",
                    title_tr="Kör Bölge / 4G Kesintisi",
                    title_en="4G Signal Outage",
                    target_km=curr_km,
                    radius_km=16.0,
                    severity="medium",
                    extra_silence_min=10.0,
                )
                st.toast("📡 4G internet kesildi — çevrimdışı koridor modu devrede!")
                st.rerun()
            if st.button("⏱️ Kör Bölge Süre Aşımı (+55 dk)", use_container_width=True):
                _inject_hazard(
                    trip_df,
                    kind="deadzone_delay",
                    title_tr="Kör Bölge Çıkış Süresi Aşıldı",
                    title_en="Dead-Zone Exit Overdue",
                    target_km=curr_km,
                    radius_km=16.0,
                    severity="critical",
                    extra_silence_min=65.0,
                    extra_delay_min=45.0,
                )
                st.toast("🚨 Çıkış süresi aşıldı — acil 160 karakterlik SMS merkeze gönderildi!")
                st.rerun()
            if st.button("🔧 Araç Arızası", use_container_width=True):
                _inject_hazard(
                    trip_df,
                    kind="breakdown",
                    title_tr="Ağır Vasıta Mekanik Arıza",
                    title_en="Mechanical Breakdown",
                    target_km=curr_km,
                    radius_km=8.0,
                    severity="critical",
                    extra_delay_min=90.0,
                )
                st.toast("🔧 Araç arızası oluşturuldu — hız 0 km/s, merkez uyarıldı!")
                st.rerun()
            if st.button("🧭 Rota Sapması (+4.5 km)", use_container_width=True):
                _inject_hazard(
                    trip_df,
                    kind="route_deviation",
                    title_tr="O-4 Koridorundan 4.5 km Sapma",
                    title_en="Route Deviation",
                    target_km=curr_km,
                    radius_km=10.0,
                    severity="critical",
                    deviation_km=4.5,
                )
                st.toast("🧭 Rota sapması tespit edildi — güvenlik uyarısı tetiklendi!")
                st.rerun()

            # Active Hazard List with individual remove buttons
            if st.session_state["hazards"]:
                st.markdown("**Aktif Olaylar:**")
                for idx_h, hz in enumerate(list(st.session_state["hazards"])):
                    hc1, hc2 = st.columns([4, 1])
                    hc1.caption(f"• {hz.title_tr} ({hz.corridor_km:.0f}. km)")
                    if hc2.button("✕", key=f"del_{hz.hazard_id}_{idx_h}", help="Bu olayı kaldır"):
                        st.session_state["hazards"] = [
                            item
                            for item in st.session_state["hazards"]
                            if item.hazard_id != hz.hazard_id
                        ]
                        st.rerun()
                if st.button("🧹 Tüm Olayları Temizle", use_container_width=True):
                    st.session_state["hazards"] = []
                    st.session_state["acknowledged_hazard_ids"] = []
                    st.toast("🧹 Yoldaki tüm test olayları temizlendi.")
                    st.rerun()

            st.divider()

        with st.expander("⚙️ Ayarlar (Dil / AI / Ses)", expanded=False):
            lang = st.radio(
                "Dil / Language",
                ["tr", "en"],
                format_func=lambda x: "🇹🇷 Türkçe" if x == "tr" else "🇬🇧 English",
                horizontal=True,
            )
            has_gemini_env = bool(os.environ.get("GEMINI_API_KEY"))
            provider_name = st.selectbox(
                "Yapay Zekâ Motoru",
                options=["gemini", "demo", "openai", "claude", "grok", "ollama"],
                index=0 if has_gemini_env else 1,
                format_func=lambda p: {
                    "gemini": "Google Gemini (Canlı)" if has_gemini_env else "Google Gemini",
                    "demo": "Demo Modu (Çevrimdışı)",
                    "openai": "OpenAI",
                    "claude": "Anthropic Claude",
                    "grok": "xAI Grok",
                    "ollama": "Yerel Ollama",
                }[p],
            )
            custom_api_key = (
                ""
                if (
                    provider_name in ("demo", "ollama")
                    or (provider_name == "gemini" and has_gemini_env)
                )
                else st.text_input("API Anahtarı", type="password")
            )
            auto_tts = st.toggle("🔊 Uyarıları otomatik sesli oku", value=False)

    is_tr = lang == "tr"

    # =========================================================================
    # PAGE 1: USER-FRIENDLY LIVE SIMULATOR (FRAGMENT-POWERED, ZERO FLICKER)
    # =========================================================================
    if page == "sim":
        if trip_df is None or dz_map is None:
            st.error("Koridor verisi bulunamadı (`data/processed/`).")
            return

        # Top Hero + 3 Multi-Step Choreographed Showcases
        st.markdown(
            f"""
            <div class="cg-hero">
                <div>
                    <h1 class="cg-hero-title">🚛 CorridorGuard {"Canlı Koridor Simülatörü" if is_tr else "Live Corridor Simulator"}</h1>
                    <p class="cg-hero-sub">
                        {"Aşağıdaki 3 canlı gösteriden birini seçerek **Şoför** ve **Kontrol Ekibinin** kör bölgelerde adım adım nasıl haberleştiğini izleyin veya sol menüden kendiniz olay çıkarın." if is_tr else "Pick one of the 3 guided multi-step showcases below to watch Driver & Dispatch behavior unfold step-by-step, or inject your own hazards from the sidebar."}
                    </p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        showcases = build_showcase_scenarios()
        sc_list = list(showcases.values())
        sc_cols = st.columns(3)
        for col, sc_obj in zip(sc_cols, sc_list):
            is_active_sc = st.session_state.get("showcase_id") == sc_obj.scenario_id
            btn_lbl = (
                f"{sc_obj.badge_tr}: {sc_obj.title_tr}"
                if is_tr
                else f"{sc_obj.badge_en}: {sc_obj.title_en}"
            )
            with col:
                if st.button(
                    btn_lbl,
                    key=f"launch_{sc_obj.scenario_id}",
                    type="primary" if is_active_sc else "secondary",
                    use_container_width=True,
                ):
                    _start_showcase(
                        trip_df,
                        sc_obj.scenario_id,
                        is_tr=is_tr,
                        auto_play=True,
                        speak_tts=True,
                    )
                    st.rerun()

        view_mode = st.radio(
            "Görünüm Seçimi",
            options=["split", "driver", "dispatch"],
            format_func=lambda x: {
                "split": "🔀 İkili Görünüm (Şoför Tableti + Merkez Masası)",
                "driver": "🚛 Sadece Şoför Tableti",
                "dispatch": "🛰️ Sadece Merkez Operasyon Masası",
            }[x],
            horizontal=True,
            label_visibility="collapsed",
        )

        active_sc_id: Optional[str] = st.session_state.get("showcase_id")
        if active_sc_id and active_sc_id in showcases and st.session_state.get("showcase_auto"):
            run_interval: Optional[float] = 4.2
        elif st.session_state.get("is_playing", False):
            run_interval = 0.95
        else:
            run_interval = None

        @st.fragment(run_every=run_interval)
        def _live_canvas() -> None:
            # Render Guided Multi-Step Story Theatre if a showcase is active!
            curr_sc_id = st.session_state.get("showcase_id")
            if curr_sc_id and curr_sc_id in showcases:
                sc_active = showcases[curr_sc_id]
                s_idx = max(
                    0, min(len(sc_active.steps) - 1, int(st.session_state["showcase_step_idx"]))
                )
                # Auto-advance step cleanly when >=3.8s elapsed on the 4.2s fragment timer
                started_at = float(st.session_state.get("showcase_step_started_at", 0.0))
                if (
                    st.session_state.get("showcase_auto")
                    and started_at > 0.0
                    and (time.monotonic() - started_at) >= 3.8
                ):
                    if s_idx + 1 < len(sc_active.steps):
                        s_idx += 1
                        _sync_showcase_step_state(
                            trip_df, sc_active, s_idx, is_tr=is_tr, speak_tts=True
                        )
                    else:
                        st.session_state["showcase_auto"] = False

                s_curr = sc_active.steps[s_idx]

                pills_html = "".join(
                    f'<span class="cg-step-pill {"cg-step-active" if i == s_idx else ("cg-step-done" if i < s_idx else "")}">'
                    f"{html.escape(st_item.short_label_tr if is_tr else st_item.short_label_en)}</span>"
                    for i, st_item in enumerate(sc_active.steps)
                )
                headline_txt = html.escape(s_curr.headline_tr if is_tr else s_curr.headline_en)
                drv_act = html.escape(
                    s_curr.driver_behavior_tr if is_tr else s_curr.driver_behavior_en
                )
                dsp_act = html.escape(
                    s_curr.dispatch_behavior_tr if is_tr else s_curr.dispatch_behavior_en
                )

                st.markdown(
                    f"""
                    <div class="cg-stage">
                        <div class="cg-stepper">{pills_html}</div>
                        <div class="cg-stage-headline">🎬 Adım {s_curr.step_number}/{len(sc_active.steps)} — {headline_txt}</div>
                        <div class="cg-actors-grid">
                            <div class="cg-actor-box cg-actor-driver">
                                <div class="cg-actor-label">{"🚛 SÜRÜCÜ DAVRANIŞI & KABİN EKRANI" if is_tr else "🚛 DRIVER BEHAVIOR & CAB"}</div>
                                {drv_act}
                            </div>
                            <div class="cg-actor-box cg-actor-dispatch">
                                <div class="cg-actor-label">{"🛰️ KONTROL EKİBİ & SİSTEM TEPKİSİ" if is_tr else "🛰️ DISPATCH & SYSTEM RESPONSE"}</div>
                                {dsp_act}
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                b_prev, b_auto, b_next, b_tts, b_exit = st.columns([1.0, 1.35, 1.0, 1.15, 1.1])
                with b_prev:
                    if st.button(
                        "◀ Önceki Adım" if is_tr else "◀ Prev Step",
                        disabled=(s_idx == 0),
                        use_container_width=True,
                    ):
                        st.session_state["showcase_auto"] = False
                        _sync_showcase_step_state(
                            trip_df, sc_active, s_idx - 1, is_tr=is_tr, speak_tts=True
                        )
                        st.rerun()
                with b_auto:
                    auto_lbl = (
                        ("⏸ Gösteriyi Duraklat" if is_tr else "⏸ Pause Demo")
                        if st.session_state.get("showcase_auto")
                        else ("▶ Otomatik Oynat" if is_tr else "▶ Auto-Play Demo")
                    )
                    if st.button(auto_lbl, type="primary", use_container_width=True):
                        new_auto = not bool(st.session_state.get("showcase_auto"))
                        if new_auto and s_idx >= len(sc_active.steps) - 1:
                            _sync_showcase_step_state(
                                trip_df, sc_active, 0, is_tr=is_tr, speak_tts=True
                            )
                        st.session_state["showcase_auto"] = new_auto
                        st.rerun()
                with b_next:
                    if st.button(
                        "Sonraki Adım ▶" if is_tr else "Next Step ▶",
                        disabled=(s_idx >= len(sc_active.steps) - 1),
                        use_container_width=True,
                    ):
                        st.session_state["showcase_auto"] = False
                        _sync_showcase_step_state(
                            trip_df, sc_active, s_idx + 1, is_tr=is_tr, speak_tts=True
                        )
                        st.rerun()
                with b_tts:
                    if st.button(
                        "🔊 Sesli Dinle" if is_tr else "🔊 Speak Step",
                        use_container_width=True,
                    ):
                        _speak_browser_tts(
                            s_curr.tts_voice_tr if is_tr else s_curr.tts_voice_en,
                            "tr-TR" if is_tr else "en-US",
                        )
                with b_exit:
                    if st.button(
                        "✕ Serbest Mod" if is_tr else "✕ Free Mode",
                        use_container_width=True,
                    ):
                        st.session_state["showcase_id"] = None
                        st.session_state["showcase_auto"] = False
                        st.rerun()

            max_step = len(trip_df) - 1
            current_idx = max(0, min(max_step, int(st.session_state["sim_step"])))
            curr_km_local = float(trip_df.iloc[current_idx].get("corridor_km", current_idx))
            active_wx = (
                live_weather.get("İstanbul")
                if curr_km_local < 120
                else (
                    live_weather.get("Bolu Dağı")
                    if curr_km_local < 290
                    else live_weather.get("Ankara")
                )
            )

            frame = evaluate_live_frame(
                trip_df=trip_df,
                step_index=current_idx,
                deadzone_map=dz_map,
                hazards=st.session_state["hazards"],
                eta_predictor=predictor,
                weather_snapshot=active_wx,
                elapsed_deadzone_min=float(st.session_state["elapsed_dz_min"]),
            )

            if frame.sms_encoded and (
                not st.session_state["sms_history"]
                or st.session_state["sms_history"][0] != frame.sms_encoded
            ):
                st.session_state["sms_history"].insert(0, frame.sms_encoded)
                _append_event_log(
                    frame.corridor_km,
                    "Acil SMS",
                    frame.sms_decoded_summary or "160 karakterlik acil SMS ulaştı",
                )
            if frame.decision.suppressed_false_alarm:
                _append_event_log(
                    frame.corridor_km,
                    "Arama Önlendi",
                    f"Normal kör bölge geçişi ({frame.deadzone_name}) — şoför gereksiz aranmadı.",
                )
            elif frame.decision.trigger_check_call:
                _append_event_log(
                    frame.corridor_km,
                    "Acil Uyarı",
                    frame.decision.explanation_tr if is_tr else frame.decision.explanation_en,
                )

            _render_route_progress(frame, is_tr)
            _render_telemetry_bar(frame, is_tr)
            _render_live_map(
                trip_df,
                dz_map,
                frame,
                st.session_state["hazards"],
                follow_truck=bool(st.session_state["follow_truck"]),
                is_tr=is_tr,
                height=315 if view_mode == "split" else 390,
            )

            if view_mode == "split":
                left_col, right_col = st.columns(2, gap="medium")
                with left_col:
                    _render_driver_panel(
                        frame,
                        is_tr=is_tr,
                        provider_name=provider_name,
                        api_key=custom_api_key,
                        has_gemini_env=has_gemini_env,
                        auto_tts=auto_tts,
                    )
                with right_col:
                    _render_dispatch_panel(frame, is_tr=is_tr, lang=lang, live_weather=live_weather)
            elif view_mode == "driver":
                _render_driver_panel(
                    frame,
                    is_tr=is_tr,
                    provider_name=provider_name,
                    api_key=custom_api_key,
                    has_gemini_env=has_gemini_env,
                    auto_tts=auto_tts,
                )
            else:
                _render_dispatch_panel(frame, is_tr=is_tr, lang=lang, live_weather=live_weather)

            # Advance simulation smoothly on fragment timer ticks
            if st.session_state["is_playing"]:
                if current_idx < max_step:
                    if frame.in_deadzone:
                        st.session_state["elapsed_dz_min"] = (
                            float(st.session_state["elapsed_dz_min"]) + 2.5
                        )
                        if frame.decision.suppressed_false_alarm:
                            st.session_state["avoided_calls"] = (
                                int(st.session_state["avoided_calls"]) + 1
                            )
                    else:
                        st.session_state["elapsed_dz_min"] = 0.0

                    ack_ids = set(st.session_state.get("acknowledged_hazard_ids", []))
                    unack_hazards = [h for h in frame.active_hazards if h.hazard_id not in ack_ids]
                    if frame.decision.trigger_check_call and unack_hazards:
                        st.session_state["triggered_calls"] = (
                            int(st.session_state["triggered_calls"]) + 1
                        )
                        for hz in unack_hazards:
                            ack_ids.add(hz.hazard_id)
                        st.session_state["acknowledged_hazard_ids"] = list(ack_ids)
                        st.session_state["is_playing"] = False
                        st.rerun()
                    else:
                        st.session_state["sim_step"] = min(max_step, current_idx + 2)
                else:
                    st.session_state["is_playing"] = False
                    st.rerun()

        _live_canvas()

    # =========================================================================
    # PAGE 2: REAL DATA & MODEL SCORECARD (HUMAN-FRIENDLY)
    # =========================================================================
    elif page == "metrics":
        st.title("📊 Gerçek Veri & Yapay Zekâ Doğruluk Karnesi")
        st.info(
            "Bu sistem sentetik (uydurma) veriyle değil; **Almanya Münih Teknik Üniversitesi (TUM) ağır vasıta veri setindeki "
            "25.337 gerçek kamyon seferi** ve **O-4 İstanbul–Ankara hattındaki 1.491 gerçek Ookla mobil sinyal ölçümü** ile eğitilip doğrulanmıştır."
        )
        if metrics_data is not None:
            ov = metrics_data["overall"]
            dz_m = metrics_data.get("dead_zone_subset") or {}
            op_m = metrics_data.get("open_road_subset") or {}
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Edilen Gerçek Sefer", f"{ov['n_samples']:,}")
            c2.metric("Ortalama Varış Hatası", f"{ov['mae_min']:.1f} dk")
            c3.metric("Tahmin Güven İsabeti", f"%{ov['empirical_coverage'] * 100:.1f} (Hedef %95)")
            c4.metric(
                "Açık Yol / Kör Bölge Hatası",
                f"{op_m.get('mae_min', 0):.1f} dk / {dz_m.get('mae_min', 0):.1f} dk",
            )
            with st.expander("Teknik Model Doğrulama Detayları (JSON)", expanded=False):
                st.json(metrics_data)

        st.divider()
        st.subheader("🗺️ O-4 İstanbul – Bolu – Ankara Hattındaki 13 Gerçek Kör Bölge")
        st.caption(
            "Kaynak: Ookla Speedtest Açık Mobil Kapsama Verisi + OpenStreetMap Otoyol/Tünel Haritası"
        )
        if dz_df is not None and not dz_df.empty:
            display_df = pd.DataFrame(
                {
                    "Bölge Kodu": dz_df["zone_id"],
                    "Güzergâh Kesiti": dz_df["name"],
                    "Uzunluk (km)": dz_df["length_km"].round(1),
                    "Tünel İçeriyor mu?": dz_df["has_tunnel"].map(
                        {True: "Evet (Tünel)", False: "Hayır"}
                    ),
                    "Ort. Mobil Hız (Mbps)": (dz_df["mean_download_kbps"] / 1000.0).round(1),
                    "Maks. Eğim (%)": dz_df["max_grade_pct"].round(1),
                    "Risk Düzeyi": dz_df["risk_level"].map(
                        {"high": "🔴 Yüksek", "medium": "🟠 Orta", "low": "🟢 Düşük"}
                    ),
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

    # =========================================================================
    # PAGE 3: SMS LAB & FLEET CSV UPLOADER (LOCALIZED & SELF-TESTABLE)
    # =========================================================================
    else:
        st.title("📡 Acil SMS Testi & Filo CSV Yükleyici")
        t_sms, t_csv = st.tabs(
            ["📡 160 Karakterlik Acil SMS Testi", "📂 Mevcut Araç Takip CSV'nizi Yükleyin"]
        )

        with t_sms:
            st.caption(
                "4G internetin tamamen koptuğu kör bölgelerde konum, hız ve arıza bilgisi **tek bir standart SMS'e (en fazla 160 karakter)** "
                "otomatik sıkıştırılır; ek uydu donanımı gerektirmez."
            )
            l1, l2 = st.columns(2)
            status_codes = [e.value for e in VehicleStatusCode]
            with l1:
                vid_in = st.text_input("Araç Plakası", value="34CG001")
                lat_in = st.number_input("Enlem (Latitude)", value=40.73512, format="%.5f")
                lon_in = st.number_input("Boylam (Longitude)", value=31.50128, format="%.5f")
            with l2:
                status_in = st.selectbox(
                    "Olay / Durum Kodu",
                    options=status_codes,
                    index=4,
                    format_func=lambda c: STATUS_LABELS_TR.get(c, c),
                )
                sev_in = st.selectbox(
                    "Aciliyet Seviyesi",
                    options=[0, 1, 2, 3],
                    index=3,
                    format_func=lambda s: SEVERITY_LABELS_TR.get(s, str(s)),
                )
                note_in = st.text_input(
                    "Şoför Notu (Türkçe karakterler otomatik uyumlu hale getirilir)",
                    value="Bolu tüneli çıkışı kaza, 30 dk",
                )

            lab_encoded = encode_sms(
                TelemetrySMSPacket(
                    vehicle_id=vid_in,
                    timestamp=datetime.now(timezone.utc),
                    latitude=lat_in,
                    longitude=lon_in,
                    speed_kmh=0.0,
                    heading_deg=95.0,
                    status=VehicleStatusCode(status_in),
                    severity=AnomalySeverity(sev_in),
                    signal_bars=1,
                    battery_pct=84,
                    note=note_in,
                )
            )
            _render_decoded_sms_card(lab_encoded, is_tr=True)

            st.divider()
            st.markdown("#### 📱 Kendi Telefonunuzda Ücretsiz Gerçek SMS Olarak Deneyin")
            phone = st.text_input("Alıcı Telefon Numarası (ör. +905XXXXXXXXX)", value="")
            if phone.strip():
                st.markdown(
                    f"👉 [**Telefonun SMS Uygulamasında Hazır Aç (Ücretsiz)**](sms:{phone.strip()}?&body={quote(lab_encoded)})"
                )

            with st.expander("Traccar Android SMS Gateway ile Bilgisayardan Gerçek SMS Gönder"):
                st.caption(
                    "Android telefonunuza ücretsiz açık kaynak **Traccar SMS Gateway** uygulamasını kurup aynı Wi-Fi ağındaki "
                    "adresini girerek mevcut SIM kartınız üzerinden gerçek SMS atabilirsiniz."
                )
                gw_url = st.text_input("Telefon Gateway Adresi", value="http://192.168.1.50:8082/")
                gw_token = st.text_input("Güvenlik Anahtarı (varsa)", type="password")
                if st.button("🚀 Gerçek Test SMS’i Gönder"):
                    if not phone.strip():
                        st.warning(
                            "Lütfen önce yukarıdaki 'Alıcı Telefon Numarası' alanını doldurun."
                        )
                    else:
                        try:
                            st.success(
                                _send_via_traccar_gateway(gw_url, phone, lab_encoded, gw_token)
                            )
                        except Exception as exc:
                            st.error(f"Gateway bağlantı hatası: {exc}")

            with st.expander("🔍 Gelen Şifreli SMS'i Çöz ve Doğrula"):
                inc = st.text_input("Çözülecek SMS Metni", value=lab_encoded)
                if st.button("Paketi Çöz"):
                    try:
                        st.json(decode_sms(inc).model_dump(mode="json"))
                    except SMSCodecError as err:
                        st.error(f"Geçersiz veya bozulmuş SMS paketi: {err}")

        with t_csv:
            st.caption(
                "Arvento, Mobiliz veya Traccar gibi mevcut araç takip cihazlarınızı sökmeden CSV geçmişinizi yükleyip "
                "filonuzdaki kör bölge kaynaklı gereksiz telefon aramalarını analiz edin."
            )
            c_up1, c_up2 = st.columns([1, 2])
            with c_up1:
                vendor = st.selectbox(
                    "Araç Takip Sistemi",
                    options=["arvento", "mobiliz", "traccar", "standard"],
                    format_func=lambda v: {
                        "arvento": "Arvento CSV",
                        "mobiliz": "Mobiliz CSV",
                        "traccar": "Traccar CSV",
                        "standard": "Standart GPS CSV",
                    }[v],
                )
                if st.button("⚡ Örnek Arvento Verisiyle Dene", use_container_width=True):
                    st.session_state["sample_csv_active"] = True
            with c_up2:
                up = st.file_uploader("CSV dosyanızı sürükleyin veya seçin", type=["csv"])

            csv_text: Optional[str] = None
            used_vendor = vendor
            if up is not None:
                csv_text = up.getvalue().decode("utf-8", errors="replace")
            elif st.session_state.get("sample_csv_active"):
                csv_text = SAMPLE_ARVENTO_CSV
                used_vendor = "arvento"
                st.info("Örnek Arvento Bolu geçişi verisi yüklendi.")

            if csv_text is not None:
                user_df = CSVTelematicsAdapter(
                    io.StringIO(csv_text), vendor=used_vendor
                ).load_dataframe()
                st.success(
                    f"✅ {len(user_df)} GPS kaydı ({user_df['trip_id'].nunique()} sefer) başarıyla okundu."
                )
                if not user_df.empty and dz_map is not None:
                    res = ReplayEngine(deadzone_map=dz_map, eta_predictor=predictor).run(
                        user_df, lang=lang
                    )
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Toplam GPS Noktası", f"{res.total_steps}")
                    m2.metric("Kör Bölgeye Düşen Nokta", f"{res.deadzone_steps}")
                    m3.metric(
                        "Önlenen Gereksiz Arama Oranı",
                        f"%{res.savings_report.suppression_rate_pct:.0f}",
                    )
                st.dataframe(user_df.head(20), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
