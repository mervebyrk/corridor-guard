"""CorridorGuard — Clean, Minimalist Driver Navigation & Coordination Simulator.

Design principles:
- All simulation controls (Play/Pause, KM slider, Live Hazard Injector) live in a calm
  left control rail so the main workspace stays clean and scannable.
- The main screen shows ONE unified telemetry HUD bar, ONE crisp map, and a role view
  switcher (Overview / Driver Cab / Coordination Center) with custom styled cards and
  progressive disclosure for logs and technical details.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

CORRIDOR_PARQUET = DATA_DIR / "ist_bolu_ank_corridor.parquet"
DEADZONES_PARQUET = DATA_DIR / "deadzones_tr.parquet"
REPLAY_TRIP_PARQUET = DATA_DIR / "sample_replay_trip.parquet"
ETA_MODEL_PATH = ARTIFACTS_DIR / "eta_model.cbm"
CONFORMAL_CALIB_PATH = ARTIFACTS_DIR / "conformal_calib.json"
EVAL_METRICS_PATH = ARTIFACTS_DIR / "eval_metrics.json"


CUSTOM_CSS = """
<style>
/* Clean layout & spacing */
.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2rem !important;
    max-width: 1380px !important;
}
/* Unified Telemetry Strip */
.cg-hud-bar {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 14px;
    color: #f8fafc;
}
.cg-hud-item {
    display: flex;
    flex-direction: column;
    gap: 3px;
}
.cg-hud-label {
    font-size: 0.72rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #94a3b8;
    font-weight: 600;
}
.cg-hud-value {
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.cg-hud-sub {
    font-size: 0.76rem;
    color: #cbd5e1;
}
/* Status pills */
.cg-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.cg-pill-ok { background: rgba(16, 185, 129, 0.16); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.35); }
.cg-pill-warn { background: rgba(245, 158, 11, 0.16); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.35); }
.cg-pill-err { background: rgba(239, 68, 68, 0.16); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.35); }

/* Clean role cards */
.cg-card {
    background: rgba(15, 23, 42, 0.03);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 12px;
}
.cg-card-dark {
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
}
.cg-card-title {
    font-size: 0.95rem;
    font-weight: 700;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.cg-muted {
    font-size: 0.84rem;
    color: #64748b;
}
.cg-sms-box {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78rem;
    background: #0b1220;
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 10px;
    padding: 10px 12px;
    word-break: break-all;
    margin: 6px 0;
}
.cg-alert-strip {
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 0.88rem;
    line-height: 1.45;
}
.cg-alert-ok { background: rgba(16, 185, 129, 0.10); border-left: 4px solid #10b981; }
.cg-alert-warn { background: rgba(245, 158, 11, 0.12); border-left: 4px solid #f59e0b; }
.cg-alert-err { background: rgba(239, 68, 68, 0.12); border-left: 4px solid #ef4444; }
.cg-alert-info { background: rgba(59, 130, 246, 0.10); border-left: 4px solid #3b82f6; }
</style>
"""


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
) -> None:
    idx = _step_for_km(trip_df, target_km)
    row = trip_df.iloc[idx]
    hz = LiveHazard(
        hazard_id=f"HZ-{len(st.session_state['hazards']) + 1:02d}",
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
    _append_event_log(hz.corridor_km, "Simülasyon", title_tr)


def _render_telemetry_bar(frame: LiveFrameEvaluation, is_tr: bool) -> None:
    if frame.decision.trigger_check_call or frame.active_hazards:
        sig_html = '<span class="cg-pill cg-pill-err">🚨 ACİL DURUM</span>'
    elif not frame.is_connected:
        sig_html = '<span class="cg-pill cg-pill-warn">📡 KÖR BÖLGE (4G YOK)</span>'
    else:
        sig_html = '<span class="cg-pill cg-pill-ok">🟢 4G AKTİF</span>'

    wx_short = (
        "❄️ Kar / Buzlanma"
        if frame.weather_severity >= 0.65
        else (
            frame.weather_summary_tr.split("•")[0]
            if is_tr
            else frame.weather_summary_en.split("•")[0]
        )
    )
    eta_txt = f"{frame.eta_window.lower_min:.0f}–{frame.eta_window.upper_min:.0f} dk"
    eta_sub = "%95 güven • Kör bölge" if frame.in_deadzone else "%95 güven • Açık yol"

    st.markdown(
        f"""
        <div class="cg-hud-bar">
            <div class="cg-hud-item">
                <span class="cg-hud-label">{"GÜZERGÂH & KONUM" if is_tr else "CORRIDOR & POS"}</span>
                <span class="cg-hud-value">O-4 • km {frame.corridor_km:.0f} / {frame.total_km:.0f}</span>
                <span class="cg-hud-sub">→ {html.escape(frame.next_landmark)}</span>
            </div>
            <div class="cg-hud-item">
                <span class="cg-hud-label">{"HIZ & EĞİM" if is_tr else "SPEED & GRADE"}</span>
                <span class="cg-hud-value">{frame.effective_speed_kmh:.0f} km/s <span style="font-size:0.78rem;color:#94a3b8">/ {frame.speed_limit_kmh:.0f}</span></span>
                <span class="cg-hud-sub">Rakım {frame.elevation_m:.0f} m • Eğim %{frame.grade_pct:.1f}</span>
            </div>
            <div class="cg-hud-item">
                <span class="cg-hud-label">{"BAĞLANTI & DURUM" if is_tr else "LINK STATUS"}</span>
                <span class="cg-hud-value">{sig_html}</span>
                <span class="cg-hud-sub">{html.escape(frame.deadzone_name or ("Kapsama normal" if is_tr else "Coverage normal"))}</span>
            </div>
            <div class="cg-hud-item">
                <span class="cg-hud-label">{"HAVA DURUMU" if is_tr else "WEATHER"}</span>
                <span class="cg-hud-value">{html.escape(wx_short)}</span>
                <span class="cg-hud-sub">Risk skoru: {frame.weather_severity:.2f}</span>
            </div>
            <div class="cg-hud-item">
                <span class="cg-hud-label">{"CONFORMAL ETA" if is_tr else "CONFORMAL ETA"}</span>
                <span class="cg-hud-value">{eta_txt}</span>
                <span class="cg-hud-sub">{eta_sub}</span>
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
    height: int = 340,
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
                data=[{"name": "O-4 İstanbul–Ankara", "path": path_coords}],
                get_path="path",
                get_width=1300,
                width_min_pixels=4,
                get_color=[148, 163, 184, 140],
            ),
            pdk.Layer(
                "PathLayer",
                data=[{"name": "Tamamlanan", "path": traveled_coords}],
                get_path="path",
                get_width=1900,
                width_min_pixels=5,
                get_color=[16, 185, 129, 235],
            ),
        ]

        if deadzone_map is not None and deadzone_map.segments:
            dz_points = pd.DataFrame(
                [
                    {
                        "name": f"Kör Bölge: {seg.name} ({seg.length_km:.1f} km)",
                        "latitude": (seg.entry_lat + seg.exit_lat) / 2.0,
                        "longitude": (seg.entry_lon + seg.exit_lon) / 2.0,
                        "radius": max(1800.0, seg.length_km * 460.0),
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
                    get_fill_color="[239, 68, 68, 75]",
                    get_line_color="[220, 38, 38, 190]",
                    line_width_min_pixels=1.5,
                    stroked=True,
                    pickable=True,
                )
            )

        if hazards:
            hz_df = pd.DataFrame(
                [
                    {
                        "name": f"Olay (km {h.corridor_km:.0f}): {h.title_tr}",
                        "latitude": h.latitude,
                        "longitude": h.longitude,
                        "radius": max(2600.0, h.radius_km * 320.0),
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
                    radius_min_pixels=11,
                    get_fill_color="[168, 85, 247, 150]",
                    get_line_color="[255, 255, 255, 240]",
                    line_width_min_pixels=2,
                    stroked=True,
                    pickable=True,
                )
            )

        if frame.decision.trigger_check_call or frame.active_hazards:
            truck_color, halo_color = [239, 68, 68, 255], [239, 68, 68, 110]
        elif frame.in_deadzone:
            truck_color, halo_color = [245, 158, 11, 255], [245, 158, 11, 110]
        else:
            truck_color, halo_color = [16, 185, 129, 255], [16, 185, 129, 95]

        truck_df = pd.DataFrame(
            [
                {
                    "name": f"34CG001 • km {frame.corridor_km:.1f} • {frame.effective_speed_kmh:.0f} km/s",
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
                    get_radius=6500,
                    radius_min_pixels=16,
                    get_fill_color=halo_color,
                    pickable=False,
                ),
                pdk.Layer(
                    "ScatterplotLayer",
                    data=truck_df,
                    get_position="[longitude, latitude]",
                    get_radius=3000,
                    radius_min_pixels=9,
                    get_fill_color=truck_color,
                    get_line_color=[255, 255, 255, 255],
                    line_width_min_pixels=2,
                    stroked=True,
                    pickable=True,
                ),
            ]
        )

        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                initial_view_state=pdk.ViewState(
                    latitude=frame.latitude,
                    longitude=frame.longitude,
                    zoom=8.2,
                    pitch=20,
                ),
                tooltip={"text": "{name}"},
            ),
            use_container_width=True,
            height=height,
        )
    except ImportError:
        st.map(trip_df.iloc[[frame.step_index]][["latitude", "longitude"]])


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
    # Mark active hazards at this location as handled so the truck resumes smoothly.
    ack_ids: set[str] = set(st.session_state.get("acknowledged_hazard_ids", []))
    for hz in frame.active_hazards:
        ack_ids.add(hz.hazard_id)
    st.session_state["acknowledged_hazard_ids"] = list(ack_ids)
    st.session_state["sim_step"] = int(st.session_state["sim_step"]) + 2
    st.session_state["is_playing"] = True
    _append_event_log(
        frame.corridor_km,
        source_lbl,
        f"{ext.event_type.upper()} (+{ext.estimated_delay_min} dk): {ext.evidence_quote}",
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
    st.markdown("### 🚛 Şoför Ekranı" if is_tr else "### 🚛 Driver Cab")

    # 1. Single Focused Road Advisory Card (only the most important alert!)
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
        extra_cnt = f" (+{len(driver_notifs) - 1} diğer uyarı)" if len(driver_notifs) > 1 else ""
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
            f'<div class="cg-alert-strip cg-alert-ok"><strong>{"Yol açık, ileride aktif bir tehlike yok." if is_tr else "Road clear, no active hazards ahead."}</strong></div>',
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

    # 2. Clean 2-tab Driver Comms: Voice (Mic + TTS) vs Quick Message
    drv_tab_voice, drv_tab_msg = st.tabs(
        [
            "🎙️ Sesli Destek" if is_tr else "🎙️ Voice",
            "💬 Hızlı Mesaj & SMS" if is_tr else "💬 Quick SMS",
        ]
    )
    with drv_tab_voice:
        c_tts, c_hint = st.columns([1.2, 1.8])
        with c_tts:
            if st.button(
                "🔊 Uyarıyı Dinle" if is_tr else "🔊 Play Alert", use_container_width=True
            ):
                _speak_browser_tts(spoken_text, "tr-TR" if is_tr else "en-US")
        with c_hint:
            st.caption(
                "4G yoksa sesiniz Gemini ile çözülüp **160-byte SMS**’e sıkıştırılır."
                if is_tr
                else "Offline voice reports are compressed into **160-byte SMS**."
            )

        audio_file = st.audio_input(
            "Mikrofona basıp durumu söyleyin" if is_tr else "Tap mic and speak",
        )
        if audio_file is not None and st.button(
            "🚀 Sesi Merkeze Gönder (Gemini)" if is_tr else "🚀 Send Voice (Gemini)",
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

    with drv_tab_msg:
        q1, q2, q3 = st.columns(3)
        presets = [
            ("🚗 Kaza (30 dk)", "Bolu tüneli çıkışında kaza var, yarım saat kitlendik."),
            ("🔧 Lastik (2 sa)", "Gerede rampasında lastik patladı, çekici 2 saat sürer."),
            ("❄️ Kar (45 dk)", "Yoğun kar ve buzlanma başladı, zincir takıyoruz 45 dakika gecikme."),
        ]
        for col, (lbl, txt) in zip((q1, q2, q3), presets):
            with col:
                if st.button(lbl, use_container_width=True):
                    st.session_state["driver_msg_draft"] = txt

        msg_in = st.text_input(
            "Şoför mesajı",
            value=st.session_state["driver_msg_draft"],
            label_visibility="collapsed",
        )
        st.session_state["driver_msg_draft"] = msg_in
        if st.button(
            "📤 Merkeze Gönder" if is_tr else "📤 Send to Dispatch",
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

    # Compact SMS Pill (only when an SMS exists!)
    latest_sms = frame.sms_encoded or (
        st.session_state["sms_history"][0] if st.session_state["sms_history"] else None
    )
    if latest_sms:
        st.markdown(
            f'<div class="cg-muted">📡 Son 160-Byte SMS ({len(latest_sms)}/{MAX_SMS_SEPTETS} karakter):</div>'
            f'<div class="cg-sms-box">{html.escape(latest_sms)}</div>',
            unsafe_allow_html=True,
        )


def _render_dispatch_panel(
    frame: LiveFrameEvaluation,
    *,
    is_tr: bool,
    lang: str,
    live_weather: dict[str, Optional[WeatherSnapshot]],
) -> None:
    st.markdown("### 🛰️ Koordinasyon Ekibi" if is_tr else "### 🛰️ Coordination Center")

    # 1. Single Clear System Decision Card
    if frame.decision.reason == AnomalyReason.NORMAL_CONNECTED and not frame.active_hazards:
        st.markdown(
            f'<div class="cg-alert-strip cg-alert-ok"><strong>✅ Normal Seyir</strong> — {"Araç 4G’de, rota normal. Şoförü aramaya gerek yok." if is_tr else "Truck online and on schedule."}</div>',
            unsafe_allow_html=True,
        )
    elif frame.decision.reason == AnomalyReason.EXPECTED_DEADZONE and not frame.active_hazards:
        st.markdown(
            f'<div class="cg-alert-strip cg-alert-warn"><strong>🛡️ Gereksiz Arama Önledi ({html.escape(frame.deadzone_name or "Kör Bölge")})</strong> — Sessizlik {frame.elapsed_silence_min:.0f} dk ≤ çıkış sınırı {frame.eta_window.upper_min:.0f} dk.</div>',
            unsafe_allow_html=True,
        )
    else:
        expl = html.escape(
            frame.decision.explanation_tr if is_tr else frame.decision.explanation_en
        )
        st.markdown(
            f'<div class="cg-alert-strip cg-alert-err"><strong>🚨 Müdahale Gerekiyor</strong> — {expl}</div>',
            unsafe_allow_html=True,
        )

    # 2. Latest AI Check-Call & Customer Notification (clean card!)
    ai_res: Optional[CheckCallResult] = st.session_state.get("last_ai_result")
    if ai_res is not None:
        ext = ai_res.extraction
        cust_msg = html.escape(ext.customer_message_tr if is_tr else ext.customer_message_en)
        quote_txt = html.escape(ext.evidence_quote)
        eta_line = (
            f"Güncel ETA: {ai_res.updated_eta_window.lower_min:.0f}–{ai_res.updated_eta_window.upper_min:.0f} dk"
            if ai_res.updated_eta_window
            else ""
        )
        st.markdown(
            f"""
            <div class="cg-card">
                <div class="cg-card-title">
                    <span>🤖 AI Raporu ({html.escape(ext.event_type.upper())} • +{ext.estimated_delay_min} dk)</span>
                    <span class="cg-muted">{html.escape(eta_line)}</span>
                </div>
                <div class="cg-muted" style="margin-bottom:8px;">Şoför: <em>“{quote_txt}”</em></div>
                <div class="cg-alert-strip cg-alert-ok" style="margin-bottom:0;">
                    <strong>📩 Müşteri Mesajı:</strong> {cust_msg}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 3. Compact 3-Metric Row + Download Report Button
    k1, k2, k3 = st.columns(3)
    k1.metric("Önlenen Arama", f"{st.session_state['avoided_calls']}")
    k2.metric("Gelen SMS", f"{len(st.session_state['sms_history'])}")
    k3.metric("Aktif Olay", f"{len(st.session_state['hazards'])}")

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
            "⬇️ Rapor İndir (.md)" if is_tr else "⬇️ Report (.md)",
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
            "⬇️ Günlük İndir (.csv)" if is_tr else "⬇️ Log (.csv)",
            data=log_csv,
            file_name=f"corridorguard_log_km{int(frame.corridor_km)}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # 4. Progressive disclosure: Event Log + Corridor Weather inside clean expanders
    with st.expander(f"📋 Olay Günlüğü ({len(st.session_state['event_log'])})", expanded=False):
        if st.session_state["event_log"]:
            log_df = pd.DataFrame(st.session_state["event_log"][:12]).rename(
                columns={"time": "Saat", "km": "KM", "source": "Kaynak", "message": "Olay"}
            )
            st.dataframe(log_df, use_container_width=True, hide_index=True)
        else:
            st.caption("Henüz olay kaydı yok. Sol menüden sürüşü başlatın veya yolda olay çıkarın.")

    with st.expander("🌤️ O-4 Canlı Hava Tahmini (Open-Meteo)", expanded=False):
        for city, snap in live_weather.items():
            if snap is not None:
                flags = ", ".join(snap.hazard_flags) if snap.hazard_flags else "Açık"
                st.write(
                    f"**{city}:** {snap.temperature_c:.1f}°C • Rüzgâr {snap.wind_speed_kmh:.0f} km/s • Yağış {snap.precipitation_mm:.1f} mm ({flags})"
                )
            else:
                st.write(f"**{city}:** Çevrimdışı önbellek")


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
        page_title="CorridorGuard",
        page_icon="🚛",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Initialize session state
    defaults: dict[str, Any] = {
        "sim_step": 185,
        "is_playing": False,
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
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    dz_map, predictor, trip_df, dz_df, metrics_data = _load_corridor_resources()
    live_weather = _fetch_live_corridor_weather()

    # =========================================================================
    # LEFT SIDEBAR: THE CLEAN "REMOTE CONTROL"
    # =========================================================================
    with st.sidebar:
        st.markdown("## 🚛 CorridorGuard")
        page = st.radio(
            "Menü",
            options=["sim", "metrics", "tools"],
            format_func=lambda x: {
                "sim": "🎮 Canlı Simülatör",
                "metrics": "📊 Gerçek Veri & Model",
                "tools": "📡 SMS & CSV Araçları",
            }[x],
            label_visibility="collapsed",
        )

        st.divider()

        if page == "sim" and trip_df is not None:
            max_step = len(trip_df) - 1
            curr_idx = max(0, min(max_step, int(st.session_state["sim_step"])))
            curr_km = float(trip_df.iloc[curr_idx].get("corridor_km", curr_idx))

            st.markdown("#### ▶️ Yolculuk Kumandası")
            p1, p2 = st.columns(2)
            with p1:
                play_lbl = "⏸ Durdur" if st.session_state["is_playing"] else "▶ Başlat"
                if st.button(play_lbl, type="primary", use_container_width=True):
                    new_state = not st.session_state["is_playing"]
                    st.session_state["is_playing"] = new_state
                    if new_state:
                        # Acknowledge any hazard currently under the truck so Play always moves forward.
                        ack_ids = set(st.session_state.get("acknowledged_hazard_ids", []))
                        for hz in st.session_state["hazards"]:
                            if abs(hz.corridor_km - curr_km) <= hz.radius_km:
                                ack_ids.add(hz.hazard_id)
                        st.session_state["acknowledged_hazard_ids"] = list(ack_ids)
                    st.rerun()
            with p2:
                if st.button("🔄 Sıfırla", use_container_width=True):
                    st.session_state["sim_step"] = 185
                    st.session_state["is_playing"] = False
                    st.session_state["hazards"] = []
                    st.session_state["acknowledged_hazard_ids"] = []
                    st.session_state["elapsed_dz_min"] = 0.0
                    st.session_state["avoided_calls"] = 0
                    st.session_state["triggered_calls"] = 0
                    st.session_state["event_log"] = []
                    st.session_state["sms_history"] = []
                    st.session_state["customer_messages"] = []
                    st.session_state["last_ai_result"] = None
                    st.rerun()

            slider_val = st.slider(
                f"Konum: km {curr_km:.0f} / 409",
                min_value=0,
                max_value=max_step,
                value=curr_idx,
            )
            if slider_val != curr_idx and not st.session_state["is_playing"]:
                st.session_state["sim_step"] = slider_val
                st.rerun()

            st.divider()
            st.markdown("#### ⚡ Yolda Olay Çıkar")
            st.caption("Tıkladığınız anda haritada olay oluşur ve iki ekran birden tepki verir.")
            if st.button("🚧 İleride Kaza (+15 km)", use_container_width=True):
                _inject_hazard(
                    trip_df,
                    kind="accident",
                    title_tr="O-4 Zincirleme Kaza",
                    title_en="O-4 Traffic Accident",
                    target_km=min(405.0, curr_km + 15.0),
                    radius_km=6.0,
                    severity="critical",
                    extra_delay_min=35.0,
                )
                st.rerun()
            if st.button("❄️ Kar & Buzlanma Başlat", use_container_width=True):
                _inject_hazard(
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
                st.rerun()
            if st.button("🧭 Rota Sapması (+4.5 km)", use_container_width=True):
                _inject_hazard(
                    trip_df,
                    kind="route_deviation",
                    title_tr="O-4 Koridorundan Sapma",
                    title_en="Route Deviation",
                    target_km=curr_km,
                    radius_km=10.0,
                    severity="critical",
                    deviation_km=4.5,
                )
                st.rerun()

            if st.session_state["hazards"] and st.button(
                "🧹 Olayları Temizle", use_container_width=True
            ):
                st.session_state["hazards"] = []
                st.session_state["acknowledged_hazard_ids"] = []
                st.rerun()

            st.divider()

        with st.expander("⚙️ Ayarlar (AI / Dil / Ses)", expanded=False):
            lang = st.radio(
                "Dil",
                ["tr", "en"],
                format_func=lambda x: "Türkçe" if x == "tr" else "English",
                horizontal=True,
            )
            has_gemini_env = bool(os.environ.get("GEMINI_API_KEY"))
            provider_name = st.selectbox(
                "AI Motoru",
                options=["gemini", "demo", "openai", "claude", "grok", "ollama"],
                index=0 if has_gemini_env else 1,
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
    # PAGE 1: CLEAN LIVE SIMULATOR
    # =========================================================================
    if page == "sim":
        if trip_df is None or dz_map is None:
            st.error("Koridor verisi bulunamadı (`data/processed/`).")
            return

        max_step = len(trip_df) - 1
        current_idx = max(0, min(max_step, int(st.session_state["sim_step"])))
        curr_km = float(trip_df.iloc[current_idx].get("corridor_km", current_idx))
        active_wx = (
            live_weather.get("İstanbul")
            if curr_km < 120
            else (live_weather.get("Bolu Dağı") if curr_km < 290 else live_weather.get("Ankara"))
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

        # Log significant transitions cleanly
        if frame.sms_encoded and (
            not st.session_state["sms_history"]
            or st.session_state["sms_history"][0] != frame.sms_encoded
        ):
            st.session_state["sms_history"].insert(0, frame.sms_encoded)
            _append_event_log(
                frame.corridor_km, "160B SMS", frame.sms_decoded_summary or "SMS alındı"
            )
        if frame.decision.suppressed_false_alarm:
            _append_event_log(
                frame.corridor_km,
                "Bastırma",
                f"Normal kör bölge ({frame.deadzone_name}) — arama önlendi.",
            )
        elif frame.decision.trigger_check_call:
            _append_event_log(
                frame.corridor_km,
                "Alarm",
                frame.decision.explanation_tr if is_tr else frame.decision.explanation_en,
            )

        # 1. Unified Sleek Telemetry Strip
        _render_telemetry_bar(frame, is_tr)

        # 2. Clean Role View Switcher
        view_mode = st.radio(
            "Görünüm",
            options=["split", "driver", "dispatch"],
            format_func=lambda x: {
                "split": "🔀 Genel Bakış (Şoför + Koordinasyon)",
                "driver": "🚛 Sadece Şoför Navigasyonu",
                "dispatch": "🛰️ Sadece Koordinasyon Ekibi",
            }[x],
            horizontal=True,
            label_visibility="collapsed",
        )

        # 3. Clean Interactive Map
        _render_live_map(
            trip_df,
            dz_map,
            frame,
            st.session_state["hazards"],
            height=300 if view_mode == "split" else 380,
        )

        # 4. Focused Role Workspace Below Map
        if view_mode == "split":
            left_col, right_col = st.columns(2, gap="large")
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

        # Smooth auto-play loop (pauses at most once per NEW unacknowledged critical event)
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
                else:
                    time.sleep(0.45)
                    st.session_state["sim_step"] = min(max_step, current_idx + 2)
                    st.rerun()
            else:
                st.session_state["is_playing"] = False

    # =========================================================================
    # PAGE 2: REAL DATA & MODEL METRICS
    # =========================================================================
    elif page == "metrics":
        st.title("📊 Gerçek Veri & Model Karnesi")
        if metrics_data is not None:
            ov = metrics_data["overall"]
            dz_m = metrics_data.get("dead_zone_subset") or {}
            op_m = metrics_data.get("open_road_subset") or {}
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Seferi (TUM)", f"{ov['n_samples']:,}")
            c2.metric("Ortalama Hata (MAE)", f"{ov['mae_min']:.2f} dk")
            c3.metric("Gerçek %95 Kapsama", f"%{ov['empirical_coverage'] * 100:.2f}")
            c4.metric(
                "Açık Yol / Kör Bölge MAE",
                f"{op_m.get('mae_min', 0):.1f} / {dz_m.get('mae_min', 0):.1f} dk",
            )
            with st.expander("Ham JSON Metrikleri"):
                st.json(metrics_data)

        st.divider()
        st.subheader("O-4 İstanbul – Bolu – Ankara Gerçek Kör Bölgeleri (Ookla + OSM)")
        if dz_df is not None and not dz_df.empty:
            cols = [
                c
                for c in [
                    "zone_id",
                    "name",
                    "length_km",
                    "has_tunnel",
                    "mean_download_kbps",
                    "max_grade_pct",
                    "risk_level",
                ]
                if c in dz_df.columns
            ]
            st.dataframe(dz_df[cols], use_container_width=True, hide_index=True)

    # =========================================================================
    # PAGE 3: SMS LAB & CSV UPLOAD
    # =========================================================================
    else:
        st.title("📡 160-Byte SMS & Filo CSV Araçları")
        t_sms, t_csv = st.tabs(["📡 160-Byte SMS & Gateway", "📂 Filo CSV Yükle"])

        with t_sms:
            l1, l2 = st.columns(2)
            with l1:
                vid_in = st.text_input("Plaka / Araç ID", value="34CG001")
                lat_in = st.number_input("Enlem", value=40.73512, format="%.5f")
                lon_in = st.number_input("Boylam", value=31.50128, format="%.5f")
            with l2:
                status_in = st.selectbox(
                    "Durum", options=[e.value for e in VehicleStatusCode], index=4
                )
                sev_in = st.selectbox("Önem", options=[0, 1, 2, 3], index=3)
                note_in = st.text_input("Not", value="Bolu tüneli çıkışı kaza, 30 dk")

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
            st.markdown(
                f'<div class="cg-sms-box">{html.escape(lab_encoded)}</div>', unsafe_allow_html=True
            )
            st.caption(f"{len(lab_encoded)} / {MAX_SMS_SEPTETS} GSM-7 septet • CRC-8 korumalı")

            phone = st.text_input("Test Telefonu (+905XXXXXXXXX)", value="")
            if phone.strip():
                st.markdown(
                    f"[📱 Telefonda SMS Olarak Aç (Ücretsiz)](sms:{phone.strip()}?&body={quote(lab_encoded)})"
                )

            with st.expander("Traccar Android SMS Gateway ile Gerçek SMS Gönder"):
                gw_url = st.text_input("Gateway URL", value="http://192.168.1.50:8082/")
                gw_token = st.text_input("Token (isteğe bağlı)", type="password")
                if st.button("Test SMS Gönder") and phone.strip():
                    try:
                        st.success(_send_via_traccar_gateway(gw_url, phone, lab_encoded, gw_token))
                    except Exception as exc:
                        st.error(f"Hata: {exc}")

            with st.expander("Gelen SMS Çözücü (CRC-8)"):
                inc = st.text_input("CG1 SMS", value=lab_encoded)
                if st.button("Çöz"):
                    try:
                        st.json(decode_sms(inc).model_dump(mode="json"))
                    except SMSCodecError as err:
                        st.error(str(err))

        with t_csv:
            vendor = st.selectbox("Format", options=["standard", "arvento", "mobiliz", "traccar"])
            up = st.file_uploader("CSV dosyası seçin", type=["csv"])
            if up is not None:
                user_df = CSVTelematicsAdapter(
                    io.StringIO(up.getvalue().decode("utf-8", errors="replace")), vendor=vendor
                ).load_dataframe()
                st.success(f"{len(user_df)} GPS kaydı yüklendi.")
                st.dataframe(user_df.head(20), use_container_width=True)
                if not user_df.empty and dz_map is not None:
                    res = ReplayEngine(deadzone_map=dz_map, eta_predictor=predictor).run(
                        user_df, lang=lang
                    )
                    st.metric(
                        "Önlenen Check-Call Oranı",
                        f"%{res.savings_report.suppression_rate_pct:.1f}",
                    )


if __name__ == "__main__":
    main()
