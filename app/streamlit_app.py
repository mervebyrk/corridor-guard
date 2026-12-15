"""CorridorGuard End-to-End Interactive Digital Twin: Driver Navigation + Coordination Center.

Features:
- Continuous live truck journey along the real O-4 Istanbul–Bolu–Ankara corridor (409.5 km)
- Live Road Hazard Injector: trigger accidents, snow/ice storms, 4G outages, breakdowns,
  route deviations, or dead-zone delays at ANY km and watch both screens react in real time
- Left: Driver In-Cab Navigation HUD (turn-by-turn landmark, speed/grade, live Open-Meteo
  weather, spoken Turkish TTS warnings, microphone voice check-in via Gemini multimodal audio,
  and 160-byte GSM-7 offline SMS fallback)
- Right: Coordination Center (live map with hazard pins, dual weather/incident alert feed,
  decoded 160-byte SMS receiver, Gemini AI Check-Call customer messages, and downloadable
  Markdown/CSV operational dispatch reports)
"""

from __future__ import annotations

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
    """Fetch real live Open-Meteo forecasts for Istanbul, Bolu Pass, and Ankara (with offline fallback)."""
    client = OpenMeteoClient(timeout=8.0)
    points = {
        "İstanbul (Başlangıç)": (40.92, 29.31),
        "Bolu Dağı Geçidi (Orta)": (40.735, 31.49),
        "Ankara (Varış)": (40.06, 32.58),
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
    """Trigger native browser Web Speech API TTS to read critical alerts aloud to the driver."""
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


def _render_live_map(
    trip_df: pd.DataFrame,
    deadzone_map: Optional[DeadZoneMap],
    frame: LiveFrameEvaluation,
    hazards: list[LiveHazard],
) -> None:
    """Render live PyDeck map with route, real red dead zones, user-injected hazards, and truck."""
    try:
        import pydeck as pdk

        path_coords = [
            [float(r.longitude), float(r.latitude)] for r in trip_df.itertuples(index=False)
        ]
        traveled_coords = path_coords[: max(2, frame.step_index + 1)]

        layers: list[Any] = [
            pdk.Layer(
                "PathLayer",
                data=[{"name": "O-4 İstanbul–Bolu–Ankara", "path": path_coords}],
                get_path="path",
                get_width=1400,
                width_min_pixels=4,
                get_color=[96, 165, 250, 130],
            ),
            pdk.Layer(
                "PathLayer",
                data=[{"name": "Gidilen Mesafe", "path": traveled_coords}],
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
                        "name": f"📡 Kör Bölge: {seg.name} ({seg.length_km:.1f} km)",
                        "latitude": (seg.entry_lat + seg.exit_lat) / 2.0,
                        "longitude": (seg.entry_lon + seg.exit_lon) / 2.0,
                        "radius": max(1800.0, seg.length_km * 470.0),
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
                    get_fill_color="[239, 68, 68, 85]",
                    get_line_color="[220, 38, 38, 210]",
                    line_width_min_pixels=2,
                    stroked=True,
                    pickable=True,
                )
            )

        if hazards:
            hz_df = pd.DataFrame(
                [
                    {
                        "name": f"⚡ Olay (km {h.corridor_km:.0f}): {h.title_tr}",
                        "latitude": h.latitude,
                        "longitude": h.longitude,
                        "radius": max(2800.0, h.radius_km * 350.0),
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
                    get_fill_color="[168, 85, 247, 140]",
                    get_line_color="[255, 255, 255, 240]",
                    line_width_min_pixels=2,
                    stroked=True,
                    pickable=True,
                )
            )

        if frame.decision.trigger_check_call or frame.active_hazards:
            truck_color = [239, 68, 68, 255]
            halo_color = [239, 68, 68, 115]
        elif frame.in_deadzone:
            truck_color = [245, 158, 11, 255]
            halo_color = [245, 158, 11, 110]
        else:
            truck_color = [16, 185, 129, 255]
            halo_color = [16, 185, 129, 100]

        truck_df = pd.DataFrame(
            [
                {
                    "name": f"🚛 34CG001 | km {frame.corridor_km:.1f} | {frame.effective_speed_kmh:.0f} km/s",
                    "latitude": frame.latitude,
                    "longitude": frame.longitude,
                }
            ]
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=truck_df,
                get_position="[longitude, latitude]",
                get_radius=7000,
                radius_min_pixels=17,
                get_fill_color=halo_color,
                pickable=False,
            )
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=truck_df,
                get_position="[longitude, latitude]",
                get_radius=3200,
                radius_min_pixels=9,
                get_fill_color=truck_color,
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=2,
                stroked=True,
                pickable=True,
            )
        )

        view_state = pdk.ViewState(
            latitude=frame.latitude,
            longitude=frame.longitude,
            zoom=8.1,
            pitch=25,
        )
        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                initial_view_state=view_state,
                tooltip={"text": "{name}"},
            ),
            use_container_width=True,
        )
    except ImportError:
        st.map(trip_df.iloc[[frame.step_index]][["latitude", "longitude"]])


def _append_event_log(km: float, source: str, message: str) -> None:
    log: list[dict[str, str]] = st.session_state["event_log"]
    if log and log[0]["message"] == message and log[0]["km"] == f"{km:.1f}":
        return
    log.insert(
        0,
        {
            "time": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            "km": f"{km:.1f}",
            "source": source,
            "message": message,
        },
    )
    st.session_state["event_log"] = log[:40]


def _step_for_km(trip_df: pd.DataFrame, target_km: float) -> int:
    if "corridor_km" not in trip_df.columns:
        return min(len(trip_df) - 1, max(0, int(target_km)))
    diffs = (trip_df["corridor_km"] - target_km).abs()
    return int(diffs.idxmin())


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
    _append_event_log(hz.corridor_km, "⚡ Simülasyon", f"Yolda olay çıkarıldı: {title_tr}")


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
        page_title="CorridorGuard — Şoför Navigasyonu & Koordinasyon Simülatörü",
        page_icon="🚛",
        layout="wide",
    )

    # Session state setup
    defaults: dict[str, Any] = {
        "sim_step": 185,  # Starts right before Bolu Mountain Pass for instant excitement!
        "is_playing": False,
        "hazards": [],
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

    # Clean minimal sidebar
    lang = st.sidebar.radio(
        "Dil / Language",
        options=["tr", "en"],
        format_func=lambda x: "🇹🇷 Türkçe" if x == "tr" else "🇬🇧 English",
        horizontal=True,
    )
    is_tr = lang == "tr"

    has_gemini_env = bool(os.environ.get("GEMINI_API_KEY"))
    st.sidebar.markdown("### 🤖 AI & Sesli Destek Motoru" if is_tr else "### 🤖 AI & Voice Engine")
    provider_name = st.sidebar.selectbox(
        "Yapay Zekâ Sağlayıcısı" if is_tr else "AI Provider",
        options=["gemini", "demo", "openai", "claude", "grok", "ollama"],
        index=0 if has_gemini_env else 1,
        format_func=lambda p: {
            "gemini": "✨ Google Gemini (Sesli + Metin Canlı)"
            if has_gemini_env
            else "✨ Google Gemini (API Anahtarı)",
            "demo": "⚡ Demo Modu (Anahtarsız, Metin)",
            "openai": "OpenAI (BYOK)",
            "claude": "Anthropic Claude (BYOK)",
            "grok": "xAI Grok (BYOK)",
            "ollama": "Yerel Ollama",
        }[p],
    )
    custom_api_key = ""
    if provider_name not in ("demo", "ollama") and not (
        provider_name == "gemini" and has_gemini_env
    ):
        custom_api_key = st.sidebar.text_input(
            "API Anahtarı" if is_tr else "API Key", type="password"
        )
    elif provider_name == "gemini" and has_gemini_env:
        st.sidebar.success(
            "Gemini API (Sesli + Metin) aktif." if is_tr else "Gemini API (Voice + Text) ready."
        )

    auto_tts = st.sidebar.toggle(
        "🔊 Kritik uyarıları sesli oku (TTS)" if is_tr else "🔊 Speak critical alerts aloud (TTS)",
        value=False,
    )

    dz_map, predictor, trip_df, dz_df, metrics_data = _load_corridor_resources()
    live_weather = _fetch_live_corridor_weather()

    st.title(
        "🚛 CorridorGuard"
        + (
            " — Şoför Navigasyonu & Koordinasyon Simülatörü"
            if is_tr
            else " — Driver Navigation & Dispatch Simulator"
        )
    )
    st.caption(
        "Kamyonu İstanbul → Bolu Dağı → Ankara hattında sürün, **istediğiniz an yolda kaza / kar / sinyal kesintisi / arıza çıkarın** ve hem **Şoför Navigasyonunun** hem **Koordinasyon Ekibinin** tepkisini canlı test edin."
        if is_tr
        else "Drive along the real O-4 Istanbul–Bolu–Ankara corridor, **inject live road hazards at any km**, and test both **Driver Navigation** and **Coordination Center** reactions end-to-end."
    )

    tab_live, tab_data, tab_csv, tab_sms = st.tabs(
        [
            "🎮 Canlı Yolculuk & Olay Testi" if is_tr else "🎮 Live Journey & Fault Lab",
            "📊 Gerçek Veri & Model Karnesi" if is_tr else "📊 Real Data & Model Metrics",
            "📂 Kendi Filo CSV’ni Yükle" if is_tr else "📂 Upload Fleet CSV",
            "📡 160-Byte SMS & Gateway Testi" if is_tr else "📡 160-Byte SMS & Gateway Lab",
        ]
    )

    # =========================================================================
    # TAB 1: FULL END-TO-END LIVE JOURNEY + FAULT INJECTION + VOICE + DISPATCH
    # =========================================================================
    with tab_live:
        if trip_df is None or dz_map is None:
            st.error("Gerçek koridor dosyaları (`data/processed/*.parquet`) bulunamadı.")
            return

        max_step = len(trip_df) - 1
        current_idx = max(0, min(max_step, int(st.session_state["sim_step"])))
        curr_km = float(trip_df.iloc[current_idx].get("corridor_km", current_idx))

        # Pick nearest real live Open-Meteo snapshot along O-4
        active_wx: Optional[WeatherSnapshot] = (
            live_weather.get("İstanbul (Başlangıç)")
            if curr_km < 120
            else (
                live_weather.get("Bolu Dağı Geçidi (Orta)")
                if curr_km < 290
                else live_weather.get("Ankara (Varış)")
            )
        )

        # ---------------------------------------------------------------------
        # TOP BAR 1: Live Journey Movement Controls
        # ---------------------------------------------------------------------
        m1, m2, m3, m4, m5 = st.columns([1.1, 1.3, 1.1, 3.0, 1.3])
        with m1:
            if st.button("◀ 10 km Geri" if is_tr else "◀ -10 km", use_container_width=True):
                st.session_state["is_playing"] = False
                st.session_state["sim_step"] = max(0, current_idx - 8)
                st.rerun()
        with m2:
            play_txt = (
                ("⏸ Durdur" if is_tr else "⏸ Pause")
                if st.session_state["is_playing"]
                else ("▶ Sürüşü Başlat" if is_tr else "▶ Start Driving")
            )
            if st.button(play_txt, type="primary", use_container_width=True):
                st.session_state["is_playing"] = not st.session_state["is_playing"]
                st.rerun()
        with m3:
            if st.button("10 km İleri ▶" if is_tr else "+10 km ▶", use_container_width=True):
                st.session_state["is_playing"] = False
                st.session_state["sim_step"] = min(max_step, current_idx + 8)
                st.rerun()
        with m4:
            slider_val = st.slider(
                "Koridor Konumu",
                min_value=0,
                max_value=max_step,
                value=current_idx,
                label_visibility="collapsed",
            )
            if slider_val != current_idx and not st.session_state["is_playing"]:
                st.session_state["sim_step"] = slider_val
                current_idx = slider_val
        with m5:
            if st.button("🔄 Sıfırla" if is_tr else "🔄 Reset", use_container_width=True):
                st.session_state["sim_step"] = 185
                st.session_state["is_playing"] = False
                st.session_state["hazards"] = []
                st.session_state["elapsed_dz_min"] = 0.0
                st.session_state["avoided_calls"] = 0
                st.session_state["triggered_calls"] = 0
                st.session_state["event_log"] = []
                st.session_state["sms_history"] = []
                st.session_state["customer_messages"] = []
                st.session_state["last_ai_result"] = None
                st.rerun()

        # ---------------------------------------------------------------------
        # TOP BAR 2: Interactive "Yolda Hata / Olay Çıkar" Studio!
        # ---------------------------------------------------------------------
        st.markdown(
            "#### ⚡ Yolda Olay / Hata Çıkar (İstediğiniz An Tıklayın, Sistemin Tepkisini Görün)"
            if is_tr
            else "#### ⚡ Inject Live Road Hazards (Click Anytime to Test System Reaction)"
        )
        h1, h2, h3, h4, h5, h6 = st.columns(6)
        with h1:
            if st.button(
                "🚧 İleride Kaza (+15 km)" if is_tr else "🚧 Accident Ahead",
                use_container_width=True,
            ):
                _inject_hazard(
                    trip_df,
                    kind="accident",
                    title_tr="O-4 Zincirleme Kaza (Yol Daraldı)",
                    title_en="O-4 Traffic Accident Ahead",
                    target_km=min(405.0, curr_km + 15.0),
                    radius_km=6.0,
                    severity="critical",
                    extra_delay_min=35.0,
                )
                st.rerun()
        with h2:
            if st.button(
                "❄️ Kar & Buzlanma" if is_tr else "❄️ Snow / Ice Storm", use_container_width=True
            ):
                _inject_hazard(
                    trip_df,
                    kind="severe_weather",
                    title_tr="Yoğun Kar Yağışı & Gizli Buzlanma",
                    title_en="Heavy Snow & Black-Ice Storm",
                    target_km=curr_km + 4.0,
                    radius_km=28.0,
                    severity="high",
                    extra_delay_min=20.0,
                    weather_override=0.85,
                )
                st.rerun()
        with h3:
            if st.button(
                "📡 4G Sinyalini Kes" if is_tr else "📡 Cut 4G Signal", use_container_width=True
            ):
                _inject_hazard(
                    trip_df,
                    kind="signal_outage",
                    title_tr="Kör Bölge / 4G Kesintisi",
                    title_en="Cellular Dead-Zone Outage",
                    target_km=curr_km,
                    radius_km=16.0,
                    severity="medium",
                    extra_silence_min=10.0,
                )
                st.rerun()
        with h4:
            if st.button(
                "⏱️ Kör Bölge +55 dk" if is_tr else "⏱️ Overdue +55m", use_container_width=True
            ):
                _inject_hazard(
                    trip_df,
                    kind="deadzone_delay",
                    title_tr="Kör Bölgede Süre Aşımı (Çıkış Gecikti)",
                    title_en="Dead-Zone Exit Window Overdue",
                    target_km=curr_km,
                    radius_km=16.0,
                    severity="critical",
                    extra_silence_min=65.0,
                    extra_delay_min=45.0,
                )
                st.rerun()
        with h5:
            if st.button("🔧 Araç Arızası" if is_tr else "🔧 Breakdown", use_container_width=True):
                _inject_hazard(
                    trip_df,
                    kind="breakdown",
                    title_tr="Ağır Vasıta Mekanik / Lastik Arızası",
                    title_en="Heavy-Truck Mechanical Breakdown",
                    target_km=curr_km,
                    radius_km=8.0,
                    severity="critical",
                    extra_delay_min=90.0,
                )
                st.rerun()
        with h6:
            if st.button(
                "🧭 Rota Sapması" if is_tr else "🧭 Route Deviation", use_container_width=True
            ):
                _inject_hazard(
                    trip_df,
                    kind="route_deviation",
                    title_tr="O-4 Koridorundan 4.5 km Sapma",
                    title_en="4.5 km Corridor Route Deviation",
                    target_km=curr_km,
                    radius_km=10.0,
                    severity="critical",
                    deviation_km=4.5,
                )
                st.rerun()

        # Evaluate current live frame across ALL subsystems
        frame = evaluate_live_frame(
            trip_df=trip_df,
            step_index=current_idx,
            deadzone_map=dz_map,
            hazards=st.session_state["hazards"],
            eta_predictor=predictor,
            weather_snapshot=active_wx,
            elapsed_deadzone_min=float(st.session_state["elapsed_dz_min"]),
        )

        # Track live SMS & Check-Call logs without duplicates
        if frame.sms_encoded and (
            not st.session_state["sms_history"]
            or st.session_state["sms_history"][0] != frame.sms_encoded
        ):
            st.session_state["sms_history"].insert(0, frame.sms_encoded)
            _append_event_log(
                frame.corridor_km,
                "📡 160B SMS",
                f"Çevrimdışı acil SMS alındı ({len(frame.sms_encoded)}/160 karakter): {frame.sms_decoded_summary}",
            )
        if frame.decision.suppressed_false_alarm:
            _append_event_log(
                frame.corridor_km,
                "🛡️ Bastırma",
                f"Kör bölge normal geçiş ({frame.deadzone_name}) — gereksiz şoför araması önlendi.",
            )
        elif frame.decision.trigger_check_call:
            _append_event_log(
                frame.corridor_km,
                "🚨 Alarm",
                frame.decision.explanation_tr if is_tr else frame.decision.explanation_en,
            )

        # Live Map across full width
        _render_live_map(trip_df, dz_map, frame, st.session_state["hazards"])

        # Real-time Open-Meteo Corridor Weather Strip (Visible to BOTH Driver & Coordination)
        w1, w2, w3 = st.columns(3)
        for col, (city_label, snap) in zip((w1, w2, w3), live_weather.items()):
            with col:
                if snap is not None:
                    flag_str = (
                        ", ".join(snap.hazard_flags)
                        if snap.hazard_flags
                        else ("Açık" if is_tr else "Clear")
                    )
                    st.caption(
                        f"**🌤️ {city_label}:** {snap.temperature_c:.1f}°C • Rüzgâr {snap.wind_speed_kmh:.0f} km/s • Yağış {snap.precipitation_mm:.1f} mm ({flag_str})"
                    )
                else:
                    st.caption(f"**🌤️ {city_label}:** Çevrimdışı önbellek aktif")

        st.divider()

        # =====================================================================
        # SPLIT SCREEN: LEFT = DRIVER NAVIGATION HUD | RIGHT = COORDINATION CENTER
        # =====================================================================
        col_driver, col_dispatch = st.columns(2, gap="large")

        # ---------------------------------------------------------------------
        # LEFT: 🚛 DRIVER IN-CAB NAVIGATION & OFFLINE VOICE/SMS ASSISTANT
        # ---------------------------------------------------------------------
        with col_driver:
            st.header(
                "🚛 Şoför Ekranı — Kabin İçi Navigasyon"
                if is_tr
                else "🚛 Driver In-Cab Navigation HUD"
            )

            # Navigation Turn-by-Turn & Speed HUD
            nav_badge = "🟢 4G BAĞLI" if frame.is_connected else "🔴 ÇEKMİYOR — ÇEVRİMDIŞI MOD"
            st.info(
                f"### ⬆️ O-4 / TEM — Ankara Yönü  |  `{nav_badge}`\n"
                f"**Sonraki Nokta:** {frame.next_landmark} • **Kalan Mesafe:** {frame.remaining_km:.0f} km\n\n"
                f"**Hız:** `{frame.effective_speed_kmh:.0f} km/s` *(Güvenli Sınır: {frame.speed_limit_kmh:.0f} km/s)* • "
                f"**Rakım:** `{frame.elevation_m:.0f} m` • **Eğim:** `%{frame.grade_pct:.1f}`"
            )

            # Live Weather & Road Hazards for Driver
            if frame.weather_severity >= 0.45:
                st.error(
                    f"**Hava Durumu Uyarısı:** {frame.weather_summary_tr if is_tr else frame.weather_summary_en}"
                )
            else:
                st.caption(
                    f"**Anlık Yol Havası:** {frame.weather_summary_tr if is_tr else frame.weather_summary_en}"
                )

            # Upcoming dead-zone or active notifications to driver
            driver_notifs = [n for n in frame.notifications if n.audience in ("both", "driver")]
            voice_script_parts: list[str] = []
            for notif in driver_notifs:
                msg = notif.message_tr if is_tr else notif.message_en
                if notif.level == "critical":
                    st.error(f"🚨 {msg}")
                elif notif.level == "warning":
                    st.warning(f"⚠️ {msg}")
                else:
                    st.info(f"ℹ️ {msg}")
                vp = notif.voice_prompt_tr if is_tr else notif.voice_prompt_en
                if vp:
                    voice_script_parts.append(vp)

            if not driver_notifs:
                st.success(
                    "✅ Önünüzde bildirilmiş kaza veya şiddetli hava riski yok. Güvenli sürüşler."
                    if is_tr
                    else "✅ No active road hazards or severe weather ahead. Safe driving."
                )

            # Spoken TTS Assistant for Driver (Hands-Free Safety!)
            combined_voice = (
                " ".join(voice_script_parts)
                if voice_script_parts
                else (
                    f"O-4 Ankara yönünde ilerliyorsunuz. Kalan mesafe {int(frame.remaining_km)} kilometre. Yol açık."
                    if is_tr
                    else f"Cruising on O-4 toward Ankara. {int(frame.remaining_km)} kilometers remaining. Road clear."
                )
            )
            if st.button(
                "🔊 Navigasyon Uyarısını Sesli Dinle (TTS)"
                if is_tr
                else "🔊 Play Spoken Driver Alert (TTS)",
                use_container_width=True,
            ):
                _speak_browser_tts(combined_voice, "tr-TR" if is_tr else "en-US")
            if (
                auto_tts
                and voice_script_parts
                and combined_voice != st.session_state["last_spoken_text"]
            ):
                st.session_state["last_spoken_text"] = combined_voice
                _speak_browser_tts(combined_voice, "tr-TR" if is_tr else "en-US")

            st.divider()

            # Offline / Check-Call Driver Communication (VOICE MIC + 1-TAP + 160B SMS!)
            st.subheader(
                "🎙️ Çekmeyen Yerde Sesli / Mesajlı Bildirim"
                if is_tr
                else "🎙️ Offline Voice & 160-Byte SMS Driver Check-In"
            )
            if not frame.is_connected:
                st.warning(
                    "📡 **4G internet şu an yok!** Konuşmanız veya tek tuşla seçiminiz **160-byte GSM-7 SMS** ile merkeze iletilmeye hazır."
                    if is_tr
                    else "📡 **No 4G signal!** Your voice or quick status will be transmitted over **160-byte GSM-7 SMS**."
                )

            # Native Microphone Audio Recording -> Gemini Multimodal Audio!
            audio_file = st.audio_input(
                "🎙️ Mikrofona Basıp Konuşun (Örn: 'Bolu çıkışında kaza var yarım saat kitlendik')"
                if is_tr
                else "🎙️ Press Mic & Speak (e.g., 'Accident after Bolu exit, stuck 30 minutes')"
            )
            if audio_file is not None:
                if st.button(
                    "🚀 Ses Kaydını Gemini AI ile İşle & Merkeze İlet"
                    if is_tr
                    else "🚀 Process Voice via Gemini AI & Send to Dispatch",
                    type="primary",
                    use_container_width=True,
                ):
                    with st.spinner(
                        "Gemini ses kaydınızı dinleyip olayı çıkarıyor..."
                        if is_tr
                        else "Gemini listening to driver audio..."
                    ):
                        try:
                            voice_agent = CheckCallAgent(
                                provider_config=ProviderConfig(
                                    provider="gemini"
                                    if (provider_name == "gemini" or has_gemini_env)
                                    else provider_name,  # type: ignore[arg-type]
                                    api_key=custom_api_key or None,
                                )
                            )
                            res = voice_agent.process_driver_audio(
                                audio_file.getvalue(),
                                mime_type=audio_file.type or "audio/wav",
                                current_eta_window=frame.eta_window,
                                vehicle_context={
                                    "vehicle_id": "34CG001",
                                    "corridor_km": frame.corridor_km,
                                    "deadzone_name": frame.deadzone_name,
                                },
                            )
                            st.session_state["last_ai_result"] = res
                            ext = res.extraction
                            st.session_state["customer_messages"].insert(
                                0, ext.customer_message_tr if is_tr else ext.customer_message_en
                            )
                            # Pack structured voice summary into 160-byte GSM-7 SMS if offline!
                            sms_pkt = encode_sms(
                                TelemetrySMSPacket(
                                    vehicle_id="34CG001",
                                    timestamp=datetime.now(timezone.utc),
                                    latitude=frame.latitude,
                                    longitude=frame.longitude,
                                    speed_kmh=frame.effective_speed_kmh,
                                    heading_deg=95.0,
                                    status=VehicleStatusCode.ACCIDENT
                                    if ext.event_type == "trafik"
                                    else VehicleStatusCode.BREAKDOWN,
                                    severity=AnomalySeverity.CRITICAL
                                    if ext.severity in ("high", "critical")
                                    else AnomalySeverity.WARNING,
                                    signal_bars=1 if not frame.is_connected else 4,
                                    note=f"{ext.event_type} +{ext.estimated_delay_min}m: {ext.evidence_quote[:55]}",
                                )
                            )
                            st.session_state["sms_history"].insert(0, sms_pkt)
                            _append_event_log(
                                frame.corridor_km,
                                "🎙️ Sesli Bildirim",
                                f"Şoför sesi çözüldü ({ext.event_type.upper()}, +{ext.estimated_delay_min} dk): '{ext.evidence_quote}'",
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Sesli analiz hatası: {exc}")

            # 1-Tap Quick Status + Text Fallback
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("🚗 Kaza (30 dk)", use_container_width=True):
                    st.session_state["driver_msg_draft"] = (
                        "Bolu tüneli çıkışında kaza var, yarım saat kitlendik."
                    )
            with b2:
                if st.button("🔧 Lastik (2 sa)", use_container_width=True):
                    st.session_state["driver_msg_draft"] = (
                        "Gerede rampasında lastik patladı, çekici bekliyorum 2 saat sürer."
                    )
            with b3:
                if st.button("❄️ Kar (45 dk)", use_container_width=True):
                    st.session_state["driver_msg_draft"] = (
                        "Yoğun kar ve buzlanma başladı, zincir takıyoruz 45 dakika gecikme."
                    )

            drv_text = st.text_input(
                "Veya kısa mesaj yazın" if is_tr else "Or type a short message",
                value=st.session_state["driver_msg_draft"],
            )
            st.session_state["driver_msg_draft"] = drv_text

            if st.button(
                f"📤 Merkeze Bildir ({provider_name.upper()} + 160-Byte SMS)"
                if is_tr
                else f"📤 Send to Dispatch ({provider_name.upper()} + 160-Byte SMS)",
                use_container_width=True,
            ):
                with st.spinner("İşleniyor..."):
                    try:
                        agent = CheckCallAgent(
                            provider_config=ProviderConfig(
                                provider=provider_name,  # type: ignore[arg-type]
                                api_key=custom_api_key or None,
                            )
                        )
                        res = agent.process_driver_response(
                            drv_text,
                            current_eta_window=frame.eta_window,
                            vehicle_context={
                                "vehicle_id": "34CG001",
                                "corridor_km": frame.corridor_km,
                                "deadzone_name": frame.deadzone_name,
                            },
                        )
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
                                status=VehicleStatusCode.ACCIDENT
                                if ext.event_type == "trafik"
                                else VehicleStatusCode.WEATHER_DELAY,
                                severity=AnomalySeverity.WARNING,
                                signal_bars=1 if not frame.is_connected else 4,
                                note=f"{ext.event_type} +{ext.estimated_delay_min}m: {drv_text[:55]}",
                            )
                        )
                        st.session_state["sms_history"].insert(0, sms_pkt)
                        _append_event_log(
                            frame.corridor_km,
                            "💬 Şoför Mesajı",
                            f"{ext.event_type.upper()} (+{ext.estimated_delay_min} dk) — {ext.summary_tr if is_tr else ext.summary_en}",
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Hata: {exc}")

            # Live 160-Byte SMS Packet Bubble
            latest_sms = frame.sms_encoded or (
                st.session_state["sms_history"][0] if st.session_state["sms_history"] else None
            )
            if latest_sms:
                st.caption(
                    f"📡 **Son 160-Byte GSM-7 SMS Paketi ({len(latest_sms)}/{MAX_SMS_SEPTETS} karakter, CRC-8):**"
                )
                st.code(latest_sms, language="text")

        # ---------------------------------------------------------------------
        # RIGHT: 🛰️ COORDINATION CENTER (DISPATCH TOWER + REPORTS)
        # ---------------------------------------------------------------------
        with col_dispatch:
            st.header(
                "🛰️ Koordinasyon Ekibi — Kontrol Kulesi"
                if is_tr
                else "🛰️ Coordination Center — Control Tower"
            )

            # Live Dispatch KPIs
            d1, d2, d3 = st.columns(3)
            d1.metric(
                "Kalibre ETA (%95)" if is_tr else "Calibrated ETA (95%)",
                f"{frame.eta_window.lower_min:.0f}–{frame.eta_window.upper_min:.0f} dk",
                "Kör bölge rejimi" if frame.in_deadzone else "Açık yol rejimi",
            )
            d2.metric(
                "Önlenen Arama" if is_tr else "Calls Avoided",
                f"{st.session_state['avoided_calls']}",
                f"Gerçek alarm: {st.session_state['triggered_calls']}",
            )
            d3.metric(
                "Gelen 160B SMS" if is_tr else "160B SMS Received",
                f"{len(st.session_state['sms_history'])}",
                f"Aktif olay: {len(frame.active_hazards)}",
            )

            # Dispatch Traffic-Light Decision Banner
            if frame.decision.reason == AnomalyReason.NORMAL_CONNECTED and not frame.active_hazards:
                st.success(
                    "✅ **Normal Seyir:** Araç 4G’de, rota ve hız normal. Müdahale gerekmiyor."
                    if is_tr
                    else "✅ **Normal Transit:** Truck online and on schedule."
                )
            elif (
                frame.decision.reason == AnomalyReason.EXPECTED_DEADZONE
                and not frame.active_hazards
            ):
                st.warning(
                    f"🟡 **Bilinen Kör Bölge ({frame.deadzone_name}) — Şoförü Aramanıza Gerek Yok!**\n\n"
                    f"Geçen sessizlik: `{frame.elapsed_silence_min:.0f} dk` ≤ Kalibre çıkış üst sınırı: `{frame.eta_window.upper_min:.0f} dk`."
                    if is_tr
                    else f"🟡 **Known Dead Zone ({frame.deadzone_name}) — Check-Call Suppressed!**"
                )
            else:
                st.error(
                    f"🚨 **OPERASYONEL MÜDAHALE GEREKİYOR!**\n\n"
                    f"{frame.decision.explanation_tr if is_tr else frame.decision.explanation_en}"
                )

            # Show latest AI Check-Call Resolution + Customer Message
            ai_res: Optional[CheckCallResult] = st.session_state.get("last_ai_result")
            if ai_res is not None:
                ext = ai_res.extraction
                st.markdown(f"**🤖 AI Check-Call Raporu (`{ai_res.provider_name.upper()}`):**")
                st.info(
                    f"**Kategori:** `{ext.event_type.upper()}` • **Gecikme:** `+{ext.estimated_delay_min} dk` • "
                    f"**Sevk Müdahalesi:** `{'EVET' if ext.requires_dispatch_intervention else 'HAYIR'}`\n\n"
                    f"**Şoför İfadesi (Kanıt):** *“{ext.evidence_quote}”*\n\n"
                    f"{ext.summary_tr if is_tr else ext.summary_en}"
                )
                st.success(
                    f"**📩 Müşteriye Hazır Bilgilendirme:**\n\n{ext.customer_message_tr if is_tr else ext.customer_message_en}"
                )
                if ai_res.updated_eta_window is not None:
                    uw = ai_res.updated_eta_window
                    st.caption(
                        f"🔄 Güncellenmiş Conformal ETA: **{uw.lower_min:.0f}–{uw.upper_min:.0f} dk** (%95 güven)"
                    )

            # Dispatch Live Chronological Event Log
            st.subheader(
                "📋 Canlı Olay & Uyarı Günlüğü" if is_tr else "📋 Live Dispatch Event Feed"
            )
            if st.session_state["event_log"]:
                st.dataframe(
                    pd.DataFrame(st.session_state["event_log"][:12]),
                    use_container_width=True,
                    hide_index=True,
                    height=220,
                )
            else:
                st.caption(
                    "Sürüşü başlatın veya yukarıdaki **⚡ Yolda Olay Çıkar** butonlarından birine basın; tüm olaylar burada anlık kaydedilecek."
                    if is_tr
                    else "Start driving or inject a road hazard above to populate the live dispatch log."
                )

            # Downloadable Operational Report!
            st.subheader("📄 Koordinasyon Raporu Al" if is_tr else "📄 Download Dispatch Report")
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
            r1, r2 = st.columns(2)
            with r1:
                st.download_button(
                    "⬇️ Sefer Raporu İndir (.md)" if is_tr else "⬇️ Download Report (.md)",
                    data=report_md,
                    file_name=f"corridorguard_rapor_km{int(frame.corridor_km)}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with r2:
                log_csv = (
                    pd.DataFrame(st.session_state["event_log"]).to_csv(index=False)
                    if st.session_state["event_log"]
                    else "time,km,source,message\n"
                )
                st.download_button(
                    "⬇️ Olay Günlüğü İndir (.csv)" if is_tr else "⬇️ Download Event Log (.csv)",
                    data=log_csv,
                    file_name=f"corridorguard_log_km{int(frame.corridor_km)}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        # Auto-play loop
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
                if frame.decision.trigger_check_call:
                    st.session_state["triggered_calls"] = (
                        int(st.session_state["triggered_calls"]) + 1
                    )
                    # Pause automatically on a critical anomaly so the user can inspect & respond!
                    st.session_state["is_playing"] = False
                else:
                    time.sleep(0.45)
                    st.session_state["sim_step"] = min(max_step, current_idx + 2)
                    st.rerun()
            else:
                st.session_state["is_playing"] = False

    # =========================================================================
    # TAB 2: REAL DATA & MODEL METRICS
    # =========================================================================
    with tab_data:
        st.subheader(
            "📊 Gerçek TUM DT-CARGO Conformal ETA Karnesi"
            if is_tr
            else "📊 Real TUM DT-CARGO Benchmarks"
        )
        if metrics_data is not None:
            ov = metrics_data["overall"]
            dz_m = metrics_data.get("dead_zone_subset") or {}
            op_m = metrics_data.get("open_road_subset") or {}
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Seferi (Gelecek Turlar)", f"{ov['n_samples']:,}")
            c2.metric("Ortalama Hata (MAE)", f"{ov['mae_min']:.2f} dk")
            c3.metric("Gerçek %95 Kapsama", f"%{ov['empirical_coverage'] * 100:.2f}")
            c4.metric(
                "Açık Yol / Kör Bölge MAE",
                f"{op_m.get('mae_min', 0):.1f} / {dz_m.get('mae_min', 0):.1f} dk",
            )
            with st.expander("Ham JSON Metrikleri"):
                st.json(metrics_data)

        st.divider()
        st.subheader("🗺️ O-4 Gerçek Kör Bölgeleri (Ookla + OSM)")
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
    # TAB 3: UPLOAD FLEET CSV
    # =========================================================================
    with tab_csv:
        st.subheader("📂 Kendi Arvento / Mobiliz / Traccar CSV Dosyanızı Test Edin")
        v_col, f_col = st.columns([1, 2])
        with v_col:
            vendor = st.selectbox(
                "Telematik Formatı", options=["standard", "arvento", "mobiliz", "traccar"]
            )
        with f_col:
            uploaded_csv = st.file_uploader("CSV dosyası seçin", type=["csv"])

        if uploaded_csv is not None:
            raw_text = uploaded_csv.getvalue().decode("utf-8", errors="replace")
            user_df = CSVTelematicsAdapter(io.StringIO(raw_text), vendor=vendor).load_dataframe()
            st.success(
                f"{len(user_df)} GPS noktası ve {user_df['trip_id'].nunique()} sefer yüklendi!"
            )
            st.dataframe(user_df.head(20), use_container_width=True)
            if not user_df.empty and dz_map is not None:
                user_summary = ReplayEngine(deadzone_map=dz_map, eta_predictor=predictor).run(
                    user_df, lang=lang
                )
                st.metric(
                    "Önlenen Check-Call Oranı",
                    f"%{user_summary.savings_report.suppression_rate_pct:.1f}",
                )

    # =========================================================================
    # TAB 4: 160-BYTE SMS LAB & FREE REAL SMS GATEWAY
    # =========================================================================
    with tab_sms:
        st.subheader("📡 160-Byte GSM-7 SMS Laboratuvarı & Gerçek SMS Testi")
        l1, l2 = st.columns(2)
        with l1:
            vid_in = st.text_input("Plaka / Araç ID", value="34CG001")
            lat_in = st.number_input("Enlem", value=40.73512, format="%.5f")
            lon_in = st.number_input("Boylam", value=31.50128, format="%.5f")
            spd_in = st.number_input("Hız (km/s)", min_value=0.0, max_value=255.0, value=0.0)
        with l2:
            status_in = st.selectbox(
                "Durum Kodu", options=[e.value for e in VehicleStatusCode], index=4
            )
            sev_in = st.selectbox("Önem Derecesi", options=[0, 1, 2, 3], index=3)
            note_in = st.text_input("Kısa Not", value="Bolu tüneli çıkışı kaza, 30 dk")

        lab_encoded = encode_sms(
            TelemetrySMSPacket(
                vehicle_id=vid_in,
                timestamp=datetime.now(timezone.utc),
                latitude=lat_in,
                longitude=lon_in,
                speed_kmh=spd_in,
                heading_deg=95.0,
                status=VehicleStatusCode(status_in),
                severity=AnomalySeverity(sev_in),
                signal_bars=1,
                battery_pct=84,
                note=note_in,
            )
        )
        st.code(lab_encoded, language="text")
        st.caption(
            f"Uzunluk: **{len(lab_encoded)} / {MAX_SMS_SEPTETS}** GSM-7 septet • CRC-8 doğrulamalı"
        )

        target_phone = st.text_input("Test Telefon Numarası (ör. +905XXXXXXXXX)", value="")
        if target_phone.strip():
            st.markdown(
                f"[📱 Telefonda SMS Uygulamasıyla Aç (Ücretsiz)](sms:{target_phone.strip()}?&body={quote(lab_encoded)})"
            )

        with st.expander("🚀 Ücretsiz Gerçek SMS — Traccar Android SMS Gateway"):
            gw_url = st.text_input("Traccar SMS Gateway URL", value="http://192.168.1.50:8082/")
            gw_token = st.text_input("Gateway Token (varsa)", type="password")
            if st.button("Gerçek Test SMS’i Gönder"):
                if not target_phone.strip():
                    st.warning("Önce telefon numarası girin.")
                else:
                    try:
                        st.success(
                            _send_via_traccar_gateway(gw_url, target_phone, lab_encoded, gw_token)
                        )
                    except Exception as exc:
                        st.error(f"Gateway hatası: {exc}")

        with st.expander("🔍 Gelen SMS Çözücü (CRC-8 Kontrolü)"):
            incoming = st.text_input("CG1 SMS Paketi", value=lab_encoded)
            if st.button("Paketi Çöz"):
                try:
                    st.json(decode_sms(incoming).model_dump(mode="json"))
                except SMSCodecError as err:
                    st.error(f"Hata: {err}")


if __name__ == "__main__":
    main()
