"""CorridorGuard Interactive Simulator: Visual Control Tower + Driver View (TR / EN).

Designed for immediate clarity and live simulation:
- 1-click realistic scenarios along the real O-4 Istanbul–Bolu–Ankara corridor
- Animated live truck replay over 13 real Ookla+OSM cellular dead zones
- Calibrated Conformal ETA windows powered by real TUM DT-CARGO CatBoost artifacts
- Live Gemini AI Check-Call extraction (auto-loaded from local `.env`) with Demo/BYOK/Ollama modes
- Live 160-byte GSM-7 SMS preview + optional free Traccar Android SMS Gateway test sender
"""

from __future__ import annotations

import io
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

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
from corridor_guard.corridor.edge_cache import CorridorEdgeCache
from corridor_guard.ml.anomaly import AnomalyReason
from corridor_guard.ml.conformal_eta import ConformalETAPredictor, ETAWindow
from corridor_guard.replay.engine import FaultInjection, ReplayEngine, ReplaySummary

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

CORRIDOR_PARQUET = DATA_DIR / "ist_bolu_ank_corridor.parquet"
DEADZONES_PARQUET = DATA_DIR / "deadzones_tr.parquet"
REPLAY_TRIP_PARQUET = DATA_DIR / "sample_replay_trip.parquet"
ETA_MODEL_PATH = ARTIFACTS_DIR / "eta_model.cbm"
CONFORMAL_CALIB_PATH = ARTIFACTS_DIR / "conformal_calib.json"
EVAL_METRICS_PATH = ARTIFACTS_DIR / "eval_metrics.json"


SCENARIOS: dict[str, dict[str, Any]] = {
    "normal": {
        "icon": "🟢",
        "title_tr": "Normal Bolu Geçişi",
        "title_en": "Normal Bolu Transit",
        "desc_tr": "Kamyon 13 gerçek kör bölgeden geçer. Sistem paniklemez, şoförü 0 kez arar.",
        "desc_en": "Truck crosses 13 real dead zones. CorridorGuard stays calm with 0 false check-calls.",
        "fault_type": "none",
        "inject_at_step": None,
        "extra_silence_min": 0.0,
        "deviation_km": 0.0,
        "driver_reply_tr": "Her şey yolunda, Bolu tünelini geçtim normal ilerliyorum.",
        "driver_reply_en": "All good, cleared Bolu tunnel and moving normally.",
        "highlight_step": 288,
    },
    "accident": {
        "icon": "🚨",
        "title_tr": "O-4 Kör Bölgede Kaza",
        "title_en": "Dead-Zone Accident",
        "desc_tr": "Araç 19 km'lik kör bölgede takılır → süre aşılır → 160-byte SMS + AI Check-Call devreye girer.",
        "desc_en": "Truck stalls inside a 19 km dead zone → exit window exceeded → 160-byte SMS + AI Check-Call.",
        "fault_type": "traffic_accident",
        "inject_at_step": 285,
        "extra_silence_min": 65.0,
        "deviation_km": 0.0,
        "driver_reply_tr": "Bolu tüneli çıkışında kaza var, yarım saat kitlendik.",
        "driver_reply_en": "Traffic accident right after Bolu tunnel exit, stuck for half an hour.",
        "highlight_step": 288,
    },
    "breakdown": {
        "icon": "🔧",
        "title_tr": "Rampada Araç Arızası",
        "title_en": "Mechanical Breakdown",
        "desc_tr": "Lastik patlar, araç kör bölgede durur → kritik SMS + çekici ve müşteri bilgilendirmesi.",
        "desc_en": "Tire blowout inside dead zone → critical SMS + tow dispatch & customer update.",
        "fault_type": "breakdown",
        "inject_at_step": 318,
        "extra_silence_min": 70.0,
        "deviation_km": 0.0,
        "driver_reply_tr": "Gerede rampasında lastik patladı, çekici bekliyorum 2 saat sürer.",
        "driver_reply_en": "Flat tire on Gerede grade, waiting for tow truck, 2 hours delay.",
        "highlight_step": 322,
    },
    "deviation": {
        "icon": "🧭",
        "title_tr": "Otoyoldan Rota Sapması",
        "title_en": "Corridor Route Deviation",
        "desc_tr": "Kamyon O-4 koridorundan 4,5 km sapar → anında güvenlik alarmı tetiklenir.",
        "desc_en": "Truck deviates 4.5 km off O-4 highway → immediate security alert triggered.",
        "fault_type": "route_deviation",
        "inject_at_step": 180,
        "extra_silence_min": 0.0,
        "deviation_km": 4.5,
        "driver_reply_tr": "Yol çalışması yüzünden yan yola yönlendirdiler, 20 dakika uzar.",
        "driver_reply_en": "Diverted to detour road due to roadworks, 20 minutes extra.",
        "highlight_step": 182,
    },
}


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


@st.cache_data(show_spinner=False)
def _run_cached_scenario(scenario_key: str, lang: str) -> Optional[ReplaySummary]:
    dz_map, predictor, trip_df, _, _ = _load_corridor_resources()
    if dz_map is None or trip_df is None or trip_df.empty:
        return None
    sc = SCENARIOS[scenario_key]
    engine = ReplayEngine(
        deadzone_map=dz_map,
        eta_predictor=predictor,
        check_call_agent=CheckCallAgent(provider_config=ProviderConfig(provider="demo")),
    )
    return engine.run(
        trip_df,
        fault=FaultInjection(
            fault_type=sc["fault_type"],
            inject_at_step=sc["inject_at_step"],
            extra_silence_min=sc["extra_silence_min"],
            deviation_km=sc["deviation_km"],
            driver_reply_tr=sc["driver_reply_tr"],
            driver_reply_en=sc["driver_reply_en"],
        ),
        lang=lang,
    )


def _render_live_map(
    trip_df: pd.DataFrame,
    deadzone_map: Optional[DeadZoneMap],
    current_idx: int,
    *,
    is_alert: bool,
    in_deadzone: bool,
) -> None:
    """Render an intuitive PyDeck map with route line, real red dead zones, and live truck marker."""
    try:
        import pydeck as pdk

        path_coords = [
            [float(r.longitude), float(r.latitude)] for r in trip_df.itertuples(index=False)
        ]
        traveled_coords = path_coords[: max(2, current_idx + 1)]
        curr = trip_df.iloc[current_idx]
        curr_lat, curr_lon = float(curr["latitude"]), float(curr["longitude"])

        layers: list[Any] = [
            # Full planned O-4 highway corridor (muted slate blue)
            pdk.Layer(
                "PathLayer",
                data=[{"name": "O-4 İstanbul–Bolu–Ankara", "path": path_coords}],
                get_path="path",
                get_width=1400,
                width_min_pixels=4,
                get_color=[100, 149, 237, 130],
            ),
            # Traveled route segment (bright teal/blue)
            pdk.Layer(
                "PathLayer",
                data=[{"name": "Tamamlanan Rota", "path": traveled_coords}],
                get_path="path",
                get_width=1800,
                width_min_pixels=5,
                get_color=[16, 185, 129, 230],
            ),
        ]

        if deadzone_map is not None and deadzone_map.segments:
            dz_points = pd.DataFrame(
                [
                    {
                        "name": f"{seg.name} ({seg.length_km:.1f} km)",
                        "latitude": (seg.entry_lat + seg.exit_lat) / 2.0,
                        "longitude": (seg.entry_lon + seg.exit_lon) / 2.0,
                        "radius": max(1800.0, seg.length_km * 480.0),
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
                    get_fill_color="[239, 68, 68, 95]",
                    get_line_color="[220, 38, 38, 220]",
                    line_width_min_pixels=2,
                    stroked=True,
                    pickable=True,
                )
            )

        # Live truck marker (green = 4G OK, amber = expected dead zone, red = alert!)
        if is_alert:
            truck_color = [239, 68, 68, 255]
            halo_color = [239, 68, 68, 110]
        elif in_deadzone:
            truck_color = [245, 158, 11, 255]
            halo_color = [245, 158, 11, 110]
        else:
            truck_color = [16, 185, 129, 255]
            halo_color = [16, 185, 129, 100]

        truck_df = pd.DataFrame(
            [
                {
                    "name": f"🚛 34CG001 — km {float(curr.get('corridor_km', current_idx)):.1f}",
                    "latitude": curr_lat,
                    "longitude": curr_lon,
                }
            ]
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=truck_df,
                get_position="[longitude, latitude]",
                get_radius=6500,
                radius_min_pixels=16,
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
            latitude=curr_lat,
            longitude=curr_lon,
            zoom=8.2,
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
        st.map(trip_df.iloc[[current_idx]][["latitude", "longitude"]])


def _send_via_traccar_gateway(gateway_url: str, phone: str, message: str, token: str = "") -> str:
    """Send a real 160-byte SMS through a self-hosted free Traccar Android SMS Gateway."""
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
        page_title="CorridorGuard — Canlı Lojistik Simülatörü",
        page_icon="🚛",
        layout="wide",
    )

    # Sidebar: Keep super clean & minimal!
    lang = st.sidebar.radio(
        "Dil / Language",
        options=["tr", "en"],
        format_func=lambda x: "🇹🇷 Türkçe" if x == "tr" else "🇬🇧 English",
        horizontal=True,
    )
    is_tr = lang == "tr"

    has_gemini_env = bool(os.environ.get("GEMINI_API_KEY"))
    provider_options = ["gemini", "demo", "openai", "claude", "grok", "ollama"]
    default_provider_idx = 0 if has_gemini_env else 1

    st.sidebar.markdown("### 🤖 AI Check-Call Motoru" if is_tr else "### 🤖 AI Check-Call Engine")
    provider_name = st.sidebar.selectbox(
        "Yapay Zekâ Sağlayıcısı" if is_tr else "AI Provider",
        options=provider_options,
        index=default_provider_idx,
        format_func=lambda p: {
            "gemini": "✨ Google Gemini (Canlı API — .env hazır)"
            if has_gemini_env
            else "✨ Google Gemini (API Anahtarı)",
            "demo": "⚡ Demo Modu (Anahtarsız, Çevrimdışı)",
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
            "API Anahtarı" if is_tr else "API Key",
            type="password",
        )
    elif provider_name == "gemini" and has_gemini_env:
        st.sidebar.success(
            "GEMINI_API_KEY `.env` dosyasından yüklendi."
            if is_tr
            else "GEMINI_API_KEY loaded from local `.env`."
        )

    dz_map, predictor, trip_df, dz_df, metrics_data = _load_corridor_resources()

    # Session state initialization
    if "scenario" not in st.session_state:
        st.session_state["scenario"] = "accident"
    if "sim_step" not in st.session_state:
        st.session_state["sim_step"] = 278  # Right as truck enters the long O-4 dead zone!
    if "is_playing" not in st.session_state:
        st.session_state["is_playing"] = False
    if "live_ai_result" not in st.session_state:
        st.session_state["live_ai_result"] = None

    # Hero Title
    st.title(
        "🚛 CorridorGuard"
        + (" — Canlı Kör Bölge Simülatörü" if is_tr else " — Live Dead-Zone Simulator")
    )
    st.caption(
        "İstanbul – Bolu Dağı – Ankara (O-4) gerçek verisi üzerinde **4G kesildiğinde kamyonun nasıl takip edildiğini** adım adım deneyimleyin."
        if is_tr
        else "Experience how **CorridorGuard tracks trucks through real cellular dead zones** along the O-4 Istanbul–Bolu–Ankara highway."
    )

    tab_sim, tab_data, tab_csv, tab_sms = st.tabs(
        [
            "🎮 Canlı Yolculuk Simülatörü" if is_tr else "🎮 Live Journey Simulator",
            "📊 Gerçek Veri & Model Karnesi" if is_tr else "📊 Real Data & Model Metrics",
            "📂 Kendi Filo CSV’ni Yükle" if is_tr else "📂 Upload Fleet CSV",
            "📡 160-Byte SMS Laboratuvarı" if is_tr else "📡 160-Byte SMS Lab",
        ]
    )

    # =========================================================================
    # TAB 1: INTUITIVE LIVE SIMULATOR
    # =========================================================================
    with tab_sim:
        if trip_df is None or dz_map is None:
            st.error("Gerçek koridor dosyaları (`data/processed/*.parquet`) bulunamadı.")
            return

        # Step 1: 1-Click Scenario Picker
        st.markdown("#### 1️⃣ Bir Senaryo Seçin" if is_tr else "#### 1️⃣ Choose a Scenario")
        sc_cols = st.columns(4)
        for col, (key, sc) in zip(sc_cols, SCENARIOS.items()):
            selected = st.session_state["scenario"] == key
            btn_type = "primary" if selected else "secondary"
            label = f"{sc['icon']} {sc['title_tr'] if is_tr else sc['title_en']}"
            with col:
                if st.button(label, key=f"sc_{key}", type=btn_type, use_container_width=True):
                    st.session_state["scenario"] = key
                    st.session_state["is_playing"] = False
                    st.session_state["live_ai_result"] = None
                    # Jump just before the interesting moment so user immediately sees the transition!
                    start_step = max(0, sc["highlight_step"] - 10)
                    st.session_state["sim_step"] = min(len(trip_df) - 1, start_step)
                    st.rerun()
                st.caption(sc["desc_tr"] if is_tr else sc["desc_en"])

        active_key = st.session_state["scenario"]
        active_sc = SCENARIOS[active_key]
        summary = _run_cached_scenario(active_key, lang)
        if summary is None:
            st.error("Simülasyon verisi yüklenemedi.")
            return

        max_step = len(summary.steps) - 1
        current_idx = max(0, min(max_step, int(st.session_state["sim_step"])))

        # Step 2: Intuitive Playback Controls & Journey Slider
        st.markdown(
            "#### 2️⃣ Kamyonu İstanbul → Ankara Hattında İlerletin"
            if is_tr
            else "#### 2️⃣ Move the Truck Along Istanbul → Ankara"
        )
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1, 1.3, 1.5, 3.2])
        with ctrl1:
            if st.button("◀ Geri" if is_tr else "◀ Back", use_container_width=True):
                st.session_state["is_playing"] = False
                st.session_state["sim_step"] = max(0, current_idx - 5)
                st.rerun()
        with ctrl2:
            play_label = (
                ("⏸ Durdur" if is_tr else "⏸ Pause")
                if st.session_state["is_playing"]
                else ("▶ Oynat" if is_tr else "▶ Play")
            )
            if st.button(play_label, type="primary", use_container_width=True):
                st.session_state["is_playing"] = not st.session_state["is_playing"]
                st.rerun()
        with ctrl3:
            if st.button(
                "⚡ Olay Anına Atla" if is_tr else "⚡ Jump to Event", use_container_width=True
            ):
                st.session_state["is_playing"] = False
                st.session_state["sim_step"] = min(max_step, active_sc["highlight_step"])
                st.rerun()
        with ctrl4:
            slider_val = st.slider(
                "Yolculuk İlerlemesi (Adım)" if is_tr else "Journey Progress (Step)",
                min_value=0,
                max_value=max_step,
                value=current_idx,
                label_visibility="collapsed",
            )
            if slider_val != current_idx and not st.session_state["is_playing"]:
                st.session_state["sim_step"] = slider_val
                current_idx = slider_val

        step = summary.steps[current_idx]
        curr_row = trip_df.iloc[current_idx]
        curr_km = float(curr_row.get("corridor_km", current_idx))
        total_km = (
            float(trip_df["corridor_km"].iloc[-1]) if "corridor_km" in trip_df.columns else 409.5
        )

        # Count check-calls up to current_idx for live running scoreboard
        so_far = summary.steps[: current_idx + 1]
        cg_calls_so_far = sum(1 for s in so_far if s.decision.trigger_check_call)
        suppressed_so_far = sum(1 for s in so_far if s.decision.suppressed_false_alarm)

        # 4 Crystal-Clear Plain-Language KPI Cards
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "📍 Konum & Hız" if is_tr else "📍 Position & Speed",
            f"km {curr_km:.0f} / {total_km:.0f}",
            f"{step.speed_kmh:.0f} km/s • Rakım {float(curr_row.get('elevation_m', 0)):.0f} m",
        )
        if step.is_connected:
            sig_val = "🟢 4G Aktif" if is_tr else "🟢 4G Online"
            sig_delta = "Canlı GPS akıyor" if is_tr else "Live GPS streaming"
        else:
            sig_val = "🔴 Kör Bölge (4G Yok)" if is_tr else "🔴 Dead Zone (No 4G)"
            sig_delta = (
                f"{step.elapsed_silence_min:.0f} dk sessiz • SMS hazır"
                if is_tr
                else f"{step.elapsed_silence_min:.0f} min silent • SMS armed"
            )
        k2.metric("📶 Bağlantı Durumu" if is_tr else "📶 Connectivity", sig_val, sig_delta)

        if step.conformal_exit_window is not None:
            w = step.conformal_exit_window
            eta_val = f"{w.earliest_eta_utc.strftime('%H:%M')}–{w.latest_eta_utc.strftime('%H:%M')}"
            eta_delta = (
                f"%{int(w.confidence_level * 100)} güven (Çıkış penceresi)"
                if is_tr
                else f"{int(w.confidence_level * 100)}% conf (Exit window)"
            )
        else:
            rem_km = max(0.0, total_km - curr_km)
            eta_min = (rem_km / max(40.0, step.speed_kmh if step.speed_kmh > 10 else 72.0)) * 60.0
            eta_val = f"~{eta_min:.0f} dk kaldı" if is_tr else f"~{eta_min:.0f} min left"
            eta_delta = "Ankara varış" if is_tr else "To Ankara"
        k3.metric("⏱️ Tahmini Çıkış / Varış" if is_tr else "⏱️ Calibrated ETA", eta_val, eta_delta)

        k4.metric(
            "📞 Önlenen Gereksiz Arama" if is_tr else "📞 Avoided Check-Calls",
            f"{suppressed_so_far} arama önlendi" if is_tr else f"{suppressed_so_far} avoided",
            f"CorridorGuard: {cg_calls_so_far} gerçek uyarı"
            if is_tr
            else f"CorridorGuard: {cg_calls_so_far} real alerts",
        )

        # Live Map
        _render_live_map(
            trip_df,
            dz_map,
            current_idx,
            is_alert=step.decision.trigger_check_call,
            in_deadzone=step.in_deadzone,
        )
        st.caption(
            "Harita açıklaması: 🟢 Yeşil nokta = Kamyon (4G aktif) | 🟠 Turuncu = Kör bölgede normal geçiş | 🔴 Kırmızı = Acil alarm / Kırmızı daireler = Gerçek Ookla+OSM kör bölgeleri"
            if is_tr
            else "Legend: 🟢 Truck online | 🟠 Normal dead-zone transit | 🔴 Alert triggered / Red circles = Real Ookla+OSM cellular dead zones"
        )

        # Step 3: Side-by-Side Real-World Experience (Control Tower vs Driver Phone)
        st.divider()
        st.markdown(
            "#### 3️⃣ Operasyon Merkezi ve Şoför Telefonunda Anlık Olarak Ne Oluyor?"
            if is_tr
            else "#### 3️⃣ Live Split View: Dispatch Center vs. Driver Phone"
        )
        col_ops, col_drv = st.columns([1.15, 1.0], gap="large")

        with col_ops:
            st.subheader(
                "🛰️ Operasyon Merkezi (Kontrol Kulesi)" if is_tr else "🛰️ Operations Control Tower"
            )
            reason = step.decision.reason
            if reason == AnomalyReason.NORMAL_CONNECTED:
                st.success(
                    "✅ **Her şey yolunda.** Araç 4G kapsama alanında ve planlı hızında ilerliyor. Müdahale gerekmiyor."
                    if is_tr
                    else "✅ **All clear.** Vehicle is connected on 4G and cruising normally."
                )
            elif reason == AnomalyReason.EXPECTED_DEADZONE:
                st.warning(
                    f"🟡 **Kör Bölgede — Şoförü Aramanıza Gerek Yok!**\n\n"
                    f"Araç bilinen **{step.deadzone_name}** kör bölgesinde ({step.elapsed_silence_min:.0f} dk'dır 4G yok). "
                    f"Conformal ETA modeline göre çıkış süresi henüz dolmadı; **gereksiz Check-Call otomatik bastırıldı.**"
                    if is_tr
                    else f"🟡 **Expected Dead Zone — Do NOT Call Driver!**\n\n"
                    f"Vehicle is inside **{step.deadzone_name}** ({step.elapsed_silence_min:.0f} min offline). "
                    f"Still within calibrated Conformal exit window; false-alarm check-call suppressed."
                )
            else:
                expl = step.decision.explanation_tr if is_tr else step.decision.explanation_en
                st.error(f"🚨 **GERÇEK ANOMALİ TESPİT EDİLDİ!**\n\n{expl}")

            # Show AI Check-Call output (either live Gemini result from user click or scenario step result)
            active_ai: Optional[CheckCallResult] = (
                st.session_state.get("live_ai_result") or step.check_call_result
            )
            if active_ai is not None:
                ext = active_ai.extraction
                st.markdown(
                    f"**🤖 AI Check-Call Özeti (`{active_ai.provider_name.upper()}`):**"
                    if is_tr
                    else f"**🤖 AI Check-Call Summary (`{active_ai.provider_name.upper()}`):**"
                )
                st.info(
                    f"**Olay Tipi:** `{ext.event_type.upper()}` • **Ek Gecikme:** `+{ext.estimated_delay_min} dk` • **Önem:** `{ext.severity.upper()}`\n\n"
                    f"{ext.summary_tr if is_tr else ext.summary_en}"
                )
                st.markdown(
                    "**📩 Müşteriye Gönderilmeye Hazır Bilgilendirme Mesajı:**"
                    if is_tr
                    else "**📩 Ready-to-Send Customer Notification:**"
                )
                st.success(ext.customer_message_tr if is_tr else ext.customer_message_en)
                if active_ai.updated_eta_window is not None:
                    uw = active_ai.updated_eta_window
                    st.caption(
                        f"Güncel kalibre varış aralığı: **{uw.lower_min:.0f}–{uw.upper_min:.0f} dk** (%95 güven)"
                        if is_tr
                        else f"Updated calibrated ETA range: **{uw.lower_min:.0f}–{uw.upper_min:.0f} min** (95% confidence)"
                    )
            else:
                st.info(
                    "💡 Sağdaki şoför telefonundan bir mesaj göndererek **Gemini AI Check-Call** ajanını canlı deneyebilir veya **🚨 O-4 Kör Bölgede Kaza** senaryosunda **⚡ Olay Anına Atla** butonuna basabilirsiniz."
                    if is_tr
                    else "💡 Send a driver reply on the right to test **Gemini AI Check-Call** live, or pick **Dead-Zone Accident** and click **Jump to Event**."
                )

        with col_drv:
            st.subheader(
                "📱 Şoför Telefonu (Çevrimdışı Asistan)"
                if is_tr
                else "📱 Driver Phone (Offline Assistant)"
            )

            # Offline Predictive Edge-Cache Alerts
            edge_pkg = CorridorEdgeCache().build_package(
                corridor_name="O-4 Istanbul-Bolu-Ankara",
                current_corridor_km=curr_km,
                deadzone_map=dz_map,
                lookahead_km=80.0,
            )
            alerts = edge_pkg.driver_alerts(lang=lang)
            if alerts:
                with st.expander(
                    f"🛡️ Önbellekteki Yol Uyarıları (Önümüzdeki 80 km — {len(alerts)} uyarı)"
                    if is_tr
                    else f"🛡️ Offline Edge-Cache Alerts (Next 80 km — {len(alerts)} alerts)",
                    expanded=False,
                ):
                    for a in alerts[:3]:
                        st.write(f"• {a}")

            # Live 160-byte GSM-7 SMS Packet Preview
            sms_packet = TelemetrySMSPacket(
                vehicle_id=step.vehicle_id,
                timestamp=step.timestamp,
                latitude=step.latitude,
                longitude=step.longitude,
                speed_kmh=step.speed_kmh,
                heading_deg=step.heading_deg,
                status=step.decision.recommended_status,
                severity=step.decision.severity,
                signal_bars=4 if step.is_connected else 1,
                battery_pct=86,
                note=step.deadzone_name or "O-4 normal seyir",
            )
            encoded_sms = step.sms_packet_encoded or encode_sms(sms_packet)
            sms_status_label = (
                "📤 **4G Yok → 160-Byte Acil SMS Gönderildi!**"
                if step.sms_packet_encoded
                else "💬 **Hazırda Bekleyen 160-Byte SMS Paketi (4G kesilip arıza olursa gider):**"
            )
            st.markdown(
                sms_status_label if is_tr else "💬 **160-Byte GSM-7 SMS Telemetry Packet:**"
            )
            st.code(encoded_sms, language="text")
            st.progress(min(1.0, len(encoded_sms) / MAX_SMS_SEPTETS))
            st.caption(
                f"Tek SMS garantili: **{len(encoded_sms)} / {MAX_SMS_SEPTETS} GSM-7 karakter** (CRC-8 doğrulamalı)"
                if is_tr
                else f"Single-SMS safe: **{len(encoded_sms)} / {MAX_SMS_SEPTETS} GSM-7 septets** (CRC-8 verified)"
            )

            # Interactive Driver Reply -> Live Gemini AI Check-Call!
            st.markdown(
                "**🎙️ Şoför Olarak Yanıt Verin (Canlı AI Check-Call Testi):**"
                if is_tr
                else "**🎙️ Reply as Driver (Live AI Check-Call Test):**"
            )
            q1, q2, q3 = st.columns(3)
            if "driver_input_text" not in st.session_state:
                st.session_state["driver_input_text"] = active_sc[
                    "driver_reply_tr" if is_tr else "driver_reply_en"
                ]
            with q1:
                if st.button(
                    "🚗 Kaza (30 dk)" if is_tr else "🚗 Accident", use_container_width=True
                ):
                    st.session_state["driver_input_text"] = (
                        "Bolu tüneli çıkışında kaza var, yarım saat kitlendik."
                    )
            with q2:
                if st.button(
                    "🔧 Lastik (2 sa)" if is_tr else "🔧 Flat Tire", use_container_width=True
                ):
                    st.session_state["driver_input_text"] = (
                        "Gerede rampasında lastik patladı, çekici 2 saat sürer."
                    )
            with q3:
                if st.button("❄️ Kar (45 dk)" if is_tr else "❄️ Snow", use_container_width=True):
                    st.session_state["driver_input_text"] = (
                        "Bolu Dağı'nda yoğun kar ve tipi başladı, zincir takıyoruz 45 dakika gecikme."
                    )

            driver_text = st.text_area(
                "Şoför mesajı" if is_tr else "Driver message",
                value=st.session_state["driver_input_text"],
                height=72,
                label_visibility="collapsed",
            )
            st.session_state["driver_input_text"] = driver_text

            if st.button(
                f"🤖 {provider_name.upper()} ile Olayı Analiz Et & Müşteri Mesajı Yaz"
                if is_tr
                else f"🤖 Analyze with {provider_name.upper()} & Draft Customer Update",
                type="primary",
                use_container_width=True,
            ):
                with st.spinner(
                    "Yapay zekâ şoför bildirimini işliyor..."
                    if is_tr
                    else "AI agent processing driver report..."
                ):
                    try:
                        agent = CheckCallAgent(
                            provider_config=ProviderConfig(
                                provider=provider_name,  # type: ignore[arg-type]
                                api_key=custom_api_key or None,
                            )
                        )
                        base_win = step.conformal_exit_window or ETAWindow(
                            point_estimate_min=35.0,
                            lower_min=20.0,
                            upper_min=55.0,
                            confidence_level=0.95,
                            regime="dead_zone" if step.in_deadzone else "open_road",
                            reference_time_utc=datetime.now(timezone.utc),
                            earliest_eta_utc=datetime.now(timezone.utc) + timedelta(minutes=20),
                            expected_eta_utc=datetime.now(timezone.utc) + timedelta(minutes=35),
                            latest_eta_utc=datetime.now(timezone.utc) + timedelta(minutes=55),
                        )
                        res = agent.process_driver_response(
                            driver_text,
                            current_eta_window=base_win,
                            vehicle_context={
                                "vehicle_id": step.vehicle_id,
                                "corridor_name": "O-4 Istanbul-Bolu-Ankara",
                                "deadzone_name": step.deadzone_name,
                            },
                        )
                        st.session_state["live_ai_result"] = res
                        st.rerun()
                    except Exception as exc:
                        st.error(f"AI hatası ({provider_name}): {exc}")

        # Smooth auto-play animation loop
        if st.session_state["is_playing"]:
            if current_idx < max_step:
                # Pause automatically right when a real fault triggers so user can see it!
                if active_key != "normal" and current_idx == active_sc["highlight_step"]:
                    st.session_state["is_playing"] = False
                else:
                    time.sleep(0.35)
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
            else "📊 Real TUM DT-CARGO Conformal ETA Benchmarks"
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
                "Açık Yol vs Kör Bölge MAE",
                f"{op_m.get('mae_min', 0):.1f} / {dz_m.get('mae_min', 0):.1f} dk",
            )

            st.caption(
                f"Veri kaynağı: {metrics_data.get('dataset', 'TUM DT-CARGO')} • Sıfır veri sızıntılı tur-bazlı zamansal bölme"
            )
            with st.expander("Ham JSON Metrikleri"):
                st.json(metrics_data)

        st.divider()
        st.subheader(
            "🗺️ O-4 İstanbul – Bolu – Ankara Gerçek Kör Bölge Listesi (Ookla + OSM)"
            if is_tr
            else "🗺️ Real O-4 Dead Zones (Ookla + OSM)"
        )
        if dz_df is not None and not dz_df.empty:
            show_cols = [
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
            st.dataframe(dz_df[show_cols], use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 3: UPLOAD FLEET CSV
    # =========================================================================
    with tab_csv:
        st.subheader(
            "📂 Kendi Arvento / Mobiliz / Traccar CSV Dosyanızı Test Edin"
            if is_tr
            else "📂 Test Your Own Fleet CSV"
        )
        st.write(
            "Mevcut araç takip sisteminizden aldığınız CSV dışa aktarımını yükleyin; sistem otomatik normalize edip O-4 kör bölgeleriyle eşleştirsin."
            if is_tr
            else "Upload a CSV export from Arvento, Mobiliz, Traccar, or standard GPS logs to run real-data replay."
        )
        v_col, f_col = st.columns([1, 2])
        with v_col:
            vendor = st.selectbox(
                "Telematik Formatı", options=["standard", "arvento", "mobiliz", "traccar"]
            )
        with f_col:
            uploaded_csv = st.file_uploader("CSV dosyası seçin", type=["csv"])

        if uploaded_csv is not None:
            raw_text = uploaded_csv.getvalue().decode("utf-8", errors="replace")
            adapter = CSVTelematicsAdapter(io.StringIO(raw_text), vendor=vendor)
            user_df = adapter.load_dataframe()
            st.success(
                f"{len(user_df)} GPS noktası ve {user_df['trip_id'].nunique()} sefer başarıyla yüklendi!"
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
    # TAB 4: 160-BYTE SMS LAB & FREE REAL SMS TESTING
    # =========================================================================
    with tab_sms:
        st.subheader(
            "📡 160-Byte GSM-7 SMS Codec & Gerçek SMS Testi"
            if is_tr
            else "📡 160-Byte GSM-7 SMS Lab & Live Testing"
        )
        l1, l2 = st.columns(2)
        with l1:
            vid_in = st.text_input("Plaka / Araç ID", value="34CG001")
            lat_in = st.number_input("Enlem (Latitude)", value=40.73512, format="%.5f")
            lon_in = st.number_input("Boylam (Longitude)", value=31.50128, format="%.5f")
            spd_in = st.number_input("Hız (km/s)", min_value=0.0, max_value=255.0, value=0.0)
        with l2:
            status_in = st.selectbox(
                "Durum Kodu", options=[e.value for e in VehicleStatusCode], index=4
            )
            sev_in = st.selectbox("Önem Derecesi", options=[0, 1, 2, 3], index=3)
            note_in = st.text_input(
                "Kısa Not (Türkçe karakterler otomatik GSM-7 olur)",
                value="Bolu tüneli çıkışı kaza, 30 dk",
            )

        lab_packet = TelemetrySMSPacket(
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
        lab_encoded = encode_sms(lab_packet)
        st.code(lab_encoded, language="text")
        st.caption(
            f"Uzunluk: **{len(lab_encoded)} / {MAX_SMS_SEPTETS}** GSM-7 septet • CRC-8 korumalı"
        )

        # Direct mobile sms: URI link (zero cost!)
        target_phone = st.text_input("Test Telefon Numarası (ör. +905XXXXXXXXX)", value="")
        if target_phone.strip():
            sms_uri = f"sms:{target_phone.strip()}?&body={quote(lab_encoded)}"
            st.markdown(f"[📱 Telefonda SMS Uygulamasıyla Aç (Ücretsiz)]({sms_uri})")

        with st.expander("🚀 Ücretsiz Gerçek SMS Gönderimi — Traccar Android SMS Gateway Testi"):
            st.caption(
                "Android telefonunuza ücretsiz açık kaynak **Traccar SMS Gateway** uygulamasını kurup aynı Wi-Fi'daki "
                "yerel adresini (ör. `http://192.168.1.42:8082/`) buraya yazarak mevcut hattınızla ücretsiz gerçek 160-byte SMS gönderebilirsiniz."
            )
            gw_url = st.text_input("Traccar SMS Gateway URL", value="http://192.168.1.50:8082/")
            gw_token = st.text_input("Gateway Token (varsa)", type="password")
            if st.button("Gerçek Test SMS’i Gönder"):
                if not target_phone.strip():
                    st.warning("Lütfen yukarıya bir telefon numarası girin.")
                else:
                    try:
                        resp_txt = _send_via_traccar_gateway(
                            gw_url, target_phone, lab_encoded, gw_token
                        )
                        st.success(f"SMS Gateway yanıtı: {resp_txt}")
                    except Exception as exc:
                        st.error(f"Gateway bağlantı hatası: {exc}")

        with st.expander("🔍 Gelen SMS Çözücü (CRC-8 Doğrulama)"):
            incoming = st.text_input("Çözülecek CG1 SMS paketi", value=lab_encoded)
            if st.button("Paketi Çöz"):
                try:
                    decoded = decode_sms(incoming)
                    st.json(decoded.model_dump(mode="json"))
                except SMSCodecError as err:
                    st.error(f"Hata: {err}")


if __name__ == "__main__":
    main()
