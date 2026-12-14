"""CorridorGuard Streamlit Demo: Operations Control Tower + Driver View (TR / EN).

Runs with zero API keys required. Automatically loads real processed artifacts from
`data/processed/` and `artifacts/` once produced by the Google Colab notebooks, and
also accepts live Arvento / Mobiliz / Traccar / Standard CSV fleet uploads directly
in the browser.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from corridor_guard.adapters.csv_telematics import CSVTelematicsAdapter
from corridor_guard.agent.check_call_agent import CheckCallAgent
from corridor_guard.agent.providers import ProviderConfig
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
from corridor_guard.ml.anomaly import AnomalyDetector, VehicleObservation
from corridor_guard.ml.conformal_eta import ConformalETAPredictor, ETAWindow
from corridor_guard.replay.engine import FaultInjection, ReplayEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

CORRIDOR_PARQUET = DATA_DIR / "ist_bolu_ank_corridor.parquet"
DEADZONES_PARQUET = DATA_DIR / "deadzones_tr.parquet"
REPLAY_TRIP_PARQUET = DATA_DIR / "sample_replay_trip.parquet"
ETA_MODEL_PATH = ARTIFACTS_DIR / "eta_model.cbm"
CONFORMAL_CALIB_PATH = ARTIFACTS_DIR / "conformal_calib.json"
EVAL_METRICS_PATH = ARTIFACTS_DIR / "eval_metrics.json"


TEXT: dict[str, dict[str, str]] = {
    "tr": {
        "page_title": "CorridorGuard — Kör Bölge Görünürlüğü & AI Check-Call",
        "subtitle": "Donanımsız Kör Bölge Görünürlüğü • Conformal ETA • 160-Byte GSM-7 SMS • AI Check-Call",
        "lang_label": "Dil / Language",
        "sidebar_header": "Sistem & Artefakt Durumu",
        "artifacts_ready": "Colab artefaktları yüklendi.",
        "artifacts_missing": (
            "Gerçek veri artefaktları henüz Colab'dan üretilmedi (`data/processed/` ve `artifacts/`). "
            "Aşağıdaki CSV yükleyici ile kendi filo verinizi deneyebilir veya SMS Codec / Anomali / AI Ajan "
            "araçlarını hemen test edebilirsiniz. Gerçek Ookla + OpenCelliD + TUM artefaktları için "
            "`notebooks/01_corridor_etl_colab.ipynb` ve `notebooks/02_train_conformal_eta.ipynb` defterlerini çalıştırın."
        ),
        "csv_upload_header": "Filo CSV Yükle (Arvento / Mobiliz / Traccar)",
        "vendor_label": "Telematik Formatı",
        "csv_file_label": "CSV dosyası seçin",
        "agent_settings": "AI Check-Call Sağlayıcısı",
        "provider_label": "Sağlayıcı Modu",
        "api_key_label": "API Anahtarı (BYOK — Demo/Ollama için boş bırakın)",
        "model_label": "Model Adı (isteğe bağlı)",
        "left_title": "Operasyon Kontrol Kulesi",
        "right_title": "Şoför Görünümü & 160-Byte SMS",
        "replay_header": "Gerçek Veri Replay + Kontrollü Arıza Enjeksiyonu",
        "fault_label": "Kontrollü Arıza Senaryosu",
        "silence_label": "Ek Kör Bölge Sessizliği (dk)",
        "run_replay": "Replay Çalıştır",
        "no_replay_data": (
            "Harita replay'i için `data/processed/sample_replay_trip.parquet` + `deadzones_tr.parquet` "
            "Colab çıktıları veya sol menüden yüklenmiş bir filo CSV'si gerekir."
        ),
        "anomaly_sandbox": "Kör Nokta vs. Gerçek Gecikme Karar Motoru",
        "in_dz_label": "Araç bilinen kör bölgede mi?",
        "connected_label": "4G bağlantısı aktif mi?",
        "silence_input": "Geçen sinyal sessizliği (dk)",
        "exit_upper_input": "Kalibre Conformal çıkış üst sınırı (dk)",
        "dev_input": "Koridordan sapma (km)",
        "stop_input": "Duruş süresi (dk)",
        "sms_header": "160-Byte GSM-7 SMS Telemetri Codec",
        "sms_encode_btn": "SMS Paketle & Doğrula",
        "sms_decode_header": "Gelen SMS Çözücü (CRC-8 Kontrolü)",
        "sms_decode_btn": "SMS Çöz",
        "agent_header": "Anomali Tetiklemeli AI Check-Call Ajanı",
        "driver_msg_label": "Şoförün sesli/yazılı yanıtı",
        "driver_msg_default": "Bolu tüneli çıkışında kaza var, yarım saat kitlendik.",
        "run_agent_btn": "Olay Çıkar & Conformal ETA Güncelle",
        "metrics_header": "Model Kalibrasyon Metrikleri (Colab Test Seti)",
    },
    "en": {
        "page_title": "CorridorGuard — Dead-Zone Visibility & AI Check-Call",
        "subtitle": "Software-First Dead-Zone Visibility • Conformal ETA • 160-Byte GSM-7 SMS • AI Check-Call",
        "lang_label": "Language / Dil",
        "sidebar_header": "System & Artifact Status",
        "artifacts_ready": "Colab artifacts loaded.",
        "artifacts_missing": (
            "Real processed artifacts have not been generated from Colab yet (`data/processed/` & `artifacts/`). "
            "You can upload a fleet CSV in the sidebar or interactively test the 160-byte SMS Codec, "
            "Anomaly Decision Engine, and AI Check-Call Agent immediately. Run "
            "`notebooks/01_corridor_etl_colab.ipynb` and `notebooks/02_train_conformal_eta.ipynb` to populate real data."
        ),
        "csv_upload_header": "Upload Fleet CSV (Arvento / Mobiliz / Traccar)",
        "vendor_label": "Telematics Format",
        "csv_file_label": "Choose a CSV file",
        "agent_settings": "AI Check-Call Provider",
        "provider_label": "Provider Mode",
        "api_key_label": "API Key (BYOK — leave blank for Demo/Ollama)",
        "model_label": "Model Name (optional)",
        "left_title": "Operations Control Tower",
        "right_title": "Driver View & 160-Byte SMS",
        "replay_header": "Real-Data Replay + Controlled Fault Injection",
        "fault_label": "Controlled Fault Scenario",
        "silence_label": "Injected Dead-Zone Silence (min)",
        "run_replay": "Run Replay",
        "no_replay_data": (
            "Map replay requires `data/processed/sample_replay_trip.parquet` + `deadzones_tr.parquet` "
            "from Colab, or a fleet CSV uploaded in the sidebar."
        ),
        "anomaly_sandbox": "Expected Dead-Zone vs. Actionable Delay Engine",
        "in_dz_label": "Vehicle inside known dead zone?",
        "connected_label": "4G connection active?",
        "silence_input": "Elapsed signal silence (min)",
        "exit_upper_input": "Calibrated Conformal exit upper bound (min)",
        "dev_input": "Lateral corridor deviation (km)",
        "stop_input": "Stationary duration (min)",
        "sms_header": "160-Byte GSM-7 SMS Telemetry Codec",
        "sms_encode_btn": "Encode & Verify SMS",
        "sms_decode_header": "Incoming SMS Decoder (CRC-8 Verification)",
        "sms_decode_btn": "Decode SMS",
        "agent_header": "Anomaly-Triggered AI Check-Call Agent",
        "driver_msg_label": "Driver voice/text response",
        "driver_msg_default": "Accident right after Bolu tunnel exit, stuck for half an hour.",
        "run_agent_btn": "Extract Event & Update Conformal ETA",
        "metrics_header": "Model Calibration Metrics (Colab Test Split)",
    },
}


def _artifact_inventory() -> dict[str, bool]:
    return {
        "ist_bolu_ank_corridor.parquet": CORRIDOR_PARQUET.exists(),
        "deadzones_tr.parquet": DEADZONES_PARQUET.exists(),
        "sample_replay_trip.parquet": REPLAY_TRIP_PARQUET.exists(),
        "eta_model.cbm": ETA_MODEL_PATH.exists(),
        "conformal_calib.json": CONFORMAL_CALIB_PATH.exists(),
        "eval_metrics.json": EVAL_METRICS_PATH.exists(),
    }


def _load_optional_predictor() -> Optional[ConformalETAPredictor]:
    if ETA_MODEL_PATH.exists() and CONFORMAL_CALIB_PATH.exists():
        try:
            return ConformalETAPredictor.load(ETA_MODEL_PATH, CONFORMAL_CALIB_PATH)
        except Exception as exc:  # pragma: no cover - UI defensive guard
            st.sidebar.warning(f"Model load warning: {exc}")
    return None


def _render_map(trajectory_df: pd.DataFrame, deadzone_map: Optional[DeadZoneMap]) -> None:
    """Render route points (and dead-zone highlights when PyDeck is available)."""
    map_df = trajectory_df[["latitude", "longitude"]].dropna().copy()
    if map_df.empty:
        return

    try:
        import pydeck as pdk

        layers: list[Any] = [
            pdk.Layer(
                "ScatterplotLayer",
                data=map_df,
                get_position="[longitude, latitude]",
                get_radius=450,
                get_fill_color="[25, 118, 210, 190]",
                pickable=True,
            )
        ]

        if deadzone_map is not None and deadzone_map.segments:
            dz_points = pd.DataFrame(
                [
                    {
                        "name": seg.name,
                        "latitude": (seg.entry_lat + seg.exit_lat) / 2.0,
                        "longitude": (seg.entry_lon + seg.exit_lon) / 2.0,
                        "radius": max(1500.0, seg.length_km * 450.0),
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
                    get_fill_color="[220, 38, 38, 95]",
                    get_line_color="[220, 38, 38, 220]",
                    stroked=True,
                    pickable=True,
                )
            )

        view_state = pdk.ViewState(
            latitude=float(map_df["latitude"].mean()),
            longitude=float(map_df["longitude"].mean()),
            zoom=7.5,
            pitch=20,
        )
        st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view_state))
    except ImportError:
        st.map(map_df)


def main() -> None:
    st.set_page_config(
        page_title="CorridorGuard",
        page_icon="🚛",
        layout="wide",
    )

    lang_choice = st.sidebar.radio(
        "Dil / Language",
        options=["tr", "en"],
        format_func=lambda x: "Türkçe (TR)" if x == "tr" else "English (EN)",
        horizontal=True,
    )
    t = TEXT[lang_choice]

    st.title(f"🚛 {t['page_title']}")
    st.caption(t["subtitle"])

    # Sidebar: Artifact status + CSV upload + LLM provider config.
    st.sidebar.header(t["sidebar_header"])
    inventory = _artifact_inventory()
    all_ready = all(inventory.values())
    if all_ready:
        st.sidebar.success(t["artifacts_ready"])
    else:
        st.sidebar.info(t["artifacts_missing"])

    for fname, present in inventory.items():
        badge = "✅" if present else "⬜"
        st.sidebar.text(f"{badge} {fname}")

    st.sidebar.divider()
    st.sidebar.subheader(t["csv_upload_header"])
    vendor = st.sidebar.selectbox(
        t["vendor_label"],
        options=["standard", "arvento", "mobiliz", "traccar"],
    )
    uploaded_csv = st.sidebar.file_uploader(t["csv_file_label"], type=["csv"])

    st.sidebar.divider()
    st.sidebar.subheader(t["agent_settings"])
    provider_name = st.sidebar.selectbox(
        t["provider_label"],
        options=["demo", "openai", "claude", "grok", "ollama"],
    )
    api_key = st.sidebar.text_input(t["api_key_label"], type="password")
    model_name = st.sidebar.text_input(t["model_label"], value="")

    # Load real artifacts if present.
    deadzone_map: Optional[DeadZoneMap] = None
    if DEADZONES_PARQUET.exists():
        deadzone_map = DeadZoneMap.from_parquet(
            DEADZONES_PARQUET,
            corridor_parquet_path=CORRIDOR_PARQUET if CORRIDOR_PARQUET.exists() else None,
        )
    eta_predictor = _load_optional_predictor()

    active_trip_df: Optional[pd.DataFrame] = None
    if uploaded_csv is not None:
        raw_text = uploaded_csv.getvalue().decode("utf-8", errors="replace")
        adapter = CSVTelematicsAdapter(io.StringIO(raw_text), vendor=vendor)
        active_trip_df = adapter.load_dataframe()
    elif REPLAY_TRIP_PARQUET.exists():
        active_trip_df = pd.read_parquet(REPLAY_TRIP_PARQUET)

    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    # =========================================================================
    # LEFT PANEL: Operations Control Tower
    # =========================================================================
    with left_col:
        st.header(f"🛰️ {t['left_title']}")

        if EVAL_METRICS_PATH.exists():
            with st.expander(t["metrics_header"], expanded=True):
                metrics_data = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
                st.json(metrics_data)

        st.subheader(t["replay_header"])
        if active_trip_df is not None and not active_trip_df.empty:
            _render_map(active_trip_df, deadzone_map)

            fault_col1, fault_col2 = st.columns(2)
            with fault_col1:
                fault_type = st.selectbox(
                    t["fault_label"],
                    options=[
                        "none",
                        "traffic_accident",
                        "breakdown",
                        "severe_weather",
                        "route_deviation",
                    ],
                )
            with fault_col2:
                extra_silence = st.slider(t["silence_label"], min_value=0, max_value=90, value=0)

            if st.button(t["run_replay"], type="primary"):
                dz_for_replay = deadzone_map if deadzone_map is not None else DeadZoneMap([])
                agent = CheckCallAgent(
                    provider_config=ProviderConfig(
                        provider=provider_name,  # type: ignore[arg-type]
                        api_key=api_key or None,
                        model=model_name or None,
                    )
                )
                engine = ReplayEngine(
                    deadzone_map=dz_for_replay,
                    eta_predictor=eta_predictor,
                    check_call_agent=agent,
                )
                summary = engine.run(
                    active_trip_df,
                    fault=FaultInjection(
                        fault_type=fault_type,  # type: ignore[arg-type]
                        extra_silence_min=float(extra_silence),
                        deviation_km=4.0 if fault_type == "route_deviation" else 0.0,
                    ),
                    lang=lang_choice,
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Steps", summary.total_steps)
                m2.metric("Dead-Zone Steps", summary.deadzone_steps)
                m3.metric("SMS Sent", summary.sms_sent_count)
                m4.metric(
                    "Check-Call Suppression",
                    f"{summary.savings_report.suppression_rate_pct:.1f}%",
                )
                step_rows = [
                    {
                        "step": s.step_index,
                        "time_utc": s.timestamp.strftime("%H:%M:%S"),
                        "in_deadzone": s.in_deadzone,
                        "silence_min": s.elapsed_silence_min,
                        "reason": s.decision.reason.value,
                        "check_call": s.decision.trigger_check_call,
                        "sms_septets": s.sms_septets,
                    }
                    for s in summary.steps
                ]
                st.dataframe(pd.DataFrame(step_rows), use_container_width=True)
        else:
            st.warning(t["no_replay_data"])

        st.divider()
        st.subheader(t["anomaly_sandbox"])
        c1, c2 = st.columns(2)
        with c1:
            in_dz = st.checkbox(t["in_dz_label"], value=True)
            is_conn = st.checkbox(t["connected_label"], value=False)
            silence_min = st.slider(t["silence_input"], 0.0, 60.0, 14.0, step=1.0)
        with c2:
            exit_upper = st.slider(t["exit_upper_input"], 5.0, 60.0, 22.0, step=1.0)
            dev_km = st.slider(t["dev_input"], 0.0, 10.0, 0.2, step=0.1)
            stop_min = st.slider(t["stop_input"], 0.0, 45.0, 0.0, step=1.0)

        now_utc = datetime.now(timezone.utc)
        sample_window = ETAWindow(
            point_estimate_min=round(exit_upper * 0.78, 1),
            lower_min=round(exit_upper * 0.6, 1),
            upper_min=exit_upper,
            confidence_level=0.95,
            regime="dead_zone" if in_dz else "open_road",
            reference_time_utc=now_utc,
            earliest_eta_utc=now_utc + timedelta(minutes=exit_upper * 0.6),
            expected_eta_utc=now_utc + timedelta(minutes=exit_upper * 0.78),
            latest_eta_utc=now_utc + timedelta(minutes=exit_upper),
        )
        decision = AnomalyDetector().evaluate(
            VehicleObservation(
                vehicle_id="34CG001",
                timestamp=now_utc,
                is_connected=is_conn,
                in_known_deadzone=in_dz,
                deadzone_name="Bolu Dağı Tüneli (O-4)",
                elapsed_silence_min=silence_min,
                speed_kmh=0.0 if stop_min > 0 else 72.0,
                stopped_duration_min=stop_min,
                corridor_deviation_km=dev_km,
                conformal_exit_window=sample_window,
            )
        )
        explanation = decision.explanation_tr if lang_choice == "tr" else decision.explanation_en
        if decision.trigger_check_call:
            st.error(f"🚨 **{decision.reason.value}** — {explanation}")
        elif decision.suppressed_false_alarm:
            st.success(f"✅ **{decision.reason.value}** — {explanation}")
        else:
            st.info(f"ℹ️ **{decision.reason.value}** — {explanation}")
        st.caption(
            sample_window.format_summary(lang=lang_choice, zone_length_km=22.0 if in_dz else None)
        )

    # =========================================================================
    # RIGHT PANEL: Driver View, 160-Byte SMS Codec & AI Check-Call Agent
    # =========================================================================
    with right_col:
        st.header(f"📱 {t['right_title']}")

        st.subheader(t["sms_header"])
        s1, s2 = st.columns(2)
        with s1:
            vid_in = st.text_input("Vehicle ID / Plaka", value="34CG001")
            lat_in = st.number_input("Latitude", value=40.73512, format="%.5f")
            spd_in = st.number_input("Speed (km/h)", min_value=0.0, max_value=255.0, value=0.0)
            status_in = st.selectbox(
                "Status",
                options=[e.value for e in VehicleStatusCode],
                index=2,
            )
        with s2:
            hdg_in = st.number_input("Heading (deg)", min_value=0.0, max_value=359.0, value=95.0)
            lon_in = st.number_input("Longitude", value=31.50128, format="%.5f")
            sev_in = st.selectbox("Severity", options=[0, 1, 2, 3], index=2)
            note_in = st.text_input(
                "Note (TR chars auto-transliterated)", value="Bolu tüneli çıkışı kaza"
            )

        packet = TelemetrySMSPacket(
            vehicle_id=vid_in,
            timestamp=datetime.now(timezone.utc),
            latitude=lat_in,
            longitude=lon_in,
            speed_kmh=spd_in,
            heading_deg=hdg_in,
            status=VehicleStatusCode(status_in),
            severity=AnomalySeverity(sev_in),
            signal_bars=1,
            battery_pct=84,
            note=note_in,
        )
        encoded = encode_sms(packet)
        st.code(encoded, language="text")
        st.progress(min(1.0, len(encoded) / MAX_SMS_SEPTETS))
        st.caption(
            f"GSM-7 Basic Septets: **{len(encoded)} / {MAX_SMS_SEPTETS}** "
            f"(Single-SMS safe, CRC-8 verified)"
        )

        with st.expander(t["sms_decode_header"]):
            incoming_sms = st.text_input("Incoming CG1 SMS", value=encoded)
            if st.button(t["sms_decode_btn"]):
                try:
                    decoded = decode_sms(incoming_sms)
                    st.json(decoded.model_dump(mode="json"))
                except SMSCodecError as err:
                    st.error(f"SMS Decode Error: {err}")

        st.divider()
        st.subheader(t["agent_header"])
        driver_msg = st.text_area(
            t["driver_msg_label"],
            value=t["driver_msg_default"],
            height=90,
        )
        if st.button(t["run_agent_btn"], type="primary"):
            try:
                agent = CheckCallAgent(
                    provider_config=ProviderConfig(
                        provider=provider_name,  # type: ignore[arg-type]
                        api_key=api_key or None,
                        model=model_name or None,
                    )
                )
                result = agent.process_driver_response(
                    driver_msg,
                    current_eta_window=sample_window,
                    vehicle_context={
                        "vehicle_id": vid_in,
                        "corridor_name": "O-4 Istanbul-Bolu-Ankara",
                    },
                )
                ext = result.extraction
                st.success(ext.summary_tr if lang_choice == "tr" else ext.summary_en)
                st.info(
                    f"**Müşteri Mesajı / Customer Notice:**\n\n"
                    f"{ext.customer_message_tr if lang_choice == 'tr' else ext.customer_message_en}"
                )
                if result.updated_eta_window is not None:
                    st.metric(
                        "Updated Conformal ETA Window",
                        f"{result.updated_eta_window.lower_min:.0f}–{result.updated_eta_window.upper_min:.0f} min",
                        delta=f"+{ext.estimated_delay_min} min",
                    )
                with st.expander("Structured JSON (Pydantic Validated)"):
                    st.json(result.model_dump(mode="json"))
            except Exception as err:
                st.error(f"Agent error: {err}")


if __name__ == "__main__":
    main()
