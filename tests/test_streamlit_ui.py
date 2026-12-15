"""End-to-end user-journey UI tests using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest

from corridor_guard.comms.sms_codec import MAX_SMS_SEPTETS, decode_sms
from corridor_guard.replay.showcase import (
    build_showcase_scenarios,
    evaluate_showcase_ai_step,
)

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_showcase_scenarios_have_valid_sms_and_ai_extractions() -> None:
    scenarios = build_showcase_scenarios()
    assert set(scenarios.keys()) == {
        "dispatch_to_driver_accident",
        "driver_voice_roadworks",
        "check_call_suppression_vs_overdue",
    }
    for sc in scenarios.values():
        assert len(sc.steps) >= 3
        for step in sc.steps:
            if step.sms_packet is not None:
                assert len(step.sms_packet) <= MAX_SMS_SEPTETS
                decoded = decode_sms(step.sms_packet)
                assert decoded.vehicle_id == "34CG001"
            if step.driver_transcript_for_ai is not None:
                res = evaluate_showcase_ai_step(step.driver_transcript_for_ai, provider_name="demo")
                assert res.extraction.estimated_delay_min > 0


def test_ui_guided_showcase_stepper_and_bidirectional_dispatch_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("corridor_guard.agent.providers.load_local_env", lambda *a, **kw: {})
    monkeypatch.setattr(
        "corridor_guard.corridor.weather.OpenMeteoClient.fetch_forecast",
        lambda *a, **kw: [],
    )

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    # 1. Launch Showcase 1: Dispatch -> Driver Accident Alert (5 steps)
    at.button(key="launch_dispatch_to_driver_accident").click().run()
    assert not at.exception
    assert at.session_state["showcase_id"] == "dispatch_to_driver_accident"
    assert at.session_state["showcase_step_idx"] == 0

    # Step forward through Act 2 -> Act 3 (Dispatch sends 2G SMS to offline driver) -> Act 4 -> Act 5
    for expected_idx in (1, 2, 3, 4):
        next_btns = [b for b in at.button if "Sonraki Adım" in b.label]
        assert len(next_btns) == 1
        next_btns[0].click().run()
        assert not at.exception
        assert at.session_state["showcase_step_idx"] == expected_idx

    assert len(at.session_state["sms_history"]) >= 2
    assert at.session_state["last_ai_result"] is not None

    # 2. Test manual Dispatch -> Driver 2G SMS + TTS preset button
    at.button(key="disp_preset_🚧 İleride Kaza").click().run()
    assert not at.exception
    assert "MERKEZDEN ACİL MESAJ" in (at.session_state["dispatch_to_driver_alert"] or "")

    # 3. Test 1-click Driver -> Dispatch preset ("🚗 Kaza (+30 dk)")
    at.button(key="preset_🚗 Kaza (+30 dk)").click().run()
    assert not at.exception
    assert len(at.session_state["customer_messages"]) >= 1


def test_ui_metrics_and_tools_pages_render_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("corridor_guard.agent.providers.load_local_env", lambda *a, **kw: {})
    monkeypatch.setattr(
        "corridor_guard.corridor.weather.OpenMeteoClient.fetch_forecast",
        lambda *a, **kw: [],
    )

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    at.radio(key="nav_page_radio").set_value("metrics").run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    at.radio(key="nav_page_radio").set_value("tools").run()
    assert not at.exception
    sample_btns = [b for b in at.button if "Örnek Arvento" in b.label]
    assert len(sample_btns) == 1
    sample_btns[0].click().run()
    assert not at.exception
    assert at.session_state["sample_csv_active"] is True
