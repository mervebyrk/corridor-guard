"""End-to-end user-journey UI tests using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_ui_initial_load_scenarios_and_hazard_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force offline Demo provider & stub live weather so automated UI tests never hit the network.
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("corridor_guard.agent.providers.load_local_env", lambda *a, **kw: {})
    monkeypatch.setattr(
        "corridor_guard.corridor.weather.OpenMeteoClient.fetch_forecast",
        lambda *a, **kw: [],
    )

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    # Click Demo Scenario 2 ("Tünelde Kaza & Acil SMS")
    demo2_btns = [b for b in at.button if "Örnek 2" in b.label]
    assert len(demo2_btns) == 1
    demo2_btns[0].click().run()
    assert not at.exception
    assert len(at.session_state["hazards"]) == 1
    assert len(at.session_state["sms_history"]) >= 1

    # Click 1-click Driver Preset ("🚗 Kaza (+30 dk)") and verify AI customer message appears
    preset_btns = [b for b in at.button if "Kaza (+30 dk)" in b.label]
    assert len(preset_btns) == 1
    preset_btns[0].click().run()
    assert not at.exception
    assert at.session_state["last_ai_result"] is not None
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

    # Navigate to "📊 Gerçek Veri & Model Karnesi"
    at.radio(key="nav_page_radio").set_value("metrics").run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    # Navigate to "📡 SMS & Filo CSV Araçları" and test 1-click Sample Arvento CSV button
    at.radio(key="nav_page_radio").set_value("tools").run()
    assert not at.exception
    sample_btns = [b for b in at.button if "Örnek Arvento" in b.label]
    assert len(sample_btns) == 1
    sample_btns[0].click().run()
    assert not at.exception
    assert at.session_state["sample_csv_active"] is True
