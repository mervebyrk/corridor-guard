"""Deterministic tests for the AI Check-Call Agent (Demo mode & Pydantic validation)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from corridor_guard.agent.check_call_agent import CheckCallAgent
from corridor_guard.agent.providers import GeminiProvider, ProviderConfig, load_local_env
from corridor_guard.ml.conformal_eta import ETAWindow


def _base_window() -> ETAWindow:
    now = datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc)
    return ETAWindow(
        point_estimate_min=20.0,
        lower_min=15.0,
        upper_min=26.0,
        confidence_level=0.95,
        regime="dead_zone",
        reference_time_utc=now,
        earliest_eta_utc=now + timedelta(minutes=15),
        expected_eta_utc=now + timedelta(minutes=20),
        latest_eta_utc=now + timedelta(minutes=26),
    )


def test_demo_agent_parses_turkish_accident_and_revises_conformal_eta() -> None:
    agent = CheckCallAgent(provider_config=ProviderConfig(provider="demo"))
    result = agent.process_driver_response(
        "Bolu tüneli çıkışında kaza var, yarım saat kitlendik.",
        current_eta_window=_base_window(),
    )

    ext = result.extraction
    assert result.provider_name == "demo"
    assert ext.event_type == "trafik"
    assert ext.estimated_delay_min == 30
    assert ext.location_hint is not None and "Bolu" in ext.location_hint
    assert ext.driver_safe is True
    assert "30 dakika" in ext.customer_message_tr
    assert result.updated_eta_window is not None
    assert result.updated_eta_window.point_estimate_min == 50.0
    assert result.updated_eta_window.upper_min > 56.0


@pytest.mark.parametrize(
    ("message", "expected_event", "expected_delay"),
    [
        ("Gerede rampasında lastik patladı, çekici bekliyorum 2 saat sürer", "ariza", 120),
        ("Yoğun kar ve tipi başladı, zincir takıyoruz 45 dakika gecikme", "hava", 45),
        ("Takograf zorunlu mola verdim, 15 dk sonra çıkıyorum", "mola", 15),
        ("Depo rampasında yükleme sırası var, bir buçuk saat bekleriz", "yukleme", 90),
        ("Heavy snow storm near Bolu pass, 1.5 hours delay", "hava", 90),
    ],
)
def test_demo_agent_classifies_all_five_logistics_event_types(
    message: str, expected_event: str, expected_delay: int
) -> None:
    agent = CheckCallAgent()
    result = agent.process_driver_response(message)
    assert result.extraction.event_type == expected_event
    assert result.extraction.estimated_delay_min == expected_delay
    assert result.extraction.evidence_quote in message


def test_agent_rejects_empty_driver_message() -> None:
    agent = CheckCallAgent()
    with pytest.raises(ValueError, match="cannot be empty"):
        agent.process_driver_response("   ")


def test_gemini_provider_candidate_urls_and_env_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("CORRIDOR_TEST_KEY=secret123\n", encoding="utf-8")
    monkeypatch.delenv("CORRIDOR_TEST_KEY", raising=False)

    loaded = load_local_env(env_file)
    assert loaded["CORRIDOR_TEST_KEY"] == "secret123"

    provider = GeminiProvider(api_key="AQ.test-key")
    urls = provider._candidate_urls()
    assert any("generativelanguage.googleapis.com" in u for u in urls)
    assert any("aiplatform.googleapis.com" in u for u in urls)
