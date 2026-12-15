"""Anomaly-triggered AI Check-Call agent for structured incident extraction & ETA revision."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from corridor_guard.agent.providers import LLMProvider, ProviderConfig, create_provider
from corridor_guard.ml.conformal_eta import ETAWindow

EventType = Literal["trafik", "ariza", "hava", "mola", "yukleme", "diger"]
SeverityLevel = Literal["low", "medium", "high", "critical"]

_UNCERTAINTY_EXPANSION_FACTOR: dict[str, float] = {
    "low": 0.05,
    "medium": 0.15,
    "high": 0.25,
    "critical": 0.40,
}


class CheckCallExtraction(BaseModel):
    """Pydantic-validated structured event extracted from a driver's check-call response."""

    event_type: EventType
    estimated_delay_min: int = Field(..., ge=0, le=1440)
    severity: SeverityLevel
    location_hint: Optional[str] = None
    requires_dispatch_intervention: bool = False
    driver_safe: bool = True
    summary_tr: str
    summary_en: str
    customer_message_tr: str
    customer_message_en: str
    evidence_quote: str = Field(..., min_length=1)


class CheckCallResult(BaseModel):
    """Complete output of an AI Check-Call interaction, including revised Conformal ETA."""

    provider_name: str
    processed_at_utc: datetime
    extraction: CheckCallExtraction
    previous_eta_window: Optional[ETAWindow] = None
    updated_eta_window: Optional[ETAWindow] = None


def revise_eta_window(
    current_window: ETAWindow,
    *,
    delay_min: int,
    severity: SeverityLevel,
) -> ETAWindow:
    """Shift and widen a Conformal ETA window based on a verified driver delay report."""
    extra_spread = round(delay_min * _UNCERTAINTY_EXPANSION_FACTOR[severity], 3)
    new_point = round(current_window.point_estimate_min + delay_min, 3)
    new_lower = round(max(0.0, current_window.lower_min + delay_min * 0.8), 3)
    new_upper = round(max(new_point, current_window.upper_min + delay_min + extra_spread), 3)
    ref = current_window.reference_time_utc

    return ETAWindow(
        point_estimate_min=new_point,
        lower_min=new_lower,
        upper_min=new_upper,
        confidence_level=current_window.confidence_level,
        regime=current_window.regime,
        reference_time_utc=ref,
        earliest_eta_utc=ref + timedelta(minutes=new_lower),
        expected_eta_utc=ref + timedelta(minutes=new_point),
        latest_eta_utc=ref + timedelta(minutes=new_upper),
    )


class CheckCallAgent:
    """Converts one-sentence driver status updates into validated events and revised ETAs."""

    def __init__(
        self,
        provider: Optional[LLMProvider] = None,
        *,
        provider_config: Optional[ProviderConfig] = None,
    ) -> None:
        self.provider = provider or create_provider(provider_config)

    def process_driver_response(
        self,
        driver_message: str,
        *,
        current_eta_window: Optional[ETAWindow] = None,
        vehicle_context: Optional[dict[str, Any]] = None,
    ) -> CheckCallResult:
        """Extract structured event JSON, validate with Pydantic, and revise Conformal ETA."""
        if not driver_message or not driver_message.strip():
            raise ValueError("Driver response message cannot be empty.")

        context = dict(vehicle_context or {})
        raw_payload = self.provider.extract_incident(driver_message.strip(), context)
        extraction = CheckCallExtraction.model_validate(raw_payload)

        updated_window: Optional[ETAWindow] = None
        if current_eta_window is not None:
            updated_window = revise_eta_window(
                current_eta_window,
                delay_min=extraction.estimated_delay_min,
                severity=extraction.severity,
            )

        return CheckCallResult(
            provider_name=self.provider.name,
            processed_at_utc=datetime.now(timezone.utc),
            extraction=extraction,
            previous_eta_window=current_eta_window,
            updated_eta_window=updated_window,
        )

    def process_driver_audio(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        current_eta_window: Optional[ETAWindow] = None,
        vehicle_context: Optional[dict[str, Any]] = None,
    ) -> CheckCallResult:
        """Process a driver's raw voice recording directly via multimodal LLM (e.g., Gemini)."""
        if not audio_bytes:
            raise ValueError("Driver audio payload cannot be empty.")

        context = dict(vehicle_context or {})
        raw_payload = self.provider.extract_incident_from_audio(audio_bytes, mime_type, context)
        extraction = CheckCallExtraction.model_validate(raw_payload)

        updated_window: Optional[ETAWindow] = None
        if current_eta_window is not None:
            updated_window = revise_eta_window(
                current_eta_window,
                delay_min=extraction.estimated_delay_min,
                severity=extraction.severity,
            )

        return CheckCallResult(
            provider_name=f"{self.provider.name}_voice",
            processed_at_utc=datetime.now(timezone.utc),
            extraction=extraction,
            previous_eta_window=current_eta_window,
            updated_eta_window=updated_window,
        )
