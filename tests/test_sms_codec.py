"""Deterministic unit tests for the 160-septet GSM-7 SMS telemetry codec and SQLite buffer."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from corridor_guard.comms.sms_codec import (
    MAX_SMS_SEPTETS,
    AnomalySeverity,
    LocalTelemetryBuffer,
    SMSChecksumError,
    SMSCodecError,
    SMSLengthError,
    TelemetrySMSPacket,
    VehicleStatusCode,
    count_gsm7_septets,
    decode_sms,
    encode_sms,
    is_gsm7_basic,
    transliterate_to_gsm7,
)


def _sample_packet(**overrides) -> TelemetrySMSPacket:
    base = {
        "vehicle_id": "34CG001",
        "timestamp": datetime(2026, 12, 14, 14, 20, 30, tzinfo=timezone.utc),
        "latitude": 40.73512,
        "longitude": 31.50128,
        "speed_kmh": 68.0,
        "heading_deg": 94.0,
        "status": VehicleStatusCode.DEAD_ZONE,
        "severity": AnomalySeverity.WARNING,
        "signal_bars": 1,
        "battery_pct": 87,
        "note": "Bolu tüneli çıkışı yoğun sis; yavaş ilerliyoruz",
    }
    base.update(overrides)
    return TelemetrySMSPacket(**base)


def test_sms_round_trip_and_gsm7_compliance() -> None:
    packet = _sample_packet()
    encoded = encode_sms(packet)

    assert len(encoded) <= MAX_SMS_SEPTETS
    assert is_gsm7_basic(encoded)
    assert count_gsm7_septets(encoded) == len(encoded)
    assert encoded.startswith("CG1;")

    decoded = decode_sms(encoded)
    assert decoded.vehicle_id == "34CG001"
    assert decoded.timestamp == packet.timestamp
    assert decoded.latitude == pytest.approx(packet.latitude, abs=1e-5)
    assert decoded.longitude == pytest.approx(packet.longitude, abs=1e-5)
    assert decoded.speed_kmh == 68.0
    assert decoded.heading_deg == 94.0
    assert decoded.status == VehicleStatusCode.DEAD_ZONE
    assert decoded.severity == AnomalySeverity.WARNING
    assert decoded.signal_bars == 1
    assert decoded.battery_pct == 87
    # Turkish characters & semicolons are transliterated to GSM-7 basic safely.
    assert "Bolu tuneli cikisi yogun sis, yavas ilerliyoruz" == decoded.note


def test_sms_negative_coordinates_and_optional_fields() -> None:
    packet = _sample_packet(
        latitude=-33.86882,
        longitude=-151.20929,
        signal_bars=None,
        battery_pct=None,
        note="",
    )
    encoded = encode_sms(packet)
    decoded = decode_sms(encoded)
    assert decoded.latitude == pytest.approx(-33.86882, abs=1e-5)
    assert decoded.longitude == pytest.approx(-151.20929, abs=1e-5)
    assert decoded.signal_bars is None
    assert decoded.battery_pct is None
    assert decoded.note == ""


def test_sms_auto_truncates_long_note_to_160_septets() -> None:
    long_note = "Bolu Dağı tünel çıkışı kaza " * 20
    packet = _sample_packet(note=long_note)

    encoded = encode_sms(packet, truncate_note=True)
    assert len(encoded) <= MAX_SMS_SEPTETS
    assert is_gsm7_basic(encoded)
    decoded = decode_sms(encoded)
    assert decoded.note.startswith("Bolu Dagi tunel cikisi")


def test_sms_raises_when_truncation_disabled_and_note_too_long() -> None:
    packet = _sample_packet(note="A" * 200)
    with pytest.raises(SMSLengthError):
        encode_sms(packet, truncate_note=False)


def test_sms_crc8_detects_single_character_corruption() -> None:
    encoded = encode_sms(_sample_packet())
    # Flip a character inside the vehicle ID field while keeping GSM-7 valid.
    corrupted = encoded[:4] + ("Z" if encoded[4] != "Z" else "Y") + encoded[5:]
    with pytest.raises(SMSChecksumError):
        decode_sms(corrupted)


def test_sms_rejects_malformed_or_non_gsm7_payloads() -> None:
    with pytest.raises(SMSCodecError):
        decode_sms("")
    with pytest.raises(SMSCodecError):
        decode_sms("CG1;34CG001;invalid")
    with pytest.raises(SMSCodecError):
        decode_sms("CG1;34CG001;şğü;00")


def test_transliterate_handles_gsm7_extension_chars() -> None:
    text = "Araç [Bolu] {tünel} | şoför €"
    cleaned = transliterate_to_gsm7(text)
    assert is_gsm7_basic(cleaned)
    assert "[" not in cleaned and "|" not in cleaned and "€" not in cleaned


def test_local_sqlite_buffer_store_and_forward() -> None:
    buf = LocalTelemetryBuffer(":memory:")
    try:
        routine = _sample_packet(severity=AnomalySeverity.NONE)
        critical = _sample_packet(
            status=VehicleStatusCode.ACCIDENT,
            severity=AnomalySeverity.CRITICAL,
            note="Kaza var",
        )

        res1 = buf.enqueue(routine, is_online=False)
        res2 = buf.enqueue(critical, is_online=False)
        assert res1["channel"] == "local_buffer"
        assert res1["sms_payload"] is None
        assert res2["channel"] == "sms_fallback"
        assert res2["sms_payload"] is not None
        assert len(res2["sms_payload"]) <= MAX_SMS_SEPTETS

        pending = buf.pending_records()
        assert len(pending) == 2

        updated = buf.mark_synced([pending[0]["id"], pending[1]["id"]])
        assert updated == 2
        assert buf.pending_records() == []
    finally:
        buf.close()
