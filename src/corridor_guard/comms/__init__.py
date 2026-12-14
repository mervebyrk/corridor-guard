"""Low-bandwidth communication primitives (160-byte GSM-7 SMS codec and SQLite local buffer)."""

from corridor_guard.comms.sms_codec import (
    GSM7_BASIC_CHARSET,
    MAX_SMS_SEPTETS,
    PROTOCOL_VERSION,
    AnomalySeverity,
    LocalTelemetryBuffer,
    SMSChecksumError,
    SMSCodecError,
    SMSLengthError,
    TelemetrySMSPacket,
    VehicleStatusCode,
    compute_crc8,
    count_gsm7_septets,
    decode_sms,
    encode_sms,
    is_gsm7_basic,
    transliterate_to_gsm7,
)

__all__ = [
    "GSM7_BASIC_CHARSET",
    "MAX_SMS_SEPTETS",
    "PROTOCOL_VERSION",
    "AnomalySeverity",
    "LocalTelemetryBuffer",
    "SMSChecksumError",
    "SMSCodecError",
    "SMSLengthError",
    "TelemetrySMSPacket",
    "VehicleStatusCode",
    "compute_crc8",
    "count_gsm7_septets",
    "decode_sms",
    "encode_sms",
    "is_gsm7_basic",
    "transliterate_to_gsm7",
]
