"""160-septet GSM-7 SMS telemetry codec and SQLite store-and-forward buffer.

Protocol v1 (`CG1`) packs critical vehicle telemetry into a single standard GSM-7
SMS segment (<= 160 septets) without requiring binary PDU/UDH gateway support.
Every encoded character belongs strictly to the GSM-7 basic 1-septet alphabet
(3GPP TS 23.038), preventing UCS-2 fallback (70 chars) and 2-septet extension
escape penalties on Turkish SMS gateways (e.g., Netgsm, Ileti Merkezi, Twilio).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

PROTOCOL_VERSION = "CG1"
DELIMITER = ";"
MAX_SMS_SEPTETS = 160
COORD_SCALE = 100_000  # 1e-5 degrees (~1.1 m precision at equator)
MAX_VEHICLE_ID_LEN = 12

# 3GPP TS 23.038 GSM-7 basic single-septet ASCII-safe subset.
# Excludes GSM-7 extension table chars (^ { } \ [ ~ ] | €) which cost 2 septets each.
GSM7_BASIC_CHARSET = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 !\"#$%&'()*+,-./:;<=>?@_"
)

# Turkish and common diacritic transliteration map to keep SMS strictly GSM-7 1-septet.
_TRANSLITERATION_TABLE = str.maketrans(
    {
        "ç": "c",
        "Ç": "C",
        "ğ": "g",
        "Ğ": "G",
        "ı": "i",
        "İ": "I",
        "ö": "o",
        "Ö": "O",
        "ş": "s",
        "Ş": "S",
        "ü": "u",
        "Ü": "U",
        "â": "a",
        "Â": "A",
        "î": "i",
        "Î": "I",
        "û": "u",
        "Û": "U",
        ";": ",",
        "|": "/",
        "\n": " ",
        "\r": " ",
        "\t": " ",
    }
)

_BASE36_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


class SMSCodecError(ValueError):
    """Base exception for SMS telemetry encoding/decoding failures."""


class SMSChecksumError(SMSCodecError):
    """Raised when an incoming SMS fails CRC-8 integrity verification."""


class SMSLengthError(SMSCodecError):
    """Raised when an SMS payload exceeds the 160-septet single-SMS limit."""


class VehicleStatusCode(str, Enum):
    """Compact 2-character vehicle operational status codes."""

    NORMAL = "OK"
    DEAD_ZONE = "DZ"
    UNEXPECTED_STOP = "ST"
    ROUTE_DEVIATION = "DV"
    ACCIDENT = "AC"
    BREAKDOWN = "BD"
    WEATHER_DELAY = "WX"
    REST_BREAK = "BR"
    LOADING = "LD"
    EMERGENCY = "EM"


class AnomalySeverity(IntEnum):
    """4-level anomaly severity code packed into 1 character."""

    NONE = 0
    ADVISORY = 1
    WARNING = 2
    CRITICAL = 3


class TelemetrySMSPacket(BaseModel):
    """Structured telemetry packet suitable for 160-septet GSM-7 SMS transport."""

    vehicle_id: str = Field(..., min_length=1, max_length=32)
    timestamp: datetime = Field(..., description="UTC timestamp of telemetry capture.")
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    speed_kmh: float = Field(0.0, ge=0.0, le=255.0)
    heading_deg: float = Field(0.0, ge=0.0, lt=360.0)
    status: VehicleStatusCode = VehicleStatusCode.NORMAL
    severity: AnomalySeverity = AnomalySeverity.NONE
    signal_bars: Optional[int] = Field(None, ge=0, le=5)
    battery_pct: Optional[int] = Field(None, ge=0, le=100)
    note: str = Field("", description="Optional short note; auto-transliterated to GSM-7.")

    @field_validator("timestamp")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


def _int_to_base36(value: int) -> str:
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    num = abs(value)
    digits: list[str] = []
    while num:
        num, rem = divmod(num, 36)
        digits.append(_BASE36_ALPHABET[rem])
    return sign + "".join(reversed(digits))


def _base36_to_int(text: str) -> int:
    try:
        return int(text, 36)
    except ValueError as exc:
        raise SMSCodecError(f"Invalid base36 integer field: {text!r}") from exc


def compute_crc8(payload: str) -> str:
    """Compute CRC-8/SMBUS (poly=0x07, init=0x00) as a 2-character uppercase hex string."""
    crc = 0x00
    for byte in payload.encode("ascii"):
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return f"{crc:02X}"


def is_gsm7_basic(text: str) -> bool:
    """Return True if every character is in the single-septet GSM-7 basic subset."""
    return all(ch in GSM7_BASIC_CHARSET for ch in text)


def count_gsm7_septets(text: str) -> int:
    """Return GSM-7 septet length (raises SMSCodecError if non-GSM-7 basic chars exist)."""
    if not is_gsm7_basic(text):
        bad_chars = sorted({ch for ch in text if ch not in GSM7_BASIC_CHARSET})
        raise SMSCodecError(f"Non-GSM-7 basic characters found: {bad_chars}")
    return len(text)


def transliterate_to_gsm7(text: str, *, allow_delimiter: bool = False) -> str:
    """Transliterate Turkish/diacritic text into strictly GSM-7 basic 1-septet characters."""
    normalized = text.translate(_TRANSLITERATION_TABLE)
    cleaned_chars: list[str] = []
    for ch in normalized:
        if ch == DELIMITER and not allow_delimiter:
            cleaned_chars.append(",")
        elif ch in GSM7_BASIC_CHARSET:
            cleaned_chars.append(ch)
        else:
            cleaned_chars.append(" ")
    return " ".join("".join(cleaned_chars).split())


def _sanitize_vehicle_id(vehicle_id: str) -> str:
    cleaned = transliterate_to_gsm7(vehicle_id).replace(" ", "")
    cleaned = "".join(ch for ch in cleaned if ch.isalnum() or ch in "-_")
    if not cleaned:
        raise SMSCodecError("Vehicle ID must contain at least one alphanumeric character.")
    return cleaned[:MAX_VEHICLE_ID_LEN].upper()


def encode_sms(packet: TelemetrySMSPacket, *, truncate_note: bool = True) -> str:
    """Encode a TelemetrySMSPacket into a <=160-septet GSM-7 SMS string with CRC-8."""
    vid = _sanitize_vehicle_id(packet.vehicle_id)
    ts_sec = int(packet.timestamp.timestamp())
    if ts_sec < 0:
        raise SMSCodecError("Timestamp must be >= Unix epoch (1970-01-01T00:00:00Z).")

    lat_scaled = round(packet.latitude * COORD_SCALE)
    lon_scaled = round(packet.longitude * COORD_SCALE)
    spd = int(round(packet.speed_kmh))
    hdg = int(round(packet.heading_deg)) % 360
    sig = "-" if packet.signal_bars is None else str(packet.signal_bars)
    bat = "-" if packet.battery_pct is None else _int_to_base36(packet.battery_pct)
    clean_note = transliterate_to_gsm7(packet.note)

    prefix_fields = [
        PROTOCOL_VERSION,
        vid,
        _int_to_base36(ts_sec),
        _int_to_base36(lat_scaled),
        _int_to_base36(lon_scaled),
        _int_to_base36(spd),
        _int_to_base36(hdg),
        packet.status.value,
        str(int(packet.severity)),
        sig,
        bat,
    ]
    base_prefix = DELIMITER.join(prefix_fields) + DELIMITER
    # Remaining budget after base_prefix, trailing delimiter, and 2-char CRC-8.
    max_note_len = MAX_SMS_SEPTETS - len(base_prefix) - len(DELIMITER) - 2
    if max_note_len < 0:
        raise SMSLengthError("Telemetry header alone exceeds 160 GSM-7 septets.")

    if len(clean_note) > max_note_len:
        if not truncate_note:
            raise SMSLengthError(
                f"Encoded SMS would be {len(base_prefix) + len(clean_note) + 3} septets "
                f"(limit {MAX_SMS_SEPTETS})."
            )
        clean_note = clean_note[:max_note_len].rstrip()

    body = f"{base_prefix}{clean_note}"
    crc = compute_crc8(body)
    message = f"{body}{DELIMITER}{crc}"

    septets = count_gsm7_septets(message)
    if septets > MAX_SMS_SEPTETS:
        raise SMSLengthError(f"Encoded SMS exceeded {MAX_SMS_SEPTETS} septets ({septets}).")
    return message


def decode_sms(message: str) -> TelemetrySMSPacket:
    """Decode and verify a CG1 GSM-7 SMS telemetry packet."""
    stripped = message.strip()
    if not stripped:
        raise SMSCodecError("Empty SMS payload.")
    if len(stripped) > MAX_SMS_SEPTETS:
        raise SMSLengthError(f"SMS length {len(stripped)} exceeds {MAX_SMS_SEPTETS} septets.")
    if not is_gsm7_basic(stripped):
        raise SMSCodecError("SMS contains characters outside GSM-7 basic table.")

    parts = stripped.split(DELIMITER)
    if len(parts) != 13:
        raise SMSCodecError(f"Expected 13 semicolon-separated fields, got {len(parts)}.")

    body = DELIMITER.join(parts[:-1])
    received_crc = parts[-1].upper()
    expected_crc = compute_crc8(body)
    if received_crc != expected_crc:
        raise SMSChecksumError(f"CRC-8 mismatch: received {received_crc}, expected {expected_crc}.")

    (
        version,
        vid,
        ts_b36,
        lat_b36,
        lon_b36,
        spd_b36,
        hdg_b36,
        status_raw,
        sev_raw,
        sig_raw,
        bat_raw,
        note,
    ) = parts[:12]
    if version != PROTOCOL_VERSION:
        raise SMSCodecError(f"Unsupported SMS protocol version: {version!r}")

    ts_sec = _base36_to_int(ts_b36)
    lat = _base36_to_int(lat_b36) / COORD_SCALE
    lon = _base36_to_int(lon_b36) / COORD_SCALE
    speed_kmh = float(_base36_to_int(spd_b36))
    heading_deg = float(_base36_to_int(hdg_b36))

    try:
        status = VehicleStatusCode(status_raw)
    except ValueError as exc:
        raise SMSCodecError(f"Unknown status code: {status_raw!r}") from exc

    try:
        severity = AnomalySeverity(int(sev_raw))
    except (ValueError, TypeError) as exc:
        raise SMSCodecError(f"Unknown severity level: {sev_raw!r}") from exc

    signal_bars = None if sig_raw == "-" else int(sig_raw)
    battery_pct = None if bat_raw == "-" else _base36_to_int(bat_raw)

    try:
        return TelemetrySMSPacket(
            vehicle_id=vid,
            timestamp=datetime.fromtimestamp(ts_sec, tz=timezone.utc),
            latitude=lat,
            longitude=lon,
            speed_kmh=speed_kmh,
            heading_deg=heading_deg,
            status=status,
            severity=severity,
            signal_bars=signal_bars,
            battery_pct=battery_pct,
            note=note,
        )
    except Exception as exc:
        raise SMSCodecError(f"Decoded field failed validation: {exc}") from exc


class LocalTelemetryBuffer:
    """SQLite-backed store-and-forward buffer for dead-zone telemetry and SMS uplink queue."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_id TEXT NOT NULL,
                timestamp_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                sms_payload TEXT,
                channel TEXT NOT NULL,
                synced INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def enqueue(
        self,
        packet: TelemetrySMSPacket,
        *,
        is_online: bool = False,
        send_sms_if_critical: bool = True,
    ) -> dict[str, Any]:
        """Store telemetry locally; generate a 160-byte SMS payload when offline + critical."""
        sms_payload: Optional[str] = None
        if is_online:
            channel = "http_4g"
        elif send_sms_if_critical and packet.severity >= AnomalySeverity.WARNING:
            channel = "sms_fallback"
            sms_payload = encode_sms(packet)
        else:
            channel = "local_buffer"

        now_iso = datetime.now(timezone.utc).isoformat()
        cursor = self._conn.execute(
            """
            INSERT INTO telemetry_queue (
                vehicle_id, timestamp_utc, payload_json, sms_payload, channel, synced, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                packet.vehicle_id,
                packet.timestamp.isoformat(),
                packet.model_dump_json(),
                sms_payload,
                channel,
                1 if is_online else 0,
                now_iso,
            ),
        )
        self._conn.commit()
        return {
            "id": cursor.lastrowid,
            "channel": channel,
            "sms_payload": sms_payload,
            "synced": is_online,
        }

    def pending_records(self) -> list[dict[str, Any]]:
        """Return all unsynced buffered records in chronological order."""
        rows = self._conn.execute(
            "SELECT * FROM telemetry_queue WHERE synced = 0 ORDER BY id ASC"
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            result.append(item)
        return result

    def mark_synced(self, record_ids: list[int]) -> int:
        """Mark buffered records as uploaded after 4G connectivity returns."""
        if not record_ids:
            return 0
        placeholders = ",".join("?" for _ in record_ids)
        cursor = self._conn.execute(
            f"UPDATE telemetry_queue SET synced = 1 WHERE id IN ({placeholders})",
            record_ids,
        )
        self._conn.commit()
        return cursor.rowcount

    def close(self) -> None:
        self._conn.close()
