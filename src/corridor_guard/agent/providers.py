"""Pluggable LLM providers for AI Check-Call extraction: Demo (offline), BYOK, and Ollama."""

from __future__ import annotations

import base64
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from pydantic import BaseModel

ProviderName = Literal["demo", "gemini", "openai", "claude", "grok", "ollama"]


def load_local_env(env_path: Optional[Path] = None) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a local .env file without overriding existing env vars."""
    candidates = (
        [env_path]
        if env_path is not None
        else [Path.cwd() / ".env", Path(__file__).resolve().parents[3] / ".env"]
    )
    loaded: dict[str, str] = {}
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value
                loaded[key] = value
        break
    return loaded


SYSTEM_PROMPT = """You are CorridorGuard's logistics Check-Call extraction agent.
Convert a truck driver's short Turkish or English message into a strict JSON object with keys:
- event_type: one of ["trafik", "ariza", "hava", "mola", "yukleme", "diger"]
- estimated_delay_min: integer >= 0 and <= 1440
- severity: one of ["low", "medium", "high", "critical"]
- location_hint: string or null
- requires_dispatch_intervention: boolean
- driver_safe: boolean
- summary_tr: concise Turkish operational summary
- summary_en: concise English operational summary
- customer_message_tr: polite Turkish customer notification without blaming the driver
- customer_message_en: polite English customer notification without blaming the driver
- evidence_quote: exact short quote copied from the driver's message

Return ONLY valid JSON with no markdown fences."""


class ProviderConfig(BaseModel):
    """Configuration for selecting and authenticating a Check-Call LLM provider."""

    provider: ProviderName = "demo"
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    timeout_sec: float = 30.0


class LLMProvider(ABC):
    """Abstract provider returning a raw structured dictionary for CheckCallExtraction."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name identifier."""

    @abstractmethod
    def extract_incident(
        self,
        driver_message: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Parse a driver's status message into structured incident fields."""

    def extract_incident_from_audio(
        self,
        audio_bytes: bytes,
        mime_type: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Parse a driver's raw voice recording into structured incident fields."""
        raise NotImplementedError(
            f"Provider {self.name!r} does not support direct audio input; use 'gemini' or text."
        )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from an LLM response, tolerating optional markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model response did not contain a valid JSON object: {raw_text!r}")
    return json.loads(cleaned[start : end + 1])


class DemoRuleProvider(LLMProvider):
    """Zero-API-key deterministic TR/EN incident parser for offline demos and unit testing."""

    _EVENT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "ariza",
            (
                "arıza",
                "ariza",
                "lastik",
                "patla",
                "motor",
                "hararet",
                "fren",
                "akü",
                "aku",
                "çekici",
                "cekici",
                "breakdown",
                "engine",
                "tire",
                "flat",
                "tow",
                "mechanical",
            ),
        ),
        (
            "hava",
            (
                "kar ",
                "karlı",
                "karli",
                "tipi",
                "sis",
                "buzlan",
                "fırtına",
                "firtina",
                "zincir",
                "yağmur",
                "yagmur",
                "snow",
                "ice",
                "blizzard",
                "fog",
                "storm",
                "weather",
            ),
        ),
        (
            "trafik",
            (
                "kaza",
                "trafik",
                "kitlen",
                "kilitlen",
                "tıkalı",
                "tikali",
                "kapalı",
                "kapali",
                "yoğunluk",
                "yogunluk",
                "çalışma",
                "calisma",
                "gişe",
                "gise",
                "accident",
                "traffic",
                "congestion",
                "jam",
                "closed",
                "blocked",
            ),
        ),
        (
            "yukleme",
            (
                "yükle",
                "yukle",
                "boşalt",
                "bosalt",
                "rampa",
                "depo",
                "gümrük",
                "gumruk",
                "sınır",
                "sinir",
                "sıra",
                "sira",
                "loading",
                "unloading",
                "dock",
                "warehouse",
                "customs",
                "border",
            ),
        ),
        (
            "mola",
            (
                "mola",
                "dinlen",
                "yemek",
                "uyku",
                "takograf",
                "tesis",
                "break",
                "rest",
                "tachograph",
                "fuel",
                "yakıt",
                "yakit",
            ),
        ),
    )

    _LOCATION_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(
            r"([A-ZÇĞİÖŞÜa-zçğıöşü0-9\-]+\s+(?:tüneli|tuneli|dağı|dagi|geçidi|gecidi|gişeleri|giseleri|kavşağı|kavsagi|çıkışı|cikisi|rampası|rampasi))",
            re.IGNORECASE,
        ),
        re.compile(
            r"((?:Bolu|Gerede|Düzce|Duzce|Kızılcahamam|Kizilcahamam|Hendek|Sakarya|İzmit|Izmit|Ankara|İstanbul|Istanbul|Zigana|Toroslar|Pozantı|Pozanti)[^,\.;]{0,30})",
            re.IGNORECASE,
        ),
        re.compile(r"((?:km|KM)\s*\d+(?:\.\d+)?)"),
    )

    @property
    def name(self) -> str:
        return "demo"

    def _parse_delay_minutes(self, text_lower: str) -> int:
        if (
            "bir buçuk saat" in text_lower
            or "1.5 saat" in text_lower
            or "1,5 saat" in text_lower
            or "hour and a half" in text_lower
        ):
            return 90
        if (
            "yarım saat" in text_lower
            or "yarim saat" in text_lower
            or "half an hour" in text_lower
            or "half hour" in text_lower
        ):
            return 30
        if (
            "çeyrek saat" in text_lower
            or "ceyrek saat" in text_lower
            or "quarter hour" in text_lower
        ):
            return 15

        hour_match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:saat|hr|hrs|hour|hours)\b", text_lower)
        if hour_match:
            val = float(hour_match.group(1).replace(",", "."))
            return max(0, min(1440, int(round(val * 60))))

        min_match = re.search(r"(\d+)\s*(?:dakika|dk|min|mins|minute|minutes)\b", text_lower)
        if min_match:
            return max(0, min(1440, int(min_match.group(1))))

        return 30  # Conservative operational default when driver does not specify exact duration.

    def _detect_event_type(self, text_lower: str) -> str:
        padded = f" {text_lower} "
        for event_type, keywords in self._EVENT_KEYWORDS:
            if any(kw in padded for kw in keywords):
                return event_type
        return "diger"

    def _extract_location(self, original_text: str, context: dict[str, Any]) -> Optional[str]:
        for pattern in self._LOCATION_PATTERNS:
            match = pattern.search(original_text)
            if match:
                return match.group(1).strip()
        return context.get("deadzone_name") or context.get("corridor_name")

    def extract_incident(
        self,
        driver_message: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        msg = driver_message.strip()
        lower = msg.lower()
        event_type = self._detect_event_type(lower)
        delay_min = self._parse_delay_minutes(lower)
        location_hint = self._extract_location(msg, context)

        unsafe_markers = (
            "yaralı",
            "yarali",
            "ambulans",
            "yangın",
            "yangin",
            "injured",
            "fire",
            "emergency",
            "acil",
        )
        driver_safe = not any(marker in lower for marker in unsafe_markers)

        if not driver_safe or event_type == "ariza" or delay_min >= 90:
            severity = "critical" if (not driver_safe or delay_min >= 120) else "high"
            requires_dispatch = True
        elif event_type in ("trafik", "hava") and delay_min >= 30:
            severity = "high" if delay_min >= 60 else "medium"
            requires_dispatch = delay_min >= 45
        elif event_type in ("mola", "yukleme"):
            severity = "low" if delay_min <= 45 else "medium"
            requires_dispatch = False
        else:
            severity = "medium"
            requires_dispatch = delay_min >= 45

        loc_tr = f" ({location_hint})" if location_hint else ""
        loc_en = f" ({location_hint})" if location_hint else ""
        label_map_tr = {
            "trafik": "trafik / yol aksaklığı",
            "ariza": "araç arızası",
            "hava": "olumsuz hava koşulu",
            "mola": "sürüş molası",
            "yukleme": "yükleme / rampa beklemesi",
            "diger": "operasyonel gecikme",
        }
        label_map_en = {
            "trafik": "traffic / road incident",
            "ariza": "vehicle mechanical breakdown",
            "hava": "adverse weather conditions",
            "mola": "driver rest break",
            "yukleme": "loading / dock queue",
            "diger": "operational delay",
        }

        summary_tr = (
            f"Şoför bildirimi{loc_tr}: {label_map_tr[event_type]}, "
            f"tahmini ek gecikme ~{delay_min} dk."
        )
        summary_en = (
            f"Driver report{loc_en}: {label_map_en[event_type]}, "
            f"estimated additional delay ~{delay_min} min."
        )
        customer_message_tr = (
            f"Bilgilendirme: Sevkiyatınız güzergâh üzerindeki {label_map_tr[event_type]}{loc_tr} "
            f"nedeniyle yaklaşık {delay_min} dakika gecikmeli ilerlemektedir. "
            "Güncel kalibre varış penceresi paylaşılmıştır."
        )
        customer_message_en = (
            f"Shipment update: Your delivery is experiencing an estimated {delay_min}-minute delay "
            f"due to {label_map_en[event_type]}{loc_en}. "
            "An updated calibrated arrival window has been issued."
        )

        return {
            "event_type": event_type,
            "estimated_delay_min": delay_min,
            "severity": severity,
            "location_hint": location_hint,
            "requires_dispatch_intervention": requires_dispatch,
            "driver_safe": driver_safe,
            "summary_tr": summary_tr,
            "summary_en": summary_en,
            "customer_message_tr": customer_message_tr,
            "customer_message_en": customer_message_en,
            "evidence_quote": msg[:180],
        }


class OpenAICompatibleProvider(LLMProvider):
    """Supports OpenAI BYOK, xAI Grok BYOK, and local Ollama via OpenAI-compatible chat API."""

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self._provider_name = provider_name
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout_sec = timeout_sec

    @property
    def name(self) -> str:
        return self._provider_name

    def extract_incident(
        self,
        driver_message: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        payload = {
            "model": self._model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"driver_message": driver_message, "context": context},
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = Request(
            f"{self._base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(req, timeout=self._timeout_sec) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return _extract_json_object(content)


class AnthropicProvider(LLMProvider):
    """Supports Anthropic Claude BYOK via the Messages REST API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-3-5-sonnet-latest",
        base_url: str = "https://api.anthropic.com",
        timeout_sec: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("AnthropicProvider requires an API key.")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_sec = timeout_sec

    @property
    def name(self) -> str:
        return "claude"

    def extract_incident(
        self,
        driver_message: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        payload = {
            "model": self._model,
            "max_tokens": 512,
            "temperature": 0.0,
            "system": SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": json.dumps(
                        {"driver_message": driver_message, "context": context},
                        ensure_ascii=False,
                    ),
                }
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }
        req = Request(
            f"{self._base_url}/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(req, timeout=self._timeout_sec) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))
        content = data["content"][0]["text"]
        return _extract_json_object(content)


class GeminiProvider(LLMProvider):
    """Supports Google Gemini via Google AI Studio / Vertex Express REST API."""

    _FALLBACK_MODELS: tuple[str, ...] = (
        "gemini-3.1-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
    )

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.1-flash-lite",
        base_url: Optional[str] = None,
        timeout_sec: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("GeminiProvider requires an API key (GEMINI_API_KEY).")
        self._api_key = api_key.strip()
        self._model = model
        self._base_url = base_url.rstrip("/") if base_url else None
        self._timeout_sec = timeout_sec

    @property
    def name(self) -> str:
        return "gemini"

    def _candidate_urls(self) -> list[str]:
        models = [self._model] + [m for m in self._FALLBACK_MODELS if m != self._model]
        if self._base_url:
            return [f"{self._base_url}/models/{m}:generateContent" for m in models]
        urls: list[str] = []
        for m in models:
            urls.append(
                f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
            )
        if self._api_key.startswith("AQ."):
            urls.append(
                f"https://aiplatform.googleapis.com/v1/publishers/google/models/{self._model}:generateContent"
            )
        return urls

    def _post_parts(self, parts: list[dict[str, Any]]) -> dict[str, Any]:
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": parts,
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        encoded_payload = json.dumps(payload).encode("utf-8")

        last_err: Optional[Exception] = None
        for url in self._candidate_urls():
            full_url = f"{url}?key={quote(self._api_key, safe='')}"
            req = Request(full_url, data=encoded_payload, headers=headers, method="POST")
            try:
                with urlopen(req, timeout=self._timeout_sec) as resp:  # noqa: S310
                    data = json.loads(resp.read().decode("utf-8"))
                candidates = data.get("candidates") or []
                resp_parts = candidates[0]["content"]["parts"]
                text = "".join(part.get("text", "") for part in resp_parts)
                return _extract_json_object(text)
            except HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:300]
                last_err = RuntimeError(f"Gemini HTTP {exc.code} at {url}: {body}")
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Gemini API call failed: {last_err}")

    def extract_incident(
        self,
        driver_message: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        user_prompt = json.dumps(
            {"driver_message": driver_message, "context": context},
            ensure_ascii=False,
        )
        return self._post_parts([{"text": user_prompt}])

    def extract_incident_from_audio(
        self,
        audio_bytes: bytes,
        mime_type: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        if not audio_bytes:
            raise ValueError("Audio recording is empty.")
        audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
        instruction = (
            "Listen carefully to this truck driver's Turkish or English voice report. "
            "Transcribe what they said into `evidence_quote` and extract the structured JSON "
            f"incident fields. Context: {json.dumps(context, ensure_ascii=False)}"
        )
        return self._post_parts(
            [
                {"text": instruction},
                {"inlineData": {"mimeType": mime_type, "data": audio_b64}},
            ]
        )


def create_provider(config: Optional[ProviderConfig] = None) -> LLMProvider:
    """Instantiate the requested LLM provider (defaults to zero-key DemoRuleProvider)."""
    load_local_env()
    cfg = config or ProviderConfig()
    if cfg.provider == "demo":
        return DemoRuleProvider()
    if cfg.provider == "gemini":
        key = cfg.api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("Gemini provider requires GEMINI_API_KEY.")
        return GeminiProvider(
            api_key=key,
            model=cfg.model or "gemini-3.1-flash-lite",
            base_url=cfg.base_url,
            timeout_sec=cfg.timeout_sec,
        )
    if cfg.provider == "openai":
        key = cfg.api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OpenAI provider requires api_key (BYOK).")
        return OpenAICompatibleProvider(
            provider_name="openai",
            base_url=cfg.base_url or "https://api.openai.com/v1",
            model=cfg.model or "gpt-4o-mini",
            api_key=key,
            timeout_sec=cfg.timeout_sec,
        )
    if cfg.provider == "grok":
        key = cfg.api_key or os.environ.get("XAI_API_KEY")
        if not key:
            raise ValueError("Grok provider requires api_key (BYOK).")
        return OpenAICompatibleProvider(
            provider_name="grok",
            base_url=cfg.base_url or "https://api.x.ai/v1",
            model=cfg.model or "grok-2-latest",
            api_key=key,
            timeout_sec=cfg.timeout_sec,
        )
    if cfg.provider == "ollama":
        return OpenAICompatibleProvider(
            provider_name="ollama",
            base_url=cfg.base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://localhost:11434/v1",
            model=cfg.model or "llama3.1",
            api_key=cfg.api_key,
            timeout_sec=cfg.timeout_sec,
        )
    if cfg.provider == "claude":
        key = cfg.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("Claude provider requires api_key (BYOK).")
        return AnthropicProvider(
            api_key=key,
            model=cfg.model or "claude-3-5-sonnet-latest",
            base_url=cfg.base_url or "https://api.anthropic.com",
            timeout_sec=cfg.timeout_sec,
        )
    raise ValueError(f"Unsupported provider: {cfg.provider!r}")
