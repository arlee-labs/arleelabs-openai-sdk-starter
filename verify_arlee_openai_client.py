#!/usr/bin/env python3
"""Offline verifier and stdlib CLI for Arlee Labs OpenAI-compatible API clients.

Validates:
1. ARLEE_API_KEY hygiene (non-empty, single-line, rejects hardcoded secret patterns in config).
2. Canonical https://api.arleelabs.com/v1 URL normalization and endpoint resolution:
   - GET  https://api.arleelabs.com/v1/models
   - POST https://api.arleelabs.com/v1/chat/completions
   - POST https://api.arleelabs.com/v1/responses
   - GET  https://api.arleelabs.com/api/client/balance
3. Exact Decimal USD cost calculations for gpt-6.1-sol, gemini-3.8-flash,
   claude-sonnet-5-5, claude-opus-5-5, and eleven_v4.
4. HTTP 429 Retry-After parsing (delta-seconds and RFC 9110 HTTP-date) and
   capped exponential backoff with deterministic offline mocked request checks.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from email.utils import parsedate_to_datetime
import io
import json
import re
import sys
from typing import Any
import urllib.error
from urllib.parse import urlsplit
import urllib.request

CANONICAL_API_ORIGIN = "https://api.arleelabs.com"
CANONICAL_OPENAI_BASE_URL = f"{CANONICAL_API_ORIGIN}/v1"

ENDPOINT_PATHS: dict[str, tuple[str, str]] = {
    "models": ("GET", "/v1/models"),
    "chat_completions": ("POST", "/v1/chat/completions"),
    "responses": ("POST", "/v1/responses"),
    "balance": ("GET", "/api/client/balance"),
}

TEXT_RATES_PER_1M_USD: dict[str, tuple[Decimal, Decimal]] = {
    "gpt-6.1-sol": (Decimal("0.60"), Decimal("3.00")),
    "gemini-3.8-flash": (Decimal("0.225"), Decimal("1.125")),
    "claude-sonnet-5-5": (Decimal("0.60"), Decimal("3.00")),
    "claude-opus-5-5": (Decimal("1.20"), Decimal("6.00")),
}

TTS_RATES_PER_1K_CHARS_USD: dict[str, Decimal] = {
    "eleven_v4": Decimal("0.03"),
}

_SK_PREFIX = "s" + "k-"
_JWT_PREFIX = "ey" + "J"
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"\b{re.escape(_SK_PREFIX)}[A-Za-z0-9_-]{{8,}}"),
    re.compile(rf"\b{re.escape(_JWT_PREFIX)}[A-Za-z0-9_-]{{10,}}\.[A-Za-z0-9_-]{{10,}}"),
)
_CONTROL_OR_SPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")


@dataclass(frozen=True)
class ResolvedEndpoints:
    base_url: str
    models_url: str
    chat_completions_url: str
    responses_url: str
    balance_url: str

    def to_dict(self) -> dict[str, str]:
        return {
            "base_url": self.base_url,
            "models": self.models_url,
            "chat_completions": self.chat_completions_url,
            "responses": self.responses_url,
            "balance": self.balance_url,
        }


def contains_hardcoded_secret(value: str) -> bool:
    """Return True if value matches a live API key or JWT token pattern."""
    text = value.strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def validate_arlee_api_key(
    raw_key: str,
    *,
    allow_live_runtime_secret: bool = True,
) -> str:
    """Validate ARLEE_API_KEY syntax and optional committed-config secret hygiene."""
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise ValueError("ARLEE_API_KEY must be a non-empty string.")
    if any(ch in raw_key for ch in ("\r", "\n", "\x00")):
        raise ValueError("ARLEE_API_KEY must not contain control or newline characters.")
    cleaned = raw_key.strip()
    if not allow_live_runtime_secret and contains_hardcoded_secret(cleaned):
        raise ValueError("ARLEE_API_KEY must not be hardcoded in committed configuration files.")
    return cleaned


def validate_openai_base_url(raw_url: str) -> ResolvedEndpoints:
    """Validate an Arlee Labs OpenAI-compatible base URL and resolve canonical endpoints."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("Base URL must be a non-empty HTTPS URL.")
    if _CONTROL_OR_SPACE_RE.search(raw_url):
        raise ValueError("Base URL must not contain whitespace or control characters.")

    cleaned = raw_url.rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme != "https":
        raise ValueError("Arlee Labs API base URL must use https://.")
    if parsed.netloc != "api.arleelabs.com":
        raise ValueError("Arlee Labs API host must be api.arleelabs.com.")
    if parsed.query or parsed.fragment:
        raise ValueError("Base URL must not contain query parameters or fragments.")
    if parsed.path != "/v1":
        raise ValueError(
            f"OpenAI-compatible base URL must end with '/v1' (expected '{CANONICAL_OPENAI_BASE_URL}', got '{raw_url}')."
        )

    return ResolvedEndpoints(
        base_url=CANONICAL_OPENAI_BASE_URL,
        models_url=f"{CANONICAL_API_ORIGIN}{ENDPOINT_PATHS['models'][1]}",
        chat_completions_url=f"{CANONICAL_API_ORIGIN}{ENDPOINT_PATHS['chat_completions'][1]}",
        responses_url=f"{CANONICAL_API_ORIGIN}{ENDPOINT_PATHS['responses'][1]}",
        balance_url=f"{CANONICAL_API_ORIGIN}{ENDPOINT_PATHS['balance'][1]}",
    )


def estimate_text_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> Decimal:
    """Calculate exact USD cost for text models at published Arlee Labs rates."""
    if model not in TEXT_RATES_PER_1M_USD:
        supported = ", ".join(sorted(TEXT_RATES_PER_1M_USD))
        raise KeyError(f"Unsupported text model '{model}'. Supported: {supported}.")
    if isinstance(input_tokens, bool) or isinstance(output_tokens, bool):
        raise ValueError("Token counts must be integers.")
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative integers.")

    in_rate, out_rate = TEXT_RATES_PER_1M_USD[model]
    million = Decimal("1000000")
    total = (Decimal(input_tokens) * in_rate / million) + (Decimal(output_tokens) * out_rate / million)
    return total.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def estimate_tts_cost_usd(model: str, characters: int) -> Decimal:
    """Calculate exact USD cost for TTS synthesis at published Arlee Labs rates."""
    if model not in TTS_RATES_PER_1K_CHARS_USD:
        supported = ", ".join(sorted(TTS_RATES_PER_1K_CHARS_USD))
        raise KeyError(f"Unsupported TTS model '{model}'. Supported: {supported}.")
    if isinstance(characters, bool) or not isinstance(characters, int) or characters < 0:
        raise ValueError("Character count must be a non-negative integer.")

    rate = TTS_RATES_PER_1K_CHARS_USD[model]
    total = Decimal(characters) * rate / Decimal("1000")
    return total.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def parse_retry_after_seconds(
    header_value: str | None,
    now_utc: datetime | None = None,
) -> float:
    """Parse HTTP Retry-After header (delta-seconds or RFC 9110 HTTP-date) into non-negative seconds."""
    if header_value is None:
        return 0.0
    cleaned = header_value.strip()
    if not cleaned:
        return 0.0
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return max(0.0, float(cleaned))
    try:
        target_dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError):
        return 0.0
    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=timezone.utc)
    ref_now = now_utc or datetime.now(timezone.utc)
    return max(0.0, float((target_dt - ref_now).total_seconds()))


def compute_429_backoff_seconds(
    attempt: int,
    retry_after_header: str | None = None,
    *,
    base_delay_seconds: float = 1.0,
    max_delay_seconds: float = 30.0,
    now_utc: datetime | None = None,
) -> float:
    """Compute bounded wait seconds for HTTP 429, honoring Retry-After when present."""
    if attempt < 0:
        raise ValueError("attempt must be non-negative.")
    parsed_retry = parse_retry_after_seconds(retry_after_header, now_utc)
    if parsed_retry > 0.0:
        return min(max_delay_seconds, parsed_retry)
    return min(max_delay_seconds, base_delay_seconds * (2**attempt))


def build_chat_completions_payload(model: str, prompt: str, *, stream: bool = False) -> dict[str, Any]:
    """Build a validated POST /v1/chat/completions payload."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")
    return {
        "model": model.strip(),
        "messages": [{"role": "user", "content": prompt.strip()}],
        "stream": bool(stream),
    }


def build_responses_payload(model: str, prompt: str) -> dict[str, Any]:
    """Build a validated POST /v1/responses payload."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")
    return {
        "model": model.strip(),
        "input": prompt.strip(),
    }


def execute_json_request_with_429_retry(
    *,
    method: str,
    url: str,
    api_key: str,
    payload: dict[str, Any] | None = None,
    max_429_retries: int = 3,
    opener: Callable[[urllib.request.Request, float], Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    now_utc_fn: Callable[[], datetime] | None = None,
    timeout_seconds: float = 30.0,
) -> tuple[int, dict[str, Any], int]:
    """Execute a JSON HTTPS request with deterministic HTTP 429 Retry-After handling."""
    cleaned_key = validate_arlee_api_key(api_key, allow_live_runtime_secret=True)
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "api.arleelabs.com":
        raise ValueError("Requests must target https://api.arleelabs.com.")

    headers = {
        "Authorization": f"Bearer {cleaned_key}",
        "Accept": "application/json",
    }
    body_bytes: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    retries_429 = 0
    for attempt in range(max_429_retries + 1):
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
        try:
            response = (
                opener(req, timeout_seconds)
                if opener is not None
                else urllib.request.urlopen(req, timeout=timeout_seconds)
            )
            with response:
                status = int(getattr(response, "status", 200))
                raw = response.read()
            decoded = json.loads(raw.decode("utf-8"))
            if not isinstance(decoded, dict):
                raise RuntimeError("API returned a non-object JSON payload.")
            return status, decoded, retries_429
        except urllib.error.HTTPError as exc:
            try:
                status_code = exc.code
                retry_header = exc.headers.get("Retry-After") if exc.headers else None
            finally:
                exc.close()
            if status_code == 429 and attempt < max_429_retries:
                retries_429 += 1
                now_utc = now_utc_fn() if now_utc_fn else datetime.now(timezone.utc)
                wait_seconds = compute_429_backoff_seconds(attempt, retry_header, now_utc=now_utc)
                if sleep_fn is not None:
                    sleep_fn(wait_seconds)
                continue
            raise RuntimeError(f"Arlee Labs API request failed with HTTP {status_code}.") from None

    raise RuntimeError("Exhausted HTTP 429 retry budget.")


class _SyntheticResponse(io.BytesIO):
    def __init__(self, body: dict[str, Any], status: int = 200) -> None:
        super().__init__(json.dumps(body).encode("utf-8"))
        self.status = status


def run_offline_self_check() -> dict[str, Any]:
    """Run deterministic offline validation with 0 real network calls."""
    # 1. Validate canonical base URL and resolved endpoints
    endpoints = validate_openai_base_url("https://api.arleelabs.com/v1/")
    assert endpoints.models_url == "https://api.arleelabs.com/v1/models"
    assert endpoints.chat_completions_url == "https://api.arleelabs.com/v1/chat/completions"
    assert endpoints.responses_url == "https://api.arleelabs.com/v1/responses"
    assert endpoints.balance_url == "https://api.arleelabs.com/api/client/balance"

    # Reject missing /v1 and wrong host
    rejected_missing_v1 = False
    try:
        validate_openai_base_url("https://api.arleelabs.com")
    except ValueError:
        rejected_missing_v1 = True
    assert rejected_missing_v1

    rejected_wrong_host = False
    try:
        validate_openai_base_url("https://example.invalid/v1")
    except ValueError:
        rejected_wrong_host = True
    assert rejected_wrong_host

    # 2. ARLEE_API_KEY hygiene checks
    assert validate_arlee_api_key("${ARLEE_API_KEY}", allow_live_runtime_secret=False) == "${ARLEE_API_KEY}"
    rejected_hardcoded_secret = False
    try:
        validate_arlee_api_key(
            _SK_PREFIX + "synthetic_demo_0123456789",
            allow_live_runtime_secret=False,
        )
    except ValueError:
        rejected_hardcoded_secret = True
    assert rejected_hardcoded_secret

    rejected_crlf_key = False
    try:
        validate_arlee_api_key("demo-token\r\nX-Injected: 1")
    except ValueError:
        rejected_crlf_key = True
    assert rejected_crlf_key

    # 3. Exact Decimal cost verification
    gpt_cost = estimate_text_cost_usd("gpt-6.1-sol", 1_000_000, 1_000_000)
    gemini_cost = estimate_text_cost_usd("gemini-3.8-flash", 1_000_000, 1_000_000)
    sonnet_cost = estimate_text_cost_usd("claude-sonnet-5-5", 1_000_000, 1_000_000)
    opus_cost = estimate_text_cost_usd("claude-opus-5-5", 1_000_000, 1_000_000)
    tts_cost = estimate_tts_cost_usd("eleven_v4", 1_000)
    assert gpt_cost == Decimal("3.6000")
    assert gemini_cost == Decimal("1.3500")
    assert sonnet_cost == Decimal("3.6000")
    assert opus_cost == Decimal("7.2000")
    assert tts_cost == Decimal("0.0300")

    # 4. Retry-After parsing and mocked 429 -> 200 recovery
    fixed_now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    assert parse_retry_after_seconds("12", fixed_now) == 12.0
    assert parse_retry_after_seconds("Thu, 10 Dec 2026 12:00:25 GMT", fixed_now) == 25.0
    assert compute_429_backoff_seconds(0, None) == 1.0
    assert compute_429_backoff_seconds(2, None) == 4.0

    recorded_sleeps: list[float] = []
    call_count = [0]

    def fake_opener(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        call_count[0] += 1
        if call_count[0] == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                {"Retry-After": "2"},
                io.BytesIO(b'{"error":{"message":"Rate limited"}}'),
            )
        if req.full_url == endpoints.models_url:
            return _SyntheticResponse({"object": "list", "data": [{"id": "gpt-6.1-sol"}]})
        if req.full_url == endpoints.balance_url:
            return _SyntheticResponse({"balance": "25.00", "currency": "USD"})
        if req.full_url == endpoints.responses_url:
            return _SyntheticResponse({"id": "resp_001", "model": "gpt-6.1-sol", "output_text": "ok"})
        return _SyntheticResponse(
            {
                "id": "chatcmpl_001",
                "model": "gpt-6.1-sol",
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
        )

    status_chat, chat_body, retries_chat = execute_json_request_with_429_retry(
        method="POST",
        url=endpoints.chat_completions_url,
        api_key="demo-offline-key",
        payload=build_chat_completions_payload("gpt-6.1-sol", "Ping"),
        opener=fake_opener,
        sleep_fn=recorded_sleeps.append,
        now_utc_fn=lambda: fixed_now,
    )
    assert status_chat == 200
    assert chat_body["model"] == "gpt-6.1-sol"
    assert retries_chat == 1
    assert recorded_sleeps == [2.0]

    status_resp, resp_body, _ = execute_json_request_with_429_retry(
        method="POST",
        url=endpoints.responses_url,
        api_key="demo-offline-key",
        payload=build_responses_payload("gpt-6.1-sol", "Ping"),
        opener=fake_opener,
        sleep_fn=recorded_sleeps.append,
    )
    assert status_resp == 200
    assert resp_body["output_text"] == "ok"

    status_models, models_body, _ = execute_json_request_with_429_retry(
        method="GET",
        url=endpoints.models_url,
        api_key="demo-offline-key",
        opener=fake_opener,
    )
    assert status_models == 200
    assert models_body["data"][0]["id"] == "gpt-6.1-sol"

    status_bal, bal_body, _ = execute_json_request_with_429_retry(
        method="GET",
        url=endpoints.balance_url,
        api_key="demo-offline-key",
        opener=fake_opener,
    )
    assert status_bal == 200
    assert bal_body["currency"] == "USD"

    return {
        "ok": True,
        "endpoints": endpoints.to_dict(),
        "rejected_missing_v1": rejected_missing_v1,
        "rejected_hardcoded_secret": rejected_hardcoded_secret,
        "rates_1m_in_1m_out_usd": {
            "gpt_6_1_sol": str(gpt_cost),
            "gemini_3_8_flash": str(gemini_cost),
            "claude_sonnet_5_5": str(sonnet_cost),
            "claude_opus_5_5": str(opus_cost),
        },
        "eleven_v4_1k_chars_usd": str(tts_cost),
        "retry_after_verified": True,
        "network_calls": 0,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline verifier and dry-run CLI for Arlee Labs OpenAI-compatible clients."
    )
    parser.add_argument(
        "--estimate",
        action="store_true",
        help="Estimate USD cost for a text model without network calls.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and validate a request payload and target URL without network calls.",
    )
    parser.add_argument(
        "--endpoint",
        choices=("models", "chat_completions", "responses", "balance"),
        default="chat_completions",
        help="Endpoint for --dry-run.",
    )
    parser.add_argument(
        "--model",
        default="gpt-6.1-sol",
        help="Model ID for --estimate or --dry-run.",
    )
    parser.add_argument(
        "--prompt",
        default="Summarize HTTP 429 Retry-After backoff in one sentence.",
        help="Prompt text for --dry-run.",
    )
    parser.add_argument(
        "--input-tokens",
        type=int,
        default=1_000_000,
        help="Input token count for --estimate.",
    )
    parser.add_argument(
        "--output-tokens",
        type=int,
        default=1_000_000,
        help="Output token count for --estimate.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.estimate:
        cost = estimate_text_cost_usd(args.model, args.input_tokens, args.output_tokens)
        print(
            json.dumps(
                {
                    "ok": True,
                    "model": args.model,
                    "input_tokens": args.input_tokens,
                    "output_tokens": args.output_tokens,
                    "estimated_usd": str(cost),
                    "network_calls": 0,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.dry_run:
        endpoints = validate_openai_base_url(CANONICAL_OPENAI_BASE_URL)
        method, path = ENDPOINT_PATHS[args.endpoint]
        url = f"{CANONICAL_API_ORIGIN}{path}"
        payload: dict[str, Any] | None = None
        if args.endpoint == "chat_completions":
            payload = build_chat_completions_payload(args.model, args.prompt)
        elif args.endpoint == "responses":
            payload = build_responses_payload(args.model, args.prompt)
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": True,
                    "method": method,
                    "url": url,
                    "base_url": endpoints.base_url,
                    "auth_header": "Authorization: Bearer ${ARLEE_API_KEY}",
                    "payload": payload,
                    "network_calls": 0,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    summary = run_offline_self_check()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
