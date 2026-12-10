#!/usr/bin/env python3
"""Zero-dependency Python 3.10+ starter & verifier for the Arlee Labs HTTP API.

Defaults to --dry-run (0 network calls). Validates:
- Base URL normalization (https://api.arleelabs.com/v1)
- Idempotency-Key formatting (UUIDv4 and OpenAPI pattern ^[A-Za-z0-9_.:-]{1,128}$)
- Request payloads for /v1/chat/completions and /v1/images/generations
- Response parsers for /v1/plans, /v1/models, /v1/usage
- HTTP 429 limit_exceeded / concurrency_limit handling (Retry-After + resets_at)
- Creator / Pro / Business hourly quota & monthly video credit planning
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
import re
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import uuid

DEFAULT_BASE_URL = "https://api.arleelabs.com/v1"
IDEMPOTENCY_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")

TRIAL = {"days": 3, "price_usd": 5}
BETA_SEATS_TOTAL = 10


@dataclass(frozen=True)
class PlanSpec:
    id: str
    name: str
    beta_price_usd: int
    regular_price_usd: int
    images_per_hour: int
    voice_chars_per_hour: int
    text_tokens_per_hour: int
    video_credits_per_month: int
    elevenlabs_chars_per_month: int
    gemini_tts_chars_per_day: int
    parallel_jobs: int


PLANS: dict[str, PlanSpec] = {
    "creator": PlanSpec(
        id="creator",
        name="Creator",
        beta_price_usd=39,
        regular_price_usd=79,
        images_per_hour=125,
        voice_chars_per_hour=200_000,
        text_tokens_per_hour=200_000,
        video_credits_per_month=60,
        elevenlabs_chars_per_month=1_500_000,
        gemini_tts_chars_per_day=500_000,
        parallel_jobs=5,
    ),
    "pro": PlanSpec(
        id="pro",
        name="Pro",
        beta_price_usd=119,
        regular_price_usd=239,
        images_per_hour=500,
        voice_chars_per_hour=500_000,
        text_tokens_per_hour=500_000,
        video_credits_per_month=150,
        elevenlabs_chars_per_month=3_500_000,
        gemini_tts_chars_per_day=1_000_000,
        parallel_jobs=15,
    ),
    "business": PlanSpec(
        id="business",
        name="Business",
        beta_price_usd=199,
        regular_price_usd=399,
        images_per_hour=1_000,
        voice_chars_per_hour=1_000_000,
        text_tokens_per_hour=2_000_000,
        video_credits_per_month=600,
        elevenlabs_chars_per_month=7_000_000,
        gemini_tts_chars_per_day=2_000_000,
        parallel_jobs=25,
    ),
}

LIVE_MODELS: dict[str, tuple[str, ...]] = {
    "image": (
        "nano-banana-3",
        "nano-banana-2.1",
        "nano-banana-pro",
        "nano-banana-2-lite",
        "chatgpt-image-2.6-fast",
        "chatgpt-image-2.6-thinking",
    ),
    "speech": (
        "eleven_v4",
        "eleven_v4_turbo",
        "gemini-3.8-flash-tts",
    ),
    "text": (
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gpt-6.1-terra",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    ),
    "video": (
        "gemini-omni-1.2-flash",
        "veo-3.1-lite",
    ),
}

ALL_MODEL_IDS: set[str] = {m for group in LIVE_MODELS.values() for m in group}


def normalize_base_url(url: str = DEFAULT_BASE_URL) -> str:
    """Normalize an Arlee Labs OpenAI-compatible base URL to https://host/v1."""
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Expected an https base URL, got: {url!r}")
    path = parsed.path.rstrip("/")
    if path == "":
        path = "/v1"
    elif path != "/v1":
        raise ValueError(f"Unexpected base URL path {path!r}; expected '' or '/v1'")
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def endpoint_url(path: str, base_url: str = DEFAULT_BASE_URL) -> str:
    """Build a full endpoint URL without duplicating /v1."""
    root = normalize_base_url(base_url)
    rel = path.strip()
    if rel.startswith("/v1/"):
        rel = rel[3:]
    if not rel.startswith("/"):
        rel = f"/{rel}"
    return f"{root}{rel}"


def generate_idempotency_key() -> str:
    """Generate a UUIDv4 Idempotency-Key accepted by Arlee Labs."""
    return str(uuid.uuid4())


def validate_idempotency_key(key: str) -> str:
    """Validate an Idempotency-Key against the OpenAPI regex ^[A-Za-z0-9_.:-]{1,128}$."""
    if not IDEMPOTENCY_PATTERN.match(key):
        raise ValueError(
            "Idempotency-Key must be 1..128 chars from A-Z, a-z, 0-9, '_', '.', ':', '-'"
        )
    return key


def build_auth_headers(
    api_key: str | None = None,
    idempotency_key: str | None = None,
    content_type: str | None = "application/json",
) -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if content_type:
        headers["Content-Type"] = content_type
    if api_key is not None:
        token = api_key.strip()
        if not token:
            raise ValueError("API key cannot be blank")
        headers["Authorization"] = f"Bearer {token}"
    if idempotency_key is not None:
        headers["Idempotency-Key"] = validate_idempotency_key(idempotency_key)
    return headers


def build_chat_completion_payload(
    model: str,
    messages: list[dict[str, str]],
    *,
    stream: bool = False,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    if model not in LIVE_MODELS["text"]:
        raise ValueError(f"Unsupported text model: {model!r}")
    if not messages:
        raise ValueError("messages must contain at least one message")
    for msg in messages:
        if msg.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported message role: {msg.get('role')!r}")
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            raise ValueError("Each message must include non-empty string content")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }
    if max_tokens is not None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        payload["max_tokens"] = max_tokens
    return payload


def build_image_generation_payload(
    model: str,
    prompt: str,
    *,
    size: str | None = None,
) -> dict[str, Any]:
    if model not in LIVE_MODELS["image"]:
        raise ValueError(f"Unsupported image model: {model!r}")
    if not prompt.strip():
        raise ValueError("prompt cannot be blank")
    payload: dict[str, Any] = {"model": model, "prompt": prompt.strip()}
    if size is not None:
        payload["size"] = size
    return payload


def parse_iso_utc(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_rate_limit_429(
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Parse an Arlee Labs HTTP 429 response (Retry-After header + resets_at + limit)."""
    lower_headers = {k.lower(): v for k, v in headers.items()}
    retry_after_raw = lower_headers.get("retry-after")
    retry_after_seconds: int | None = None
    if retry_after_raw is not None:
        try:
            parsed = int(retry_after_raw.strip())
            if parsed >= 0:
                retry_after_seconds = parsed
        except ValueError:
            retry_after_seconds = None

    err = body.get("error") if isinstance(body, dict) else None
    if not isinstance(err, dict):
        raise ValueError("Expected JSON object with top-level 'error' object")

    code = err.get("code", "unknown")
    resets_at_raw = err.get("resets_at")
    resets_at_dt = parse_iso_utc(resets_at_raw) if isinstance(resets_at_raw, str) else None

    if retry_after_seconds is None and resets_at_dt is not None:
        ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        retry_after_seconds = max(1, math.ceil((resets_at_dt - ref_now).total_seconds()))

    limit_obj = err.get("limit") if isinstance(err.get("limit"), dict) else {}
    return {
        "code": code,
        "message": err.get("message"),
        "retry_after_seconds": retry_after_seconds,
        "resets_at": resets_at_dt.isoformat().replace("+00:00", "Z") if resets_at_dt else None,
        "kind": limit_obj.get("kind"),
        "per": limit_obj.get("per"),
        "used": limit_obj.get("used"),
        "limit": limit_obj.get("limit"),
        "plan": limit_obj.get("plan"),
        "next_plan": limit_obj.get("next_plan"),
        "plans_url": limit_obj.get("plans_url"),
    }


def validate_plans_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate shape of GET /v1/plans."""
    if not isinstance(payload, dict):
        raise ValueError("Plans payload must be a JSON object")
    plans = payload.get("plans")
    models = payload.get("models")
    beta = payload.get("beta")
    if not isinstance(plans, list) or not plans:
        raise ValueError("Plans payload must include non-empty 'plans' list")
    if not isinstance(models, list) or not models:
        raise ValueError("Plans payload must include non-empty 'models' list")
    if not isinstance(beta, dict) or "seats_total" not in beta or "seats_left" not in beta:
        raise ValueError("Plans payload must include 'beta' seat counts")
    return {
        "plan_ids": [p["id"] for p in plans if isinstance(p, dict) and "id" in p],
        "model_count": len(models),
        "beta_seats_left": beta["seats_left"],
        "beta_seats_total": beta["seats_total"],
    }


def validate_models_response(payload: dict[str, Any]) -> dict[str, int]:
    """Validate shape of GET /v1/models and count models by kind."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise ValueError("Models response must include a non-empty 'data' array")
    counts: dict[str, int] = {}
    for item in data:
        if not isinstance(item, dict) or not item.get("id") or not item.get("kind"):
            raise ValueError(f"Invalid model entry: {item!r}")
        kind = str(item["kind"])
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def validate_usage_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate shape of GET /v1/usage."""
    if not isinstance(payload, dict):
        raise ValueError("Usage response must be a JSON object")
    for field in ("plan", "resetsAt", "limits"):
        if field not in payload:
            raise ValueError(f"Usage response missing required field {field!r}")
    resets_at = parse_iso_utc(str(payload["resetsAt"]))
    limits = payload["limits"]
    if not isinstance(limits, dict):
        raise ValueError("Usage 'limits' must be an object")
    remaining: dict[str, float] = {}
    for kind, entry in limits.items():
        if isinstance(entry, dict) and "used" in entry and "limit" in entry:
            remaining[kind] = max(0, entry["limit"] - entry["used"])
    return {
        "plan": payload["plan"],
        "resets_at": resets_at.isoformat().replace("+00:00", "Z"),
        "remaining": remaining,
    }


def plan_hourly_workload(
    plan_id: str,
    *,
    images: int = 0,
    voice_chars: int = 0,
    text_tokens: int = 0,
    videos: int = 0,
    voice_provider: str = "elevenlabs",
) -> dict[str, Any]:
    """Estimate hours, concurrency waves, and monthly video coverage for a plan."""
    key = plan_id.lower()
    if key not in PLANS:
        raise ValueError(f"Unknown plan {plan_id!r}; expected one of {sorted(PLANS)}")
    if min(images, voice_chars, text_tokens, videos) < 0:
        raise ValueError("Workload counts must be non-negative")
    if voice_provider not in {"elevenlabs", "gemini_tts"}:
        raise ValueError("voice_provider must be 'elevenlabs' or 'gemini_tts'")

    spec = PLANS[key]
    image_hours = math.ceil(images / spec.images_per_hour) if images else 0
    voice_hours = math.ceil(voice_chars / spec.voice_chars_per_hour) if voice_chars else 0
    text_hours = math.ceil(text_tokens / spec.text_tokens_per_hour) if text_tokens else 0
    min_hours_needed = max(image_hours, voice_hours, text_hours)

    fits_video_month = videos <= spec.video_credits_per_month
    if voice_provider == "elevenlabs":
        voice_cap_ok = voice_chars <= spec.elevenlabs_chars_per_month
        voice_cap_detail = f"{spec.elevenlabs_chars_per_month:,} chars/month (ElevenLabs)"
    else:
        voice_cap_ok = voice_chars <= spec.gemini_tts_chars_per_day
        voice_cap_detail = f"{spec.gemini_tts_chars_per_day:,} chars/day (Gemini TTS)"

    recommended_plan = next(
        (
            p.id
            for p in (PLANS["creator"], PLANS["pro"], PLANS["business"])
            if images <= p.images_per_hour
            and voice_chars <= p.voice_chars_per_hour
            and text_tokens <= p.text_tokens_per_hour
            and videos <= p.video_credits_per_month
        ),
        "business",
    )

    return {
        "plan": spec.name,
        "beta_price_usd": spec.beta_price_usd,
        "regular_price_usd": spec.regular_price_usd,
        "parallel_jobs_cap": spec.parallel_jobs,
        "image_hours_needed": image_hours,
        "voice_hours_needed": voice_hours,
        "text_hours_needed": text_hours,
        "minimum_utc_hours": min_hours_needed,
        "video_credits_used": videos,
        "video_credits_monthly_cap": spec.video_credits_per_month,
        "fits_monthly_video_credits": fits_video_month,
        "voice_service_cap": voice_cap_detail,
        "fits_voice_service_cap": voice_cap_ok,
        "single_hour_recommended_plan": recommended_plan,
    }


def _http_get_json(url: str, headers: dict[str, str], timeout: int = 15) -> dict[str, Any]:
    req = Request(url, headers=headers, method="GET")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    base = normalize_base_url(args.base_url)
    idem_key = generate_idempotency_key()
    validate_idempotency_key(idem_key)

    chat_payload = build_chat_completion_payload(
        "gemini-4-hydrogen",
        [{"role": "user", "content": "Return one sentence confirming Arlee Labs API readiness."}],
        stream=False,
        max_tokens=128,
    )
    image_payload = build_image_generation_payload(
        "nano-banana-3",
        "Minimalist studio product photograph of a matte ceramic coffee cup, daylight",
        size="1024x1024",
    )

    sample_429 = parse_rate_limit_429(
        {"Retry-After": "420"},
        {
            "error": {
                "code": "limit_exceeded",
                "message": "All 125 images for this hour on Creator are used. The limit resets at 2026-12-10 15:00 UTC.",
                "resets_at": "2026-12-10T15:00:00.000Z",
                "limit": {
                    "kind": "image",
                    "per": "hour",
                    "limit": 125,
                    "used": 125,
                    "plan": "Creator",
                    "next_plan": {"name": "Pro", "limit": 500},
                    "plans_url": "https://app.arleelabs.com/client/plans",
                },
            }
        },
    )

    sample_usage = validate_usage_response(
        {
            "plan": "Creator",
            "resetsAt": "2026-12-10T15:00:00.000Z",
            "periodEnd": "2027-01-10T00:00:00.000Z",
            "limits": {
                "image": {"used": 25, "limit": 125},
                "speech": {"used": 10_000, "limit": 200_000},
                "text": {"used": 50_000, "limit": 200_000},
                "video": {"used": 4, "limit": 60},
            },
        }
    )

    workload = plan_hourly_workload(
        args.plan,
        images=args.images,
        voice_chars=args.voice_chars,
        text_tokens=args.text_tokens,
        videos=args.videos,
    )

    return {
        "mode": "dry-run",
        "network_calls": 0,
        "base_url": base,
        "endpoints": {
            "plans": endpoint_url("/v1/plans", base),
            "models": endpoint_url("/v1/models", base),
            "usage": endpoint_url("/v1/usage", base),
            "chat_completions": endpoint_url("/v1/chat/completions", base),
            "images_generations": endpoint_url("/v1/images/generations", base),
        },
        "idempotency_key_sample": idem_key,
        "models_catalog_count": len(ALL_MODEL_IDS),
        "sample_chat_payload": chat_payload,
        "sample_image_payload": image_payload,
        "sample_429_parsed": sample_429,
        "sample_usage_parsed": sample_usage,
        "workload_plan": workload,
        "status": "ok",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Arlee Labs OpenAI-compatible HTTP API configuration and plan hourly quotas."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Arlee API base URL (default: https://api.arleelabs.com/v1)")
    parser.add_argument("--plan", default="creator", choices=sorted(PLANS), help="Subscription plan for quota planning")
    parser.add_argument("--images", type=int, default=125, help="Planned images to generate")
    parser.add_argument("--voice-chars", type=int, default=100_000, help="Planned voice characters")
    parser.add_argument("--text-tokens", type=int, default=150_000, help="Planned text tokens")
    parser.add_argument("--videos", type=int, default=10, help="Planned monthly video credits")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Offline validation (default, 0 network calls)")
    parser.add_argument("--live-plans", action="store_true", help="Fetch public GET /v1/plans (no API key needed)")
    parser.add_argument("--live-account", action="store_true", help="Fetch GET /v1/models and GET /v1/usage using ARLEE_API_KEY")
    args = parser.parse_args(argv)

    if args.live_plans:
        url = endpoint_url("/v1/plans", args.base_url)
        try:
            raw = _http_get_json(url, build_auth_headers(content_type=None))
            summary = validate_plans_response(raw)
        except (HTTPError, URLError, ValueError) as exc:
            print(json.dumps({"mode": "live-plans", "url": url, "status": "error", "error": str(exc)}, indent=2))
            return 1
        print(json.dumps({"mode": "live-plans", "url": url, "summary": summary, "status": "ok"}, indent=2))
        return 0

    if args.live_account:
        api_key = os.environ.get("ARLEE_API_KEY", "").strip()
        if not api_key:
            print("ARLEE_API_KEY environment variable is required for --live-account", file=sys.stderr)
            return 2
        headers = build_auth_headers(api_key=api_key, content_type=None)
        try:
            models_raw = _http_get_json(endpoint_url("/v1/models", args.base_url), headers)
            usage_raw = _http_get_json(endpoint_url("/v1/usage", args.base_url), headers)
            result = {
                "mode": "live-account",
                "models_by_kind": validate_models_response(models_raw),
                "usage": validate_usage_response(usage_raw),
                "status": "ok",
            }
        except (HTTPError, URLError, ValueError) as exc:
            print(json.dumps({"mode": "live-account", "status": "error", "error": str(exc)}, indent=2))
            return 1
        print(json.dumps(result, indent=2))
        return 0

    report = run_dry_run(args)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
