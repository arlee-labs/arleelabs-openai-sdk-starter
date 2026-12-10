#!/usr/bin/env python3
"""Offline unit tests for verify_arlee_openai_client.py (0 network calls)."""

from datetime import datetime, timezone
import json
from io import StringIO
import unittest
from unittest.mock import patch

import verify_arlee_openai_client as mod


class TestArleeOpenAIClient(unittest.TestCase):
    def test_base_url_normalization(self) -> None:
        self.assertEqual(mod.normalize_base_url("https://api.arleelabs.com"), "https://api.arleelabs.com/v1")
        self.assertEqual(mod.normalize_base_url("https://api.arleelabs.com/v1/"), "https://api.arleelabs.com/v1")
        self.assertEqual(
            mod.endpoint_url("/v1/chat/completions", "https://api.arleelabs.com"),
            "https://api.arleelabs.com/v1/chat/completions",
        )
        self.assertEqual(
            mod.endpoint_url("/models", "https://api.arleelabs.com/v1"),
            "https://api.arleelabs.com/v1/models",
        )
        with self.assertRaises(ValueError):
            mod.normalize_base_url("http://api.arleelabs.com/v1")
        with self.assertRaises(ValueError):
            mod.normalize_base_url("https://api.arleelabs.com/v2")

    def test_idempotency_key_validation(self) -> None:
        key = mod.generate_idempotency_key()
        self.assertEqual(mod.validate_idempotency_key(key), key)
        self.assertEqual(mod.validate_idempotency_key("job_2026.12:item-1"), "job_2026.12:item-1")
        with self.assertRaises(ValueError):
            mod.validate_idempotency_key("")
        with self.assertRaises(ValueError):
            mod.validate_idempotency_key("bad key with spaces")
        with self.assertRaises(ValueError):
            mod.validate_idempotency_key("x" * 129)

    def test_live_model_catalog_count_is_17(self) -> None:
        self.assertEqual(len(mod.ALL_MODEL_IDS), 17)
        self.assertEqual(len(mod.LIVE_MODELS["image"]), 6)
        self.assertEqual(len(mod.LIVE_MODELS["speech"]), 3)
        self.assertEqual(len(mod.LIVE_MODELS["text"]), 6)
        self.assertEqual(len(mod.LIVE_MODELS["video"]), 2)

    def test_payload_builders(self) -> None:
        chat = mod.build_chat_completion_payload(
            "claude-sonnet-5-5",
            [{"role": "user", "content": "Hello"}],
            stream=True,
            max_tokens=256,
        )
        self.assertEqual(chat["model"], "claude-sonnet-5-5")
        self.assertTrue(chat["stream"])
        self.assertEqual(chat["max_tokens"], 256)

        img = mod.build_image_generation_payload("nano-banana-3", "A ceramic mug", size="1024x1024")
        self.assertEqual(img["model"], "nano-banana-3")
        self.assertEqual(img["size"], "1024x1024")

        with self.assertRaises(ValueError):
            mod.build_chat_completion_payload("nano-banana-3", [{"role": "user", "content": "wrong kind"}])
        with self.assertRaises(ValueError):
            mod.build_image_generation_payload("gemini-4-neon", "wrong kind")

    def test_rate_limit_429_parser(self) -> None:
        parsed = mod.parse_rate_limit_429(
            {"Retry-After": "900"},
            {
                "error": {
                    "code": "limit_exceeded",
                    "message": "All 500 images for this hour on Pro are used.",
                    "resets_at": "2026-12-10T16:00:00.000Z",
                    "limit": {
                        "kind": "image",
                        "per": "hour",
                        "limit": 500,
                        "used": 500,
                        "plan": "Pro",
                        "next_plan": {"name": "Business", "limit": 1000},
                        "plans_url": "https://app.arleelabs.com/client/plans",
                    },
                }
            },
        )
        self.assertEqual(parsed["code"], "limit_exceeded")
        self.assertEqual(parsed["retry_after_seconds"], 900)
        self.assertEqual(parsed["resets_at"], "2026-12-10T16:00:00Z")
        self.assertEqual(parsed["next_plan"]["name"], "Business")

        fallback = mod.parse_rate_limit_429(
            {},
            {"error": {"code": "limit_exceeded", "resets_at": "2026-12-10T16:00:00Z"}},
            now=datetime(2026, 12, 10, 15, 55, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(fallback["retry_after_seconds"], 300)

    def test_hourly_quota_planner(self) -> None:
        plan = mod.plan_hourly_workload("creator", images=250, voice_chars=150_000, text_tokens=200_000, videos=60)
        self.assertEqual(plan["beta_price_usd"], 39)
        self.assertEqual(plan["regular_price_usd"], 79)
        self.assertEqual(plan["image_hours_needed"], 2)
        self.assertEqual(plan["minimum_utc_hours"], 2)
        self.assertTrue(plan["fits_monthly_video_credits"])
        self.assertEqual(plan["single_hour_recommended_plan"], "pro")

        biz = mod.plan_hourly_workload("business", images=1_000, voice_chars=1_000_000, text_tokens=2_000_000, videos=600)
        self.assertEqual(biz["minimum_utc_hours"], 1)
        self.assertEqual(biz["parallel_jobs_cap"], 25)
        self.assertTrue(biz["fits_monthly_video_credits"])

    def test_dry_run_cli_makes_zero_network_calls(self) -> None:
        buf = StringIO()
        with patch.object(mod, "urlopen", side_effect=AssertionError("Network call forbidden in dry-run")):
            with patch("sys.stdout", buf):
                code = mod.main(["--plan", "pro", "--images", "500"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["mode"], "dry-run")
        self.assertEqual(data["network_calls"], 0)
        self.assertEqual(data["models_catalog_count"], 17)
        self.assertEqual(data["status"], "ok")


if __name__ == "__main__":
    unittest.main()
