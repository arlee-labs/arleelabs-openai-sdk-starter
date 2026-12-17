"""Preview locally or explicitly send a single text request."""
import argparse
import os
import sys
from verify_arlee_openai_client import (
    DEFAULT_BASE_URL, build_chat_completion_payload, generate_idempotency_key,
)


def run(live=False, factory=None):
    payload = build_chat_completion_payload(
        "gemini-4-hydrogen",
        [{"role": "user", "content": "Give one short title for a travel blog about Kyoto."}],
        max_tokens=128,
    )
    if not live:
        print("Preview only, zero requests", DEFAULT_BASE_URL, payload)
        return 0
    key = os.getenv("ARLEE_API_KEY", "").strip()
    if not key:
        sys.exit("Set ARLEE_API_KEY in your environment first.")
    if factory is None:
        from openai import OpenAI
        factory = OpenAI
    try:
        with factory(base_url=DEFAULT_BASE_URL, api_key=key, timeout=30, max_retries=0) as client:
            result = client.chat.completions.create(
                **payload, extra_headers={"Idempotency-Key": generate_idempotency_key()}
            )
            choice = result.choices[0]
            if choice.finish_reason != "stop" or not (choice.message.content or "").strip():
                sys.exit("Incomplete response. Check usage before trying again.")
            print(choice.message.content)
            return 0
    except Exception as exc:
        sys.exit(f"Request failed ({type(exc).__name__}). Check usage before trying again.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Uses your subscription quota")
    run(parser.parse_args().live)
