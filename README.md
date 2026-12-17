# Arlee Labs — OpenAI-Compatible HTTP API Starter

## Try it offline

Run the SDK compatibility and request validation tests.

```sh
python3 -B -m unittest discover -s .
```

![Excerpt from the offline run](offline-preview.png)

[Open the guide](https://arleelabs.com/docs/api-reference?utm_source=github&utm_medium=readme&utm_campaign=arleelabs-openai-sdk-starter&utm_content=quickstart)

## First text response

Run `python3 -B first_chat.py` to inspect the request locally. No package or key is required for this preview.

For one real request, install `python3 -m pip install openai` in a virtual environment and set `ARLEE_API_KEY` through your secret manager. Run `python3 -B first_chat.py --live`. This uses text quota. Expect one blog title in the terminal. On timeout, check usage before repeating the command. Each new run has a fresh idempotency key.

Zero-dependency Python 3.10+ starter, request validator, and hourly-quota planner for the **Arlee Labs** flat-price subscription HTTP API (`https://api.arleelabs.com`).

Web Studio, HTTP API and remote MCP share the same subscription. Images, voice and text have hourly limits. Video uses monthly credits.

## Quick Verification (Offline by Default)

`verify_arlee_openai_client.py` defaults to `--dry-run` (zero network requests, zero API keys needed):

```bash
python3 verify_arlee_openai_client.py
python3 verify_arlee_openai_client.py --plan pro --images 850 --text-tokens 600000 --voice-chars 350000 --videos 40
python3 -m unittest discover -s . -p "test_*.py" -v
```

To verify the public plans endpoint (`GET /v1/plans`) or your live account (`GET /v1/models` and `GET /v1/usage`):

```bash
python3 verify_arlee_openai_client.py --live-plans
ARLEE_API_KEY="your-key" python3 verify_arlee_openai_client.py --live-account
```

## Using with the Official OpenAI Python SDK

Point any OpenAI-compatible SDK to `https://api.arleelabs.com/v1` with your `ARLEE_API_KEY`:

```python
import os
import uuid
from openai import OpenAI

client = OpenAI(
    base_url="https://api.arleelabs.com/v1",
    api_key=os.environ["ARLEE_API_KEY"],
)

response = client.chat.completions.create(
    model="gemini-4-hydrogen",
    messages=[{"role": "user", "content": "Draft a concise launch checklist."}],
    extra_headers={"Idempotency-Key": str(uuid.uuid4())},
)
print(response.choices[0].message.content)
```

## HTTP API Endpoints

Base URL: `https://api.arleelabs.com` · Auth: `Authorization: Bearer YOUR_KEY`

| Method & Path | Purpose | Notes |
| --- | --- | --- |
| `GET /v1/plans` | Public plan & beta-seat catalog | No auth required |
| `GET /v1/models` | Models included in your plan | Returns `data[]` with `id` and `kind` |
| `GET /v1/usage` | Current hourly & monthly usage | Returns `plan`, `resetsAt`, `periodEnd`, `limits` |
| `POST /v1/chat/completions` | Text completions (SSE streaming supported) | Supports `Idempotency-Key` |
| `POST /v1/images/generations` | Generate one image per request | Supports `Idempotency-Key` |
| `POST /v1/audio/speech` | Text-to-speech (`audio/mpeg` or JSON) | Supports `Idempotency-Key` |
| `POST /v1/audio/transcriptions` | Multipart audio upload (up to 25 MB) | Active once a transcription model is listed |
| `POST /v1/videos/generations` | Start an async video job (`202 Accepted`) | Uses monthly video credits |
| `GET /v1/videos/generations/{id}` | Poll job status (`queued`, `running`, `succeeded`, `failed`, `ambiguous`) | Finished URL in `data[0].url` |

## Plans, Quotas & Live Models

- **Trial:** 3 days for `$5` (card via Stripe in USD).
- **Beta seats:** up to 10 beta seats at a time; beta price stays locked while subscribed.
- **Resets:** hourly limits reset at the top of every hour UTC; video credits renew monthly and do not roll over.

| Plan | Beta | Regular | Images / hr | Voice chars / hr | Text tokens / hr | Video credits / mo | Parallel jobs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Creator** | `$39/mo` | `$79/mo` | `125` | `200,000` | `200,000` | `60` | `5` |
| **Pro** | `$119/mo` | `$239/mo` | `500` | `500,000` | `500,000` | `150` | `15` |
| **Business** | `$199/mo` | `$399/mo` | `1,000` | `1,000,000` | `2,000,000` | `600` | `25` |

Speech service caps per plan: ElevenLabs `1,500,000` / `3,500,000` / `7,000,000` chars/mo; Gemini TTS `500,000` / `1,000,000` / `2,000,000` chars/day.

**17 Live Models:**
- **Image (6):** `nano-banana-3`, `nano-banana-2.1`, `nano-banana-pro`, `nano-banana-2-lite`, `chatgpt-image-2.6-fast`, `chatgpt-image-2.6-thinking`
- **Speech (3):** `eleven_v4`, `eleven_v4_turbo`, `gemini-3.8-flash-tts`
- **Text (6):** `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-3.5-flash-lite`, `gpt-6.1-terra`, `claude-sonnet-5-5`, `claude-haiku-5-5`
- **Video (2):** `gemini-omni-1.2-flash`, `veo-3.1-lite`

## Idempotency & HTTP 429 Handling

- Attach `Idempotency-Key` (`^[A-Za-z0-9_.:-]{1,128}$`, e.g. UUIDv4) to generation requests. Retrying the same key and body never generates twice (`409 request_already_processed`); reusing the key with a different body returns `409 idempotency_conflict`. On `504 outcome_unknown`, retry with the same `Idempotency-Key`.
- When a plan limit is reached, the API responds with HTTP `429`, a `Retry-After` header (seconds), and a JSON error body with `resets_at`, `message`, and `limit` (`kind`, `per`, `limit`, `used`, `plan`, `next_plan`, `plans_url`).

## Links

- [Arlee Labs Home](https://arleelabs.com/?utm_source=github&utm_medium=readme&utm_campaign=arleelabs-openai-sdk-starter&utm_content=guide)
- [Pricing & Limits](https://arleelabs.com/pricing?utm_source=github&utm_medium=readme&utm_campaign=arleelabs-openai-sdk-starter&utm_content=guide)
- [API Reference](https://arleelabs.com/docs/api-reference?utm_source=github&utm_medium=readme&utm_campaign=arleelabs-openai-sdk-starter&utm_content=guide)
- [Public OpenAPI 3.1](https://arleelabs.com/api/public/openapi.json?utm_source=github&utm_medium=readme&utm_campaign=arleelabs-openai-sdk-starter&utm_content=guide)
- [MCP Guide](https://arleelabs.com/docs/mcp?utm_source=github&utm_medium=readme&utm_campaign=arleelabs-openai-sdk-starter&utm_content=guide)
- [FAQ](https://arleelabs.com/faq?utm_source=github&utm_medium=readme&utm_campaign=arleelabs-openai-sdk-starter&utm_content=guide) · [Contact](https://arleelabs.com/contact?utm_source=github&utm_medium=readme&utm_campaign=arleelabs-openai-sdk-starter&utm_content=guide)

Operated by **Arlee, LLC**, 2810 N Church St, STE 91730, Wilmington, DE 19802, USA (`admin@arleelabs.com`).
