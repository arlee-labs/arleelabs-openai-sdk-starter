# Arlee Labs OpenAI SDK Starter (`https://api.arleelabs.com/v1`)

Zero-friction integration kit and offline Python 3.10+ stdlib verifier for connecting OpenAI SDK clients and HTTPS workloads to **Arlee Labs** (`https://api.arleelabs.com/v1`) using a single `ARLEE_API_KEY` and prepaid USD card balance.

## Canonical Links & Documentation

- **Website:** [https://arleelabs.com](https://arleelabs.com)
- **Live Model Catalog (138 models):** [https://arleelabs.com/models](https://arleelabs.com/models)
- **API Reference:** [https://arleelabs.com/docs/api-reference](https://arleelabs.com/docs/api-reference)
- **Public OpenAPI Specification:** [https://arleelabs.com/api/public/openapi.json](https://arleelabs.com/api/public/openapi.json)
- **OpenAI API Pricing Comparison:** [https://arleelabs.com/compare/openai-api-pricing](https://arleelabs.com/compare/openai-api-pricing)
- **Gemini API Pricing Comparison:** [https://arleelabs.com/compare/gemini-api-pricing](https://arleelabs.com/compare/gemini-api-pricing)
- **ElevenLabs API Pricing Comparison:** [https://arleelabs.com/compare/elevenlabs-api-pricing](https://arleelabs.com/compare/elevenlabs-api-pricing)
- **OpenRouter Comparison:** [https://arleelabs.com/openrouter-alternative](https://arleelabs.com/openrouter-alternative)
- **FAQ & Contact:** [https://arleelabs.com/faq](https://arleelabs.com/faq) · [https://arleelabs.com/contact](https://arleelabs.com/contact)

---

## Verified Endpoints & Published USD Rates

| Endpoint | Method | Purpose |
|---|---|---|
| `https://api.arleelabs.com/v1/models` | `GET` | Discover live models available to your key |
| `https://api.arleelabs.com/v1/chat/completions` | `POST` | OpenAI-compatible Chat Completions |
| `https://api.arleelabs.com/v1/responses` | `POST` | OpenAI Responses API |
| `https://api.arleelabs.com/v1/audio/speech` | `POST` | Text-to-speech synthesis (`eleven_v4`) |
| `https://api.arleelabs.com/api/client/balance` | `GET` | Monitor current prepaid USD balance |

| Model ID | Modality | Published Arlee Labs Rate (USD) |
|---|---|---|
| `gpt-6.1-sol` | Text & Reasoning | `$0.60` input / `$3.00` output per 1M tokens |
| `gemini-3.8-flash` | Text & Multimodal | `$0.225` input / `$1.125` output per 1M tokens |
| `claude-sonnet-5-5` | Text & Coding | `$0.60` input / `$3.00` output per 1M tokens |
| `claude-opus-5-5` | Text & Architecture | `$1.20` input / `$6.00` output per 1M tokens |
| `eleven_v4` | Speech / TTS | `$0.03` per 1,000 characters |

> **Billing & Operator:** Customers pay by card in USD against a single prepaid balance. Arlee Labs is operated by Arlee, LLC, 2810 N Church St, STE 91730, Wilmington, DE 19802, USA (`admin@arleelabs.com`).

---

## Quickstart

### 1. Export `ARLEE_API_KEY` safely

Never hardcode live API keys or JWT tokens in source files. Read your key into the environment:

```bash
read -rs -p "Arlee Labs API Key: " ARLEE_API_KEY && echo
export ARLEE_API_KEY
```

### 2. Python (`openai` SDK)

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["ARLEE_API_KEY"],
    base_url="https://api.arleelabs.com/v1",
)

# Chat Completions
completion = client.chat.completions.create(
    model="gpt-6.1-sol",
    messages=[{"role": "user", "content": "Summarize HTTP 429 Retry-After handling in two lines."}],
)
print(completion.choices[0].message.content)

# Responses API
response = client.responses.create(
    model="gpt-6.1-sol",
    input="Return a 3-item checklist for verifying a model allowlist.",
)
print(response.output_text)
```

### 3. Direct HTTPS Checks (`curl`)

```bash
# Check models available to your key
curl -sS https://api.arleelabs.com/v1/models \
  -H "Authorization: Bearer $ARLEE_API_KEY"

# Check current USD prepaid balance
curl -sS https://api.arleelabs.com/api/client/balance \
  -H "Authorization: Bearer $ARLEE_API_KEY"
```

---

## Customer-Side Reliability & Rate-Limit Handling

Retries, HTTP 429 `Retry-After` backoff, request queueing, and application-level fallback are implemented in your client application. The bundled `verify_arlee_openai_client.py` script includes a reusable `Retry-After` parser supporting both delta-seconds and RFC 9110 HTTP-date headers, plus capped exponential backoff.

---

## Offline Verifier & CLI (`verify_arlee_openai_client.py`)

Run the zero-dependency Python 3.10+ stdlib verifier to validate endpoint resolution, `ARLEE_API_KEY` hygiene, `Decimal` cost calculations, and mocked HTTP 429 `Retry-After` backoff with **zero network calls**:

```bash
# Default offline self-check (0 network calls, prints JSON with "ok": true)
python3 -B verify_arlee_openai_client.py

# Estimate exact USD token cost offline
python3 -B verify_arlee_openai_client.py --estimate --model gpt-6.1-sol --input-tokens 1000000 --output-tokens 1000000

# Dry-run request builder (0 network calls)
python3 -B verify_arlee_openai_client.py --dry-run --endpoint responses --model gpt-6.1-sol --prompt "Hello"
```
