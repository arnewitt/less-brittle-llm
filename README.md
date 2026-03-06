# Less-Brittle-LLM

A middleware service that makes LLM responses more consistent by sending the same request multiple times in parallel and returning the best answer. Drop-in compatible with any OpenAI-compatible endpoint.

Best suited for tasks with a small, stable answer space: classification, yes/no questions, structured extraction.

---

## How it works

LLMs are non-deterministic — the same prompt can return different answers on different runs. Less-Brittle-LLM addresses this by:

1. Receiving a standard OpenAI `/v1/chat/completions` request
2. Forwarding it to the upstream LLM `n_requests` times concurrently
3. Selecting the best response using a configurable `algo`
4. Returning a single standard OpenAI response to the caller

> **Cost note:** The `usage` field reflects the **total** tokens consumed across all requests. With `n_requests: 5` you pay approximately 5× the normal cost.

---

## Custom parameters

These fields are accepted alongside all standard OpenAI parameters and stripped before forwarding to the upstream LLM:

| Parameter    | Type    | Values                                  | Default         | Description                                                         |
|--------------|---------|-----------------------------------------|-----------------|---------------------------------------------------------------------|
| `n_requests` | integer | `≥ 1`                                   | `1`             | How many times to call the upstream LLM                             |
| `algo`       | string  | `majority_vote`, `embedding_similarity` | `majority_vote` | Algorithm used to pick the final response                           |
| `debug_mode`    | boolean | `true`, `false`                         | `false`         | Attach all raw upstream responses in `debug_responses` for debugging |

### Selection algorithms

**`majority_vote`**
Returns the most frequent response (case- and whitespace-insensitive). On a tie, the first occurrence wins. Works best when answers are short and consistent. For open-ended or creative prompts there will rarely be a majority, making `n_requests > 1` wasteful.

**`embedding_similarity`**
Embeds all responses using the configured embedding model, computes the centroid of the resulting vectors, and returns the response closest to the centroid by dot product. Semantically robust — works even when responses are phrased differently but mean the same thing. Requires one extra call to `/v1/embeddings` per request. Configure the model via `OPENAI_EMBEDDING_MODEL` in `.env` (default: `text-embedding-3-small`).

---

## Limitations

- **Not a transparent proxy.** Parameters not explicitly modelled (`tools`, `tool_choice`, `response_format`, `seed`, `logprobs`, etc.) are silently dropped. Tool calling does not work.
- **Streaming is not supported.** Requests with `stream: true` are rejected with a `501`. The service must wait for all upstream responses before it can select one.
- **`n > 1` is ignored.** The standard `n` parameter is always overridden to `1`; use `n_requests` instead.

---

## Setup

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your_key_here
OPENAI_API_BASE_URL=https://api.openai.com/v1
```

`OPENAI_API_BASE_URL` can point to any OpenAI-compatible endpoint.

---

## Running

**Docker (recommended):**
```bash
docker compose up --build
```

**Local:**
```bash
uv pip install -e ".[dev]"
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000
```

---

## Examples

### Majority vote

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-5-mini",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant"},
      {"role": "user", "content": "What is the capital of France? Answer with one word only."}
    ],
    "n_requests": 5,
    "algo": "majority_vote"
  }'
```

### Embedding similarity

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-5-mini",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant"},
      {"role": "user", "content": "Explain what a REST API is in one sentence."}
    ],
    "n_requests": 5,
    "algo": "embedding_similarity"
  }'
```

### Debug mode (inspect all upstream responses)

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-5-mini",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant"},
      {"role": "user", "content": "What is the capital of France? Answer with one word only."}
    ],
    "n_requests": 3,
    "algo": "majority_vote",
    "debug_mode": true
  }'
```

The response will include a `debug_responses` array containing all raw upstream responses, so you can see what was discarded by the selection algorithm.

---

## Development

```bash
uv run pytest                       # run tests (with coverage: add --cov=src)
uv run ruff check src tests         # lint
uv run ruff check --fix src tests   # lint + auto-fix
```
