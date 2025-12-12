Note: I used the gemini cli tool to create this project and in order to learn more about working with coding agents:

│  Interaction Summary                                                                                           │
│  Session ID:                 2434206a-d15e-48b8-87ea-d1698e0cfb87                                              │
│  Tool Calls:                 68 ( ✓ 64 x 4 )                                                                   │
│  Success Rate:               94.1%                                                                             │
│  User Agreement:             95.6% (68 reviewed)                                                               │
│  Code Changes:               +674 -16                                                                          │
│                                                                                                                │
│  Performance                                                                                                   │
│  Wall Time:                  1h 3m 47s                                                                         │
│  Agent Active:               35m 30s                                                                           │
│    » API Time:               12m 32s (35.3%)                                                                   │
│    » Tool Time:              22m 58s (64.7%)                                                                   │
│                                                                                                                │
│                                                                                                                │
│  Model Usage                  Reqs   Input Tokens  Output Tokens                                               │
│  ───────────────────────────────────────────────────────────────                                               │
│  gemini-2.5-flash-lite          19        226.098          2.691                                               │
│  gemini-2.5-pro                 31        441.196          8.089                                               │
│  gemini-2.5-flash               51      1.491.902         15.308

Savings Highlight: 1.609.261 (74.5%) of input tokens were served from the cache, reducing costs.

# Less-Brittle-LLM: A Resilient LLM Request Wrapper

## 1. Overview

This project provides a web service that acts as a resilient wrapper around any OpenAI-compatible Large Language Model (LLM) endpoint.

The core problem this service addresses is the inherent non-determinism of many LLM responses. For tasks requiring high consistency and predictability, this wrapper can significantly improve reliability. It achieves this by sending the same user-provided request multiple times to the underlying LLM and then selecting the best response based on a configurable algorithm.

The service introduces two custom parameters to the standard API request:

- `n_requests`: Specifies how many times the request should be sent to the LLM.
- `algo`: Defines the algorithm used to select the final response from the set of generated responses.

This process is entirely transparent to the end-user, who receives a single, standard API response.

## 2. Features

- **OpenAI API Compatible:** Exposes a `/v1/chat/completions` endpoint that accepts standard request bodies.
- **Request Multiplication:** Forwards the same request `n_requests` times to the target LLM.
- **Response Selection:** Implements algorithms to choose the final response.
- **Initial Algorithm:** Starts with a `majority_vote` algorithm, which returns the most frequent response.

## 3. API Specification

### Endpoint

- **URL:** `/v1/chat/completions`
- **Method:** `POST`

### Request Body

The request body accepts all standard OpenAI `chat/completions` parameters (like `model`, `messages`, `temperature`, etc.), plus the following custom parameters:

| Parameter      | Type    | Description                                                                                             | Default           |
| -------------- | ------- | ------------------------------------------------------------------------------------------------------- | ----------------- |
| `n_requests`   | integer | The number of times to send the request to the underlying LLM.                                          | `1`               |
| `algo`         | string  | The algorithm to use for selecting the final response. Currently, only `majority_vote` is supported.    | `majority_vote`   |

### Example Request

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
-H "Content-Type: application/json" \
-d '{'
  "model": "gpt-4",
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    },
    {
      "role": "user",
      "content": "What is the capital of France?"
    }
  ],
  "temperature": 0.7,
  "n_requests": 5,
  "algo": "majority_vote"
}'
```

### How to Run

#### 1. Environment Setup

Create a `.env` file in the project root with the following variables:

```
OPENAI_API_KEY="your_openai_api_key_here"
OPENAI_API_BASE_URL="https://api.openai.com/v1" # Or your custom LLM endpoint
```

Replace `"your_openai_api_key_here"` with your actual OpenAI API key or the API key for your compatible LLM. Adjust `OPENAI_API_BASE_URL` if you are using a custom LLM endpoint.

#### 2. Install Dependencies

Ensure you have `uv` installed. Then, install the project dependencies:

```bash
uv pip install -e ".[dev]"
```

#### 3. Run the Application

Start the FastAPI application using `uvicorn`:

```bash
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000
```

The application will be accessible at `http://localhost:8000`.

#### 4. Run Tests

To run the unit tests:

```bash
PYTHONPATH=$PYTHONPATH:$(pwd) uv run pytest
```

#### 5. API Usage

You can interact with the API using `curl` or any HTTP client.

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
-H "Content-Type: application/json" \
-d '{'
  "model": "gpt-4",
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    },
    {
      "role": "user",
      "content": "What is the capital of France?"
    }
  ],
  "temperature": 0.7,
  "n_requests": 5,
  "algo": "majority_vote"
}'
```

### Response Body

The response body will be identical to a standard OpenAI API response, containing the single chosen response.

```json
{
  "id": "chatcmpl-விட்டது",
  "object": "chat.completion",
  "created": 1677652288,
  "model": "gpt-4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The capital of France is Paris."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 30,
    "completion_tokens": 8,
    "total_tokens": 38
  }
}
```
*(Note: The `usage` object will likely reflect the usage of a single successful completion, though this can be configured during implementation.)*

## 4. Implementation Recommendation

### Technology Stack

-   **Language:** **Python 3.13.3+**
- **Framework:** **FastAPI**
- **Key Libraries:**
    -   `uvicorn`: For serving the FastAPI application.
    -   `pydantic`: For data validation and settings management (built into FastAPI).
    -   `httpx`: As an asynchronous HTTP client to efficiently send concurrent requests to the LLM endpoint.

### Why this stack?

- **Performance:** FastAPI is one of the fastest Python web frameworks available, and its asynchronous nature is perfect for handling concurrent I/O-bound tasks like making multiple API calls.
- **Developer Experience:** FastAPI provides automatic interactive API documentation (Swagger UI), which is invaluable for testing and sharing. Its Pydantic integration makes data validation robust and simple.
- **Ecosystem:** Python has a mature ecosystem for AI and data science, making it easy to integrate other tools or libraries in the future.

### Proposed Project Structure

```
.
├── .gitignore
├── .python-version
├── Dockerfile
├── LICENSE
├── README.md
├── pyproject.toml
└── src/
    ├── __init__.py
    ├── main.py             # FastAPI application and endpoint definitions
    ├── core/
    │   ├── __init__.py
    │   └── selection.py    # Logic for response selection algorithms (e.g., majority_vote)
    ├── models/
    │   ├── __init__.py
    │   └── openai.py       # Pydantic models for OpenAI request/response objects
    └── services/
        ├── __init__.py
        └── llm_client.py     # Client for making concurrent requests to the LLM
```

## 5. Implementation Status

The project structure outlined above has been created. The development plan, outlining the concrete implementation steps, can be found in [TODO.md](TODO.md).

## 6. Future Work

- **Additional Selection Algorithms:**
    -   `longest_response` / `shortest_response`: Select based on content length.
    -   `embedding_similarity`: Convert responses to vector embeddings and find the response closest to the centroid of the cluster, filtering outliers.
- **Streaming Support:** Implement support for streaming responses back to the client.
- **Caching:** Introduce a caching layer to store results for identical requests, reducing redundant LLM calls.
- **Configuration:** Allow the target LLM endpoint and API key to be configured via environment variables.
