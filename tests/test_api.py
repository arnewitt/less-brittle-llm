from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from src.main import app, create_chat_completion
from src.models.openai import ChatCompletionRequest, ChatCompletionResponse, Model, ModelList
from src.services.llm_client import LLMClient, get_llm_client
from tests.conftest import make_response

BASE_PAYLOAD = {
    "model": "gpt-5-mini",
    "messages": [{"role": "user", "content": "What is 2+2?"}],
}


def make_client(responses: list[ChatCompletionResponse]) -> LLMClient:
    client = AsyncMock(spec=LLMClient)
    client.chat_completion = AsyncMock(return_value=responses)
    return client


@pytest.fixture
def api_client():
    with TestClient(app) as c:
        yield c


def test_root_endpoint(api_client):
    response = api_client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to Less-Brittle-LLM!"}


def test_list_models(api_client):
    model_list = ModelList(
        object="list",
        data=[Model(id="gpt-5-mini", object="model", created=0, owned_by="openai")],
    )
    mock_client = AsyncMock(spec=LLMClient)
    mock_client.list_models = AsyncMock(return_value=model_list)
    app.dependency_overrides[get_llm_client] = lambda: mock_client
    try:
        response = api_client.get("/v1/models")
        assert response.status_code == 200
        assert response.json()["data"][0]["id"] == "gpt-5-mini"
    finally:
        app.dependency_overrides.clear()


def test_stream_not_supported(api_client):
    response = api_client.post(
        "/v1/chat/completions", json={**BASE_PAYLOAD, "stream": True}
    )
    assert response.status_code == 501


def test_502_when_no_llm_responses(api_client):
    app.dependency_overrides[get_llm_client] = lambda: make_client([])
    try:
        response = api_client.post("/v1/chat/completions", json=BASE_PAYLOAD)
        assert response.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_successful_majority_vote(api_client):
    r1 = make_response("Four")
    r2 = make_response("Four")
    r3 = make_response("4")
    app.dependency_overrides[get_llm_client] = lambda: make_client([r1, r2, r3])
    try:
        response = api_client.post("/v1/chat/completions", json=BASE_PAYLOAD)
        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["content"] == "Four"
    finally:
        app.dependency_overrides.clear()


def test_debug_mode_false_omits_field(api_client):
    app.dependency_overrides[get_llm_client] = lambda: make_client([make_response("Four")])
    try:
        response = api_client.post("/v1/chat/completions", json=BASE_PAYLOAD)
        assert response.status_code == 200
        assert "debug_responses" not in response.json()
    finally:
        app.dependency_overrides.clear()


def test_debug_mode_attaches_all_responses(api_client):
    r1 = make_response("Four")
    r2 = make_response("Four")
    r3 = make_response("4")
    app.dependency_overrides[get_llm_client] = lambda: make_client([r1, r2, r3])
    try:
        response = api_client.post(
            "/v1/chat/completions", json={**BASE_PAYLOAD, "n_requests": 3, "debug_mode": True}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["choices"][0]["message"]["content"] == "Four"
        assert len(data["debug_responses"]) == 3
    finally:
        app.dependency_overrides.clear()


def test_embedding_similarity_algo(api_client):
    r1 = make_response("Paris")
    r2 = make_response("London")
    mock_client = AsyncMock(spec=LLMClient)
    mock_client.chat_completion = AsyncMock(return_value=[r1, r2])
    mock_client.get_embeddings = AsyncMock(return_value=[[1.0, 0.0], [0.0, 1.0]])
    app.dependency_overrides[get_llm_client] = lambda: mock_client
    try:
        response = api_client.post(
            "/v1/chat/completions",
            json={**BASE_PAYLOAD, "algo": "embedding_similarity"},
        )
        assert response.status_code == 200
        # centroid=[0.5,0.5]; both dot to 0.5 — tie, first response wins
        assert response.json()["choices"][0]["message"]["content"] == "Paris"
    finally:
        app.dependency_overrides.clear()


def test_embedding_similarity_falls_back_when_no_content(api_client):
    # All responses have empty content — valid_responses falls back to responses
    r1 = make_response("")
    r2 = make_response("")
    mock_client = AsyncMock(spec=LLMClient)
    mock_client.chat_completion = AsyncMock(return_value=[r1, r2])
    mock_client.get_embeddings = AsyncMock(return_value=[[1.0, 0.0], [0.0, 1.0]])
    app.dependency_overrides[get_llm_client] = lambda: mock_client
    try:
        response = api_client.post(
            "/v1/chat/completions",
            json={**BASE_PAYLOAD, "algo": "embedding_similarity"},
        )
        assert response.status_code == 200
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_unknown_algo_fallback():
    r = make_response("Hi")
    mock_client = AsyncMock(spec=LLMClient)
    mock_client.chat_completion = AsyncMock(return_value=[r])
    request = ChatCompletionRequest.model_construct(
        stream=False, algo="unknown", debug_mode=False
    )
    result = await create_chat_completion(request, mock_client)
    assert result.choices[0].message.content == "Hi"


def test_502_when_selected_response_is_none(api_client):
    app.dependency_overrides[get_llm_client] = lambda: make_client([make_response("Hi")])
    try:
        with patch("src.main.majority_vote", return_value=None):
            response = api_client.post("/v1/chat/completions", json=BASE_PAYLOAD)
        assert response.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_usage_is_summed(api_client):
    responses = [make_response("Four"), make_response("Four"), make_response("Four")]
    app.dependency_overrides[get_llm_client] = lambda: make_client(responses)
    try:
        response = api_client.post("/v1/chat/completions", json=BASE_PAYLOAD)
        assert response.status_code == 200
        usage = response.json()["usage"]
        # Each dummy response has prompt=10, completion=5, total=15; 3 responses -> 3x
        assert usage["prompt_tokens"] == 30
        assert usage["completion_tokens"] == 15
        assert usage["total_tokens"] == 45
    finally:
        app.dependency_overrides.clear()
