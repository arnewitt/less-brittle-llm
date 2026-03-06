from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.models.openai import ChatCompletionRequest
from src.services.llm_client import LLMClient
from tests.conftest import make_response

API_KEY = "test-key"
BASE_URL = "https://api.example.com/v1"

BASE_REQUEST = ChatCompletionRequest(
    model="gpt-5-mini",
    messages=[{"role": "user", "content": "Hello"}],
    n_requests=3,
)


def _raw_response(content: str) -> dict:
    r = make_response(content)
    return r.model_dump()


@pytest.fixture
def client():
    return LLMClient(api_key=API_KEY, base_url=BASE_URL)


@pytest.mark.asyncio
async def test_chat_completion_sends_n_requests(client):
    mock_http_response = MagicMock(spec=httpx.Response)
    mock_http_response.status_code = 200
    mock_http_response.json.return_value = _raw_response("Hello back")
    mock_http_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as mock_cls:
        mock_http_client = AsyncMock()
        mock_http_client.__aenter__.return_value = mock_http_client
        mock_http_client.__aexit__.return_value = None
        mock_http_client.post = AsyncMock(return_value=mock_http_response)
        mock_cls.return_value = mock_http_client

        results = await client.chat_completion(BASE_REQUEST)

    assert len(results) == 3
    assert mock_http_client.post.call_count == 3


@pytest.mark.asyncio
async def test_chat_completion_strips_custom_params(client):
    mock_http_response = MagicMock(spec=httpx.Response)
    mock_http_response.status_code = 200
    mock_http_response.json.return_value = _raw_response("Hi")
    mock_http_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as mock_cls:
        mock_http_client = AsyncMock()
        mock_http_client.__aenter__.return_value = mock_http_client
        mock_http_client.__aexit__.return_value = None
        mock_http_client.post = AsyncMock(return_value=mock_http_response)
        mock_cls.return_value = mock_http_client

        await client.chat_completion(BASE_REQUEST)

    sent_payload = mock_http_client.post.call_args.kwargs["json"]
    assert "n_requests" not in sent_payload
    assert "algo" not in sent_payload
    assert sent_payload.get("n") == 1


@pytest.mark.asyncio
async def test_get_embeddings_returns_sorted_vectors(client):
    raw_response = {
        "data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]
    }
    mock_http_response = MagicMock(spec=httpx.Response)
    mock_http_response.status_code = 200
    mock_http_response.json.return_value = raw_response
    mock_http_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as mock_cls:
        mock_http_client = AsyncMock()
        mock_http_client.__aenter__.return_value = mock_http_client
        mock_http_client.__aexit__.return_value = None
        mock_http_client.post = AsyncMock(return_value=mock_http_response)
        mock_cls.return_value = mock_http_client

        result = await client.get_embeddings(["first", "second"], "text-embedding-3-small")

    assert result == [[1.0, 0.0], [0.0, 1.0]]
    mock_http_client.post.assert_called_once()
    call_kwargs = mock_http_client.post.call_args
    assert call_kwargs.kwargs["json"]["input"] == ["first", "second"]
    assert call_kwargs.kwargs["json"]["model"] == "text-embedding-3-small"
    assert f"{BASE_URL}/embeddings" in call_kwargs.args[0]


@pytest.mark.asyncio
async def test_chat_completion_strips_debug_mode(client):
    mock_http_response = MagicMock(spec=httpx.Response)
    mock_http_response.status_code = 200
    mock_http_response.json.return_value = _raw_response("Hi")
    mock_http_response.raise_for_status = MagicMock()

    request = ChatCompletionRequest(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "Hello"}],
        debug_mode=True,
    )

    with patch("httpx.AsyncClient") as mock_cls:
        mock_http_client = AsyncMock()
        mock_http_client.__aenter__.return_value = mock_http_client
        mock_http_client.__aexit__.return_value = None
        mock_http_client.post = AsyncMock(return_value=mock_http_response)
        mock_cls.return_value = mock_http_client

        await client.chat_completion(request)

    sent_payload = mock_http_client.post.call_args.kwargs["json"]
    assert "debug_mode" not in sent_payload


@pytest.mark.asyncio
async def test_chat_completion_handles_request_error(client):
    with patch("httpx.AsyncClient") as mock_cls:
        mock_http_client = AsyncMock()
        mock_http_client.__aenter__.return_value = mock_http_client
        mock_http_client.__aexit__.return_value = None
        mock_http_client.post = AsyncMock(
            side_effect=httpx.RequestError("connection failed", request=MagicMock())
        )
        mock_cls.return_value = mock_http_client

        results = await client.chat_completion(BASE_REQUEST)

    assert results == []


@pytest.mark.asyncio
async def test_chat_completion_handles_unexpected_error(client):
    with patch("httpx.AsyncClient") as mock_cls:
        mock_http_client = AsyncMock()
        mock_http_client.__aenter__.return_value = mock_http_client
        mock_http_client.__aexit__.return_value = None
        mock_http_client.post = AsyncMock(side_effect=ValueError("boom"))
        mock_cls.return_value = mock_http_client

        results = await client.chat_completion(BASE_REQUEST)

    assert results == []


@pytest.mark.asyncio
async def test_list_models(client):
    raw_response = {
        "object": "list",
        "data": [{"id": "gpt-5-mini", "object": "model", "created": 0, "owned_by": "openai"}],
    }
    mock_http_response = MagicMock(spec=httpx.Response)
    mock_http_response.status_code = 200
    mock_http_response.json.return_value = raw_response
    mock_http_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as mock_cls:
        mock_http_client = AsyncMock()
        mock_http_client.__aenter__.return_value = mock_http_client
        mock_http_client.__aexit__.return_value = None
        mock_http_client.get = AsyncMock(return_value=mock_http_response)
        mock_cls.return_value = mock_http_client

        result = await client.list_models()

    assert result.data[0].id == "gpt-5-mini"


@pytest.mark.asyncio
async def test_chat_completion_skips_failed_requests(client):
    good_response = MagicMock(spec=httpx.Response)
    good_response.status_code = 200
    good_response.json.return_value = _raw_response("OK")
    good_response.raise_for_status = MagicMock()

    bad_response = MagicMock(spec=httpx.Response)
    bad_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "error", request=MagicMock(), response=MagicMock(status_code=500, text="err")
    )

    with patch("httpx.AsyncClient") as mock_cls:
        mock_http_client = AsyncMock()
        mock_http_client.__aenter__.return_value = mock_http_client
        mock_http_client.__aexit__.return_value = None
        mock_http_client.post = AsyncMock(
            side_effect=[good_response, bad_response, good_response]
        )
        mock_cls.return_value = mock_http_client

        results = await client.chat_completion(BASE_REQUEST)

    assert len(results) == 2
