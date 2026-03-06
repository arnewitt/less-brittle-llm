import asyncio
import logging
from functools import lru_cache
from typing import Optional

import httpx

from src.models.openai import ChatCompletionRequest, ChatCompletionResponse, ModelList

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, api_key: str, base_url: str):
        self.api_key = api_key
        self.base_url = base_url
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    async def _send_request(
        self, client: httpx.AsyncClient, request_payload: dict, index: int
    ) -> tuple[Optional[ChatCompletionResponse], Optional[str]]:
        logger.info("→ Sending request %d to %s/chat/completions", index, self.base_url)
        try:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=request_payload,
                headers=self.headers,
                timeout=60.0,
            )
            response.raise_for_status()
            result = ChatCompletionResponse.model_validate(response.json())
            logger.info("← Request %d succeeded", index)
            return result, None
        except httpx.HTTPStatusError as e:
            error = f"HTTP error: {e.response.status_code} - {e.response.text}"
            logger.warning("← Request %d failed: %s", index, error)
            return None, error
        except httpx.RequestError as e:
            error = f"Request error for {e.request.url!r}: {e}"
            logger.warning("← Request %d failed: %s", index, error)
            return None, error
        except Exception as e:
            error = f"Unexpected error: {e}"
            logger.warning("← Request %d failed: %s", index, error)
            return None, error

    async def chat_completion(
        self, request: ChatCompletionRequest
    ) -> list[ChatCompletionResponse]:
        payload = request.model_dump(exclude_unset=True, exclude_none=True)
        payload.pop("n_requests", None)
        payload.pop("algo", None)
        payload.pop("debug_mode", None)
        # Force n=1 — response selection is handled by n_requests + algo
        payload["n"] = 1

        n_requests = request.n_requests or 1
        logger.info(
            "Dispatching %d request(s) [model=%s, algo=%s]", n_requests, request.model, request.algo
        )

        async with httpx.AsyncClient() as client:
            tasks = [self._send_request(client, payload, i + 1) for i in range(n_requests)]
            results = await asyncio.gather(*tasks)

        successful: list[ChatCompletionResponse] = []
        for response, error in results:
            if response is not None:
                successful.append(response)

        logger.info("%d/%d request(s) succeeded", len(successful), n_requests)
        return successful

    async def get_embeddings(self, texts: list[str], model: str) -> list[list[float]]:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                json={"input": texts, "model": model},
                headers=self.headers,
                timeout=30.0,
            )
            response.raise_for_status()
            data = response.json()["data"]
            data.sort(key=lambda x: x["index"])
            return [item["embedding"] for item in data]

    async def list_models(self) -> ModelList:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{self.base_url}/models",
                headers=self.headers,
                timeout=10.0,
            )
            response.raise_for_status()
            return ModelList.model_validate(response.json())


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    from src.config import settings

    return LLMClient(api_key=settings.openai_api_key, base_url=settings.openai_api_base_url)
