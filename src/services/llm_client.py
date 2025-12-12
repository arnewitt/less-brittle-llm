import asyncio
from typing import List, Optional, Tuple

import httpx

from src.config import settings
from src.models.openai import ChatCompletionRequest, ChatCompletionResponse


class LLMClient:
    def __init__(self, api_key: str, base_url: str):
        self.api_key = api_key
        self.base_url = base_url
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    async def _send_request(
        self, client: httpx.AsyncClient, request_payload: dict
    ) -> Tuple[Optional[ChatCompletionResponse], Optional[str]]:
        try:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=request_payload,
                headers=self.headers,
                timeout=60.0,  # Timeout after 60 seconds
            )
            response.raise_for_status()  # Raise an exception for bad status codes
            return ChatCompletionResponse.model_validate(response.json()), None
        except httpx.HTTPStatusError as e:
            return (
                None,
                f"HTTP error occurred: {e.response.status_code} - {e.response.text}",
            )
        except httpx.RequestError as e:
            return None, f"An error occurred while requesting {e.request.url!r}: {e}"
        except Exception as e:
            return None, f"An unexpected error occurred: {e}"

    async def chat_completion(
        self, request: ChatCompletionRequest
    ) -> List[ChatCompletionResponse]:
        original_request_payload = request.model_dump(exclude_unset=True)
        # Remove custom parameters before sending to LLM
        original_request_payload.pop("n_requests", None)
        original_request_payload.pop("algo", None)

        n_requests = request.n_requests if request.n_requests is not None else 1

        successful_responses: List[ChatCompletionResponse] = []

        async with httpx.AsyncClient() as client:
            tasks = [
                self._send_request(client, original_request_payload)
                for _ in range(n_requests)
            ]
            results = await asyncio.gather(
                *tasks, return_exceptions=False
            )  # return_exceptions=False to handle exceptions within _send_request

            for response, error in results:
                if response:
                    print("success")
                    successful_responses.append(response)
                else:
                    # Log the error, or handle it as appropriate.
                    # For now, we'll just skip failed requests.
                    print(
                        f"LLM request failed: {error}"
                    )  # TODO: Replace with proper logging

        return successful_responses


# Instantiate the client to be used globally or passed via dependency injection
llm_client = LLMClient(
    api_key=settings.openai_api_key, base_url=settings.openai_api_base_url
)
