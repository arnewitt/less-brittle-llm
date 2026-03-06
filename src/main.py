import logging
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException

from src.config import settings
from src.core.selection import embedding_similarity, majority_vote
from src.models.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseUsage,
    ModelList,
)
from src.services.llm_client import LLMClient, get_llm_client

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Less-Brittle-LLM",
    description="A wrapper for OpenAI-compatible LLMs aimed at making responses more robust.",
    version="0.1.0",
)


@app.get("/")
def read_root():
    return {"message": "Welcome to Less-Brittle-LLM!"}


@app.get("/v1/models", response_model=ModelList)
async def list_models(llm_client: LLMClient = Depends(get_llm_client)):
    return await llm_client.list_models()


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    response_model_exclude_none=True,
)
async def create_chat_completion(
    request: ChatCompletionRequest,
    llm_client: LLMClient = Depends(get_llm_client),
):
    if request.stream:
        raise HTTPException(status_code=501, detail="Streaming is not supported.")

    responses: list[ChatCompletionResponse] = await llm_client.chat_completion(request)

    if not responses:
        raise HTTPException(
            status_code=502, detail="No valid responses received from upstream LLM."
        )

    if request.algo == "majority_vote":
        selected_response: Optional[ChatCompletionResponse] = majority_vote(responses)
    elif request.algo == "embedding_similarity":
        valid_responses = [
            r for r in responses if r.choices and r.choices[0].message.content
        ]
        if not valid_responses:
            valid_responses = responses
        texts = [r.choices[0].message.content for r in valid_responses]
        embeddings = await llm_client.get_embeddings(
            texts, settings.openai_embedding_model
        )
        selected_response = embedding_similarity(valid_responses, embeddings)
    else:
        selected_response = responses[0]

    if selected_response is None:
        raise HTTPException(
            status_code=502,
            detail="Could not select a valid response from upstream LLM.",
        )

    total_usage = ChatCompletionResponseUsage(
        prompt_tokens=sum(r.usage.prompt_tokens for r in responses),
        completion_tokens=sum(r.usage.completion_tokens for r in responses),
        total_tokens=sum(r.usage.total_tokens for r in responses),
    )
    update: dict = {"usage": total_usage}
    if request.debug_mode:
        update["debug_responses"] = responses
    return selected_response.model_copy(update=update)
