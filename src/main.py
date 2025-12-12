from fastapi import FastAPI
from src.models.openai import ChatCompletionRequest, ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage, ChatCompletionResponseUsage
from src.services.llm_client import llm_client
from src.core.selection import majority_vote
import time
import uuid

app = FastAPI(
    title="Less-Brittle-LLM",
    description="A resilient wrapper for OpenAI-compatible LLMs.",
    version="0.1.0",
)

@app.get("/")
def read_root():
    """Returns a welcome message."""
    return {"message": "Welcome to Less-Brittle-LLM!"}

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(request: ChatCompletionRequest):
    """
    Handles incoming chat completion requests,
    forwards them to the LLM, and returns a selected response.
    """
    responses: List[ChatCompletionResponse] = await llm_client.chat_completion(request)

    if not responses:
        # If no responses were received, return a default error response
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4()}",
            object="chat.completion",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="Error: No valid responses from LLM."),
                    finish_reason="length" # Using 'length' as a generic error reason
                )
            ],
            usage=ChatCompletionResponseUsage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0
            )
        )

    # Select the response based on the algorithm
    selected_response: Optional[ChatCompletionResponse] = None
    if request.algo == "majority_vote":
        selected_response = majority_vote(responses)
    else:
        # Fallback if algo is not recognized (should not happen with Literal type)
        # For now, just pick the first response if algo is invalid
        selected_response = responses[0]

    if selected_response is None:
        # This could happen if majority_vote returns None (e.g., no content in choices)
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4()}",
            object="chat.completion",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content="Error: Could not select a valid response."),
                    finish_reason="length"
                )
            ],
            usage=ChatCompletionResponseUsage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0
            )
        )

    return selected_response