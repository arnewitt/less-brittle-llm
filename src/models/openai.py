from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "function"]
    content: Optional[str]
    # function_call: Optional[Dict[str, str]] = None # Not implementing function calls for now


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    n: Optional[int] = Field(default=1, ge=1)
    stream: Optional[bool] = False
    stop: Optional[List[str]] = None
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    presence_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)
    logit_bias: Optional[Dict[str, float]] = None
    user: Optional[str] = None

    # Custom parameters for Less-Brittle-LLM
    n_requests: Optional[int] = Field(
        default=1,
        ge=1,
        description="Number of times to send the request to the underlying LLM.",
    )
    algo: Literal["majority_vote", "embedding_similarity"] = Field(
        default="majority_vote",
        description="Algorithm to use for selecting the final response.",
    )
    debug_mode: bool = Field(
        default=False,
        description="If true, attach all raw upstream responses in debug_responses.",
    )


class Model(BaseModel):
    id: str
    object: Literal["model"]
    created: int
    owned_by: str


class ModelList(BaseModel):
    object: Literal["list"]
    data: List[Model]


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Literal["stop", "length", "function_call", "content_filter"]


class ChatCompletionResponseUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"]
    created: int
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: ChatCompletionResponseUsage
    debug_responses: Optional[List["ChatCompletionResponse"]] = None


ChatCompletionResponse.model_rebuild()
