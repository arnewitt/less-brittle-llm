import pytest
from src.core.selection import majority_vote
from src.models.openai import ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage, ChatCompletionResponseUsage
import time
import uuid

# Helper function to create a dummy ChatCompletionResponse
def create_dummy_response(content: str, model: str = "test-model") -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        object="chat.completion",
        created=int(time.time()),
        model=model,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop"
            )
        ],
        usage=ChatCompletionResponseUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15
        )
    )

def test_majority_vote_empty_list():
    """Test with an empty list of responses."""
    assert majority_vote([]) is None

def test_majority_vote_single_response():
    """Test with a single response."""
    response = create_dummy_response("Hello World")
    assert majority_vote([response]) == response

def test_majority_vote_clear_majority():
    """Test with a clear majority response."""
    response1 = create_dummy_response("Paris is the capital of France.")
    response2 = create_dummy_response("The capital of France is Paris.")
    response3 = create_dummy_response("Paris is the capital of France.")
    response4 = create_dummy_response("The capital of Germany is Berlin.")

    responses = [response1, response2, response3, response4]
    selected = majority_vote(responses)

    # Expecting response1 or response3 to be selected, as they have the majority content.
    # The current implementation returns the *first* one it finds.
    assert selected is not None
    assert selected.choices[0].message.content == "Paris is the capital of France."
    assert selected == response1 # Should return the first one encountered

def test_majority_vote_tie():
    """Test with responses having a tie in content."""
    response1 = create_dummy_response("Answer A")
    response2 = create_dummy_response("Answer B")
    response3 = create_dummy_response("Answer A")
    response4 = create_dummy_response("Answer B")

    responses = [response1, response2, response3, response4]
    selected = majority_vote(responses)

    # Both "Answer A" and "Answer B" appear twice.
    # The implementation should consistently return one of them (e.g., the first one encountered)
    assert selected is not None
    assert selected.choices[0].message.content == "Answer A"
    assert selected == response1 # Should return the first one encountered

def test_majority_vote_empty_content_responses():
    """Test with responses where content is empty or None."""
    response1 = create_dummy_response("Valid content")
    response2 = create_dummy_response("")
    response3 = create_dummy_response("Valid content")
    
    # Manually create a response with None content
    response_none_content = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        object="chat.completion",
        created=int(time.time()),
        model="test-model",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=None),
                finish_reason="stop"
            )
        ],
        usage=ChatCompletionResponseUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15
        )
    )

    responses = [response1, response2, response3, response_none_content]
    selected = majority_vote(responses)
    assert selected is not None
    assert selected.choices[0].message.content == "Valid content"
    assert selected == response1

def test_majority_vote_no_valid_content():
    """Test when no responses have valid content."""
    response_no_choice = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        object="chat.completion",
        created=int(time.time()),
        model="test-model",
        choices=[], # No choices
        usage=ChatCompletionResponseUsage(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0
        )
    )
    
    response_none_content = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        object="chat.completion",
        created=int(time.time()),
        model="test-model",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=None),
                finish_reason="stop"
            )
        ],
        usage=ChatCompletionResponseUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15
        )
    )

    responses = [response_no_choice, response_none_content]
    selected = majority_vote(responses)
    # Expecting to return the first response in this scenario, as per implementation
    assert selected is not None
    assert selected == response_no_choice # The first response in the list

def test_majority_vote_different_models():
    """Test that model field doesn't affect content comparison."""
    response1 = create_dummy_response("Consistent answer", model="model-a")
    response2 = create_dummy_response("Consistent answer", model="model-b")
    response3 = create_dummy_response("Different answer", model="model-a")

    responses = [response1, response2, response3]
    selected = majority_vote(responses)
    assert selected is not None
    assert selected.choices[0].message.content == "Consistent answer"
    assert selected == response1
