import time
import uuid
from unittest.mock import MagicMock

from src.core import selection
from src.core.selection import embedding_similarity, majority_vote
from src.models.openai import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseUsage,
    ChatMessage,
)
from tests.conftest import make_response


def test_majority_vote_empty_list():
    assert majority_vote([]) is None


def test_majority_vote_single_response():
    r = make_response("Hello World")
    assert majority_vote([r]) is r


def test_majority_vote_clear_majority():
    r1 = make_response("Paris is the capital of France.")
    r2 = make_response("The capital of France is Paris.")
    r3 = make_response("Paris is the capital of France.")
    r4 = make_response("The capital of Germany is Berlin.")

    selected = majority_vote([r1, r2, r3, r4])
    assert selected is not None
    assert selected.choices[0].message.content == "Paris is the capital of France."
    assert selected is r1


def test_majority_vote_tie():
    r1 = make_response("Answer A")
    r2 = make_response("Answer B")
    r3 = make_response("Answer A")
    r4 = make_response("Answer B")

    selected = majority_vote([r1, r2, r3, r4])
    assert selected is not None
    assert selected.choices[0].message.content == "Answer A"
    assert selected is r1


def test_majority_vote_normalizes_case_and_whitespace():
    r1 = make_response("Paris")
    r2 = make_response("paris")
    r3 = make_response("  PARIS  ")
    r4 = make_response("Berlin")

    selected = majority_vote([r1, r2, r3, r4])
    assert selected is not None
    # All three Paris variants count as the same; first one wins
    assert selected is r1


def test_majority_vote_empty_content_responses():
    r_valid1 = make_response("Valid content")
    r_valid2 = make_response("Valid content")
    r_empty = make_response("")
    r_none = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        object="chat.completion",
        created=int(time.time()),
        model="test-model",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=None),
                finish_reason="stop",
            )
        ],
        usage=ChatCompletionResponseUsage(
            prompt_tokens=10, completion_tokens=5, total_tokens=15
        ),
    )

    selected = majority_vote([r_valid1, r_valid2, r_empty, r_none])
    assert selected is not None
    assert selected.choices[0].message.content == "Valid content"
    assert selected is r_valid1


def test_majority_vote_none_safeguard(monkeypatch):
    # Patch Counter to return a winner that matches no response content,
    # exercising the unreachable return None safeguard at the end of majority_vote.
    fake_counter = MagicMock()
    fake_counter.most_common.return_value = [("__no_match__", 1)]
    monkeypatch.setattr(selection, "Counter", lambda _: fake_counter)
    assert majority_vote([make_response("hello")]) is None


def test_majority_vote_no_valid_content():
    r_no_choice = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        object="chat.completion",
        created=int(time.time()),
        model="test-model",
        choices=[],
        usage=ChatCompletionResponseUsage(
            prompt_tokens=0, completion_tokens=0, total_tokens=0
        ),
    )
    r_none = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4()}",
        object="chat.completion",
        created=int(time.time()),
        model="test-model",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=None),
                finish_reason="stop",
            )
        ],
        usage=ChatCompletionResponseUsage(
            prompt_tokens=10, completion_tokens=5, total_tokens=15
        ),
    )

    selected = majority_vote([r_no_choice, r_none])
    assert selected is r_no_choice


def test_majority_vote_different_models():
    r1 = make_response("Consistent answer", model="model-a")
    r2 = make_response("Consistent answer", model="model-b")
    r3 = make_response("Different answer", model="model-a")

    selected = majority_vote([r1, r2, r3])
    assert selected is not None
    assert selected.choices[0].message.content == "Consistent answer"
    assert selected is r1


# --- embedding_similarity tests ---


def test_embedding_similarity_empty_responses():
    assert embedding_similarity([], []) is None


def test_embedding_similarity_empty_embeddings_returns_first():
    r1 = make_response("Hello")
    r2 = make_response("World")
    selected = embedding_similarity([r1, r2], [])
    assert selected is r1


def test_embedding_similarity_selects_closest_to_centroid():
    # Centroid of [[1,0],[0,1],[1,0]] is [2/3, 1/3].
    # Dot products: r1=[1,0]->2/3, r2=[0,1]->1/3, r3=[1,0]->2/3 (tie → first wins)
    r1 = make_response("A")
    r2 = make_response("B")
    r3 = make_response("C")
    embeddings = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    selected = embedding_similarity([r1, r2, r3], embeddings)
    assert selected is r1


def test_embedding_similarity_single_response():
    r = make_response("Only one")
    selected = embedding_similarity([r], [[0.5, 0.5]])
    assert selected is r


def test_embedding_similarity_clear_winner():
    # r1 points in the same direction as r3 (far from r2)
    # centroid ≈ [0.67, 0.33] → r1 wins clearly
    r1 = make_response("Close")
    r2 = make_response("Far")
    embeddings = [[1.0, 0.0], [0.0, 1.0]]
    # centroid=[0.5,0.5]; dot r1=0.5, dot r2=0.5 — tie, first wins
    selected = embedding_similarity([r1, r2], embeddings)
    assert selected is r1

    # now make r1 clearly closer
    embeddings2 = [[0.9, 0.1], [0.0, 1.0]]
    # centroid=[0.45, 0.55]; dot r1=0.9*0.45+0.1*0.55=0.46, dot r2=0*0.45+1*0.55=0.55 → r2 wins
    selected2 = embedding_similarity([r1, r2], embeddings2)
    assert selected2 is r2
