import logging
from collections import Counter
from typing import Optional

from src.models.openai import ChatCompletionResponse

logger = logging.getLogger(__name__)


def _normalize(content: str) -> str:
    return content.strip().lower()


def majority_vote(
    responses: list[ChatCompletionResponse],
) -> Optional[ChatCompletionResponse]:
    """
    Selects the response with the most frequent message content.
    Comparison is case-insensitive and whitespace-normalized.
    On a tie, the first response in the list with that content is chosen.
    Returns None if the list is empty.
    """
    if not responses:
        return None

    contents: list[str] = []
    for res in responses:
        if res.choices and res.choices[0].message and res.choices[0].message.content:
            contents.append(res.choices[0].message.content)

    if not contents:
        logger.info("majority_vote: no responses had content, returning first response")
        return responses[0]

    counts = Counter(_normalize(c) for c in contents)
    most_common_normalized, most_common_count = counts.most_common(1)[0]

    for res in responses:
        if (
            res.choices
            and res.choices[0].message
            and res.choices[0].message.content
            and _normalize(res.choices[0].message.content) == most_common_normalized
        ):
            total = len(contents)
            unique = len(counts)
            logger.info(
                'majority_vote: selected "%s" (%d/%d votes, %d unique answer(s))',
                res.choices[0].message.content,
                most_common_count,
                total,
                unique,
            )
            return res

    return None


def embedding_similarity(
    responses: list[ChatCompletionResponse],
    embeddings: list[list[float]],
) -> Optional[ChatCompletionResponse]:
    """
    Returns the response whose embedding is closest to the centroid of all embeddings.
    Similarity is measured by dot product (vectors are assumed to be unit-normalised).
    Falls back to responses[0] if embeddings is empty.
    """
    if not responses:
        return None

    if not embeddings:
        logger.info("embedding_similarity: no embeddings provided, returning first response")
        return responses[0]

    dim = len(embeddings[0])
    centroid = [sum(vec[i] for vec in embeddings) / len(embeddings) for i in range(dim)]

    def _dot(vec: list[float]) -> float:
        return sum(vec[j] * centroid[j] for j in range(dim))

    best_idx = max(range(len(embeddings)), key=lambda i: _dot(embeddings[i]))
    logger.info(
        "embedding_similarity: selected response %d (dot product closest to centroid)",
        best_idx,
    )
    return responses[best_idx]
