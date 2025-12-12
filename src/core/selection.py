from collections import Counter
from typing import List, Optional

from src.models.openai import ChatCompletionResponse


def majority_vote(
    responses: List[ChatCompletionResponse],
) -> Optional[ChatCompletionResponse]:
    """
    Selects the response with the most frequent message content from a list of LLM responses.
    If there's a tie, the first response in the list with that content is chosen.
    Returns None if the list of responses is empty.
    """
    if not responses:
        return None

    # Extract all message contents
    all_contents: List[str] = []
    for res in responses:
        if res.choices and res.choices[0].message and res.choices[0].message.content:
            all_contents.append(res.choices[0].message.content)

    if not all_contents:
        # No valid content found in any response
        # This might happen if all LLM responses had empty content or no choices
        # For now, return the first response if available, otherwise None
        return responses[0] if responses else None

    # Count occurrences of each content string
    content_counts = Counter(all_contents)

    # Find the most common content and its count
    most_common_content, _ = content_counts.most_common(1)[0]

    # Find the first response that matches the most common content
    for res in responses:
        if (
            res.choices
            and res.choices[0].message
            and res.choices[0].message.content == most_common_content
        ):
            return res

    return None  # Should not happen if all_contents is not empty
