"""Local, approximate token estimates for chatbot messages."""

from typing import Optional, Sequence

import tiktoken
from openai.types.chat import ChatCompletionMessageParam


FALLBACK_ENCODING = "o200k_base"


def estimate_message_content_tokens(
    messages: Sequence[ChatCompletionMessageParam],
    model: str,
    encoding_name: Optional[str] = None,
) -> int:
    """Estimate message content tokens, excluding chat-formatting overhead.

    Uses the model's known tiktoken encoding when available. For models that
    tiktoken does not recognize, it falls back to ``o200k_base``; this may not
    match the model's actual tokenizer. Set ``encoding_name`` to override it.
    """
    if encoding_name:
        encoding = tiktoken.get_encoding(encoding_name)
    else:
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding(FALLBACK_ENCODING)

    content_tokens = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            raise TypeError("Only text-only chat messages can be estimated.")
        content_tokens += len(encoding.encode(content, disallowed_special=()))
    return content_tokens
