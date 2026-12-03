"""
llm.py  (Step 8)

Talks to Groq and streams the answer one piece at a time.

    stream_answer(messages)  ->  yields small pieces of text as the model writes them

It uses Groq's async client, so streaming does not block other visitors.
If Groq fails, it raises LLMError with a message that is safe to show to visitors.
The real error is written to the server log.
"""

import logging
from functools import lru_cache
from typing import AsyncIterator

import groq
from groq import AsyncGroq

from app.config import LLM_TEMPERATURE, get_settings

logger = logging.getLogger(__name__)

# Caps the length of each answer, which also protects your Groq quota
MAX_TOKENS = 500


class LLMError(RuntimeError):
    """The model could not answer. The message is safe to show to visitors."""


@lru_cache
def get_llm_client() -> AsyncGroq:
    """Create the Groq client once and reuse it."""
    return AsyncGroq(api_key=get_settings().groq_api_key)


async def stream_answer(messages: list[dict]) -> AsyncIterator[str]:
    """
    Send the messages to Groq and yield the answer piece by piece.
    Raises LLMError if the request fails, before or during the stream.
    """
    try:
        stream = await get_llm_client().chat.completions.create(
            model=get_settings().groq_model,
            messages=messages,
            temperature=LLM_TEMPERATURE,
            max_completion_tokens=MAX_TOKENS,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            text = chunk.choices[0].delta.content
            if text:  # the first and last chunks carry no text
                yield text

    except groq.RateLimitError as error:
        logger.error("Groq rate limit: %s", error)
        raise LLMError("The assistant is very busy right now. Please try again in a moment.") from error
    except groq.APIConnectionError as error:  # includes timeouts
        logger.error("Could not reach Groq: %s", error)
        raise LLMError("The assistant could not reach the AI service. Please try again.") from error
    except groq.APIError as error:
        logger.error("Groq error: %s", error)
        raise LLMError("The AI service returned an error. Please try again.") from error