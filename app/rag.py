"""
rag.py  (Step 9)

Ties the pieces together for one visitor question:

    1. build_search_query()  -> use the previous question to understand follow-ups
    2. _retrieve()           -> embed the query and find the best chunks in Qdrant
    3. build_messages()      -> put the system prompt, history and chunks together
    4. stream_answer()       -> stream the answer from Groq

answer_stream() is the only function the API needs to call.
It yields plain text pieces. Turning them into server-sent events is main.py's job.
"""

import asyncio
from typing import AsyncIterator, Optional

from app.config import get_settings
from app.embedder import embed_query
from app.llm import stream_answer
from app.prompts import build_messages
from app.vector_store import search_chunks


def build_search_query(question: str, history: Optional[list[dict]] = None) -> str:
    """
    A follow-up like "tell me more about that project" matches nothing on its own.
    So when there is earlier conversation, the search text is the previous user
    question plus the new one. Only the search uses this; the model still
    receives the original question.
    """
    for turn in reversed(history or []):
        if turn.get("role") == "user":
            return f"{turn['content']} {question}"
    return question


def _retrieve(query: str) -> list[str]:
    """
    Blocking work: embed the query, then search Qdrant.
    Returns the text of each chunk found (an empty list means "nothing relevant").
    """
    hits = search_chunks(embed_query(query))
    return [hit.text for hit in hits]


async def answer_stream(question: str, history: Optional[list[dict]] = None) -> AsyncIterator[str]:
    """
    Answer one question. Yields the answer piece by piece.
    `history` is the earlier conversation as {"role": ..., "content": ...} dicts.
    """
    # Keep only the most recent messages (note: history[-0:] would keep everything)
    limit = get_settings().max_history_messages
    history = (history or [])[-limit:] if limit > 0 else []

    query = build_search_query(question, history)

    # Embedding and Qdrant calls are blocking, so run them in a worker thread
    # to keep the server free for other visitors while this one waits.
    chunk_texts = await asyncio.to_thread(_retrieve, query)

    messages = build_messages(question, chunk_texts, history)
    async for piece in stream_answer(messages):
        yield piece
