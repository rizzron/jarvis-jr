"""
main.py  (Step 10)

The FastAPI app. Two endpoints:
    GET  /health   quick "is the server running" check
    POST /chat     asks a question and streams the answer as server-sent events

Run it from the project root:
    uvicorn app.main:app --reload
Then open http://localhost:8000/docs
"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, List

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.embedder import get_model
from app.llm import LLMError
from app.rag import answer_stream
from app.schemas import ChatRequest
from app.vector_store import count_points

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the server starts, before the first visitor arrives."""
    get_settings()  # a bad .env fails right here, not in the middle of a chat
    await asyncio.to_thread(get_model)  # load the embedding model now, not on the first question

    try:
        total = await asyncio.to_thread(count_points)
        if total == 0:
            logger.warning("The Qdrant collection is empty. Run: python -m scripts.ingest")
    except Exception as error:
        logger.warning("Could not check Qdrant at startup: %s", error)

    yield


app = FastAPI(title="Jarvis Jr.", lifespan=lifespan)

# CORS will be added here later, once the frontend exists.


def sse_event(event: str, data: dict) -> str:
    """Format one server-sent event. Each event ends with a blank line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def event_stream(question: str, history: List[dict]) -> AsyncIterator[str]:
    """
    Turn the answer into events:
        token  {"text": "..."}      a piece of the answer
        done   {}                   the answer is finished
        error  {"message": "..."}   something failed (the HTTP status can't change
                                    once streaming has started, so errors travel as events)
    """
    try:
        async for piece in answer_stream(question, history):
            yield sse_event("token", {"text": piece})
        yield sse_event("done", {})
    except LLMError as error:
        yield sse_event("error", {"message": str(error)})  # already written for visitors
    except Exception:
        logger.exception("Unexpected error while answering")
        yield sse_event("error", {"message": "Something went wrong. Please try again."})


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    history = [turn.model_dump() for turn in request.history]
    return StreamingResponse(
        event_stream(request.message, history),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",  # never cache an answer
            "X-Accel-Buffering": "no",  # stop proxies (like nginx) from holding the stream back
        },
    )

