"""
embedder.py  (Step 4)

Turns text into vectors using sentence-transformers.
The SAME model must be used for ingestion and for /chat, otherwise the
vectors live in different spaces and search results become meaningless.

Two public functions, because documents and questions are embedded differently:
    embed_documents(texts)  -> used by the ingestion script (many chunks at once)
    embed_query(text)       -> used by /chat (one question)

These calls are blocking (CPU work). Inside the async FastAPI app we will run
them in a thread pool, so they do not freeze other requests (step 9).

Run a quick check with:
    python -m app.embedder
"""

import logging
import time
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import VECTOR_SIZE, ConfigError, get_settings

logger = logging.getLogger(__name__)

BATCH_SIZE = 32

# BGE models retrieve better when the QUESTION (not the documents) starts with
# this instruction. Other models, like all-MiniLM-L6-v2, do not use it.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache
def get_model() -> SentenceTransformer:
    """
    Load the embedding model once and reuse it. Call this at app startup so the
    first user does not wait for the model to load.

    Raises ConfigError if the model's vector size does not match VECTOR_SIZE
    (the size the Qdrant collection will be created with).
    """
    model_name = get_settings().embedding_model
    logger.info("Loading embedding model: %s", model_name)
    model = SentenceTransformer(model_name)

    # Measure the real output size instead of trusting the model name
    actual_size = model.encode(["size check"]).shape[-1]
    if actual_size != VECTOR_SIZE:
        raise ConfigError(
            f"Model '{model_name}' produces {actual_size}-dimensional vectors, "
            f"but VECTOR_SIZE in config.py is {VECTOR_SIZE}. Update VECTOR_SIZE "
            "(and recreate the Qdrant collection) or pick a different model."
        )
    return model


def _query_prefix() -> str:
    """Return the BGE instruction prefix only when a BGE model is in use."""
    if "bge" in get_settings().embedding_model.lower():
        return BGE_QUERY_PREFIX
    return ""


def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Embed many chunk texts at once (batched, so it is much faster than a loop).
    Returns one vector per text, in the same order.
    """
    if not texts:
        return []
    vectors = get_model().encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,  # unit length, which works with cosine distance
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Embed one user question (with the BGE instruction prefix when needed)."""
    vector = get_model().encode(
        _query_prefix() + text,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector.tolist()


# Quick self-check
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    start = time.perf_counter()
    get_model()
    print(f"Model loaded in {time.perf_counter() - start:.1f}s")

    docs = [
        "Ahmed enjoys photography, cricket and editing videos in his free time.",
        "Ahmed works with Python, FastAPI, PostgreSQL, Docker and Qdrant.",
        "Paris is the capital of France.",
    ]
    doc_vectors = embed_documents(docs)
    print(f"Vector size: {len(doc_vectors[0])} (expected {VECTOR_SIZE})")

    for question in ["What are his hobbies?", "Which technologies does he use?"]:
        q = embed_query(question)
        # Vectors are normalized, so the dot product equals cosine similarity
        scores = [sum(a * b for a, b in zip(q, d)) for d in doc_vectors]
        print(f"\nQ: {question}")
        for doc, score in sorted(zip(docs, scores), key=lambda p: -p[1]):
            print(f"  {score:.3f}  {doc}")
