"""
vector_store.py  (Step 5)

Everything that talks to Qdrant lives here, so no other file imports qdrant_client.

    ensure_collection()    create the collection + indexes if missing (safe to repeat)
    upsert_chunks()        store chunks with their vectors
    delete_stale_points()  remove old chunks that are no longer in the PDF
    search_chunks()        find the chunks closest to a question vector

These calls are blocking. Inside the async FastAPI app they will run in a
thread pool (step 9).

Run a quick check with:
    python -m app.vector_store                         # connect, create collection, count points
    python -m app.vector_store "What are his hobbies?" # also show search scores (after step 6)
"""

import logging
import sys
import uuid
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.chunker import Chunk
from app.config import VECTOR_SIZE, ConfigError, get_settings

logger = logging.getLogger(__name__)

# Fields we filter on. Qdrant Cloud can refuse to filter on a field that has
# no index, so we index all of them.
INDEXED_FIELDS = ["section", "visibility", "source"]

UPSERT_BATCH = 64

# Fixed namespace so the same text always produces the same ID
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "jarvis-jr")


@dataclass
class Hit:
    """One search result."""

    text: str
    section: str
    score: float
    chunk_index: int


# ---------------------------------------------------------------------------
# Connection and collection setup
# ---------------------------------------------------------------------------


@lru_cache
def get_client() -> QdrantClient:
    """Create the Qdrant client once and reuse it."""
    settings = get_settings()
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def ensure_collection() -> None:
    """
    Make sure the collection exists with the right vector size and indexes.
    Safe to call every time (ingestion calls it, and so can app startup).
    """
    client = get_client()
    name = get_settings().qdrant_collection

    if client.collection_exists(name):
        _check_vector_size(name)
    else:
        logger.info("Creating collection '%s'", name)
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    # Create only the indexes that are missing
    existing = set(client.get_collection(name).payload_schema or {})
    for field in INDEXED_FIELDS:
        if field not in existing:
            client.create_payload_index(
                collection_name=name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )


def _check_vector_size(name: str) -> None:
    """Fail clearly if an existing collection was built with a different model."""
    vectors = get_client().get_collection(name).config.params.vectors
    size = getattr(vectors, "size", None)
    if size is not None and size != VECTOR_SIZE:
        raise ConfigError(
            f"Collection '{name}' uses {size}-dimensional vectors but VECTOR_SIZE is "
            f"{VECTOR_SIZE}. Delete the collection in Qdrant and re-run ingestion, "
            "or change QDRANT_COLLECTION."
        )


def count_points() -> int:
    """How many chunks are stored in the collection."""
    name = get_settings().qdrant_collection
    return get_client().count(collection_name=name, exact=True).count


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def make_point_id(source: str, text: str) -> str:
    """
    Build a stable UUID from the file name + chunk text.
    Re-ingesting an unchanged chunk gives the same ID, so Qdrant updates the
    existing point instead of adding a duplicate.
    """
    return str(uuid.uuid5(_ID_NAMESPACE, f"{source}\n{text}"))


def upsert_chunks(chunks: list[Chunk], vectors: list[list[float]]) -> list[str]:
    """
    Store chunks and their vectors. Returns the point IDs that were written,
    which the ingestion script passes to delete_stale_points().
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"Got {len(chunks)} chunks but {len(vectors)} vectors.")

    client = get_client()
    name = get_settings().qdrant_collection

    points = [
        PointStruct(
            id=make_point_id(chunk.source, chunk.text),
            vector=vector,
            payload=chunk.to_payload(),
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(collection_name=name, points=points[start : start + UPSERT_BATCH], wait=True)

    return [str(p.id) for p in points]


def delete_stale_points(source: str, keep_ids: list[str]) -> int:
    """
    Delete points from `source` whose ID is NOT in keep_ids. Use this after an
    upsert so chunks you removed or rewrote in the PDF do not stay behind.
    Returns how many points were deleted.
    """
    if not keep_ids:
        raise ValueError("keep_ids is empty. Refusing to delete every point from this source.")

    client = get_client()
    name = get_settings().qdrant_collection
    stale = Filter(
        must=[FieldCondition(key="source", match=MatchValue(value=source))],
        must_not=[HasIdCondition(has_id=keep_ids)],
    )

    count = client.count(collection_name=name, count_filter=stale, exact=True).count
    if count:
        client.delete(collection_name=name, points_selector=FilterSelector(filter=stale), wait=True)
    return count


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def search_chunks(
    query_vector: list[float],
    top_k: int | None = None,
    score_threshold: float | None = None,
    public_only: bool = True,
) -> list[Hit]:
    """
    Return the chunks closest to the question, best first.
    - top_k and score_threshold default to the values in .env
    - Hits scoring below score_threshold are dropped (an empty list means "not found")
    - Private chunks are excluded unless public_only=False
    """
    settings = get_settings()

    query_filter = None
    if public_only:
        query_filter = Filter(
            must=[FieldCondition(key="visibility", match=MatchValue(value="public"))]
        )

    response = get_client().query_points(
        collection_name=settings.qdrant_collection,
        query=query_vector,
        limit=top_k if top_k is not None else settings.top_k,
        score_threshold=score_threshold if score_threshold is not None else settings.score_threshold,
        query_filter=query_filter,
        with_payload=True,
    )

    return [
        Hit(
            text=point.payload["text"],
            section=point.payload["section"],
            score=point.score,
            chunk_index=point.payload.get("chunk_index", -1),
        )
        for point in response.points
    ]


# Quick self-check
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cfg = get_settings()

    ensure_collection()
    print(f"Connected. Collection '{cfg.qdrant_collection}' is ready with {count_points()} points.")

    question = " ".join(sys.argv[1:]).strip()
    if question:
        # Imported here so the plain connection check does not load the model
        from app.embedder import embed_query

        # Threshold of -1 shows every hit, so you can see where good matches end
        hits = search_chunks(embed_query(question), top_k=max(cfg.top_k, 6), score_threshold=-1.0)
        print(f"\nQ: {question}   (SCORE_THRESHOLD = {cfg.score_threshold})")
        if not hits:
            print("  No points found. Run the ingestion script first (step 6).")
        for h in hits:
            status = "keep" if h.score >= cfg.score_threshold else "drop"
            preview = h.text[:60].replace("\n", " | ")
            print(f"  {h.score:6.3f}  {status}  [{h.section}] {preview}...")
