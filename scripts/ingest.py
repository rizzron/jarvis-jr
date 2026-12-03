"""
ingest.py  (Step 6)

Loads your PDF into Qdrant. Run it from the project root whenever the PDF changes:

    python -m scripts.ingest

Flow: read PDF -> split into chunks -> embed -> save to Qdrant
"""

import logging
import sys
from collections import Counter

from app.chunker import chunk_document
from app.config import PDF_PATH, ConfigError
from app.embedder import embed_documents
from app.pdf_loader import PDFLoadError, load_pdf_text
from app.vector_store import (
    count_points,
    delete_stale_points,
    ensure_collection,
    upsert_chunks,
)


def main() -> None:
    print(f"1/5 Reading {PDF_PATH.name} ...")
    text = load_pdf_text(PDF_PATH)

    print("2/5 Splitting into chunks ...")
    chunks = chunk_document(text, source=PDF_PATH.name)
    for section, count in Counter(c.section for c in chunks).items():
        print(f"      {section}: {count}")
    print(f"      total: {len(chunks)} chunks")

    print("3/5 Connecting to Qdrant ...")
    ensure_collection()

    print("4/5 Creating embeddings (the first run downloads the model) ...")
    vectors = embed_documents([chunk.text for chunk in chunks])

    print("5/5 Saving to Qdrant ...")
    point_ids = upsert_chunks(chunks, vectors)
    removed = delete_stale_points(PDF_PATH.name, point_ids)

    print(f"\nDone. {len(point_ids)} chunks saved, {removed} old chunks removed.")
    print(f"The collection now has {count_points()} points.")


if __name__ == "__main__":
    # WARNING level hides the noisy HTTP request logs but still shows real problems
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        main()
    except (PDFLoadError, ConfigError) as error:
        sys.exit(f"Error: {error}")
