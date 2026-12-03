"""
chunker.py  (Step 3)

Turns the clean PDF text into chunks ready for embedding.

Strategy (structure first, recursive second):
  1. Split the text into sections by matching heading lines (About, Skills, ...).
  2. Keep short sections as ONE chunk.
  3. Split only the long sections with a recursive splitter.
  4. Every chunk inherits its section name and starts with its heading,
     so a chunk still makes sense when it is retrieved on its own.

Run a quick check with:
    python -m app.chunker                  # chunks data/about_me.pdf
    python -m app.chunker path/to/any.pdf  # chunks a different file
"""

import logging
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import PDF_PATH
from app.pdf_loader import load_pdf_text

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# EDIT THESE to match your PDF
# ---------------------------------------------------------------------------

# section key -> the heading spellings you use in the PDF.
# Matching ignores case, "#" marks, colons, and hyphens, so
# "# E-commerce Project:" and "ecommerce project" both work.
SECTION_HEADINGS: dict[str, list[str]] = {
    "about": ["About", "About Me"],
    "education": ["Education", "Educational Background"],
    "skills": ["Skills"],
    "interests": ["Interests"],
    "hobbies": ["Hobbies"],
    "ecommerce_project": ["E-commerce Project", "Ecommerce Project"],
    "streaming_video_project": ["Streaming Video Project"],
}

# Optional extra keywords stored with each chunk (they do not change vector search)
SECTION_TAGS: dict[str, list[str]] = {
    "about": ["about", "introduction"],
    "education": ["education", "studies"],
    "skills": ["skills", "technologies"],
    "interests": ["interests"],
    "hobbies": ["hobbies", "free time"],
    "ecommerce_project": ["project", "e-commerce"],
    "streaming_video_project": ["project", "streaming", "video"],
}

# Sections listed here get visibility "private" (to be excluded at retrieval later).
# Better still: keep truly sensitive details out of the PDF entirely.
PRIVATE_SECTIONS: set[str] = set()

# Text before the first heading goes here
GENERAL_SECTION = "general"

# Chunk size is measured in characters (about 4 characters = 1 token).
# 1200 characters is roughly 300 tokens, well under the embedding model's limit.
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150

# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Lowercase and turn every run of non-letters/digits into one space."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


# normalized heading text -> section key (built once at import)
_HEADING_LOOKUP: dict[str, str] = {
    _normalize(heading): section
    for section, headings in SECTION_HEADINGS.items()
    for heading in headings
}

# The recursive splitter tries to break at paragraph, then line, then sentence,
# then word boundaries, in that order, and only when a section is too long.
_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
    keep_separator="end",
)


class Section(NamedTuple):
    name: str     # section key, e.g. "skills"
    heading: str  # heading as written in the PDF, e.g. "Skills"
    body: str     # the text under that heading


@dataclass
class Chunk:
    text: str
    section: str
    tags: list[str]
    visibility: str
    source: str
    chunk_index: int

    def to_payload(self) -> dict:
        """The exact dict that will be stored as the Qdrant payload."""
        return asdict(self)


def _append_section(sections: list[Section], name: str, heading: str, lines: list[str]) -> None:
    """Close the current section: join its lines and save it if it has any text."""
    body = "\n".join(lines).strip()
    if body:
        sections.append(Section(name, heading, body))
    elif name != GENERAL_SECTION:
        logger.warning("Section '%s' has a heading but no text under it. Skipped.", heading)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def split_into_sections(text: str) -> list[Section]:
    """
    Walk through the text line by line. A line that matches a known heading
    starts a new section; every other line is added to the current section.
    """
    sections: list[Section] = []
    current_name = GENERAL_SECTION
    current_heading = "General"
    current_lines: list[str] = []
    found_heading = False

    for line in text.split("\n"):
        section_name = _HEADING_LOOKUP.get(_normalize(line))
        if section_name:
            _append_section(sections, current_name, current_heading, current_lines)
            current_name = section_name
            current_heading = line.strip().lstrip("#").strip().rstrip(":").strip()
            current_lines = []
            found_heading = True
        else:
            current_lines.append(line)

    _append_section(sections, current_name, current_heading, current_lines)

    if not found_heading:
        logger.warning(
            "No known headings found. Everything was put in the '%s' section. "
            "Check SECTION_HEADINGS against the headings in your PDF.",
            GENERAL_SECTION,
        )
    return sections


def chunk_document(text: str, source: str) -> list[Chunk]:
    """
    Full chunking pipeline: sections first, recursive split only where needed.
    Returns chunks numbered 0, 1, 2, ... in document order.
    """
    chunks: list[Chunk] = []

    for section in split_into_sections(text):
        for piece in _splitter.split_text(section.body):
            # Start each chunk with its heading, so it is understandable alone
            if section.name == GENERAL_SECTION:
                chunk_text = piece
            else:
                chunk_text = f"{section.heading}\n{piece}"

            chunks.append(
                Chunk(
                    text=chunk_text,
                    section=section.name,
                    tags=list(SECTION_TAGS.get(section.name, [])),
                    visibility="private" if section.name in PRIVATE_SECTIONS else "public",
                    source=source,
                    chunk_index=len(chunks),
                )
            )

    return chunks


# Quick self-check
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else PDF_PATH
    result = chunk_document(load_pdf_text(path), source=path.name)

    print(f"{path.name}: {len(result)} chunks")
    for c in result:
        preview = c.text[:70].replace("\n", " | ")
        print(f"  [{c.chunk_index}] {c.section:<24} {len(c.text):>5} chars  {preview}...")
