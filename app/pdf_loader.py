"""
pdf_loader.py  (Step 2)

Reads the knowledge-base PDF and returns clean plain text.
It does NOT split the text into chunks. That is the job of chunker.py (step 3).

Run a quick check with:
    python -m app.pdf_loader                 # reads data/about_me.pdf
    python -m app.pdf_loader path/to/any.pdf # reads a different file
"""

import re
import sys
import unicodedata
from pathlib import Path

from pypdf import PdfReader

from app.config import PDF_PATH


class PDFLoadError(RuntimeError):
    """Raised when the PDF is missing, locked, or has no readable text."""


def _clean_text(text: str) -> str:
    """
    Tidy raw extracted text so the chunker gets predictable input.
    - NFKC normalization turns ligatures (ﬁ) and non-breaking spaces into plain characters
    - Removes null characters that some PDFs contain
    - Unifies line endings and strips trailing spaces on each line
    - Collapses 3 or more blank lines into one blank line
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf_text(pdf_path: Path = PDF_PATH) -> str:
    """
    Read every page of the PDF and return one clean text string.

    Raises PDFLoadError with a clear message if:
    - the file does not exist
    - the file cannot be parsed as a PDF
    - the PDF is password-protected
    - no text can be extracted (for example a scanned PDF made of images)
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise PDFLoadError(f"PDF not found: {pdf_path}")

    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        raise PDFLoadError(f"Could not read {pdf_path.name} as a PDF: {exc}") from exc

    if reader.is_encrypted:
        raise PDFLoadError(f"{pdf_path.name} is password-protected. Remove the password first.")

    pages = [(page.extract_text() or "") for page in reader.pages]
    text = _clean_text("\n".join(pages))

    if not text:
        raise PDFLoadError(
            f"No text could be extracted from {pdf_path.name}. "
            "It may be a scanned PDF (images only), which needs OCR."
        )

    return text


# Quick self-check
if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else PDF_PATH
    content = load_pdf_text(path)
    print(f"Loaded {path.name}: {len(content)} characters, {len(content.splitlines())} lines")
    print("-" * 40)
    print(content[:600])
    if len(content) > 600:
        print("... (truncated)")