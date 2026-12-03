"""
config.py  (Step 1)

Loads settings from the .env file using python-dotenv and exposes them as one
typed Settings object. Every other module imports from here, so no other file
ever needs to call os.getenv directly.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains `app/`
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env from the project root.
# override=False means real environment variables (for example ones set on a
# hosting platform) win over the file, which is what you want in production.
load_dotenv(BASE_DIR / ".env", override=False)

# ---------------------------------------------------------------------------
# Constants: not secrets, rarely change, so they live in code, not in .env
# ---------------------------------------------------------------------------
PDF_PATH = BASE_DIR / "data" / "about_me.pdf"
VECTOR_SIZE = 384        # must match the embedding model's output size
LLM_TEMPERATURE = 0.1    # low temperature = fewer hallucinations


class ConfigError(RuntimeError):
    """Raised when a setting is missing or has an invalid value."""


# ---------------------------------------------------------------------------
# Small helpers: each reads one env variable and checks it
# ---------------------------------------------------------------------------
def _get_required(name: str) -> str:
    """Read a variable that must exist (API keys, URLs, model name)."""
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigError(
            f"Missing required environment variable: {name}. "
            "Copy .env.example to .env and fill it in."
        )
    return value


def _get_str(name: str, default: str) -> str:
    """Read an optional text variable, falling back to a default."""
    return os.getenv(name, "").strip() or default


def _get_int(name: str, default: int) -> int:
    """Read an optional whole-number variable."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got: {raw!r}")


def _get_float(name: str, default: float) -> float:
    """Read an optional decimal variable."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got: {raw!r}")


# ---------------------------------------------------------------------------
# The Settings object
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    # Groq
    groq_api_key: str
    groq_model: str

    # Qdrant
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str

    # Embeddings
    embedding_model: str

    # Retrieval
    top_k: int
    score_threshold: float

    # Input limits
    max_message_chars: int
    max_history_messages: int


@lru_cache
def get_settings() -> Settings:
    """
    Build the Settings object once and reuse it everywhere.
    Call this at app startup so a bad config fails immediately,
    not in the middle of a user's request.
    """
    settings = Settings(
        groq_api_key=_get_required("GROQ_API_KEY"),
        groq_model=_get_required("GROQ_MODEL"),
        qdrant_url=_get_required("QDRANT_URL"),
        qdrant_api_key=_get_required("QDRANT_API_KEY"),
        qdrant_collection=_get_str("QDRANT_COLLECTION", "jarvis_jr"),
        embedding_model=_get_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        top_k=_get_int("TOP_K", 4),
        score_threshold=_get_float("SCORE_THRESHOLD", 0.4),
        max_message_chars=_get_int("MAX_MESSAGE_CHARS", 500),
        max_history_messages=_get_int("MAX_HISTORY_MESSAGES", 6),
    )

    if settings.top_k < 1:
        raise ConfigError("TOP_K must be at least 1.")
    if not 0.0 <= settings.score_threshold <= 1.0:
        raise ConfigError("SCORE_THRESHOLD must be between 0 and 1.")

    return settings


def _mask(secret: str) -> str:
    """Show only the first 4 characters of a secret, for safe printing."""
    return secret[:4] + "..." if len(secret) > 4 else "****"


# Quick self-check: run `python -m app.config` to confirm your .env loads.
if __name__ == "__main__":
    s = get_settings()
    print("Config loaded OK")
    print(f"  GROQ_API_KEY      : {_mask(s.groq_api_key)}")
    print(f"  GROQ_MODEL        : {s.groq_model}")
    print(f"  QDRANT_URL        : {s.qdrant_url}")
    print(f"  QDRANT_API_KEY    : {_mask(s.qdrant_api_key)}")
    print(f"  QDRANT_COLLECTION : {s.qdrant_collection}")
    print(f"  EMBEDDING_MODEL   : {s.embedding_model}")
    print(f"  TOP_K             : {s.top_k}")
    print(f"  SCORE_THRESHOLD   : {s.score_threshold}")
    print(f"  PDF_PATH          : {PDF_PATH}")