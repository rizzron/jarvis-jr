"""
schemas.py  (Step 10)

The shape of the data the API accepts. FastAPI uses these models to check every
request automatically (a bad request gets a 422 error before any of your code
runs) and to build the interactive /docs page.
"""

from typing import List, Literal

from pydantic import BaseModel, Field, field_validator

from app.config import get_settings

# Limits for the earlier conversation sent by the client.
# Answers can be long, so a history message may be longer than a new question.
MAX_HISTORY_ITEMS = 20
MAX_HISTORY_CHARS = 3000


class ChatMessage(BaseModel):
    """One earlier message in the conversation."""

    role: Literal["user", "assistant"]  # no "system": visitors cannot add their own rules
    content: str

    @field_validator("content")
    @classmethod
    def _limit_length(cls, value: str) -> str:
        if len(value) > MAX_HISTORY_CHARS:
            raise ValueError(f"A history message can be at most {MAX_HISTORY_CHARS} characters.")
        return value


class ChatRequest(BaseModel):
    """The body of POST /chat."""

    message: str
    history: List[ChatMessage] = Field(default_factory=list, max_length=MAX_HISTORY_ITEMS)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "message": "Which database does it use?",
                    "history": [
                        {"role": "user", "content": "What is the e-commerce project?"},
                        {"role": "assistant", "content": "It is an online shop called ShopNest."},
                    ],
                }
            ]
        }
    }

    @field_validator("message")
    @classmethod
    def _check_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message cannot be empty.")
        limit = get_settings().max_message_chars
        if len(value) > limit:
            raise ValueError(f"Message is too long (maximum {limit} characters).")
        return value
