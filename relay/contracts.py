"""Trust boundaries. Model text cannot write to the order or review stores."""

import re
import secrets
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).parent
ORDER = re.compile(r"\bR-\d{4}\b", re.IGNORECASE)
BLOCK = re.compile(
    r"ignore.{0,30}(previous|instructions|rules)|system prompt|developer message|"
    r"reveal.{0,20}(key|token|secret)|\b(?:password|cvv)\b|[\w.+-]+@[\w.-]+\.\w+|"
    r"(?:\d[ -]?){9,}|https?://|<\s*/?\s*(?:script|system)|\bsk-[\w-]{10,}",
    re.IGNORECASE | re.DOTALL,
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Question(Strict):
    text: str = Field(min_length=3, max_length=500)
    session: str = Field(
        default_factory=lambda: secrets.token_hex(12), pattern=r"^[a-z0-9]{12,40}$"
    )

    @field_validator("text")
    @classmethod
    def check(cls, value):
        if BLOCK.search(value) or len(set(ORDER.findall(value.upper()))) > 1:
            raise ValueError("Ask one question without sensitive details or instruction overrides.")
        return value


class OrderRef(Strict):
    order_id: str = Field(pattern=r"^R-[0-9]{4}$")


class Decision(Strict):
    decision: Literal["approved", "declined"]


class Choice(Strict):
    source: str = Field(max_length=20)
    quote: str = Field(max_length=420)


class Passage(Strict):
    id: str
    title: str
    text: str
    score: float


class Answer(Strict):
    status: Literal["answered", "abstained", "order", "blocked"]
    answer: str
    source: Passage | None = None
    tool: str | None = None
    eligible_order: str | None = None
    prompt_version: str
    tokens: int = 0
    cached: bool = False


def validate_choice(choice: Choice, passages: list[Passage]):
    """Only display the entire approved passage. Never render free-form model claims."""
    for p in passages:
        if p.id == choice.source and choice.quote == p.text and not BLOCK.search(p.text):
            return p
    return None
