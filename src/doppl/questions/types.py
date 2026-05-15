from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class Option(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    label: str


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    coding_rule: dict | None = None


class MultipleChoice(Question):
    kind: Literal["multiple_choice"] = "multiple_choice"
    options: list[Option]


class Likert(Question):
    kind: Literal["likert"] = "likert"
    scale: list[Option]


class Numeric(Question):
    kind: Literal["numeric"] = "numeric"
    min: float | None = None
    max: float | None = None
    unit: str | None = None


class OpenEnded(Question):
    kind: Literal["open_ended"] = "open_ended"


AnyQuestion = Annotated[
    MultipleChoice | Likert | Numeric | OpenEnded,
    Field(discriminator="kind"),
]
