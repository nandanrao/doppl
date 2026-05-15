from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from doppl.questions.types import AnyQuestion, Likert, MultipleChoice, Numeric, OpenEnded


@dataclass(slots=True)
class ParsedAnswer:
    value: Any
    ok: bool
    raw: str


def response_model_for(q: AnyQuestion) -> type[BaseModel]:
    name = f"Answer_{q.id}"
    if isinstance(q, (MultipleChoice, Likert)):
        opts = q.options if isinstance(q, MultipleChoice) else q.scale
        codes = tuple(o.code for o in opts)
        ann = Literal[codes]  # type: ignore[valid-type]
        return create_model(name, answer=(ann, ...))
    if isinstance(q, Numeric):
        constraints: dict[str, Any] = {}
        if q.min is not None:
            constraints["ge"] = q.min
        if q.max is not None:
            constraints["le"] = q.max
        field = Field(..., **constraints) if constraints else ...
        return create_model(name, answer=(float, field))
    if isinstance(q, OpenEnded):
        return create_model(name, answer=(str, ...))
    raise TypeError(f"Unsupported question type: {type(q).__name__}")


def parse_raw(q: AnyQuestion, raw: str) -> ParsedAnswer:
    text = raw.strip()
    if isinstance(q, (MultipleChoice, Likert)):
        opts = q.options if isinstance(q, MultipleChoice) else q.scale
        for o in opts:
            if text == o.code:
                return ParsedAnswer(value=o.code, ok=True, raw=raw)
        if isinstance(q, MultipleChoice):
            low = text.lower()
            for o in opts:
                if o.label and o.label.lower() in low:
                    return ParsedAnswer(value=o.code, ok=True, raw=raw)
                if low and low in o.label.lower():
                    return ParsedAnswer(value=o.code, ok=True, raw=raw)
        return ParsedAnswer(value=None, ok=False, raw=raw)
    if isinstance(q, Numeric):
        try:
            v = float(text)
        except ValueError:
            return ParsedAnswer(value=None, ok=False, raw=raw)
        if q.min is not None and v < q.min:
            return ParsedAnswer(value=v, ok=False, raw=raw)
        if q.max is not None and v > q.max:
            return ParsedAnswer(value=v, ok=False, raw=raw)
        return ParsedAnswer(value=v, ok=True, raw=raw)
    if isinstance(q, OpenEnded):
        return ParsedAnswer(value=text, ok=bool(text), raw=raw)
    raise TypeError(f"Unsupported question type: {type(q).__name__}")
