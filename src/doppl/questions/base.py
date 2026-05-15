from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

from pydantic import TypeAdapter

from doppl.questions.types import AnyQuestion, Question

_ADAPTER: TypeAdapter[list[AnyQuestion]] = TypeAdapter(list[AnyQuestion])


class QuestionBank:
    __slots__ = ("_questions", "_by_id")

    def __init__(self, questions: list[AnyQuestion]) -> None:
        self._questions: list[AnyQuestion] = questions
        self._by_id: dict[str, AnyQuestion] = {q.id: q for q in questions}

    @classmethod
    def from_yaml(cls, path: str | Path) -> QuestionBank:
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict) or "questions" not in data:
            raise ValueError("YAML must have a top-level 'questions:' key")
        return cls.from_list(data["questions"])

    @classmethod
    def from_list(cls, items: list[dict]) -> QuestionBank:
        questions = _ADAPTER.validate_python(items)
        return cls(questions)

    def to_list(self) -> list[AnyQuestion]:
        return list(self._questions)

    def hash(self) -> str:
        payload = _ADAPTER.dump_python(self._questions, mode="json")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def __iter__(self) -> Iterator[AnyQuestion]:
        return iter(self._questions)

    def __len__(self) -> int:
        return len(self._questions)

    def __getitem__(self, key: str | int) -> AnyQuestion:
        if isinstance(key, int):
            return self._questions[key]
        return self._by_id[key]

    def __contains__(self, key: object) -> bool:
        return key in self._by_id

    def __repr__(self) -> str:
        return f"QuestionBank(n={len(self._questions)})"


__all__ = ["Question", "QuestionBank"]
