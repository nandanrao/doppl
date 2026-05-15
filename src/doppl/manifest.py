"""Run-reproducibility manifest."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Manifest:
    library_version: str
    model: str
    prompt_template_hash: str
    question_bank_hash: str
    seed: int | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    git_sha: str | None = None
    extras: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    def write(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())
