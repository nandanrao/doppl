from __future__ import annotations

import json
from pathlib import Path

from doppl.manifest import Manifest, sha256_text


def _manifest(**overrides) -> Manifest:
    defaults = dict(
        library_version="0.0.0",
        model="m",
        prompt_template_hash="ph",
        question_bank_hash="qh",
    )
    defaults.update(overrides)
    return Manifest(**defaults)


def test_to_json_round_trips() -> None:
    m = _manifest(cost_usd=1.23, seed=7, extras={"k": 1})
    parsed = json.loads(m.to_json())
    assert parsed["model"] == "m"
    assert parsed["cost_usd"] == 1.23
    assert parsed["seed"] == 7
    assert parsed["extras"] == {"k": 1}


def test_to_json_is_sorted_for_diff_stability() -> None:
    m = _manifest()
    payload = m.to_json()
    keys_in_order = [line.split('"')[1] for line in payload.splitlines() if line.strip().startswith('"')]
    assert keys_in_order == sorted(keys_in_order)


def test_timestamp_is_iso_utc() -> None:
    m = _manifest()
    assert "T" in m.timestamp
    assert m.timestamp.endswith("+00:00") or m.timestamp.endswith("Z")


def test_write_creates_file(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _manifest().write(path)
    assert path.exists()
    json.loads(path.read_text())  # parses


def test_sha256_text_deterministic_and_64_chars() -> None:
    h = sha256_text("hello")
    assert h == sha256_text("hello")
    assert sha256_text("hello") != sha256_text("world")
    assert len(h) == 64
