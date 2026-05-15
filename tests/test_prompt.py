from __future__ import annotations

import pytest

from doppl.questions.base import QuestionBank
from doppl.simulator.prompt import build_messages, default_system_prompt, template_hash


@pytest.fixture
def mcq() -> QuestionBank:
    return QuestionBank.from_list(
        [
            {
                "id": "vote",
                "kind": "multiple_choice",
                "text": "Will you vote?",
                "options": [
                    {"code": "A", "label": "Yes"},
                    {"code": "B", "label": "No"},
                ],
            }
        ]
    )


def test_build_messages_has_system_then_user(mcq: QuestionBank) -> None:
    msgs = build_messages("PERSONA_TEXT", mcq[0])
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == default_system_prompt()


def test_build_messages_user_block_includes_persona_and_question(mcq: QuestionBank) -> None:
    msgs = build_messages("PERSONA_TEXT", mcq[0])
    user = msgs[1]["content"]
    assert "PERSONA_TEXT" in user
    assert "Will you vote?" in user
    assert "A. Yes" in user
    assert "B. No" in user


def test_build_messages_custom_system_overrides_default(mcq: QuestionBank) -> None:
    msgs = build_messages("p", mcq[0], system="custom-sys")
    assert msgs[0]["content"] == "custom-sys"


def test_likert_renders_scale() -> None:
    bank = QuestionBank.from_list(
        [
            {
                "id": "t",
                "kind": "likert",
                "text": "agree?",
                "scale": [
                    {"code": "1", "label": "disagree"},
                    {"code": "5", "label": "agree"},
                ],
            }
        ]
    )
    msgs = build_messages("p", bank[0])
    assert "1. disagree" in msgs[1]["content"]
    assert "5. agree" in msgs[1]["content"]


def test_numeric_block_mentions_unit_and_range() -> None:
    bank = QuestionBank.from_list(
        [{"id": "n", "kind": "numeric", "text": "income?", "min": 0, "max": 100, "unit": "USD"}]
    )
    user = build_messages("p", bank[0])[1]["content"]
    assert "USD" in user
    assert "[0.0, 100.0]" in user


def test_numeric_block_handles_unbounded() -> None:
    bank = QuestionBank.from_list(
        [{"id": "n", "kind": "numeric", "text": "x?"}]
    )
    user = build_messages("p", bank[0])[1]["content"]
    assert "-inf" in user and "inf" in user


def test_open_ended_block_says_free_text() -> None:
    bank = QuestionBank.from_list(
        [{"id": "oe", "kind": "open_ended", "text": "thoughts?"}]
    )
    user = build_messages("p", bank[0])[1]["content"]
    assert "free text" in user.lower()


def test_template_hash_stable_for_same_input() -> None:
    assert template_hash("abc") == template_hash("abc")


def test_template_hash_changes_with_system() -> None:
    assert template_hash("a") != template_hash("b")


def test_template_hash_changes_with_fmt_version() -> None:
    assert template_hash("a", fmt_version="v1") != template_hash("a", fmt_version="v2")


def test_template_hash_is_64_hex_chars() -> None:
    h = template_hash("anything")
    assert len(h) == 64
    int(h, 16)  # raises if not hex
