from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from doppl.questions import (
    Likert,
    MultipleChoice,
    Numeric,
    QuestionBank,
    parse_raw,
    response_model_for,
)
from doppl.questions.coding import apply_coding_rule

FIXTURE = Path(__file__).parent / "fixtures" / "questions_3.yaml"


@pytest.fixture
def bank() -> QuestionBank:
    return QuestionBank.from_yaml(FIXTURE)


def test_load_yaml_ids_and_types(bank: QuestionBank) -> None:
    assert len(bank) == 3
    assert [q.id for q in bank] == ["q_vote", "q_trust", "q_income"]
    assert isinstance(bank["q_vote"], MultipleChoice)
    assert isinstance(bank["q_trust"], Likert)
    assert isinstance(bank["q_income"], Numeric)


def test_hash_is_stable(bank: QuestionBank) -> None:
    h1 = bank.hash()
    h2 = QuestionBank.from_yaml(FIXTURE).hash()
    assert h1 == h2
    assert len(h1) == 64


def test_getitem_by_index_and_id(bank: QuestionBank) -> None:
    assert bank[0].id == "q_vote"
    assert bank["q_vote"].id == "q_vote"


def test_response_model_mcq_validates_codes(bank: QuestionBank) -> None:
    q = bank["q_vote"]
    Model = response_model_for(q)
    Model(answer="A")
    Model(answer="B")
    with pytest.raises(ValidationError):
        Model(answer="Z")


def test_response_model_numeric_bounds(bank: QuestionBank) -> None:
    q = bank["q_income"]
    Model = response_model_for(q)
    Model(answer=50000.0)
    with pytest.raises(ValidationError):
        Model(answer=-1.0)
    with pytest.raises(ValidationError):
        Model(answer=2_000_000.0)


def test_parse_raw_mcq_exact_and_label(bank: QuestionBank) -> None:
    q = bank["q_vote"]
    p = parse_raw(q, "A")
    assert p.ok and p.value == "A"
    p = parse_raw(q, "I voted for Candidate B last fall")
    assert p.ok and p.value == "B"
    p = parse_raw(q, "purple monkey dishwasher")
    assert not p.ok


def test_parse_raw_numeric(bank: QuestionBank) -> None:
    q = bank["q_income"]
    assert parse_raw(q, "75000").value == 75000.0
    assert parse_raw(q, "75000").ok
    assert not parse_raw(q, "lots").ok


def test_apply_coding_binary(bank: QuestionBank) -> None:
    q = bank["q_vote"]
    assert apply_coding_rule(q, "A") == 1
    assert apply_coding_rule(q, "B") == 0
    assert apply_coding_rule(q, "N") == 0


def test_apply_coding_continuous_clips(bank: QuestionBank) -> None:
    q = bank["q_income"]
    assert apply_coding_rule(q, 50000.0) == 50000.0
    assert apply_coding_rule(q, -10.0) == 0.0
    assert apply_coding_rule(q, 999999.0) == 250000.0


def test_apply_coding_reverse_likert(bank: QuestionBank) -> None:
    q = bank["q_trust"]
    assert apply_coding_rule(q, 1) == 5
    assert apply_coding_rule(q, 5) == 1
    assert apply_coding_rule(q, 3) == 3


def test_unknown_coding_key_raises() -> None:
    bank = QuestionBank.from_list(
        [
            {
                "id": "x",
                "kind": "open_ended",
                "text": "hi",
                "coding_rule": {"weird_thing": 1},
            }
        ]
    )
    with pytest.raises(ValueError, match="weird_thing"):
        apply_coding_rule(bank[0], "anything")


def test_yaml_without_questions_key_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("not_questions: []\n")
    with pytest.raises(ValueError, match="questions"):
        QuestionBank.from_yaml(bad)


def test_question_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        QuestionBank.from_list(
            [
                {
                    "id": "q",
                    "kind": "open_ended",
                    "text": "hi",
                    "made_up_field": 1,
                }
            ]
        )


def test_response_model_likert_validates_codes(bank: QuestionBank) -> None:
    q = bank["q_trust"]
    Model = response_model_for(q)
    Model(answer="1")
    Model(answer="5")
    with pytest.raises(ValidationError):
        Model(answer="9")


def test_response_model_open_ended_accepts_str() -> None:
    bank = QuestionBank.from_list(
        [{"id": "oe", "kind": "open_ended", "text": "Tell me about yourself."}]
    )
    Model = response_model_for(bank[0])
    Model(answer="hello")
    with pytest.raises(ValidationError):
        Model(answer=123)  # type: ignore[arg-type]


def test_response_model_numeric_without_bounds_accepts_any_float() -> None:
    bank = QuestionBank.from_list(
        [{"id": "n", "kind": "numeric", "text": "How old are you?"}]
    )
    Model = response_model_for(bank[0])
    Model(answer=-100.0)
    Model(answer=1e9)


def test_parse_raw_likert_by_code(bank: QuestionBank) -> None:
    q = bank["q_trust"]
    p = parse_raw(q, "3")
    assert p.ok and p.value == "3"
    assert not parse_raw(q, "9").ok


def test_parse_raw_numeric_out_of_bounds_not_ok(bank: QuestionBank) -> None:
    q = bank["q_income"]
    p = parse_raw(q, "-1")
    assert not p.ok and p.value == -1.0
    p = parse_raw(q, "5000000")
    assert not p.ok


def test_parse_raw_open_ended() -> None:
    bank = QuestionBank.from_list(
        [{"id": "oe", "kind": "open_ended", "text": "say something"}]
    )
    assert parse_raw(bank[0], "anything goes").ok
    assert not parse_raw(bank[0], "   ").ok


def test_apply_coding_no_rule_is_identity() -> None:
    bank = QuestionBank.from_list(
        [{"id": "oe", "kind": "open_ended", "text": "x"}]
    )
    assert apply_coding_rule(bank[0], "hello") == "hello"
