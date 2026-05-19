from __future__ import annotations

import hashlib

from doppl.questions.types import AnyQuestion, Likert, MultipleChoice, Numeric, OpenEnded


def default_system_prompt() -> str:
    return (
        "You are an AI assistant. Your task is to answer the 'New Survey "
        "Question' as if you are the individual described in the 'Persona "
        "Profile' (which contains their past survey responses). Remain "
        "consistent with the persona's previous answers and stated "
        "characteristics. Carefully follow any instructions provided for "
        "the new question, including formatting requirements."
    )


def _format_options(opts: list) -> str:
    return "\n".join(f"  {o.code}. {o.label}" for o in opts)


def _user_block(q: AnyQuestion) -> str:
    if isinstance(q, MultipleChoice):
        return (
            f"Question: {q.text}\n"
            f"Options:\n{_format_options(q.options)}\n\n"
            "Respond with only the option code."
        )
    if isinstance(q, Likert):
        return (
            f"Question: {q.text}\n"
            f"Options:\n{_format_options(q.scale)}\n\n"
            "Respond with only the option code."
        )
    if isinstance(q, Numeric):
        unit = q.unit or "number"
        lo = "-inf" if q.min is None else q.min
        hi = "inf" if q.max is None else q.max
        return (
            f"Question: {q.text}\n"
            f"Respond with a single {unit} in the range [{lo}, {hi}]."
        )
    if isinstance(q, OpenEnded):
        return f"Question: {q.text}\n\nRespond in free text."
    raise TypeError(f"Unsupported question type: {type(q).__name__}")


def build_messages(
    persona_text: str,
    q: AnyQuestion,
    system: str | None = None,
) -> list[dict]:
    sys = system if system is not None else default_system_prompt()
    user = f"Persona:\n{persona_text}\n\n{_user_block(q)}"
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]


def template_hash(system: str, fmt_version: str = "v1") -> str:
    payload = f"{fmt_version}\x00{system}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
