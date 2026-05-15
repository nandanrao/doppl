from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from doppl._version import __version__ as _VERSION
from doppl.manifest import Manifest
from doppl.personas.base import Persona
from doppl.questions.base import QuestionBank
from doppl.questions.parsing import response_model_for
from doppl.simulator.prompt import (
    build_messages,
    default_system_prompt,
    template_hash,
)
from doppl.simulator.providers import LLMClient, configure_litellm_cache

if TYPE_CHECKING:
    from collections.abc import Iterable

    from doppl.questions.types import AnyQuestion


_RESULT_COLS = [
    "respondent_id",
    "question_id",
    "raw_answer",
    "parsed_answer",
    "parse_ok",
    "cost_usd",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
]


class Simulator:
    __slots__ = (
        "model",
        "cache_dir",
        "concurrency",
        "max_retries",
        "temperature",
        "system_prompt",
        "_template_hash",
        "_client",
    )

    def __init__(
        self,
        model: str,
        cache_dir: str | os.PathLike = ".doppl_cache",
        concurrency: int = 10,
        max_retries: int = 3,
        temperature: float = 0.0,
        system_prompt: str | None = None,
        client: LLMClient | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.concurrency = max(1, int(concurrency))
        self.max_retries = max(1, int(max_retries))
        self.temperature = float(temperature)
        self.system_prompt = system_prompt if system_prompt is not None else default_system_prompt()
        self._template_hash = template_hash(self.system_prompt)
        self._client = client if client is not None else LLMClient()
        configure_litellm_cache(self.cache_dir)

    def run(
        self,
        personas: Iterable[Persona],
        questions: QuestionBank,
        *,
        show_progress: bool = True,
    ) -> pd.DataFrame:
        # Materialize so we can count and iterate twice (progress bar + tasks).
        personas = list(personas)
        return asyncio.run(self._arun(personas, questions, show_progress=show_progress))

    async def _arun(
        self,
        personas: list[Persona],
        questions: QuestionBank,
        *,
        show_progress: bool,
    ) -> pd.DataFrame:
        sem = asyncio.Semaphore(self.concurrency)

        pbar = _maybe_pbar(show_progress, total=len(personas) * len(questions))

        results: list[dict] = []

        async def _one(p, q: AnyQuestion) -> None:
            messages = build_messages(p.text, q, system=self.system_prompt)
            response_model = response_model_for(q)
            async with sem:
                try:
                    parsed, meta = await self._client.acomplete_structured(
                        model=self.model,
                        messages=messages,
                        response_model=response_model,
                        temperature=self.temperature,
                        max_retries=self.max_retries,
                    )
                    answer = getattr(parsed, "answer", None)
                    raw = meta.get("raw_text", "") if isinstance(meta, dict) else ""
                    cost = float(meta.get("cost_usd", 0.0)) if isinstance(meta, dict) else 0.0
                    latency = float(meta.get("latency_ms", 0.0)) if isinstance(meta, dict) else 0.0
                    p_tok = int(meta.get("prompt_tokens", 0)) if isinstance(meta, dict) else 0
                    c_tok = int(meta.get("completion_tokens", 0)) if isinstance(meta, dict) else 0
                    ok = answer is not None
                except Exception as e:
                    answer = None
                    raw = f"<error: {type(e).__name__}: {e}>"
                    cost = 0.0
                    latency = 0.0
                    p_tok = 0
                    c_tok = 0
                    ok = False

            results.append(
                {
                    "respondent_id": p.id,
                    "question_id": q.id,
                    "raw_answer": raw,
                    "parsed_answer": answer,
                    "parse_ok": ok,
                    "cost_usd": cost,
                    "latency_ms": latency,
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                }
            )
            if pbar is not None:
                pbar.update(1)

        tasks = [_one(p, q) for p in personas for q in questions]
        await asyncio.gather(*tasks)
        if pbar is not None:
            pbar.close()

        df = pd.DataFrame(results, columns=_RESULT_COLS)
        df = df.sort_values(["respondent_id", "question_id"]).reset_index(drop=True)

        manifest = Manifest(
            library_version=_VERSION,
            model=self.model,
            prompt_template_hash=self._template_hash,
            question_bank_hash=questions.hash(),
            extras={
                "n_personas": len(personas),
                "n_questions": len(questions),
                "concurrency": self.concurrency,
                "temperature": self.temperature,
            },
            cost_usd=float(df["cost_usd"].fillna(0).sum()),
            prompt_tokens=int(df["prompt_tokens"].fillna(0).sum()),
            completion_tokens=int(df["completion_tokens"].fillna(0).sum()),
        )
        manifest.write(self.cache_dir / "manifest.json")
        return df


def _maybe_pbar(show: bool, total: int):
    if not show:
        return None
    try:
        from tqdm.auto import tqdm

        return tqdm(total=total, desc="doppl", unit="call")
    except Exception:
        return None
