from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from doppl._version import __version__ as _VERSION
from doppl.confidence import Confidence
from doppl.confidence.scorer import _BaseScorer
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


_BASE_RESULT_COLS = [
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

_CONFIDENCE_RESULT_COLS = [
    "confidence_score",
    "top_k_neighbors",
]


def _confidence_cols_for(names: list[str] | None) -> list[str]:
    """Column names appended to the result when ``confidence`` is set.

    With ``names is None`` (single Confidence, no suffix), returns the
    bare names. With a list of suffixes, returns one pair per suffix.
    """
    if names is None:
        return list(_CONFIDENCE_RESULT_COLS)
    out: list[str] = []
    for name in names:
        out.append(f"confidence_score__{name}")
        out.append(f"top_k_neighbors__{name}")
    return out

# Back-compat alias for callers/tests that import the base column list.
_RESULT_COLS = _BASE_RESULT_COLS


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
        "_confidence_configs",
        "_confidence_multi",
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
        confidence: Confidence | list[Confidence] | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.concurrency = max(1, int(concurrency))
        self.max_retries = max(1, int(max_retries))
        self.temperature = float(temperature)
        self.system_prompt = system_prompt if system_prompt is not None else default_system_prompt()
        self._template_hash = template_hash(self.system_prompt)
        self._client = client if client is not None else LLMClient()
        # Normalise to (configs: list[Confidence], multi: bool).
        # multi=False means a single Confidence was passed -- column names stay bare.
        if confidence is None:
            self._confidence_configs: list[Confidence] = []
            self._confidence_multi: bool = False
        elif isinstance(confidence, Confidence):
            self._confidence_configs = [confidence]
            self._confidence_multi = False
        else:
            configs = list(confidence)
            for i, c in enumerate(configs):
                if not isinstance(c, Confidence):
                    raise ValueError(
                        f"confidence[{i}] must be a Confidence; got {type(c).__name__}"
                    )
            names = [c.resolved_name for c in configs]
            if len(set(names)) != len(names):
                raise ValueError(
                    f"confidence configs must have unique names; got {names}"
                )
            self._confidence_configs = configs
            self._confidence_multi = True

        configure_litellm_cache(self.cache_dir)

    def _result_cols(self) -> list[str]:
        if not self._confidence_configs:
            return list(_BASE_RESULT_COLS)
        if self._confidence_multi:
            names = [c.resolved_name for c in self._confidence_configs]
            return list(_BASE_RESULT_COLS) + _confidence_cols_for(names)
        return list(_BASE_RESULT_COLS) + _confidence_cols_for(None)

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
        # Build one _BaseScorer per Confidence config. When two configs
        # share the same (embedder, base) and differ only in (k, aggregator),
        # the LiteLLM disk cache absorbs the duplicate embedding call so we
        # don't manage that sharing in-process.
        scorers: list[tuple[Confidence, _BaseScorer]] = []
        for cfg in self._confidence_configs:
            scorer = _BaseScorer(
                embedder=cfg.build_embedder(),
                base=cfg.base,
                k=cfg.k,
                aggregator=cfg.aggregator,
            )
            scorers.append((cfg, scorer))

        # Score each unique target question once per scorer, before the LLM
        # loop. The base is shared across personas, so confidence_score is a
        # property of (config, question), not (persona, config, question).
        per_question_per_cfg: list[dict[str, tuple[float, str]]] = []
        for cfg, scorer in scorers:
            per_q: dict[str, tuple[float, str]] = {}
            for q in questions:
                score, neighbors = scorer.score(q.text)
                neighbors_json = json.dumps(
                    [{"text": t, "similarity": s} for t, s in neighbors],
                    separators=(",", ":"),
                )
                per_q[q.id] = (float(score), neighbors_json)
            per_question_per_cfg.append(per_q)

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

            row: dict = {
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
            if scorers:
                if self._confidence_multi:
                    for (cfg, _), per_q in zip(scorers, per_question_per_cfg):
                        suffix = cfg.resolved_name
                        score, neighbors_json = per_q[q.id]
                        row[f"confidence_score__{suffix}"] = score
                        row[f"top_k_neighbors__{suffix}"] = neighbors_json
                else:
                    score, neighbors_json = per_question_per_cfg[0][q.id]
                    row["confidence_score"] = score
                    row["top_k_neighbors"] = neighbors_json

            results.append(row)
            if pbar is not None:
                pbar.update(1)

        tasks = [_one(p, q) for p in personas for q in questions]
        await asyncio.gather(*tasks)
        if pbar is not None:
            pbar.close()

        cols = self._result_cols()
        df = pd.DataFrame(results, columns=cols)
        df = df.sort_values(["respondent_id", "question_id"]).reset_index(drop=True)

        extras: dict = {
            "n_personas": len(personas),
            "n_questions": len(questions),
            "concurrency": self.concurrency,
            "temperature": self.temperature,
        }
        if scorers:
            if self._confidence_multi:
                extras["confidence"] = [
                    {
                        "name": cfg.resolved_name,
                        "embedder_model_id": sc.embedder.model_id,
                        "embedder_dim": int(getattr(sc.embedder, "dim", 0) or 0),
                        "k": cfg.k,
                        "aggregator": cfg.aggregator,
                        "base_size": len(cfg.base),
                    }
                    for cfg, sc in scorers
                ]
            else:
                cfg, sc = scorers[0]
                extras.update(
                    {
                        "embedder_model_id": sc.embedder.model_id,
                        "embedder_dim": int(getattr(sc.embedder, "dim", 0) or 0),
                        "confidence_k": cfg.k,
                        "confidence_aggregator": cfg.aggregator,
                        "confidence_base_size": len(cfg.base),
                    }
                )

        manifest = Manifest(
            library_version=_VERSION,
            model=self.model,
            prompt_template_hash=self._template_hash,
            question_bank_hash=questions.hash(),
            extras=extras,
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
