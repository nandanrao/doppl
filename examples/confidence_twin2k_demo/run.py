"""Demo: per-question confidence on Twin-2K-500 personas.

Pulls a handful of personas from `LLM-Digital-Twin/Twin-2K-500` and asks
them a few new questions. The base of questions used for confidence
scoring is shared across all personas -- Twin-2K-500's wave 1-3 survey is
identical for every respondent, so `confidence_score` is a property of
the target question, not of any specific persona.

Run:
    python examples/confidence_twin2k_demo/run.py
    python examples/confidence_twin2k_demo/run.py --n 5 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from datasets import load_dataset

import doppl
from doppl.confidence import Confidence

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent.parent
DATASET = "LLM-Digital-Twin/Twin-2K-500"
CONFIG = "full_persona"

NEW_QUESTIONS = [
    {
        "id": "trust_media",
        "kind": "multiple_choice",
        "text": "How much do you trust mainstream news media?",
        "options": [
            {"code": "A", "label": "A great deal"},
            {"code": "B", "label": "A fair amount"},
            {"code": "C", "label": "Not very much"},
            {"code": "D", "label": "None at all"},
        ],
    },
    {
        "id": "risk_self_rating",
        "kind": "likert",
        "text": "How willing are you to take risks in general? Please rate yourself.",
        "scale": [
            {"code": "1", "label": "Not at all willing"},
            {"code": "2", "label": "Slightly"},
            {"code": "3", "label": "Moderately"},
            {"code": "4", "label": "Very"},
            {"code": "5", "label": "Extremely willing"},
        ],
    },
    {
        "id": "internet_hours",
        "kind": "numeric",
        "text": "About how many hours per day do you use the internet for personal use?",
        "min": 0,
        "max": 24,
        "unit": "hours",
    },
]


def load_dotenv() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip())
    if "OPENROUTER_API_KEY" not in os.environ and "OPEN_ROUTER_API_KEY" in os.environ:
        os.environ["OPENROUTER_API_KEY"] = os.environ["OPEN_ROUTER_API_KEY"]


def extract_base(persona_json_str: str) -> list[str]:
    """Pull the wave 1-3 question texts off any one persona_json blob.

    Twin-2K-500 asks every persona the same wave 1-3 survey, so one
    persona's JSON is enough to enumerate the base. Returns unique question
    texts in the order they appear.
    """
    blocks = json.loads(persona_json_str) if isinstance(persona_json_str, str) else persona_json_str
    seen: set[str] = set()
    out: list[str] = []
    for blk in blocks:
        for q in (blk.get("Questions") or []):
            text = (q.get("QuestionText") or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            out.append(text)
    return out


def sample_personas(n: int, seed: int) -> pd.DataFrame:
    ds = load_dataset(DATASET, CONFIG, split="data")
    df = ds.to_pandas()
    df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    df["pid"] = df["pid"].astype(str)
    return df[["pid", "persona_summary", "persona_json"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model", default="openrouter/openai/gpt-4o-mini")
    parser.add_argument("--embedding-model", default="openai/text-embedding-3-small")
    parser.add_argument(
        "--embedding-api-base",
        default="https://openrouter.ai/api/v1",
        help="Route embeddings through OpenRouter by default so a single "
        "OPENROUTER_API_KEY covers both chat and embedding. Pass an empty "
        "string to hit OpenAI directly (then OPENAI_API_KEY must be set).",
    )
    parser.add_argument(
        "--base-limit",
        type=int,
        default=0,
        help="If > 0, cap the base to this many questions (handy for "
        "quick smoke runs that don't burn embedder quota).",
    )
    parser.add_argument("--cache-dir", default=str(HERE / ".doppl_cache"))
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    load_dotenv()

    print(f"Sampling {args.n} personas from {DATASET} (seed={args.seed})…")
    sample = sample_personas(args.n, args.seed)
    print(f"PIDs: {sample['pid'].tolist()}")

    personas = [
        doppl.Persona(id=str(r.pid), text=r.persona_summary)
        for r in sample.itertuples()
    ]

    # The base is shared across personas — same wave 1-3 survey for everyone.
    base = extract_base(sample["persona_json"].iloc[0])
    if args.base_limit > 0:
        base = base[: args.base_limit]
    print(f"Confidence base: {len(base)} unique wave 1-3 questions")

    questions = doppl.QuestionBank.from_list(NEW_QUESTIONS)
    print(f"Asking {len(questions)} new questions × {len(personas)} personas\n")

    api_base = args.embedding_api_base or None
    api_key = (
        os.environ.get("OPENROUTER_API_KEY")
        if api_base and "openrouter" in api_base
        else None
    )
    confidence = [
        Confidence(
            model=args.embedding_model,
            base=base,
            k=3,
            aggregator="topk_mean",
            name="mean_k3",
            embedder_api_base=api_base,
            embedder_api_key=api_key,
        ),
        Confidence(
            model=args.embedding_model,
            base=base,
            k=1,
            aggregator="max",
            name="max_k1",
            embedder_api_base=api_base,
            embedder_api_key=api_key,
        ),
    ]

    sim = doppl.Simulator(
        model=args.model,
        cache_dir=args.cache_dir,
        concurrency=args.concurrency,
        temperature=0.0,
        confidence=confidence,
    )
    df = sim.run(personas, questions, show_progress=True)

    score_cols = [c for c in df.columns if c.startswith("confidence_score__")]
    print("\n=== responses + confidence ===")
    cols = ["respondent_id", "question_id", "parsed_answer", *score_cols]
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(df[cols].to_string(index=False))

    print("\n=== confidence per question (base is shared) ===")
    per_q = df.groupby("question_id")[score_cols].first()
    print(per_q.to_string())

    print("\n=== top neighbors per question (mean_k3 scorer) ===")
    for qid in df["question_id"].unique():
        row = df[df["question_id"] == qid].iloc[0]
        neighbors = json.loads(row["top_k_neighbors__mean_k3"])
        print(f"\n{qid} (mean_k3={row['confidence_score__mean_k3']:.4f}, "
              f"max_k1={row['confidence_score__max_k1']:.4f}):")
        for n in neighbors:
            print(f"  sim={n['similarity']:.4f}  {n['text'][:90]}")

    print(f"\nManifest: {args.cache_dir}/manifest.json")


if __name__ == "__main__":
    main()
