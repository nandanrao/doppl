# Twin-2K-500 — paper & code summary

Companion notes for `toubia-et-al-2025-twin-2k-500.pdf` and the reference implementation copied into [`twin-2k-500-code/`](./twin-2k-500-code/).

Upstream sources:
- Paper: Toubia et al. 2025, *Marketing Science* 44(6):1446–1455. [DOI:10.1287/mksc.2025.0262](https://doi.org/10.1287/mksc.2025.0262) · [arXiv:2505.17479](https://arxiv.org/abs/2505.17479)
- Code: <https://github.com/tianyipeng-lab/Digital-Twin-Simulation>
- Dataset: <https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500>
- Docs: <https://digital-twin-simulation-version2.readthedocs.io>

---

## 1. What the paper contributes

A public dataset (Twin-2K-500) + benchmark methodology for evaluating **LLM-based digital twins** of real individuals.

- **N = 2,058** US participants, recruited via Prolific, sampled to be representative on age/sex/ethnicity.
- **>500 questions** across 4 waves, ~2.42 hours total per participant.
- **Wave 4 repeats wave-1–3 heuristics/biases tasks** to give a clean **test–retest accuracy** ceiling — the central novelty vs. prior datasets.
- Released under CC-BY 4.0 with both raw data and simulation code.

### Measures collected (wave 1–3, see Table 1 in the PDF)

| Block | Examples |
|---|---|
| Demographics (14 q) | age, sex, race, region, income, party, ideology, employment, household size |
| Personality (19 scales, 279 q) | Big 5, Need for Cognition, Empathy (BES), Green values, Anxiety (BAI), Depression (BDI), Self-monitoring, Self-concept clarity, Need for Closure, Maximization, Regulatory Focus, Tightwad–Spendthrift, etc. |
| Cognitive ability (11 tests, 85 q) | CRT, fluid + crystallized intelligence, Syllogisms, Financial literacy, Numeracy, Forward Flow, Wason selection |
| Economic preferences (10 measures, 34 q) | Ultimatum (sender & receiver), Mental accounting, Discounting, Present bias, Risk aversion, Loss aversion, Trust game, Dictator game |
| Heuristics & biases — between-subject (11 expts, 16 q) | base rate, outcome bias, sunk cost, Allais, framing, Linda/conjunction, anchoring, absolute vs. relative, myside, less-is-more, WTA/WTP |
| Heuristics & biases — within-subject (5 expts, 32 q) | false consensus, risk/benefit nonseparability, omission, probability matching vs. maximizing, dominator neglect |
| Pricing (Gui & Toubia 2023) | 40 binary purchase decisions over products at random prices → demand curves |

Wave 4 re-runs the 17 heuristics/biases tasks (88 questions) → produces the **test–retest** human accuracy benchmark.

## 2. How they build a digital twin

1. **Merge** each participant's Qualtrics survey files (QSFs) with their raw responses to produce **one JSON record per person** that lists every question they actually saw, the response options, and their answer.
2. **Split** that record into:
   - `Persona JSON` — all non–hold-out content from waves 1–3 (defines the persona).
   - `Evaluation answer-block JSON` — wave-1–3 hold-out items, used as ground truth.
   - `Retest answer-block JSON` — wave-4 responses to those same hold-outs, used to compute the test–retest ceiling.
3. **Convert JSON → text** (`convert_persona_to_text.py`) — produces a readable Q&A transcript for prompting.
4. **Prompt the LLM** with a fixed system instruction:
   > *You are an AI assistant. Your task is to answer the 'New Survey Question' as if you are the person described in the 'Persona Profile' (which consists of their past survey responses). Adhere to the persona by being consistent with their previous answers and stated characteristics. Follow all instructions provided for the new question carefully regarding the format of your answer.*
5. **Parse** the model's free-text answer back into the canonical survey coding and compare to ground truth.

Default config (`text_simulation/configs/openai_config.yaml`): `gpt-4.1-mini-2025-04-14`, `temperature=0.0`, `max_tokens=16384`, async parallelism with `num_workers=300`. Retries on transient errors plus a verification callback that re-prompts if the response can't be parsed.

## 3. Accuracy metric

Accuracy is computed per task, per respondent, then averaged:

- **Binary / categorical answers** → 1 if match, else 0.
- **Numerical / unbounded answers** → `accuracy = 1 − |pred − truth| / range`. For anchoring questions with unbounded numerical answers, values are first transformed to **deciles** based on wave-2 responses before computing the absolute deviation.
- One mean accuracy per respondent per task (17 tasks total: 11 between-subject, 5 within-subject, 1 pricing).

The headline numbers (Figure 2 / Section 5.1):

| Benchmark | Mean accuracy |
|---|---|
| Random guessing | 59.17% |
| Digital twin (text persona, GPT-4.1-mini) | **71.72%** |
| Human test–retest | 81.72% |
| Relative accuracy (twin / retest) | **87.67%** |

They tested ~12 variations of persona format and prompting (Table 2): text persona, JSON persona, persona summary, "predicted output" prompting, reasoning prompting, etc. — **all land in a tight 67.88%–71.92% band.** No prompting trick moved the needle much; the choice of input format matters more than the choice between GPT-4.1 and Gemini-flash-2.5.

## 4. Aggregate-level replication of behavioral effects (Table 3)

Of the **11 between-subject** heuristics/biases effects the human data replicates, digital twins reproduce **about half**:

- ✓ Reproduced: framing, Linda/conjunction, anchoring (redwood only — *not* African countries), absolute vs. relative savings, myside, WTA/WTP–Thaler.
- ✗ Failed: outcome bias, sunk cost (effect *reversed*!), Allais, less-is-more, base rate (also not replicated by humans in wave 4).

Of the **5 within-subject** effects: twins reproduce 2/5 — false consensus and dominator neglect — and fail on nonseparability of risk/benefit, omission bias, and probability matching (twins always pick the normative option; humans pick it ~70% of the time).

**Key failure modes** called out in the paper:
- Twins can't "unlearn" world knowledge (e.g., 98.8% give the correct # African countries → no anchoring effect there).
- Twins are systematically more trusting of medical professionals than humans (drives outcome bias + omission bias failures).
- Twins are more politically polarized than the human sample on hot-button topics (e.g., on the false-consensus deportation item, 74.1% of twins *oppose* a measure 45% of humans support — possibly the RLHF "conservative-view aversion" effect from Motoki et al. 2024).
- Twins may *improve on* humans in some areas (less suboptimal behavior on absolute-vs-relative, dominator neglect) — open question whether that's desirable.

The pricing-study demand curves from the twins are closer to ground truth than Gui & Toubia 2023's demographic-only twins, though twins still respond non-monotonically to free products.

## 5. Reference code map

What's in [`twin-2k-500-code/`](./twin-2k-500-code/) (cloned from upstream main, 141 files, ~2MB; `.git` stripped):

```
text_simulation/
  configs/openai_config.yaml          # provider, model, temp, parallelism
  convert_persona_to_text.py          # Qualtrics JSON → text Q&A transcript
  batch_convert_personas.py           # parallel persona conversion
  convert_question_json_to_text.py    # hold-out questions → text
  create_text_simulation_input.py     # joins persona + question into one prompt file
  run_LLM_simulations.py              # async batch runner, writes per-persona/-question JSON
  postprocess_responses.py            # parse free-text → canonical coding
  llm_helper.py                       # async OpenAI/Gemini client w/ retry + verification callback

evaluation/
  mad_accuracy_evaluation.py          # MAD + 95% CIs across waves and twin outputs
  within_between_subjects.py          # replicate the 16 H&B experiments
  pricing_analysis.py                 # demand curves
  json2csv.py                         # flatten outputs for analysis
  evaluation_basic.yaml               # paths/config
  column_mapping.csv                  # survey column → canonical name

ml_prediction/                        # XGBoost baseline (used in Appendix benchmark)
notebooks/
  demo_simple_simulation.ipynb        # quickest entry point — Colab-friendly
  demo_full_pipeline.ipynb            # end-to-end alternative to shell scripts
scripts/
  run_pipeline.sh                     # full simulation
  run_evaluation_pipeline.sh          # full evaluation
docs/                                 # wave-by-wave block descriptions (Sphinx source)
download_dataset.py                   # pulls from HuggingFace
pyproject.toml                        # Poetry, Python ^3.11.7
```

### How to actually run it (from their README)

```bash
cd literature/twin-2k-500-code
poetry install
poetry run python download_dataset.py           # pulls from HF
echo "OPENAI_API_KEY=sk-..." > .env
./scripts/run_pipeline.sh --max_personas=5      # smoke test
./scripts/run_pipeline.sh                       # all 2058 personas
./scripts/run_evaluation_pipeline.sh
```

### Notable implementation details worth borrowing / contrasting with `doppl`

- **Persona representation is plain text Q&A**, not structured JSON, by default — and the paper's own ablation found JSON personas slightly *worse* (70.48% vs. 71.72%) at the same model. Worth keeping in mind when designing `doppl`'s persona formatters.
- **Temperature 0**, single sample per item. They do not aggregate multiple samples.
- **Verification callback** in `llm_helper.py` re-prompts up to 10× if the parser can't extract a canonical answer — a pragmatic alternative to constrained decoding.
- **System prompt is short and generic** — no chain-of-thought, no persona "voice" priming. The ablation table suggests longer/cleverer system prompts don't help.
- **Hold-out split is fixed in the dataset itself** — waves 1–3 H&B items are the training/persona signal, wave 4 repeats are the retest. `doppl` should mirror this split convention when benchmarking on Twin-2K-500.

## 6. Citation

```bibtex
@article{toubia2025twin2k500,
  title   = {Twin-2K-500: A Data Set for Building Digital Twins of over 2,000 People Based on Their Answers to over 500 Questions},
  author  = {Toubia, Olivier and Gui, George Z. and Peng, Tianyi and Merlau, Daniel J. and Li, Ang and Chen, Haozhe},
  journal = {Marketing Science},
  volume  = {44},
  number  = {6},
  pages   = {1446--1455},
  year    = {2025},
  doi     = {10.1287/mksc.2025.0262}
}
```
