# Development Philosophy & Working Approach

`doppl` is a small, focused Python library. Keep the surface area tight, the internals testable, and the docs honest.

## Default Mode: Direct & Lightweight

For most tasks, work directly — read files, make edits, run tests. Use subagents when the task benefits from parallelism or isolation, not by default.

For complex features that need structured exploration, planning, and implementation, invoke `/three-phase` to activate the full Scout → Plan → Build workflow. Before any phase touches code, read the relevant `docs/` files and module docstrings.

## Documentation-First Protocol

**This is a hard rule — no exceptions.**

### Before any work
1. Check **both** locations for docs relevant to the area:
   - `docs/` — feature- and concept-level documentation (e.g. `docs/personas.md`, `docs/evaluation.md`)
   - `README.md` — install, quick start, and the public-API mental model
2. Read them before looking at code — treat them as ground truth for known behavior.
3. If a module has a top-of-file docstring, that is part of the docs — read it too.
4. This applies to all work: ad-hoc edits, explore agents, and three-phase workflows alike.

### After any exploration that surfaces undocumented behavior
1. Complete a **separate documentation update step** — do not mix it into the exploration.
2. Update the appropriate location:
   - Cross-module feature or concept → `docs/<feature>.md`
   - Public-API change or new user-facing entrypoint → `README.md` quick example + a `docs/` page
   - Internal contract or invariant → module docstring at the top of the relevant file
3. If creating a new doc, follow the existing format: describe behavior and data flow, not line-by-line implementation.

### When dispatching explore agents
- Pass relevant `docs/` files and the `README.md` as context in the agent prompt.
- Instruct the agent to note gaps between docs and code for the follow-up doc step.

## Core Principles

### 1. Clarify Before You Code
- **Ask questions** when requirements seem unclear or broad.
- **Document the plan** before implementation.
- **Get user confirmation** on approach and priorities.
- **Pivot quickly** when the user clarifies different needs.

### 2. Incremental Progress
- **Small, focused changes** that can be tested immediately.
- **Add complexity gradually** — a little bit at a time.
- **Run `pytest` after each meaningful change.**
- **Maintain a green test suite** throughout development.

### 3. Sequential Implementation Strategy
- **Use TaskCreate/TaskUpdate** for multi-step features to track progress.
- **Break complex features into independent chunks** that can be tested in isolation.
- **Complete one component fully before moving to the next** — avoid partial implementations.
- **Follow existing patterns and naming conventions** (see `src/doppl/`).

### 4. Functional Core, Imperative Shell
- **All business logic must be pure functions** — deterministic, no side effects, easy to test. Persona formatting, response parsing, scoring math, regression replication — all pure.
- **Push IO and side effects to the edges** — LLM calls (LiteLLM), cache reads/writes, file IO, network — happen in a thin outer layer (`Simulator`, loaders) that calls into the pure core.
- **Prefer data transformations over mutation** — return new DataFrames/objects rather than mutating in place. Pandas makes this easy; use it.
- **Design for testability** — if a function is hard to test without mocks, it is probably doing too much. Split it.
- **Separate "decide" from "do"** — compute what should happen (pure), then execute it (impure).

### 5. Error Handling Philosophy
- **"Fail fast and loud"** — better than silent failures or wrong results in a benchmark report.
- **Raise specific exception types** with messages that name *what* is missing and *why* it matters (e.g. `MissingColumnError("formatter expected column 'age' in personas DataFrame")`).
- **Validate at boundaries** — Pydantic models for config, explicit checks for user-supplied DataFrames and YAML. Trust internal code.
- **Never swallow `litellm` errors** — surface them with the model name and prompt index so users can debug.

### 6. Quality Gates
- **`pytest` green** before any commit.
- **`ruff check` clean** — no warnings ignored without a written reason.
- **`ty check` clean** on `src/` — type checking runs in CI via [ty](https://github.com/astral-sh/ty). Currently non-blocking (ty is beta); treat it as blocking *locally* anyway.
- **Type hints on every public function** — internal helpers optional but encouraged. The `py.typed` marker means downstream users will see your types, so keep them honest.
- **CI must pass** on all supported Python versions (3.11, 3.12) before merge.
- **Documentation checked before exploring code** — read `docs/` and `README.md` first.
- **Documentation updated after exploration** — new findings go in a dedicated doc step, not mixed into exploration.

## Python Library Specifics

### Package Layout
- **`src/doppl/`** — library code; never import from outside this tree at runtime.
- **`tests/`** — pytest tests, mirroring the module layout. `conftest.py` holds shared fixtures.
- **`examples/`** — runnable, end-to-end demos. Each has its own README.
- **`docs/`** — narrative documentation, one file per concept.

### Public API Hygiene
- **The public API is what `import doppl` exposes.** Anything else is internal and may change without notice.
- **Re-export deliberately** in `src/doppl/__init__.py`. If it is not re-exported, it is not public.
- **Deprecate, don't break** — when changing a public name, keep the old one with a `DeprecationWarning` for at least one minor release.

### Dependency Discipline
- **Pin lower bounds, not upper bounds** in `pyproject.toml` unless a known incompatibility forces it.
- **Keep optional features optional** — heavy or niche deps belong in `[project.optional-dependencies]`.
- **Prefer the stdlib** when it is sufficient. Every new dependency is a future maintenance tax.

## Testing Framework & Strategy

### Tools
- **pytest** — runner. `pyproject.toml` already configures `testpaths = ["tests"]` and `asyncio_mode = "auto"`.
- **pytest-asyncio** — for async LLM-call paths.
- **pytest-mock** — for the rare case where mocking is the right call; prefer dependency injection over patching.
- **Hypothesis** *(add when needed)* — property-based tests for scoring math and formatters.

### What to test, and how
| Layer | What | How |
|------|------|-----|
| Pure core (formatters, parsers, scoring, regression replication) | Behavior on representative + edge inputs | Plain unit tests, no mocks. Fast. The bulk of the suite. |
| Pydantic models / config loaders | Validation rules, error messages | Unit tests with bad inputs; assert exception type + message. |
| `Simulator` and other IO shells | Orchestration logic | Inject a fake LLM client (a callable returning canned responses). Do **not** hit a real provider in unit tests. |
| End-to-end | The Quick Example in `README.md` runs without error | Marked `@pytest.mark.e2e`, skipped by default, run nightly in CI with a recorded-cassette LLM client. |

### Test conventions
- **One behavior per test.** Test names read as sentences: `test_textqa_formatter_omits_missing_demographic_columns`.
- **Fixtures in `conftest.py`** for shared persona DataFrames, mini QuestionBanks, fake LLM clients.
- **Test data in `tests/fixtures/`** — small CSV/YAML files, never large enough to slow the suite.
- **No network in the default `pytest` run.** If a test needs a live model, gate it behind a marker and an env var.
- **Determinism** — set seeds, freeze any time-dependent behavior, sort DataFrames before comparison.

### Coverage
- Track coverage with `pytest --cov=doppl` in CI, but treat the number as a smell detector, not a target. 100% coverage of trivial code is worse than 80% coverage of the parts that actually matter.

## CI/CD (GitHub Actions)

`.github/workflows/ci.yml` runs on every push and PR:
1. **Lint** — `ruff check` and `ruff format --check`.
2. **Typecheck** — `ty check` (currently non-blocking; flip `continue-on-error: false` once ty is stable).
3. **Test** — `pytest` on Python 3.11 and 3.12 (matrix).
4. **Build** — `python -m build` to confirm the wheel and sdist are valid.

Release flow (when ready to publish):
- Tag `vX.Y.Z` on `main` → `release.yml` builds and uploads to PyPI via [Trusted Publishing](https://docs.pypi.org/trusted-publishers/). No long-lived tokens.
- Update `CHANGELOG.md` in the same commit that bumps the version in `pyproject.toml`.

Keep workflows boring: use `actions/setup-python`, `astral-sh/setup-uv`, and `pypa/gh-action-pypi-publish`. Pin to major versions.

## Git & Commit Hygiene

- **Small, reviewable commits** that tell the story. One logical change per commit.
- **Conventional-ish messages**: `fix: `, `feat: `, `docs: `, `test: `, `refactor: `, `chore: `. Body explains *why* when not obvious.
- **Never force-push to `main`.** Feature branches are yours to rebase.
- **PRs run CI** — do not merge red. If CI is flaky, fix the flake, don't retry until green.

## Agent Selection Quick Reference

When using subagents, pick the right type:

| Task | Agent Type |
|------|-----------|
| Read/search/document code | `Explore` (search-only) or `explore` (lowercase, has Write/Edit) — always receive relevant `docs/` and `README.md` as context |
| Write/edit code | `general-purpose` or a specific engineer agent |
| Run commands | `Bash` |

- **NEVER use `subagent_type=general-purpose` when a specific type fits** — be precise.
- **NEVER use `EnterPlanMode`** — use `/three-phase` for structured planning.

**Documentation rule**: After any exploration, run a separate `explore` agent pass to update `docs/` or `README.md` with new findings before moving to implementation.

## Documentation Locations

| Location | Purpose | Contains |
|----------|---------|----------|
| **`README.md`** | First impression | Install, quick example, links into `docs/`. Keep it short. |
| **`docs/<concept>.md`** | Describe the FEATURES | Concepts, data flows, public-API contracts. Read before exploring code; update after exploration. |
| **Module docstring** (top of `.py` file) | Describe the MODULE | Purpose, invariants, internal contracts that aren't obvious from names. |
| **`examples/`** | Show, don't tell | Runnable end-to-end demos. Each has its own README. |

## Git Worktree Workflow

Use a git worktree for **any feature that requires running code** — tests, examples, or experimental refactors. Simple config tweaks or docs can stay in the main worktree.

```bash
git worktree add ../doppl-<feature> -b feature/<feature>
cd ../doppl-<feature>
uv venv && uv pip install -e ".[dev]"

# when done and merged
git worktree remove ../doppl-<feature>
git branch -d feature/<feature>
```

**Notes**:
- Each worktree needs its own virtualenv — dependencies are not shared.
- When dispatching subagents to a worktree, include the worktree path in the prompt.

## Emergency Procedures

### If the test suite breaks on `main`
1. **Revert** the offending commit immediately — green `main` is sacred.
2. **Reproduce locally** with the exact failing command.
3. **Fix properly** in a feature branch; do not re-merge until CI is green.

### If Requirements Change Mid-Work
1. **Stop current work** and assess impact.
2. **Clarify new requirements** with the user.
3. **Update the plan** based on the new direction.
4. **Get agreement** before proceeding.

### If Complexity Gets Out of Hand
1. **Step back** and reassess the real problem.
2. **Simplify** — what is the smallest version that delivers value?
3. **Break down** into smaller, independently-testable pieces.
4. **Get fresh perspective** from a Plan agent.

## Key Success Factors

1. **Communication**: Clear questions, documented plans, user alignment.
2. **Incremental progress**: Small steps, frequent testing, working software.
3. **Quality focus**: Tests green, lint clean, docs honest, types where they help.
4. **Adaptability**: Quick pivots when priorities or understanding change.

**Philosophy**: Build the right thing, the right way, one step at a time.
