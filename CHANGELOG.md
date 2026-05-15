# Changelog

All notable changes to `doppl` are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial `CLAUDE.md` capturing development philosophy and working approach.
- GitHub Actions CI workflow: ruff lint + format check, pytest matrix on Python 3.11 and 3.12, build verification.
- GitHub Actions release workflow: tag-triggered PyPI publish via Trusted Publishing.
- `pre-commit` configuration mirroring the CI lint step.

## [0.1.0.dev0] — unreleased

- Project scaffolding: `PersonaSet`, `QuestionBank`, `Simulator`, `evaluate`, formatters, benchmarks.
- Acceptance-test target: reproduce the Twin-2K-500 digital-twin column of Toubia et al. (2025).
