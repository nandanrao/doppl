# Releasing

`doppl` publishes to PyPI via GitHub Actions using [Trusted Publishing](https://docs.pypi.org/trusted-publishers/).
No long-lived API tokens are stored anywhere.

## One-time setup (PyPI)

This must be done on pypi.org by a maintainer — it cannot be automated from the repo.

1. Reserve the project name on PyPI by uploading the first release manually, **or** use the "pending publisher" flow:
   - Log in to [pypi.org](https://pypi.org).
   - Go to **Your account → Publishing → Add a new pending publisher**.
2. Fill in:
   - **PyPI project name**: `doppl`
   - **Owner**: your GitHub org/user
   - **Repository name**: `doppl`
   - **Workflow name**: `release.yml`
   - **Environment name**: `pypi`
3. Save. The first successful tag-push will claim the name.

## One-time setup (GitHub)

1. In the repo: **Settings → Environments → New environment** → name it `pypi`.
2. Optionally add a required reviewer so releases need manual approval.
3. No secrets needed — Trusted Publishing uses OIDC.

## Cutting a release

1. Update `CHANGELOG.md`: move items out of `[Unreleased]` into a new `[X.Y.Z]` section dated today.
2. Bump `version` in `pyproject.toml`.
3. Commit both in one commit: `chore: release vX.Y.Z`.
4. Tag and push:
   ```bash
   git tag vX.Y.Z
   git push origin main --tags
   ```
5. `release.yml` builds the sdist + wheel and publishes to PyPI. Watch the Actions tab.

## Versioning

Follow [SemVer](https://semver.org/):
- `MAJOR` — breaking changes to the public API (anything imported from `doppl`).
- `MINOR` — backwards-compatible features.
- `PATCH` — backwards-compatible bug fixes.

Pre-1.0 development uses `0.Y.Z` with `Y` for features and `Z` for fixes.
Public-API deprecations carry a `DeprecationWarning` for at least one minor release before removal.
