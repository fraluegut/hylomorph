# Contributing to Hylomorph Studio

Thanks for helping. Bug reports, ideas, photos sets that break something
and pull requests are all welcome.

## Reporting a bug or asking for a feature

Open an [issue](https://github.com/fraluegut/hylomorph/issues/new/choose)
with the form that fits. For a bug, the most useful things are: the
version (Help > About), the system (Windows / Linux / WSL, GPU), what you
did, what happened, and the stage's log (each stage writes one under the
project's `<name>_data/logs/`).

Security problems: please do not open a public issue, see
[SECURITY.md](SECURITY.md).

## Setting up

You need [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone https://github.com/fraluegut/hylomorph.git
cd hylomorph
uv sync --extra dev --extra vision --extra mesh --extra colmap   # CPU builds
uv run hylomorph
```

With an NVIDIA GPU use `--extra colmap-cuda` instead of `--extra colmap`,
and add `--extra ai` for the AI features (torch, a few GB).

## Before opening a pull request

The same checks CI runs:

```bash
uv run ruff check .          # lint
uv run ruff format .         # formatting (CI fails on unformatted code)
uv run mypy                  # types
uv run pytest                # tests, headless
```

- One change per pull request, with a test when it fixes a bug or adds
  behaviour. Tests run headless (`QT_QPA_PLATFORM=offscreen`) on Linux
  and Windows.
- Read and write text files as UTF-8 (`encoding="utf-8"`): Windows'
  default is not.
- New modules must pass mypy; the modules listed as type debt in
  `pyproject.toml` leave the list once fixed, none joins it.
- Add a line to `CHANGELOG.md` under *Unreleased* for anything a user
  would notice.
- Texts the user sees go through `hylomorph.ui.i18n.tr`; add the
  Spanish in `src/hylomorph/resources/locales/es.json`.

`master` is protected: changes go in through pull requests, merged
(squashed) once CI passes.

## Releases

Maintainers bump `version` in `pyproject.toml`, move *Unreleased* in
`CHANGELOG.md` under the new version, and push a tag `v<version>`. The
release workflow runs CI, builds the installers and publishes the
release with the changelog's section as its notes.

## Licence

By contributing you agree that your contribution is licensed under the
project's licence, the [GPL-3.0-or-later](LICENSE).
