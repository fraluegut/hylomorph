"""One version everywhere: the package, pyproject.toml and the changelog."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import hylomorph

ROOT = Path(__file__).resolve().parents[1]


def test_version_is_the_same_everywhere():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["version"] == hylomorph.__version__
    # PEP 440: X.Y.Z with an optional aN / bN / rcN
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?", hylomorph.__version__)
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert f"## [{hylomorph.__version__}]" in changelog
