"""Guided mode: the alignment recommended for the set, applied in the
dialog, with its time."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QDialog, QPushButton

from hylomorph.core.chunk import Chunk
from hylomorph.core.image import Image
from hylomorph.engines import advisor, estimates
from hylomorph.ui.main_window import MainWindow


def _chunk(photos: int) -> Chunk:
    chunk = Chunk(name="c")
    for k in range(photos):
        chunk.images[str(k)] = Image(id=str(k), path=Path(f"{k}.jpg"), width=6000, height=4000)
    return chunk


def test_a_small_set_is_aligned_the_precise_way():
    key, choices = advisor.alignment_choices(_chunk(100))
    assert key == "precise" and choices[0].settings["mapper"] == "Incremental"


def test_a_big_set_starts_quick():
    key, choices = advisor.alignment_choices(_chunk(900))
    assert key == "quick"
    assert choices[0].settings == {"mapper": "Global", "max_num_features": 4096, "accuracy": "High"}
    assert "900 photos" in choices[0].why


def test_the_time_model_follows_the_measured_runs():
    """907 photos: incremental 47 min, global 17 min at 8192, 9.7 at 4096."""
    chunk = _chunk(907)

    def sfm_minutes(mapper: str, features: int) -> float:
        parts = estimates.align_parts(chunk, 3200, features, "Auto", mapper)
        return parts["structure-from-motion"] / 60

    assert 40 < sfm_minutes("Incremental", 8192) < 55
    assert 14 < sfm_minutes("Global", 8192) < 20
    assert 8 < sfm_minutes("Global", 4096) < 12


def test_the_dialog_applies_the_recommendation(qtbot, monkeypatch):
    window = MainWindow(sample_project=False)
    qtbot.addWidget(window)
    chunk = _chunk(600)
    seen = {}

    def accept(dialog):
        seen["buttons"] = [b.text() for b in dialog.findChildren(QPushButton) if b.isCheckable()]
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", accept)
    settings = window._ask_alignment_settings(chunk)
    assert settings is not None
    assert settings.mapper == "Global" and settings.max_num_features == 4096
    assert seen["buttons"][0].startswith("Quick (recommended) · ~")
    assert seen["buttons"][1].startswith("Precise · ~")
