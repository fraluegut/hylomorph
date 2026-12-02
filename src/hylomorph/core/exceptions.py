"""Exception hierarchy for Hylomorph core operations."""

from __future__ import annotations


class HylomorphError(Exception):
    """Base class for all Hylomorph-specific errors."""


class ProjectError(HylomorphError):
    """Raised when a project file cannot be read, written or is invalid."""


class ImageImportError(HylomorphError):
    """Raised when an image cannot be imported or its metadata is unreadable."""


class EngineNotAvailableError(HylomorphError):
    """Raised when a required reconstruction engine (e.g. COLMAP) is not installed."""
