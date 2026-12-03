"""Cancelling a running stage.

The GUI's Cancel button sets a CancelToken. COLMAP calls receive the
underlying pycolmap CancellationToken and stop inside their own loops;
Python loops call `check()` between steps. Either way the stage ends
with StageCancelled, never with a half-written result in use — every
stage writes a new versioned folder that only becomes current on success.
"""

from __future__ import annotations

import threading


class StageCancelled(Exception):
    """The user cancelled the running stage."""


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._colmap = None
        try:
            import pycolmap

            self._colmap = pycolmap.CancellationToken()
        except (ImportError, AttributeError):
            pass

    def cancel(self) -> None:
        self._event.set()
        if self._colmap is not None:
            self._colmap.cancel()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def colmap(self):
        """The pycolmap CancellationToken to pass as `cancellation_token=`."""
        return self._colmap

    def check(self) -> None:
        if self._event.is_set():
            raise StageCancelled("Cancelled")


def colmap_token(token: CancelToken | None):
    return token.colmap if token is not None else None


def check(token: CancelToken | None) -> None:
    if token is not None:
        token.check()
