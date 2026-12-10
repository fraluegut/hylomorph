"""The link between the MCP server and a Hylomorph host.

One JSON object per line over a TCP socket on 127.0.0.1. A request is
{"id", "token", "method", "params"}; the answer {"id", "result"} or
{"id", "error"}. The host writes where it listens, and the token every
request must carry, to a file only the user can read (`HOST_FILE`); the
port is chosen by the system.

The window also leaves `WINDOW_FILE` (its process id) while it is open,
allowed or not, so the MCP server does not start a hidden second
Hylomorph behind the user's back: it asks for the window's permission.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path
from typing import Any

STATE_DIR = Path.home() / ".local" / "state" / "hylomorph"
HOST_FILE = STATE_DIR / "automation.json"
WINDOW_FILE = STATE_DIR / "window.pid"

#: Methods a host offers (host.Commands) — kept here so both sides agree.
METHODS = (
    "hello",
    "status",
    "new_project",
    "open_project",
    "save_project",
    "add_photos",
    "list_steps",
    "run_steps",
    "cancel",
    "log",
    "screenshot",
)


class HostError(RuntimeError):
    """The host answered with an error, or could not be reached."""


def write_private(path: Path, text: str) -> None:
    """A file only this user can read (the token is in it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_host(path: Path | None = None) -> dict | None:
    """The host's address and token, if a live host left them."""
    path = path or HOST_FILE
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict) or not process_alive(int(info.get("pid", 0))):
        return None
    return info


def window_open(path: Path | None = None) -> bool:
    """A Hylomorph window is open (whether it allows control or not)."""
    path = path or WINDOW_FILE
    try:
        return process_alive(int(path.read_text().strip()))
    except (OSError, ValueError):
        return False


class Client:
    """Requests to a host, one at a time, each answered before the next."""

    def __init__(self, port: int, token: str, timeout: float = 30.0) -> None:
        self.port = port
        self.token = token
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._buffer = b""
        self._next = 0

    def _connect(self) -> socket.socket:
        if self._sock is None:
            try:
                self._sock = socket.create_connection(("127.0.0.1", self.port), self.timeout)
            except OSError as exc:
                raise HostError(f"Hylomorph is not answering: {exc}") from exc
            self._buffer = b""
        return self._sock

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def call(self, method: str, timeout: float | None = None, **params: Any) -> Any:
        sock = self._connect()
        self._next += 1
        request = {"id": self._next, "token": self.token, "method": method, "params": params}
        try:
            sock.settimeout(timeout or self.timeout)
            sock.sendall(json.dumps(request).encode("utf-8") + b"\n")
            while b"\n" not in self._buffer:
                chunk = sock.recv(1 << 20)
                if not chunk:
                    raise HostError("Hylomorph closed the connection")
                self._buffer += chunk
        except OSError as exc:
            self.close()
            raise HostError(f"Lost the connection to Hylomorph: {exc}") from exc
        line, _, self._buffer = self._buffer.partition(b"\n")
        answer = json.loads(line)
        if "error" in answer:
            raise HostError(str(answer["error"]))
        return answer.get("result")
