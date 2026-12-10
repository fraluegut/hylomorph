"""`hylomorph mcp`: Hylomorph as an MCP server on stdio.

Add it to an MCP client (Claude Desktop, Claude Code…) as the command
`hylomorph mcp`. Each tool is a request to a host (see the package's
doc): the open window if the user allows AI control there, else a hidden
Hylomorph started here and stopped when this server ends. With a window
open but not allowing control, the tools say so instead of starting a
second Hylomorph.

Nothing may be printed to stdout here: it carries the MCP messages.
"""

# No `from __future__ import annotations`: the MCP SDK reads the tools'
# annotations, and Image is imported inside build_server.

import atexit
import base64
import os
import subprocess
import sys
import threading
import time
from typing import Any

from hylomorph import __version__
from hylomorph.automation import protocol
from hylomorph.automation.protocol import Client, HostError

INSTRUCTIONS = """\
Hylomorph Studio: photogrammetry, from photos to a textured 3D model, DEM and
orthomosaic. The usual order of steps: align, dense, model, texture, then dem
and ortho. Each step needs the one before it.

Start with `status`. Long work (open_project, run_steps) runs in the
background: follow it with `wait` (which returns once it ends or after its
timeout) and read `log` when a step fails. A step's settings are listed by
`list_steps`; leave them at their defaults unless there is a reason.
When `mode` is "window", the user sees everything you do in their window.
"""

_link: dict[str, Any] = {"client": None, "child": None}
_lock = threading.Lock()  # one request at a time on the link


def _start_hidden_host() -> dict:
    """A Hylomorph without a window, ended with this server."""
    log = protocol.STATE_DIR / "mcp_host.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    out = log.open("ab")
    child = subprocess.Popen(
        [sys.executable, "-m", "hylomorph.cli.main", "serve", "--parent", str(os.getpid())],
        stdin=subprocess.DEVNULL,
        stdout=out,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    _link["child"] = child
    atexit.register(_stop_hidden_host)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        info = protocol.read_host()
        if info is not None and int(info.get("pid", 0)) == child.pid:
            return info
        if child.poll() is not None:
            raise HostError(f"Hylomorph could not start without a window: see {log}")
        time.sleep(0.3)
    raise HostError(f"Hylomorph took too long to start: see {log}")


def _stop_hidden_host() -> None:
    child = _link.get("child")
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(10)
        except subprocess.TimeoutExpired:
            child.kill()


def client() -> Client:
    """The link to a host, made on first use and again if it was lost."""
    current = _link["client"]
    if current is not None:
        try:
            current.call("hello", timeout=5)
            return current
        except HostError:
            current.close()
            _link["client"] = None
    info = protocol.read_host()
    if info is None:
        if protocol.window_open():
            raise HostError(
                "Hylomorph is open but does not allow AI control: ask the user to turn on "
                "AI > Allow AI Control in the window"
            )
        info = _start_hidden_host()
    link = Client(int(info["port"]), str(info["token"]))
    link.call("hello", timeout=10)
    _link["client"] = link
    return link


def call(method: str, timeout: float | None = None, **params: Any) -> Any:
    with _lock:
        return client().call(method, timeout=timeout, **params)


async def acall(method: str, timeout: float | None = None, **params: Any) -> Any:
    """`call` off the server's event loop (a request may take a while)."""
    import anyio
    from mcp.server.mcpserver.exceptions import ToolError

    try:
        return await anyio.to_thread.run_sync(lambda: call(method, timeout=timeout, **params))
    except HostError as exc:  # the model reads why (an unexpected error would be hidden)
        raise ToolError(str(exc)) from exc


def build_server():
    import anyio
    from mcp.server.mcpserver import Image, MCPServer

    server = MCPServer(
        "Hylomorph Studio", version=__version__, instructions=INSTRUCTIONS, log_level="WARNING"
    )

    @server.tool()
    async def status() -> dict:
        """The project (chunks, photos, what is built, quality figures), what is
        running and its progress, the result of the last steps run, and the
        machine's free memory. `mode` is "window" when the user's window is
        being driven, "headless" for a Hylomorph without a window."""
        return await acall("status")

    @server.tool()
    async def new_project(name: str = "Untitled Project", path: str | None = None) -> dict:
        """Start an empty project; with `path` (a .hyl file) it is saved there at
        once, so results are kept in its _data folder. In the window, the user
        is asked first if the current project has unsaved changes."""
        return await acall("new_project", name=name, path=path, timeout=600)

    @server.tool()
    async def open_project(path: str) -> dict:
        """Open a saved project (.hyl). Loads in the background: call `wait`."""
        return await acall("open_project", path=path, timeout=600)

    @server.tool()
    async def save_project(path: str | None = None) -> dict:
        """Save the project, or save it as `path` (.hyl)."""
        return await acall("save_project", path=path, timeout=600)

    @server.tool()
    async def add_photos(paths: list[str]) -> dict:
        """Add photos to the active chunk: files, or folders searched
        recursively for JPEG, PNG, TIFF, BMP and WebP."""
        return await acall("add_photos", paths=paths, timeout=600)

    @server.tool()
    async def list_steps() -> dict:
        """Every processing step: its short name (align, dense, model, texture,
        dem, ortho…), what it does, its settings with defaults and choices."""
        return await acall("list_steps")

    @server.tool()
    async def run_steps(
        steps: list[str], settings: dict[str, dict[str, Any]] | None = None, save: bool = True
    ) -> dict:
        """Run steps in order on every chunk, in the background, e.g.
        steps=["align", "dense", "model", "texture"] and
        settings={"dense": {"quality": "Medium"}}. A saved project is saved at
        the end when `save`. Follow it with `wait`."""
        return await acall("run_steps", steps=steps, settings=settings or {}, save=save)

    @server.tool()
    async def wait(timeout_s: float = 60) -> dict:
        """Wait until nothing is running (or `timeout_s`, at most 600), then
        return `status` with the last Console lines. Call again while
        `busy` is still true."""
        deadline = time.monotonic() + max(1.0, min(float(timeout_s), 600.0))
        state = await acall("status")
        while state.get("busy") and time.monotonic() < deadline:
            await anyio.sleep(2.0)
            state = await acall("status")
        state["log_tail"] = await acall("log", lines=15)
        return state

    @server.tool()
    async def cancel() -> dict:
        """Cancel what is running; the project goes back to how it was before."""
        return await acall("cancel")

    @server.tool()
    async def log(lines: int = 80) -> list[str]:
        """The last lines of the Console: what each stage did, and the full
        traceback when one failed."""
        return await acall("log", lines=lines)

    @server.tool()
    async def screenshot(view: str | None = None, width: int = 1024) -> Image:
        """A picture of the 3D view (window mode only). `view`: front, right,
        top, back, left, bottom or perspective; none keeps the current one."""
        result = await acall("screenshot", view=view, width=width, timeout=60)
        return Image(data=base64.b64decode(result["png_base64"]), format="png")

    return server


def main() -> int:
    try:
        server = build_server()
    except ImportError:
        print("hylomorph mcp needs the MCP package: pip install 'hylomorph[mcp]'", file=sys.stderr)
        return 2
    server.run("stdio")
    return 0
