"""Hylomorph driven through MCP: the host in the window, the link, and the
MCP server end to end (a real `hylomorph mcp` over stdio, which starts a
Hylomorph without a window)."""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
from pathlib import Path

import pytest

from hylomorph.automation import host as H
from hylomorph.automation import protocol
from hylomorph.automation.protocol import Client, HostError


def _sample_dir() -> Path:
    from hylomorph.ui.main_window import sample_photo_paths

    paths = sample_photo_paths()
    if not paths:
        pytest.skip("no bundled sample photos")
    return Path(paths[0]).parent


@pytest.fixture
def hosted(qtbot, tmp_path: Path):
    """A window with a host, and `ask(method, **params)` from another thread
    (the client blocks; the window must keep answering)."""
    from hylomorph.ui.main_window import MainWindow

    window = MainWindow(sample_project=False)
    qtbot.addWidget(window)
    window.headless = True
    host = H.Host(window, mode="headless", host_file=tmp_path / "automation.json")
    host.start()
    info = protocol.read_host(tmp_path / "automation.json")
    client = Client(int(info["port"]), str(info["token"]))

    def ask(method: str, token: str | None = None, **params):
        box: dict = {}

        def run() -> None:
            try:
                if token is not None:
                    client.token = token
                box["result"] = client.call(method, **params)
            except Exception as exc:  # noqa: BLE001
                box["error"] = exc
            finally:
                client.token = str(info["token"])

        thread = threading.Thread(target=run)
        thread.start()
        qtbot.waitUntil(lambda: not thread.is_alive(), timeout=60_000)
        if "error" in box:
            raise box["error"]
        return box["result"]

    yield window, host, ask
    client.close()
    host.stop()


def test_host_file_is_private_and_removed(hosted, tmp_path: Path) -> None:
    _window, host, _ask = hosted
    path = tmp_path / "automation.json"
    info = json.loads(path.read_text())
    assert info["port"] == host.port and info["pid"] == os.getpid() and info["mode"] == "headless"
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    host.stop()
    assert not path.exists()


def test_a_wrong_token_or_method_is_refused(hosted) -> None:
    _window, _host, ask = hosted
    with pytest.raises(HostError, match="Wrong token"):
        ask("status", token="guess")
    assert ask("hello")["mode"] == "headless"


def test_project_photos_steps_and_log(hosted, tmp_path: Path) -> None:
    _window, _host, ask = hosted
    state = ask("status")
    assert state["busy"] is False and state["project"]["chunks"][0]["photos"] == 0
    assert state["memory"]["total_gb"] > 0

    project = ask("new_project", name="Site", path=str(tmp_path / "site"))
    assert project["path"] == str((tmp_path / "site.hyl").resolve())
    assert (tmp_path / "site.hyl").is_file()

    added = ask("add_photos", paths=[str(_sample_dir())])
    assert added["added"] > 0 and added["photos_in_chunk"] == added["added"]
    with pytest.raises(HostError, match="Not found"):
        ask("add_photos", paths=[str(tmp_path / "missing")])

    steps = ask("list_steps")
    assert steps["Align Photos"]["short"] == "align"
    assert "quality" in steps["Build Dense Cloud"]["settings"]

    with pytest.raises(HostError, match="Unknown step"):
        ask("run_steps", steps=["fly"])
    with pytest.raises(HostError, match="has no setting"):
        ask("run_steps", steps=["dense"], settings={"dense": {"colour": 1}})

    started = ask("run_steps", steps=["save project"], save=False)
    assert started["started"][0]["step"] == "Save Project"
    ask_until_idle(ask)
    state = ask("status")
    assert state["last_batch"] and state["last_batch"][0]["status"] == "done"
    assert not state["project"]["unsaved_changes"]
    assert any("Save Project" in line for line in ask("log", lines=50))
    with pytest.raises(HostError, match="need the Hylomorph window"):
        ask("screenshot")


def ask_until_idle(ask) -> None:
    import time

    deadline = time.monotonic() + 60
    while ask("status")["busy"]:
        assert time.monotonic() < deadline


def test_jobs_for_checks_names_and_values() -> None:
    jobs = H.jobs_for(["align", "Build Dense Cloud"], {"dense": {"quality": "Low"}}, save=True)
    assert [j.kind for j in jobs] == ["Align Photos", "Build Dense Cloud", "Save Project"]
    assert jobs[1].values["quality"] == "Low"
    with pytest.raises(ValueError, match="must be one of"):
        H.jobs_for(["dense"], {"dense": {"quality": "Astonishing"}}, save=False)
    with pytest.raises(ValueError, match="not among the steps"):
        H.jobs_for(["align"], {"dense": {"quality": "Low"}}, save=False)


def test_window_control_is_off_until_allowed(qtbot, tmp_path: Path, monkeypatch) -> None:
    from hylomorph.ui.main_window import MainWindow

    monkeypatch.setattr(protocol, "HOST_FILE", tmp_path / "automation.json")
    window = MainWindow(sample_project=False)
    qtbot.addWidget(window)
    assert not window.act_ai_control.isChecked() and protocol.read_host() is None
    window.act_ai_control.setChecked(True)
    info = protocol.read_host()
    assert info is not None and info["mode"] == "window"
    assert window._ai_label.text() == "AI control on"
    window.act_ai_control.setChecked(False)
    assert protocol.read_host() is None and not window._ai_label.isVisible()


# -- the MCP server, end to end -------------------------------------------


def _env(home: Path) -> dict:
    env = dict(os.environ)
    env["HOME"] = str(home)  # its own state folder (host file, window marker)
    env["USERPROFILE"] = str(home)
    env["QT_QPA_PLATFORM"] = "offscreen"
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _structured(result) -> dict:
    assert not result.is_error, result.content
    if result.structured_content is not None:
        data = result.structured_content
        return data.get("result", data) if isinstance(data, dict) else data
    return json.loads(result.content[0].text)


def test_mcp_server_drives_a_hylomorph_without_a_window(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client as MCPClient
    from mcp import StdioServerParameters

    home = tmp_path / "home"
    home.mkdir()
    photos = _sample_dir()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hylomorph.cli.main", "mcp"],
        env=_env(home),
    )

    async def session() -> dict:
        out: dict = {}
        async with MCPClient(params, read_timeout_seconds=180) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            out["tools"] = tools
            out["status"] = _structured(await client.call_tool("status", {}))
            await client.call_tool(
                "new_project", {"name": "Site", "path": str(tmp_path / "site.hyl")}
            )
            out["added"] = _structured(
                await client.call_tool("add_photos", {"paths": [str(photos)]})
            )
            await client.call_tool("run_steps", {"steps": ["save project"], "save": False})
            out["waited"] = _structured(await client.call_tool("wait", {"timeout_s": 60}))
            bad = await client.call_tool("run_steps", {"steps": ["fly"]})
            out["bad"] = (bad.is_error, bad.content[0].text)
        return out

    out = anyio.run(session)
    assert {"status", "run_steps", "wait", "screenshot", "log"} <= out["tools"]
    assert out["status"]["mode"] == "headless"
    assert out["added"]["added"] > 0
    assert out["waited"]["busy"] is False and out["waited"]["last_batch"][0]["status"] == "done"
    assert out["bad"][0] and "Unknown step" in out["bad"][1]
    assert (tmp_path / "site.hyl").is_file()
    # The hidden Hylomorph ended with the server.
    import time

    deadline = time.monotonic() + 15
    while protocol.read_host(home / ".local/state/hylomorph/automation.json") is not None:
        assert time.monotonic() < deadline, "the hidden host outlived the MCP server"
        time.sleep(0.3)


def test_mcp_server_asks_for_an_open_window_s_permission(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client as MCPClient
    from mcp import StdioServerParameters

    home = tmp_path / "home"
    marker = home / ".local/state/hylomorph/window.pid"
    marker.parent.mkdir(parents=True)
    marker.write_text(str(os.getpid()))  # "a window is open": this test process
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "hylomorph.cli.main", "mcp"], env=_env(home)
    )

    async def session():
        async with MCPClient(params, read_timeout_seconds=60) as client:
            return await client.call_tool("status", {})

    result = anyio.run(session)
    assert result.is_error and "Allow AI Control" in result.content[0].text
