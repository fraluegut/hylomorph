"""Hylomorph Studio's launcher: a small executable (Windows and Linux)
that carries the application (its wheel) and uv, installs the heavy part
on first run and starts the application.

First run (and after an update, when the wheel it carries changes):
1. A Python 3.12 environment in the app's folder (uv fetches Python if
   the machine has none).
2. Hylomorph with its extras: the AI (torch built for the CUDA of this
   machine's NVIDIA driver, else for the CPU), COLMAP (with CUDA on Linux
   when there is an NVIDIA GPU; on Windows PyPI has only the CPU build),
   Open3D, OpenCV and ffmpeg. A few GB, downloaded once into uv's cache.
A window shows the progress (the console when there is no display).

Then, and on every later run: the application, with the arguments given.

    hylomorph-launcher [args for hylomorph…]
    hylomorph-launcher --reinstall     install again from scratch
    hylomorph-launcher --where         print where it installs

HYLOMORPH_LAUNCHER_CONSOLE=1 installs in the console, with no window.

Only the standard library: it is frozen with PyInstaller.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path

APP = "Hylomorph Studio"
WINDOWS = sys.platform == "win32"
PYTHON = "3.12"


def clean_env(**extra: str) -> dict[str, str]:
    """The environment as it was before PyInstaller set its library path
    (which breaks nvidia-smi, uv's Python and the application's torch)."""
    env = dict(os.environ)
    for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        orig = env.pop(var + "_ORIG", None)
        if orig is not None:
            env[var] = orig
        elif hasattr(sys, "_MEIPASS"):
            env.pop(var, None)
    env.update(extra)
    return env


def bundle_dir() -> Path:
    """Where the wheel and uv are: inside the frozen executable, else
    next to this script (dist/ of a build)."""
    if hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def app_dir() -> Path:
    if WINDOWS:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "Hylomorph"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "hylomorph"


def env_dir() -> Path:
    return app_dir() / "env"


def env_python(gui: bool = False) -> Path:
    if WINDOWS:
        return env_dir() / "Scripts" / ("pythonw.exe" if gui else "python.exe")
    return env_dir() / "bin" / "python"


def wheel() -> Path:
    found = sorted(bundle_dir().glob("hylomorph-*.whl"))
    if not found:
        raise SystemExit(
            f"{APP}: the launcher carries no application (hylomorph-*.whl in {bundle_dir()})"
        )
    return found[-1]


def uv() -> str:
    own = bundle_dir() / ("uv.exe" if WINDOWS else "uv")
    if own.is_file():
        if not WINDOWS:
            own.chmod(0o755)
        return str(own)
    found = shutil.which("uv")
    if not found:
        raise SystemExit(f"{APP}: uv is missing (neither in the launcher nor on the PATH)")
    return found


def driver_cuda() -> tuple[int, int] | None:
    """The CUDA version the NVIDIA driver supports (nvidia-smi), None
    without one. Asked here: uv's own detection misses the GPU under WSL."""
    import re

    smi = shutil.which("nvidia-smi") or (
        "/usr/lib/wsl/lib/nvidia-smi" if Path("/usr/lib/wsl/lib/nvidia-smi").is_file() else None
    )
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
            env=clean_env(),
            creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def nvidia() -> bool:
    return driver_cuda() is not None


#: torch builds, newest first, by the driver's CUDA version they need
#: (cu128 is the one the project is tested with, and covers RTX 50).
TORCH_BACKENDS = (((12, 8), "cu128"), ((12, 6), "cu126"), ((11, 8), "cu118"))


def torch_backend() -> str:
    cuda = driver_cuda()
    if cuda is None:
        return "cpu"
    return next((name for least, name in TORCH_BACKENDS if cuda >= least), "cpu")


def extras() -> list[str]:
    colmap = "colmap-cuda" if (not WINDOWS and nvidia()) else "colmap"
    return ["ai", colmap, "mesh", "vision", "mcp"]


def marker() -> Path:
    return env_dir() / ".hylomorph-installed"


def wanted() -> str:
    """What should be installed: the wheel and its extras."""
    import hashlib

    digest = hashlib.sha256(wheel().read_bytes()).hexdigest()[:16]  # a rebuild of one version too
    return f"{wheel().name} {digest} [{','.join(extras())}] torch-{torch_backend()}"


def installed() -> bool:
    try:
        return env_python().is_file() and marker().read_text(encoding="utf-8").strip() == wanted()
    except OSError:
        return False


def steps() -> list[tuple[str, list[str]]]:
    """(what, command) of the install."""
    # always a clean environment: no builds mixed (CPU and CUDA torch, two
    # COLMAPs); the packages come from uv's cache, so it is quick
    out = [
        (
            f"A Python {PYTHON} environment",
            [uv(), "venv", "--clear", "--python", PYTHON, str(env_dir())],
        )
    ]
    spec = f"{wheel()}[{','.join(extras())}]"
    out.append(
        (
            f"{APP} with the AI, COLMAP and Open3D (a few GB the first time)",
            [
                uv(),
                "pip",
                "install",
                "--python",
                str(env_python()),
                "--torch-backend",
                torch_backend(),
                "--reinstall-package",
                "hylomorph",
                spec,
            ],
        )
    )
    return out


def install(say) -> None:
    """Run the install, each output line to `say`; raise on failure."""
    app_dir().mkdir(parents=True, exist_ok=True)
    log = (app_dir() / "install.log").open("a", encoding="utf-8")
    env = clean_env(
        UV_PYTHON_INSTALL_DIR=str(app_dir() / "python"), UV_NO_PROGRESS="1", PYTHONUTF8="1"
    )
    flags = subprocess.CREATE_NO_WINDOW if WINDOWS else 0
    try:
        marker().unlink(missing_ok=True)
        for what, cmd in steps():
            say(f"▶ {what}…")
            log.write("$ " + " ".join(cmd) + "\n")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=flags,
            )
            for line in proc.stdout:
                line = line.rstrip()
                log.write(line + "\n")
                if line:
                    say("   " + line)
            if proc.wait() != 0:
                raise RuntimeError(
                    f"{what}: failed (exit {proc.returncode}); see {app_dir() / 'install.log'}"
                )
        marker().write_text(wanted(), encoding="utf-8")
        say("✔ Installed.")
    finally:
        log.close()


def this_launcher() -> str:
    """This launcher's path: the application updates it (ui/updates_ui.py)."""
    return str(Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve())


def run_app(args: list[str]) -> int:
    code = "import sys; from hylomorph.cli.main import main; sys.exit(main())"
    env = clean_env(HYLOMORPH_LAUNCHER=this_launcher())
    # the window: no console (pythonw); a command line run keeps one
    gui = WINDOWS and (not args or args[0] not in ("process", "run", "jobs", "-h", "--help"))
    cmd = [str(env_python(gui)), "-c", code, *args]
    if WINDOWS:
        if gui:
            subprocess.Popen(
                cmd, creationflags=subprocess.DETACHED_PROCESS, close_fds=True, env=env
            )
            return 0
        return subprocess.call(cmd, env=env)
    sys.stdout.flush()  # execve drops what is buffered
    sys.stderr.flush()
    os.execve(cmd[0], cmd, env)
    return 0  # not reached


# ------------------------------------------------------------------ window


def install_with_window() -> bool:
    """The install with a window showing it; False if it failed or the
    window was closed. Falls back to the console without a display."""
    try:
        if os.environ.get("HYLOMORPH_LAUNCHER_CONSOLE"):
            raise RuntimeError("asked for the console")
        import tkinter as tk
        from tkinter import scrolledtext

        root = tk.Tk()
    except Exception:  # noqa: BLE001  no Tk, no display
        try:
            install(console)
            return True
        except Exception as e:  # noqa: BLE001
            console(f"✖ {e}")
            return False

    updating = env_python().is_file()  # installed before: a new version
    root.title(f"{APP} — " + ("updating" if updating else "first start"))
    root.geometry("760x420")
    try:
        icon = bundle_dir() / "icon-64.png"
        if icon.is_file():
            root.iconphoto(True, tk.PhotoImage(file=str(icon)))
    except tk.TclError:
        pass
    head = tk.Label(
        root,
        anchor="w",
        justify="left",
        font=("TkDefaultFont", 11),
        text=(
            f"Installing the new version of {APP}: only what changed is downloaded.\n"
            "A minute or two; later starts are quick."
            if updating
            else f"Installing {APP} on this computer: once, a few GB "
            "(the AI, COLMAP, Open3D).\nIt may take a while; later starts are quick."
        ),
    )
    head.pack(fill="x", padx=12, pady=(12, 6))
    text = scrolledtext.ScrolledText(root, height=18, font=("TkFixedFont", 9))
    text.pack(fill="both", expand=True, padx=12)
    status = tk.Label(root, anchor="w", text="Starting…")
    status.pack(fill="x", padx=12, pady=(6, 12))
    lines: queue.Queue = queue.Queue()
    result = {"ok": None}

    def work():
        try:
            install(lines.put)
            result["ok"] = True
        except Exception as e:  # noqa: BLE001
            lines.put(f"✖ {e}")
            result["ok"] = False

    def poll():
        while True:
            try:
                line = lines.get_nowait()
            except queue.Empty:
                break
            text.insert("end", line + "\n")
            text.see("end")
            if line.startswith(("▶", "✔", "✖")):
                status.config(text=line)
        if result["ok"] is True:
            root.after(600, root.destroy)
            return
        if result["ok"] is False:
            status.config(
                text=f"Failed: see {app_dir() / 'install.log'} (close this window)", fg="#a02020"
            )
            return
        root.after(150, poll)

    threading.Thread(target=work, daemon=True).start()
    root.after(150, poll)
    root.mainloop()
    return bool(result["ok"])


def console(line: str) -> None:
    """A line on the console, if there is one (a windowed .exe has none),
    whatever its encoding (a Windows console may not have ▶)."""
    if sys.stdout is None:
        return
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "ascii"
        print(line.encode(enc, "replace").decode(enc), flush=True)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--where"]:
        console(str(app_dir()))
        return 0
    fresh = args[:1] == ["--reinstall"]
    if fresh:
        args = args[1:]
    if (fresh or not installed()) and not install_with_window():
        return 1
    return run_app(args)


if __name__ == "__main__":
    sys.exit(main())
