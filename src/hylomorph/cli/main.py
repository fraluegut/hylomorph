"""Hylomorph entry point: the window, or processing from the command line.

    hylomorph                                  the application
    hylomorph process PHOTOS… -o out.hyl       a new project from photos (files or
                                               folders), processed without a window
    hylomorph run project.hyl --batch jobs.json   a saved batch on a saved project
    hylomorph jobs                             the job kinds and their settings
    hylomorph mcp                              an MCP server (stdio) for AI models
    hylomorph serve                            no window, driven by `hylomorph mcp`

The command line runs the same stages as Workflow > Batch Process (the
same code, with the window hidden), so a project made here opens in the
application with everything in it. Exit status: 0 when every step was
done, 1 when one failed, 2 for a wrong command.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from hylomorph import __version__

#: Short names for --steps -> batch job kinds.
STEPS = {
    "align": "Align Photos",
    "dense": "Build Dense Cloud",
    "model": "Build Model",
    "clean": "Clean Model",
    "refine": "Refine Mesh",
    "texture": "Build Texture",
    "dem": "Build DEM",
    "ortho": "Build Orthomosaic",
    "precision": "Analyse Precision",
    "cameras": "Export Cameras",
    "splats": "Build Gaussian Splats",
    "enhance": "Enhance Photos",
}
DEFAULT_STEPS = "align,dense,model,texture"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


#: The window's log: messages, warnings and the traceback of a crash,
#: so a window that vanished can be explained afterwards.
SESSION_LOG = Path.home() / ".local" / "state" / "hylomorph" / "session.log"


def _log_session() -> None:
    """Messages (INFO and up) to SESSION_LOG, and a crash's traceback,
    Python's or a native one (faulthandler), to the same file. The file
    holds the last session; the one before is kept as session.log.1."""
    import faulthandler
    import logging

    SESSION_LOG.parent.mkdir(parents=True, exist_ok=True)
    if SESSION_LOG.exists():
        SESSION_LOG.replace(SESSION_LOG.with_suffix(".log.1"))
    stream = SESSION_LOG.open("a", encoding="utf-8", buffering=1)
    faulthandler.enable(stream, all_threads=True)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    terminal = logging.StreamHandler()  # warnings still reach the terminal, as before
    terminal.setLevel(logging.WARNING)
    root.addHandler(terminal)
    if root.level > logging.INFO or root.level == logging.NOTSET:
        root.setLevel(logging.INFO)
    previous = sys.excepthook

    def log_uncaught(kind, value, trace) -> None:
        logging.getLogger("hylomorph").critical("Uncaught exception", exc_info=(kind, value, trace))
        previous(kind, value, trace)

    sys.excepthook = log_uncaught
    logging.getLogger("hylomorph").info("Hylomorph Studio %s started", __version__)


def gui() -> int:
    from PySide6.QtWidgets import QApplication

    from hylomorph.ui import first_run, i18n
    from hylomorph.ui.branding import app_icon
    from hylomorph.ui.theme import STYLESHEET

    _log_session()
    app = QApplication(sys.argv)
    app.setApplicationName("Hylomorph Studio")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName("hylomorph")  # the launcher entry (and its icon) on Linux
    app.setWindowIcon(app_icon())
    app.setStyleSheet(STYLESHEET)

    first_run.run_if_needed(app)  # language, theme, updates: once
    i18n.install(app)
    from hylomorph.ui.main_window import (
        MainWindow,  # after the language: its texts are read as it is built
    )

    window = MainWindow()
    window.show()
    _mark_window_open(app, window)
    if first_run.check_at_start():
        window.check_for_updates(quiet=True)

    return app.exec()


def _mark_window_open(app, window) -> None:
    """While the window is open, `hylomorph mcp` finds it (and asks for its
    permission) instead of starting a Hylomorph without a window."""
    from hylomorph.automation import protocol

    try:
        protocol.write_private(protocol.WINDOW_FILE, str(os.getpid()))
    except OSError:
        return

    def closing() -> None:
        host = getattr(window, "_ai_host", None)
        if host is not None:
            host.stop()
        try:
            if protocol.WINDOW_FILE.read_text().strip() == str(os.getpid()):
                protocol.WINDOW_FILE.unlink()
        except OSError:
            pass

    app.aboutToQuit.connect(closing)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hylomorph", description="Hylomorph Studio: photogrammetry."
    )
    parser.add_argument("--version", action="version", version=f"Hylomorph Studio {__version__}")
    sub = parser.add_subparsers(dest="command")

    process = sub.add_parser("process", help="new project from photos, processed without a window")
    process.add_argument(
        "photos",
        nargs="+",
        type=Path,
        help="photo files, folders (searched recursively) or videos (keyframes are taken)",
    )
    process.add_argument(
        "--video-frames", type=int, default=150, help="keyframes per video (default 150)"
    )
    process.add_argument(
        "--focal35", type=float, default=0.0, help="the video's focal length in 35 mm terms"
    )
    process.add_argument(
        "-o", "--output", type=Path, required=True, help="the project file to write (.hyl)"
    )
    process.add_argument(
        "--steps",
        default=DEFAULT_STEPS,
        help=f"comma-separated, in order: {', '.join(STEPS)} (default: {DEFAULT_STEPS})",
    )
    process.add_argument(
        "--batch", type=Path, help="a batch file saved from Batch Process (instead of --steps)"
    )
    process.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="STEP.SETTING=VALUE",
        help="a setting, e.g. align.accuracy=Medium or dense.quality=Low (repeatable)",
    )
    _common(process)

    run = sub.add_parser("run", help="run a batch on a saved project")
    run.add_argument("project", type=Path)
    run.add_argument("--batch", type=Path)
    run.add_argument(
        "--steps", help=f"instead of --batch: comma-separated, from {', '.join(STEPS)}"
    )
    run.add_argument("--set", action="append", default=[], metavar="STEP.SETTING=VALUE")
    _common(run)

    sub.add_parser("jobs", help="list the job kinds and their settings")
    sub.add_parser("mcp", help="an MCP server on stdio, for AI models (Claude and others)")
    serve = sub.add_parser("serve", help="Hylomorph without a window, driven by `hylomorph mcp`")
    serve.add_argument("--parent", type=int, default=0, help="end when this process ends")
    return parser


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", type=Path, help="write the results as JSON to this file")
    parser.add_argument("-q", "--quiet", action="store_true", help="only the summary")
    parser.add_argument("--native-log", action="store_true", help="also COLMAP's own log lines")


def _photos(
    paths: list[Path], frames_dir: Path | None = None, frames: int = 150, focal35: float = 0.0
) -> list[Path]:
    from hylomorph.reconstruction import video

    found: list[Path] = []
    for path in paths:
        if path.is_file() and path.suffix.lower() in video.VIDEO_SUFFIXES:
            folder = (frames_dir or path.parent) / f"{path.stem}_frames"
            found.extend(
                video.extract_keyframes(
                    path,
                    folder,
                    video.VideoSettings(max_frames=frames, focal_35mm=focal35),
                    progress=lambda m: print(m, flush=True),
                )
            )
        elif path.is_dir():
            found.extend(
                sorted(
                    p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
                )
            )
        elif path.is_file():
            found.append(path)
        else:
            raise SystemExit(f"hylomorph: no such file or folder: {path}")
    return found


def _value(text: str, current):
    if isinstance(current, bool):
        return text.lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(text)
    if isinstance(current, float):
        return float(text)
    return text


def jobs_from(
    steps: str | None, batch_file: Path | None, settings: list[str], save: bool = True
) -> list:
    """The batch jobs for the command line: from a batch file or a list of
    steps, with settings given as STEP.SETTING=VALUE."""
    from hylomorph.core import batch, plugins

    # Custom nodes by name too: "thin-dense-cloud" for "Thin Dense Cloud".
    known = STEPS | {name.lower().replace(" ", "-"): name for name in plugins.PLUGINS}
    if batch_file is not None:
        jobs = batch.load_jobs(batch_file)
    else:
        names = [s.strip().lower() for s in (steps or DEFAULT_STEPS).split(",") if s.strip()]
        unknown = [n for n in names if n not in known]
        if unknown:
            raise SystemExit(
                f"hylomorph: unknown step(s): {', '.join(unknown)} (known: {', '.join(known)})"
            )
        jobs = [batch.BatchJob(known[n]) for n in names]
    for item in settings:
        key, sep, text = item.partition("=")
        step, dot, name = key.partition(".")
        kind = known.get(step.lower(), step)
        targets = [j for j in jobs if j.kind == kind]
        if not sep or not dot or not targets:
            raise SystemExit(
                f"hylomorph: --set {item}: expected STEP.SETTING=VALUE for a step being run"
            )
        for job in targets:
            if name not in job.values:
                raise SystemExit(
                    f"hylomorph: {kind} has no setting '{name}' (it has: {', '.join(job.values)})"
                )
            allowed = batch.JOB_TYPES[kind].choices.get(name)
            value = _value(text, job.values[name])
            if allowed and value not in allowed:
                raise SystemExit(
                    f"hylomorph: {kind}.{name} must be one of: {', '.join(map(str, allowed))}"
                )
            job.values[name] = value
    if save and not any(j.kind == "Save Project" for j in jobs):
        jobs.append(batch.BatchJob("Save Project"))
    return jobs


def _plugins() -> None:
    from hylomorph.core import plugins

    for path, error in plugins.load_once():
        if error:
            print(f"Plugin {path} not loaded: {error}", file=sys.stderr)


def _list_jobs() -> int:
    from hylomorph.core import batch

    _plugins()

    reverse = {v: k for k, v in STEPS.items()}
    for kind, job_type in batch.JOB_TYPES.items():
        short = f" ({reverse[kind]})" if kind in reverse else ""
        print(f"{kind}{short}: {job_type.help}")
        for name, value in batch.default_values(kind).items():
            choices = job_type.choices.get(name)
            print(
                f"    {name} = {value!r}"
                + (f"  [{', '.join(map(str, choices))}]" if choices else "")
            )
    return 0


def headless(args: argparse.Namespace) -> int:
    """Run the batch with the window hidden; print progress; exit status
    from the results."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from hylomorph.core.project import Project
    from hylomorph.ui.main_window import MainWindow

    _plugins()
    jobs = jobs_from(args.steps, args.batch, args.set)
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("Hylomorph Studio")
    window = MainWindow(sample_project=False)
    window.headless = True

    def echo(original):
        def append(line: str, kind: str) -> None:
            original(line, kind)
            if kind == "native" and not args.native_log:
                return
            if not args.quiet or kind == "stage" and line.startswith(("✓", "✗", "—")):
                print(line, flush=True)

        return append

    window.console_panel._append = echo(window.console_panel._append)
    restore = None
    if args.quiet:  # COLMAP writes to the process's stdout itself: send that to the null device
        sys.stdout.flush()
        keep, python_stdout = os.dup(1), sys.stdout
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        os.close(null)
        sys.stdout = os.fdopen(os.dup(keep), "w", buffering=1)

        def restore() -> None:
            sys.stdout.flush()
            sys.stdout.close()
            os.dup2(keep, 1)
            os.close(keep)
            sys.stdout = python_stdout

    outcome: dict = {"status": 1, "results": []}

    def finished(results: list) -> None:
        outcome["results"] = results
        outcome["status"] = 0 if results and all(r[2] == "done" for r in results) else 1
        app.quit()

    window.batch_finished.connect(finished)

    if args.command == "process":
        output = args.output if args.output.suffix == ".hyl" else args.output.with_suffix(".hyl")
        photos = _photos(
            args.photos,
            output.parent / f"{output.stem}_data" / "video",
            args.video_frames,
            args.focal35,
        )
        if not photos:
            raise SystemExit("hylomorph: no photos found")
        project = Project.new(output.stem)
        added = project.active_chunk.add_photos(photos)
        print(f"{len(added)} photo(s) in a new project {output}", flush=True)
        project.save_as(output)
        project.history.reset("New project", project.snapshot())
        window.project = project
        window._refresh_all()
        QTimer.singleShot(0, lambda: window._start_batch(jobs, "Command line"))
    else:

        def opened(ok: bool) -> None:
            if not ok:
                print(f"hylomorph: could not open {args.project}", file=sys.stderr)
                app.exit(1)
                return
            window._start_batch(jobs, "Command line")

        window.project_opened.connect(opened)
        QTimer.singleShot(0, lambda: window._open_project_path(args.project.resolve()))

    try:
        code = app.exec()
    finally:
        if restore is not None:
            restore()
    if code and not outcome["results"]:
        return code
    chunk = window.project.active_chunk if window.project else None
    summary = {
        "version": __version__,
        "project": str(window.project.manifest_path)
        if window.project and window.project.manifest_path
        else None,
        "steps": [
            {"chunk": c, "job": k, "status": s, "note": n} for c, k, s, n in outcome["results"]
        ],
        "outputs": {
            "sparse_model": chunk.sparse_model_dir if chunk else None,
            "dense_cloud": chunk.dense_cloud_path if chunk else None,
            "model": chunk.mesh_path if chunk else None,
            "texture": chunk.texture_dir if chunk else None,
        },
    }
    for name, path in summary["outputs"].items():
        if path:
            print(f"{name}: {path}")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1))
    window.close()
    return outcome["status"]


def serve(parent: int = 0) -> int:
    """A hidden window under AI control (see hylomorph.automation), ended
    when `parent` (the MCP server) ends."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from hylomorph.automation import protocol
    from hylomorph.automation.host import Host
    from hylomorph.ui.main_window import MainWindow

    _plugins()
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("Hylomorph Studio")
    window = MainWindow(sample_project=False)
    window.headless = True
    host = Host(window, mode="headless")
    host.start()
    print(f"Hylomorph {__version__} serving on 127.0.0.1:{host.port}", flush=True)
    watch = QTimer()
    watch.setInterval(2000)
    watch.timeout.connect(lambda: parent and not protocol.process_alive(parent) and app.quit())
    watch.start()
    try:
        return app.exec()
    finally:
        host.stop()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return gui()
    args = _parser().parse_args(argv)
    if args.command is None:
        return gui()
    if args.command == "jobs":
        return _list_jobs()
    if args.command == "mcp":
        from hylomorph.automation import mcp_server

        return mcp_server.main()
    if args.command == "serve":
        return serve(args.parent)
    if args.command == "run" and args.batch is None and args.steps is None:
        raise SystemExit("hylomorph run: give --batch or --steps")
    return headless(args)


if __name__ == "__main__":
    raise SystemExit(main())
