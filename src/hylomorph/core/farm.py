"""Sending a batch to a render farm, as Meshroom submits to Deadline or
Tractor: the farm runs the command line (`hylomorph run project.hyl
--batch jobs.json`) on one of its machines, which needs Hylomorph
installed and the project's folder at the same path (a shared drive).

Written into a folder next to the project:

- `jobs.json` — the batch (the same file Batch Process saves);
- **Deadline**: `job_info.job` and `plugin_info.job` for Deadline's
  CommandLine plugin, submitted with `deadlinecommand` when it is on the
  PATH;
- **SLURM**: `submit.sbatch` (GPU, time limit), submitted with `sbatch`
  when it is on the PATH;
- **Shell**: `run.sh` / `run.bat`, for any other queue or a remote
  machine.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from hylomorph.core import batch

FARMS = ("Deadline", "SLURM", "Shell script")


@dataclass
class FarmSettings:
    farm: str = "Deadline"
    name: str = "Hylomorph"
    pool: str = ""  # Deadline pool / SLURM partition
    priority: int = 50
    gpus: int = 1
    hours: int = 12  # time limit (SLURM)
    #: The command on the farm machines; empty: this machine's.
    executable: str = ""
    submit: bool = True


@dataclass
class FarmJob:
    folder: Path
    files: list[Path]
    command: list[str]
    submitted: bool
    output: str


def executable() -> list[str]:
    """How this machine starts Hylomorph's command line."""
    found = shutil.which("hylomorph")
    return [found] if found else [sys.executable, "-m", "hylomorph.cli.main"]


def command(project: Path, jobs_file: Path, results: Path, settings: FarmSettings) -> list[str]:
    exe = shlex.split(settings.executable) if settings.executable else executable()
    return [*exe, "run", str(project), "--batch", str(jobs_file), "--json", str(results), "-q"]


def prepare(
    project: Path, jobs: list[batch.BatchJob], settings: FarmSettings, folder: Path | None = None
) -> FarmJob:
    """Write the batch and the farm's files; submit when the farm's
    command is available and `settings.submit` asks for it."""
    project = Path(project).resolve()
    folder = Path(folder or project.parent / f"{project.stem}_farm").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    jobs_file = folder / "jobs.json"
    batch.save_jobs(jobs_file, jobs)
    results = folder / "results.json"
    cmd = command(project, jobs_file, results, settings)
    files = [jobs_file]
    submit_cmd: list[str] | None = None
    if settings.farm == "Deadline":
        job_info = folder / "job_info.job"
        plugin_info = folder / "plugin_info.job"
        lines = [
            "Plugin=CommandLine",
            f"Name={settings.name}",
            f"Priority={settings.priority}",
            f"OutputDirectory0={project.parent}",
            "MachineLimit=1",
        ]
        if settings.pool:
            lines.append(f"Pool={settings.pool}")
        job_info.write_text("\n".join(lines) + "\n")
        plugin_info.write_text(
            f"Executable={cmd[0]}\nArguments={subprocess.list2cmdline(cmd[1:])}\n"
            "Shell=default\nShellExecute=False\nStartupDirectory=\n"
        )
        files += [job_info, plugin_info]
        tool = shutil.which("deadlinecommand")
        submit_cmd = [tool, str(job_info), str(plugin_info)] if tool else None
    elif settings.farm == "SLURM":
        script = folder / "submit.sbatch"
        directives = [
            f"#SBATCH --job-name={settings.name}",
            f"#SBATCH --time={settings.hours}:00:00",
            f"#SBATCH --output={folder}/slurm-%j.log",
        ]
        if settings.gpus:
            directives.append(f"#SBATCH --gres=gpu:{settings.gpus}")
        if settings.pool:
            directives.append(f"#SBATCH --partition={settings.pool}")
        script.write_text(
            "#!/bin/bash\n"
            + "\n".join(directives)
            + "\n\nexport QT_QPA_PLATFORM=offscreen\n"
            + shlex.join(cmd)
            + "\n"
        )
        script.chmod(0o755)
        files.append(script)
        tool = shutil.which("sbatch")
        submit_cmd = [tool, str(script)] if tool else None
    else:
        sh = folder / "run.sh"
        sh.write_text("#!/bin/sh\nexport QT_QPA_PLATFORM=offscreen\n" + shlex.join(cmd) + "\n")
        sh.chmod(0o755)
        bat = folder / "run.bat"
        bat.write_text(
            "@echo off\r\nset QT_QPA_PLATFORM=offscreen\r\n" + subprocess.list2cmdline(cmd) + "\r\n"
        )
        files += [sh, bat]
    submitted, output = False, ""
    if settings.submit and submit_cmd is not None:
        done = subprocess.run(submit_cmd, check=False, capture_output=True, text=True, timeout=120)
        submitted = done.returncode == 0
        output = (done.stdout + done.stderr).strip()
    elif settings.submit and settings.farm != "Shell script":
        output = (
            f"{'deadlinecommand' if settings.farm == 'Deadline' else 'sbatch'} is not on this machine's PATH: "
            "submit the files from a machine that has it."
        )
    return FarmJob(folder, files, cmd, submitted, output)
