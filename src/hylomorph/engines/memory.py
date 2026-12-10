"""How much memory the machine has free, and what to do when it runs short.

A stage that runs out of memory should go slower, not fail: it sizes its
blocks from the memory free now (`budget`), waits for memory to come back
before a large step (`wait_for_memory`), and redoes a block in smaller
pieces when an allocation fails (`is_out_of_memory`).

The figures are the system's (Linux /proc/meminfo, psutil elsewhere):
"available" counts what the kernel can hand out without swapping, cache
included, which is what a new allocation can really get.
"""

from __future__ import annotations

import errno
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hylomorph.engines.cancel import CancelToken, check

GB = 1024**3
MB = 1024**2

#: Below this fraction of the total free, or below SATURATED_BYTES, the
#: machine is saturated: warn, and heavy steps wait.
SATURATED_FRACTION = 0.10
SATURATED_BYTES = int(1.5 * GB)
#: Memory counts as back once this much is free (hysteresis, so a wait
#: does not end and start again around one value).
RECOVERED_FRACTION = 0.20
RECOVERED_BYTES = 3 * GB


@dataclass(frozen=True)
class Memory:
    total: int
    available: int
    swap_total: int = 0
    swap_free: int = 0

    @property
    def used_fraction(self) -> float:
        return 1.0 - self.available / max(self.total, 1)

    @property
    def saturated(self) -> bool:
        return self.available < SATURATED_BYTES or self.available < SATURATED_FRACTION * self.total

    @property
    def recovered(self) -> bool:
        return (
            self.available >= min(RECOVERED_BYTES, 0.5 * self.total)
            and self.available >= RECOVERED_FRACTION * self.total
        )

    def describe(self) -> str:
        return (
            f"{self.available / GB:.1f} GB free of {self.total / GB:.1f} GB "
            f"({self.used_fraction:.0%} in use)"
        )


def _meminfo(path: Path = Path("/proc/meminfo")) -> dict[str, int] | None:
    try:
        text = path.read_text(encoding="ascii")
    except OSError:
        return None
    out: dict[str, int] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            out[name] = int(parts[0]) * (1024 if len(parts) > 1 and parts[1] == "kB" else 1)
    return out


def read(meminfo: Path = Path("/proc/meminfo")) -> Memory | None:
    """The machine's memory now, or None when it cannot be read."""
    info = _meminfo(meminfo)
    if info and "MemTotal" in info:
        available = info.get("MemAvailable")
        if available is None:  # kernels before 3.14
            available = info.get("MemFree", 0) + info.get("Cached", 0)
        return Memory(
            info["MemTotal"], available, info.get("SwapTotal", 0), info.get("SwapFree", 0)
        )
    try:
        import psutil
    except ImportError:
        return None
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    return Memory(int(vm.total), int(vm.available), int(sw.total), int(sw.free))


def budget(fraction: float = 0.5, floor: int = 256 * MB, ceiling: int = 8 * GB) -> int:
    """Bytes a step may use now: a share of what is free, within limits."""
    mem = read()
    if mem is None:
        return min(max(2 * GB, floor), ceiling)
    return int(min(max(mem.available * fraction, floor), ceiling))


def is_out_of_memory(exc: BaseException) -> bool:
    """An allocation that failed: numpy's MemoryError or the kernel's ENOMEM."""
    if isinstance(exc, MemoryError):
        return True
    return isinstance(exc, OSError) and exc.errno == errno.ENOMEM


def wait_for_memory(
    need: int,
    say: Callable[[str], None] | None = None,
    cancel_token: CancelToken | None = None,
    poll: float = 2.0,
    patience: float = 1800.0,
) -> bool:
    """Wait until `need` bytes are free (and the machine is not saturated),
    saying so once; True if memory came back, False after `patience`
    seconds (the caller then goes on with smaller steps)."""
    mem = read()
    if mem is None or (mem.available >= need and not mem.saturated):
        return True
    if say is not None:
        say(
            f"Waiting for free memory: {mem.describe()}, this step needs {need / GB:.1f} GB. "
            "Closing other programs helps."
        )
    deadline = time.monotonic() + patience
    while time.monotonic() < deadline:
        check(cancel_token)
        time.sleep(poll)
        mem = read()
        if mem is None or (mem.available >= need and not mem.saturated):
            if say is not None:
                say(f"Memory is back ({mem.describe() if mem else 'unknown'}): going on")
            return True
    return False
