"""Screen logging with user-timezone timestamps, and the per-run scalar log."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TextIO


def user_timestamp() -> str:
    """Return the current local timestamp for screen logs."""
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def format_screen_message(
    component: str,
    message: str,
    *,
    level: str = "INFO",
    elapsed: float | None = None,
    rank: int | None = None,
) -> str:
    """Format one screen-log line.

    Parameters
    ----------
    component : str
        Component name shown in the log prefix.
    message : str
        Already formatted message body.
    level : str, default="INFO"
        Log level.
    elapsed : float, optional
        Elapsed seconds to include in the prefix.
    rank : int, optional
        MPI rank to include in the prefix.

    Returns
    -------
    str
        Fully formatted log line.
    """
    header = [user_timestamp(), component, level.upper()]
    if rank is not None:
        header.append(f"rank={rank}")
    if elapsed is not None:
        header.append(f"+{elapsed:.1f}s")
    return f"[{' '.join(header)}] {message}"


@dataclass
class ScreenLogger:
    """Tiny stdout/stderr logger used by workflows and scheduler code.

    Parameters
    ----------
    component : str
        Component label included in every line.
    start_time : float, optional
        Monotonic timestamp used to report elapsed seconds.
    stream : TextIO, optional
        Output stream for info/warning messages; ``sys.stdout`` at print time
        by default.
    error_stream : TextIO, optional
        Output stream for error messages; ``sys.stderr`` at print time by
        default.
    """

    component: str
    start_time: float | None = None
    stream: TextIO | None = None
    error_stream: TextIO | None = None

    def _emit(
        self,
        level: str,
        message: str,
        *args: object,
        elapsed: float | None = None,
        rank: int | None = None,
        stream: TextIO | None = None,
    ) -> None:
        text = str(message) % args if args else str(message)
        if elapsed is None and self.start_time is not None:
            elapsed = time.monotonic() - self.start_time
        target = stream
        if target is None and level.upper() == "ERROR":
            target = self.error_stream or sys.stderr
        elif target is None:
            target = self.stream or sys.stdout
        print(
            format_screen_message(
                self.component,
                text,
                level=level,
                elapsed=elapsed,
                rank=rank,
            ),
            file=target,
            flush=True,
        )

    def info(
        self,
        message: str,
        *args: object,
        elapsed: float | None = None,
        rank: int | None = None,
    ) -> None:
        """Emit an informational message."""
        self._emit("INFO", message, *args, elapsed=elapsed, rank=rank)

    def warning(
        self,
        message: str,
        *args: object,
        elapsed: float | None = None,
        rank: int | None = None,
    ) -> None:
        """Emit a warning message."""
        self._emit("WARNING", message, *args, elapsed=elapsed, rank=rank)

    def error(
        self,
        message: str,
        *args: object,
        elapsed: float | None = None,
        rank: int | None = None,
    ) -> None:
        """Emit an error message to ``error_stream``."""
        self._emit("ERROR", message, *args, elapsed=elapsed, rank=rank)


def get_screen_logger(
    component: str,
    *,
    start_time: float | None = None,
    stream: TextIO | None = None,
    error_stream: TextIO | None = None,
) -> ScreenLogger:
    """Create a :class:`ScreenLogger`.

    Parameters
    ----------
    component : str
        Component label included in every line.
    start_time : float, optional
        Monotonic timestamp used to report elapsed seconds.
    stream : TextIO, default=sys.stdout
        Output stream for info/warning messages.
    error_stream : TextIO, default=sys.stderr
        Output stream for error messages.

    Returns
    -------
    ScreenLogger
        Configured logger instance.
    """
    return ScreenLogger(
        component=component,
        start_time=start_time,
        stream=stream,
        error_stream=error_stream,
    )


class ScalarLog:
    """Append-only ``step name value`` table of training scalars.

    It offers the ``add_scalar(name, value, step)`` call of TensorBoard
    writers, so trainers and workflows can share one channel.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def add_scalar(self, name: str, value: float, step: int) -> None:
        new = not self.path.exists()
        with self.path.open("a", encoding="utf-8") as handle:
            if new:
                handle.write("step\tname\tvalue\n")
            handle.write(f"{int(step)}\t{name}\t{float(value):.17g}\n")


def read_scalar_log(path: str | Path, name: str) -> dict[int, float]:
    """Return ``{step: value}`` for one scalar; a resumed step keeps its last value."""
    values: dict[int, float] = {}
    lines = Path(path).read_text(encoding="utf-8").splitlines()[1:]
    for line in lines:
        step, label, value = line.split("\t")
        if label == name:
            values[int(step)] = float(value)
    return values
