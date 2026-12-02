"""Locate working FFmpeg command-line tools for LeRobot video encoding."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


_FFMPEG_DIR_ENV = "SIMSCALE_FFMPEG_DIR"
_VERIFIED_TOOLS: set[tuple] = set()
_VERIFY_LOCK = threading.Lock()


def _run_tool(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a short, read-only tool probe without leaking output to the terminal."""
    for attempt in range(3):
        try:
            return subprocess.run(
                args, check=False, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=30,
            )
        except subprocess.TimeoutExpired:
            if attempt == 2:
                raise


def _video_tools_error(tool_dir: Path) -> str | None:
    """Return why ``tool_dir`` is unusable, or ``None`` when it is healthy."""
    ffmpeg = tool_dir / "ffmpeg"
    ffprobe = tool_dir / "ffprobe"

    for tool in (ffmpeg, ffprobe):
        if not tool.is_file() or not os.access(tool, os.X_OK):
            return f"{tool} is missing or not executable"
        try:
            result = _run_tool([str(tool), "-version"])
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"{tool} could not be executed: {exc}"
        if result.returncode != 0:
            detail = result.stderr.strip().splitlines()
            return detail[-1] if detail else f"{tool} exited with status {result.returncode}"

    try:
        encoders = _run_tool([str(ffmpeg), "-hide_banner", "-encoders"])
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"could not query {ffmpeg} encoders: {exc}"
    if encoders.returncode != 0:
        detail = encoders.stderr.strip().splitlines()
        return detail[-1] if detail else f"could not query encoders from {ffmpeg}"
    if "libx264" not in f"{encoders.stdout}\n{encoders.stderr}":
        return f"{ffmpeg} does not provide the libx264 encoder"

    return None


def find_working_video_tools() -> Path:
    """Return a directory containing runnable ``ffmpeg``/``ffprobe`` with libx264.

    Candidate directories are checked in PATH order followed by standard system
    locations. Set ``SIMSCALE_FFMPEG_DIR`` to select an explicit tool pair.
    """
    configured = os.environ.get(_FFMPEG_DIR_ENV)
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())

    active_ffmpeg = shutil.which("ffmpeg")
    if active_ffmpeg:
        candidates.append(Path(active_ffmpeg).parent)

    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry:
            candidates.append(Path(entry))
    candidates.extend((Path("/usr/local/bin"), Path("/usr/bin"), Path("/bin")))

    failures: list[str] = []
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        # Cache successful validation while both executable identities remain
        # unchanged. Failed or timed-out probes are never cached.
        try:
            identity = tuple((str(candidate / name), (candidate / name).stat().st_ino,
                              (candidate / name).stat().st_mtime_ns,
                              (candidate / name).stat().st_size)
                             for name in ("ffmpeg", "ffprobe"))
        except OSError:
            identity = None
        with _VERIFY_LOCK:
            if identity is not None and identity in _VERIFIED_TOOLS:
                return candidate
            error = _video_tools_error(candidate)
            if error is None and identity is not None:
                _VERIFIED_TOOLS.add(identity)
        if error is None:
            return candidate
        failures.append(f"{candidate}: {error}")
        if configured and candidate == Path(configured).expanduser().resolve():
            raise RuntimeError(
                f"{_FFMPEG_DIR_ENV} points to unusable FFmpeg tools: {error}"
            )

    details = "\n  - ".join(failures)
    raise RuntimeError(
        "LeRobot video encoding requires working ffmpeg and ffprobe executables "
        f"with libx264 support. Checked:\n  - {details}\n"
        f"Install a current FFmpeg build or set {_FFMPEG_DIR_ENV} to its bin directory."
    )


@contextmanager
def working_video_tools_on_path() -> Iterator[Path]:
    """Temporarily put a verified FFmpeg tool pair first on ``PATH``."""
    tool_dir = find_working_video_tools()
    original_path = os.environ.get("PATH")

    os.environ["PATH"] = (
        str(tool_dir)
        if not original_path
        else f"{tool_dir}{os.pathsep}{original_path}"
    )
    try:
        yield tool_dir
    finally:
        if original_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = original_path
