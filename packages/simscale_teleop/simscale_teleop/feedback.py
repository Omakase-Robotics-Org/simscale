"""Shared recording messages and task-progress polling for hardware leaders."""

from dataclasses import dataclass
import os
import sys
import time


_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_EPISODE_DIVIDER = "=" * 60


def _highlight(text: str, color: str) -> str:
    """Color interactive terminal output while keeping redirected logs readable."""
    if sys.stdout.isatty() and not os.environ.get("NO_COLOR"):
        return f"{color}{text}\033[0m"
    return text


@dataclass(frozen=True)
class Controls:
    """Device labels used in otherwise identical operator instructions."""

    device: str
    start: str
    save: str
    discard: str
    sync: str | None = None


JOYLO_CONTROLS = Controls("JoyLo", "X", "X", "HOME")
YAM_CONTROLS = Controls("YAM leader arms", "top right", "bottom right", "bottom left", "top left")


class TeleopFeedback:
    """Print task stages, recording state, and collection progress consistently.

    Args:
        controls (Controls): Device-specific button names.
    """

    def __init__(self, controls: Controls):
        self.controls = controls
        self.recording = False
        self._recording_event = None
        self.complete = False
        self._stages = {}

    def _heading(self, title: str, color: str) -> None:
        """Frame JoyLo episode transitions so they stand out from live task updates."""
        heading = _highlight(title, color)
        if self.controls == JOYLO_CONTROLS:
            heading = f"\n{_EPISODE_DIVIDER}\n{heading}\n{_EPISODE_DIVIDER}"
        print(heading)

    def ready(self, *, synchronized=True) -> None:
        """Show how to begin the next demonstration."""
        if not synchronized and self.controls.sync:
            print(f"[CONTROLS] Sync: {self.controls.sync}; then start recording: {self.controls.start}.")
        else:
            if self.controls == JOYLO_CONTROLS:
                print(_EPISODE_DIVIDER)
            print(_highlight(f"[INFO] Press {self.controls.start} to start recording when ready", _YELLOW))

    def following(self) -> None:
        """Report that leader motion now controls the simulation."""
        print("[TELEOP] Following leaders.")
        if self.controls.sync:
            self.ready()

    def show_controls(self) -> None:
        """Print the device name and its recording controls."""
        print(f"[TELEOP] Device: {self.controls.device}.")
        self.ready(synchronized=self.controls.sync is None)
        print(f"[CONTROLS] Save: {self.controls.save}; discard/reset: {self.controls.discard}.")
        print("[CONTROLS] Save before pressing Ctrl-C to quit.")

    def started(self) -> None:
        """Report an acknowledged recording start."""
        self.recording = True
        self._recording_event = "start"
        self._heading("📹 EPISODE RECORDING STARTED", _GREEN)
        again = " again" if self.controls.start == self.controls.save else ""
        print(f"[INFO] Press {self.controls.save}{again} to save trajectory")
        print(f"[INFO] Press {self.controls.discard} to discard and reset")

    def finished(self, *, saved: bool) -> None:
        """Report an acknowledged save or discard and task reset."""
        self._recording_event = "save" if saved else "reset"
        if saved:
            self._heading("💾 TRAJECTORY SAVED", _GREEN)
        else:
            if self.controls == JOYLO_CONTROLS:
                self._heading("🔄 RESET TASK", _RED)
            if self.recording:
                print(_highlight("[INFO] Discarding current recording", _RED))
            print("[INFO] Task reset complete")
        self.recording = False

    @staticmethod
    def warning(message: str) -> None:
        """Display a recoverable recording or progress error."""
        print(f"[WARNING] {message}")

    def progress_error(self, error: Exception) -> None:
        """Report failures while fetching a save summary or monitoring the YAM leaders."""
        if self._recording_event == "save" or self.controls != JOYLO_CONTROLS:
            self.warning(f"Could not get progress info: {error}")

    def update(self, task_info) -> None:
        """Display changes from the simulator's ``(info, is_complete)`` reply."""
        info, complete = task_info
        stages = {key: bool(value) for key, value in (info.get("intermediate_success") or {}).items()}
        if stages and stages != self._stages:
            progress = "; ".join(
                f"{key}: {_highlight(str(value), _GREEN if value else _YELLOW)}" for key, value in stages.items()
            )
            print(f"[TASK PROGRESS] {progress}")
        if self.recording and stages.get("task_success") and not self._stages.get("task_success"):
            print(_highlight("[TASK PROGRESS] 🎉 Task is successful! Please save this trajectory", _GREEN))
        self._stages = stages

        count, target = info.get("demo_count"), info.get("demos_per_asset")
        event = self._recording_event
        self._recording_event = None
        self.complete = bool(complete)
        if event == "start" and count is not None and target is not None:
            print(_highlight(f"[INFO] 🎯 Starting to collect {count + 1}-th demo out of {target}", _YELLOW))
        elif event in ("save", "reset"):
            if count is not None and target is not None:
                color = _GREEN if event == "save" else _RED
                _print_progress("Demo Progress", count, target, color)
                total = info.get("total_demos_collected", count)
                if total is not None and total != count:
                    _print_progress("Total Progress", total, target, color)
            if self.complete:
                title = "✅ DATA COLLECTION COMPLETE!" if event == "save" else "✅ COMPLETED ALL DEMOS!"
                self._heading(title, _GREEN)
            elif self.controls.sync is None:
                if event == "save":
                    print(_highlight(f"[INFO] Ready to start next recording - Press {self.controls.start} when ready", _YELLOW))
                else:
                    self.ready()


def _print_progress(label: str, count: int, target: int, color: str) -> None:
    """Print the collection count after a save or reset."""
    percent = min(100.0, 100.0 * count / target) if target > 0 else 0.0
    print(_highlight(f"[INFO] {label}: {count}/{target} ({percent:.1f}%)", color))


class ProgressPoller:
    """Read task progress at 4 Hz without waiting in the motion-control loop.

    Args:
        request: Callable returning a future for the simulator's task info.
        feedback (TeleopFeedback): Destination for task and collection updates.
    """

    def __init__(self, request, feedback: TeleopFeedback):
        self._request = request
        self.feedback = feedback
        self._pending = None
        self._discard_pending = False
        self._next_poll = 0.0
        self._reported_error = False

    def invalidate(self) -> None:
        """Ignore any in-flight progress reply and schedule a fresh request."""
        self._discard_pending = self._pending is not None
        self._next_poll = 0.0
        self._reported_error = False

    def tick(self) -> None:
        """Consume a completed reply and keep at most one request in flight."""
        now = time.monotonic()
        try:
            if self._pending is not None:
                if not self._pending.done():
                    return
                pending, self._pending = self._pending, None
                result = pending.result()
                if not self._discard_pending:
                    self.feedback.update(result)
                self._discard_pending = False
                self._reported_error = False
            if now >= self._next_poll:
                self._next_poll = now + .25
                self._pending = self._request()
        except Exception as error:
            self._discard_pending = False
            self._next_poll = now + 1.0
            if not self._reported_error:
                self.feedback.progress_error(error)
                self._reported_error = True
