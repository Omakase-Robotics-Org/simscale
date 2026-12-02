"""Readable terminal feedback for calibration and bounded robot procedures."""

import sys
import time

import numpy as np


def table(headers, rows) -> None:
    """Print a small, aligned table without requiring terminal color support."""
    rows = [[str(value) for value in row] for row in rows]
    widths = [max([len(str(header)), *(len(row[index]) for row in rows)])
              for index, header in enumerate(headers)]
    print("  ".join(str(value).ljust(width) for value, width in zip(headers, widths)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))


def show_config(config) -> None:
    """Display the source calibration and six arm settings with units."""
    print(f"Base configuration: {config.source or 'in-memory calibration'}")
    print(f"Payload model: {config.mjcf.name}")
    table(["Joint", "Gravity factor", "kp (Nm/rad)", "kd (Nm s/rad)"],
          [(i + 1, f"{factor:.4f}", f"{kp:g}", f"{kd:g}") for i, (factor, kp, kd) in
           enumerate(zip(config.gravity_compensation, config.kp, config.kd))])


def show_plan(args, config) -> None:
    """Describe the motion, stop conditions, and files before any motors are enabled."""
    print(f"\nSinusoidal motion recording | {'EXECUTE' if args.execute else 'PREVIEW'}")
    show_config(config)
    print(f"Arm: {args.side or 'not selected'} | CAN: {args.channel or 'not connected'}")
    print("Raised pose (deg): " + ", ".join(f"{angle:.1f}" for angle in np.degrees(args.center)))
    print(f"Move to raised pose: {args.raise_duration:g} s; then confirm to start recording")
    print(f"Duration: {args.duration:g} s | Sampling: {args.hz:g} Hz | Output: {args.output}")
    print(f"Stop at tracking error/displacement > {np.degrees(args.max_error):.1f} deg ({args.max_error:g} rad)")
    print(f"Joints: {', '.join(map(str, args.joints))} | Amplitude: +/-{np.degrees(args.amplitude):.2f} deg")
    print(f"Frequency: {args.start_hz:g} -> {args.end_hz:g} Hz | Smooth ramp: {args.ramp:g} s at each end")


def countdown(seconds: int) -> None:
    """Give an operator preparation time before opening CAN; Ctrl-C cancels."""
    print("Support the arm when the procedure ends: motors will be disabled. Ctrl-C stops the procedure.")
    for remaining in range(seconds, 0, -1):
        print(f"Connecting in {remaining} s...", flush=True)
        time.sleep(1)


class Progress:
    """Rate-limit terminal updates so every sample need not produce a log line."""

    def __init__(self, duration: float):
        self.duration = duration
        self._next_update = 0.0
        self._tty = sys.stdout.isatty()
        self._active = False

    def update(self, elapsed: float, samples: int, max_error: float) -> None:
        """Show elapsed/remaining time and the current largest joint error."""
        if elapsed < self._next_update:
            return
        self._next_update = elapsed + (0.5 if self._tty else 2.0)
        message = (f"Recording {min(100, 100 * elapsed / self.duration):5.1f}% | "
                   f"{elapsed:5.1f}/{self.duration:g} s | {max(0, self.duration - elapsed):4.1f} s remaining | "
                   f"{samples} samples | max error {np.degrees(max_error):.2f} deg")
        print(("\r" if self._tty else "") + message, end="" if self._tty else "\n", flush=True)
        self._active = True

    def close(self) -> None:
        """Finish a terminal progress line before printing the result table."""
        if self._tty and self._active:
            print()


def summarize_recording(data, output, error: str | None = None) -> dict:
    """Compute exportable per-joint drift and tracking metrics from measured samples."""
    q, target, t = data["q"], data["q_des"], data["t"]
    drift = np.degrees(q - q[0])
    tracking = np.degrees(q - target)
    return dict(recording=str(output.resolve()), complete=bool(data["complete"]), error=error,
                kind=str(data["kind"]), side=str(data["side"]), samples=len(t),
                duration_s=float(t[-1] - t[0]), gravity_compensation=data["gravity_compensation"].tolist(),
                final_drift_deg=drift[-1].tolist(), max_drift_deg=np.max(np.abs(drift), axis=0).tolist(),
                tracking_rmse_deg=np.sqrt(np.mean(tracking**2, axis=0)).tolist(),
                peak_error_deg=np.max(np.abs(tracking), axis=0).tolist(),
                gripper_limits=data.get("gripper_limits"), mjcf_sha256=str(data["mjcf_sha256"]))


def show_recording(summary, summary_path) -> None:
    """Print the measurement outcome and the paths of reusable artifacts."""
    print(f"\n{'Completed' if summary['complete'] else 'Stopped; partial data saved'}: {summary['samples']} samples")
    if summary["error"]:
        print(f"Reason: {summary['error']}")
    table(["Joint", "Final drift (deg)", "Max drift (deg)", "Tracking RMSE (deg)"],
          [(i + 1, f"{summary['final_drift_deg'][i]:+.3f}", f"{summary['max_drift_deg'][i]:.3f}",
            f"{summary['tracking_rmse_deg'][i]:.3f}") for i in range(6)])
    print(f"Recording: {summary['recording']}\nSummary:   {summary_path}")
