"""Stream one video per completed episode of a vectorized evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def episode_video_name(
    slot: int, local_index: int, *, success: bool, q_score: float | None,
    finished_at: datetime | None = None,
) -> str:
    """Name a finished recording with its outcome, UTC date, and Q score."""
    when = finished_at or datetime.now(timezone.utc)
    date = when.astimezone(timezone.utc).strftime("%Y%m%d")
    outcome = "success" if success else "failure"
    reward = "" if q_score is None else f"_reward{int(round(q_score * 100)):03d}"
    return f"env_{slot:05d}_episode_{local_index:05d}_{outcome}_{date}{reward}.mp4"


class EpisodeVideoRecorder:
    """Keep one encoder per active vector slot and discard unfinished episodes."""

    def __init__(
        self, directory: Path, *, environments: int, fps: int, camera: str,
        max_episodes_per_slot: tuple[int, ...] | None = None,
    ):
        if environments <= 0 or fps <= 0:
            raise ValueError("Environment count and video frame rate must be positive")
        if max_episodes_per_slot is not None and (
            len(max_episodes_per_slot) != environments or any(n < 0 for n in max_episodes_per_slot)
        ):
            raise ValueError("Expected one nonnegative episode target per environment")
        self.directory = directory
        self.environments = environments
        self.fps = fps
        self.camera = camera
        self._writers: list[tuple | None] = [None] * environments
        self._next_episode = [1] * environments
        self.max_episodes_per_slot = max_episodes_per_slot
        self._saved: list[Path] = []

    @property
    def saved(self) -> tuple[Path, ...]:
        """Finalized video paths from this recorder instance."""
        return tuple(self._saved)

    def record(self, observations) -> None:
        """Append one RGB frame for each slot that still has episodes to record."""
        import av

        frames = observations["policy"][self.camera]
        if hasattr(frames, "detach"):
            frames = frames.detach().cpu().numpy()
        frames = np.asarray(frames)
        if frames.ndim != 4 or frames.shape[0] != self.environments or frames.shape[-1] != 3:
            raise ValueError(f"Expected [{self.environments}, H, W, 3] RGB frames, got {frames.shape}")
        self.directory.mkdir(parents=True, exist_ok=True)
        for slot, frame in enumerate(frames):
            if (self.max_episodes_per_slot is not None
                    and self._next_episode[slot] > self.max_episodes_per_slot[slot]):
                continue
            writer = self._writers[slot]
            if writer is None:
                partial = self.directory / f".env_{slot:05d}_episode_{self._next_episode[slot]:05d}.partial.mp4"
                if partial.exists():
                    raise FileExistsError(partial)
                container = av.open(str(partial), mode="w")
                stream = container.add_stream("libx264", rate=self.fps)
                stream.width = int(frame.shape[1])
                stream.height = int(frame.shape[0])
                stream.pix_fmt = "yuv420p"
                writer = (container, stream, partial)
                self._writers[slot] = writer
            container, stream, _ = writer
            for packet in stream.encode(av.VideoFrame.from_ndarray(
                np.ascontiguousarray(frame), format="rgb24"
            )):
                container.mux(packet)

    def finish(
        self, slot: int, local_index: int, *, success: bool, q_score: float | None,
    ) -> Path:
        """Finalize a slot's video under its episode index and outcome."""
        if local_index != self._next_episode[slot]:
            raise ValueError(f"Unexpected episode index {local_index} for slot {slot}")
        writer = self._writers[slot]
        if writer is None:
            raise RuntimeError(f"No video frames recorded for slot {slot}")
        container, stream, partial = writer
        final = self.directory / episode_video_name(
            slot, local_index, success=success, q_score=q_score,
        )
        if final.exists():
            raise FileExistsError(final)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        partial.rename(final)
        self._writers[slot] = None
        self._next_episode[slot] += 1
        self._saved.append(final)
        return final

    def close(self) -> None:
        """Close active encoders and remove their unfinished video files."""
        for slot, writer in enumerate(self._writers):
            if writer is None:
                continue
            container, stream, partial = writer
            try:
                for packet in stream.encode():
                    container.mux(packet)
            finally:
                container.close()
                partial.unlink(missing_ok=True)
                self._writers[slot] = None
