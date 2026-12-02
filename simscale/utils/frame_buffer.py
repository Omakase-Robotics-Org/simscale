"""Lossless disk storage for per-environment observation frames."""

from collections.abc import Iterator
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any


class DiskFrameBuffer:
    """Append frames to an owned temporary file and transfer them to a writer.

    Frames are serialized immediately, preserving array values independently
    of mutable simulator storage. Only files created by this object are read.
    The owner must call ``close`` after consumption or discard.

    Args:
        directory (Path): Existing directory for temporary frame storage.
    """

    def __init__(self, directory: Path):
        fd, name = tempfile.mkstemp(prefix="frames_", suffix=".pickle", dir=directory)
        self.path = Path(name)
        self._stream = os.fdopen(fd, "wb")
        self._count = 0
        self._sealed = False

    def __len__(self) -> int:
        """Return the number of frames available to the consumer."""
        return self._count

    def append(self, frame: dict[str, Any]) -> None:
        """Snapshot one frame without retaining its arrays in memory.

        Args:
            frame (dict[str, Any]): Pickle-compatible observation and action values.
        """
        if self._sealed or self._stream is None:
            raise RuntimeError("Cannot append to a sealed or closed frame buffer")
        pickle.dump(frame, self._stream, protocol=pickle.HIGHEST_PROTOCOL)
        self._count += 1

    def take(self, count: int) -> "DiskFrameBuffer":
        """Seal the file and transfer ownership of its leading frames.

        Args:
            count (int): Number of leading frames to expose, excluding any tail discard.

        Returns:
            DiskFrameBuffer: This sealed buffer; the consumer owns its cleanup.
        """
        if self._sealed or self._stream is None:
            raise RuntimeError("Frame buffer is already sealed or closed")
        if not 0 <= count <= self._count:
            raise ValueError("Requested frame count is outside the buffered range")
        self._stream.close()
        self._stream = None
        self._count = count
        self._sealed = True
        return self

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Read the sealed frames sequentially with one frame resident at a time."""
        if not self._sealed:
            raise RuntimeError("Seal the frame buffer before consuming it")
        with self.path.open("rb") as stream:
            for _ in range(self._count):
                yield pickle.load(stream)

    def close(self) -> None:
        """Close and remove this buffer's temporary file; repeated calls are safe."""
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self.path.unlink(missing_ok=True)
