from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
import re

import cv2
import numpy as np

from .image_utils import read_image, save_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov"}
_TRAILING_DIGITS = re.compile(r"(\d+)$")


class FrameReader(ABC):
    """Abstract base class for reading frames in batches from a video or directory."""

    def __init__(self, batch_size: int = 8) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.batch_size = batch_size
        self.fps: float = 25.0

    @classmethod
    def create(cls, source: str | Path, batch_size: int = 8) -> FrameReader:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Input source not found: {path}")
        if path.is_dir():
            return DirectoryFrameReader(path, batch_size=batch_size)
        if path.is_file():
            return VideoFrameReader(path, batch_size=batch_size)
        raise ValueError(f"Unsupported input source: {path}")

    @abstractmethod
    def read_batch(self) -> list[tuple[int, np.ndarray]]:
        """Read the next batch of (frame_id, frame_bgr) tuples."""

    def batches(self) -> Iterator[list[tuple[int, np.ndarray]]]:
        while True:
            batch = self.read_batch()
            if not batch:
                break
            yield batch

    @abstractmethod
    def release(self) -> None:
        """Release underlying resources."""

    def __enter__(self) -> FrameReader:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class DirectoryFrameReader(FrameReader):
    """Reads image frames sequentially in batches from a directory."""

    def __init__(self, directory: str | Path, batch_size: int = 8) -> None:
        super().__init__(batch_size=batch_size)
        self.directory = Path(directory)
        files = sorted(
            p
            for p in self.directory.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No image files found in directory: {self.directory}")

        parsed_ids: list[int] = []
        all_numeric = True
        for file_path in files:
            match = _TRAILING_DIGITS.search(file_path.stem)
            if match:
                parsed_ids.append(int(match.group(1)))
            else:
                all_numeric = False
                break

        if all_numeric and len(set(parsed_ids)) == len(parsed_ids):
            self._items = list(zip(parsed_ids, files))
        else:
            self._items = list(enumerate(files))

        self._index = 0

    def __len__(self) -> int:
        return len(self._items)

    def read_batch(self) -> list[tuple[int, np.ndarray]]:
        if self._index >= len(self._items):
            return []
        end = min(self._index + self.batch_size, len(self._items))
        batch: list[tuple[int, np.ndarray]] = []
        for frame_id, file_path in self._items[self._index : end]:
            batch.append((frame_id, read_image(file_path)))
        self._index = end
        return batch

    def release(self) -> None:
        self._index = len(self._items)


class VideoFrameReader(FrameReader):
    """Reads frames sequentially in batches from a video file."""

    def __init__(self, video_path: str | Path, batch_size: int = 8) -> None:
        super().__init__(batch_size=batch_size)
        self.video_path = Path(video_path)
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise ValueError(f"Failed to open video file: {self.video_path}")

        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 0.0 else 25.0
        self._frame_id = 0

    def read_batch(self) -> list[tuple[int, np.ndarray]]:
        if not self._cap.isOpened():
            return []
        batch: list[tuple[int, np.ndarray]] = []
        for _ in range(self.batch_size):
            ok, frame = self._cap.read()
            if not ok or frame is None:
                break
            batch.append((self._frame_id, frame))
            self._frame_id += 1
        return batch

    def release(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()


class FrameWriter(ABC):
    """Abstract base class for writing annotated frames to a directory or video file."""

    @classmethod
    def create(cls, destination: str | Path, fps: float = 25.0) -> FrameWriter:
        path = Path(destination)
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return VideoFrameWriter(path, fps=fps)
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write_frame(self, frame_id: int, frame: np.ndarray) -> None:
        """Write a single frame."""

    def write_batch(self, frames: Sequence[tuple[int, np.ndarray]]) -> None:
        for frame_id, frame in frames:
            self.write_frame(frame_id, frame)

    def write_all(self, batches: Iterable[Sequence[tuple[int, np.ndarray]]]) -> None:
        for batch in batches:
            self.write_batch(batch)

    @abstractmethod
    def release(self) -> None:
        """Finalize and release underlying resources."""

    def __enter__(self) -> FrameWriter:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class DirectoryFrameWriter(FrameWriter):
    """Saves annotated frames as individual JPEG files in a directory."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def write_frame(self, frame_id: int, frame: np.ndarray) -> None:
        out_path = self.directory / f"{frame_id:06d}.jpg"
        save_image(out_path, frame)

    def release(self) -> None:
        pass


class VideoFrameWriter(FrameWriter):
    """Writes annotated frames to a video file."""

    def __init__(self, video_path: str | Path, fps: float = 25.0) -> None:
        self.video_path = Path(video_path)
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps if fps > 0.0 else 25.0
        self._writer: cv2.VideoWriter | None = None

    def _init_writer(self, width: int, height: int) -> None:
        ext = self.video_path.suffix.lower()
        fourcc_str = "XVID" if ext == ".avi" else "mp4v"
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(self.video_path), fourcc, self.fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to initialize VideoWriter for {self.video_path}")
        self._writer = writer

    def write_frame(self, frame_id: int, frame: np.ndarray) -> None:
        if self._writer is None:
            h, w = frame.shape[:2]
            self._init_writer(w, h)
        assert self._writer is not None
        self._writer.write(frame)

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
