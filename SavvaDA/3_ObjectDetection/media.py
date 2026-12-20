
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    return image


def read_classnames(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Classes file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        class_names = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if not class_names:
        raise ValueError("Classes file is empty")

    return class_names


@dataclass
class ImageTransform:
    scale: float
    pad_left: int
    pad_top: int
    original_width: int
    original_height: int


class Image:
    def __init__(self, image, input_size=640):
        if image is None or image.ndim != 3:
            raise ValueError("Invalid input image")

        height, width = image.shape[:2]

        scale = min(
            input_size / width,
            input_size / height
        )

        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))

        resized = cv2.resize(
            image,
            (resized_width, resized_height)
        )

        pad_width = input_size - resized_width
        pad_height = input_size - resized_height

        pad_left = pad_width // 2
        pad_right = pad_width - pad_left

        pad_top = pad_height // 2
        pad_bottom = pad_height - pad_top

        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )

        self.tensor = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(input_size, input_size),
            swapRB=True,
            crop=False
        )

        self.transform = ImageTransform(
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            original_width=width,
            original_height=height
        )

    def restore_box(self, cx, cy, box_width, box_height):
        transform = self.transform

        x1 = int(round(
            (cx - box_width / 2 - transform.pad_left)
            / transform.scale
        ))

        y1 = int(round(
            (cy - box_height / 2 - transform.pad_top)
            / transform.scale
        ))

        x2 = int(round(
            (cx + box_width / 2 - transform.pad_left)
            / transform.scale
        ))

        y2 = int(round(
            (cy + box_height / 2 - transform.pad_top)
            / transform.scale
        ))

        x1 = max(0, min(x1, transform.original_width - 1))
        y1 = max(0, min(y1, transform.original_height - 1))
        x2 = max(0, min(x2, transform.original_width - 1))
        y2 = max(0, min(y2, transform.original_height - 1))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2


class FrameReader(ABC):
    def __init__(self, batch_size=8):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        self.batch_size = batch_size

    @abstractmethod
    def _read_next(self):
        pass

    def read_batch(self):
        batch = []

        for _ in range(self.batch_size):
            item = self._read_next()

            if item is None:
                break

            batch.append(item)

        return batch

    def __iter__(self):
        while True:
            batch = self.read_batch()

            if not batch:
                break

            yield batch

    def release(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()


class VideoFrameReader(FrameReader):
    def __init__(self, video_path, batch_size=8):
        super().__init__(batch_size)

        self.capture = cv2.VideoCapture(str(video_path))

        if not self.capture.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        self.fps = self.capture.get(cv2.CAP_PROP_FPS)

        if self.fps <= 0:
            self.fps = 25.0

        self.width = int(
            self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        self.height = int(
            self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        self.frame_index = 0

    def _read_next(self):
        success, frame = self.capture.read()

        if not success:
            return None

        frame_id = self.frame_index
        self.frame_index += 1

        return frame_id, frame

    def release(self):
        self.capture.release()


class DirectoryFrameReader(FrameReader):
    def __init__(self, directory, batch_size=8):
        super().__init__(batch_size)

        self.directory = Path(directory)

        if not self.directory.is_dir():
            raise NotADirectoryError(self.directory)

        extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        self.image_paths = sorted(
            [
                path
                for path in self.directory.iterdir()
                if path.is_file()
                and path.suffix.lower() in extensions
            ],
            key=lambda path: (
                0,
                int(path.stem)
            ) if path.stem.isdigit() else (
                1,
                path.name.lower()
            )
        )

        self.current_index = 0

    def _read_next(self):
        if self.current_index >= len(self.image_paths):
            return None

        image_path = self.image_paths[self.current_index]
        self.current_index += 1

        image = read_image(image_path)

        return image_path.stem, image


class FrameWriter(ABC):
    VIDEO_EXTENSIONS = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv"
    }

    @staticmethod
    def create(path, fps=25.0, frame_size=None):
        path = Path(path)

        if path.suffix.lower() in FrameWriter.VIDEO_EXTENSIONS:
            if frame_size is None:
                raise ValueError(
                    "Frame size is required for video output"
                )

            return VideoFrameWriter(
                path,
                fps,
                frame_size
            )

        return DirectoryFrameWriter(path)

    def write_batch(self, frames):
        for frame_id, frame in frames:
            self.write(frame_id, frame)

    def write_all(self, batches):
        for batch in batches:
            self.write_batch(batch)

    @abstractmethod
    def write(self, frame_id, frame):
        pass

    @abstractmethod
    def release(self):
        pass


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, frame_id, frame):
        filename = Path(str(frame_id)).name

        if not Path(filename).suffix:
            filename += ".jpg"

        output_path = self.directory / filename

        if not cv2.imwrite(str(output_path), frame):
            raise IOError(f"Cannot save image: {output_path}")

    def release(self):
        pass


class VideoFrameWriter(FrameWriter):
    def __init__(self, video_path, fps, frame_size):
        self.video_path = Path(video_path)
        self.video_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.frame_size = tuple(frame_size)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.writer = cv2.VideoWriter(
            str(self.video_path),
            fourcc,
            fps,
            self.frame_size
        )

        if not self.writer.isOpened():
            raise ValueError(
                f"Cannot create video: {self.video_path}"
            )

    def write(self, frame_id, frame):
        current_size = (
            frame.shape[1],
            frame.shape[0]
        )

        if current_size != self.frame_size:
            raise ValueError(
                f"Unexpected frame size: {current_size}"
            )

        self.writer.write(frame)

    def release(self):
        self.writer.release()
