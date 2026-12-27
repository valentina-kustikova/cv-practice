"""Чтение кадров (папка или видео) и запись результатов (папка или видео)."""

import abc
import re
from dataclasses import dataclass
from pathlib import Path

import cv2

from detector import read_image

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class Frame:
    """Кадр с номером: по номеру предсказания сопоставляются с разметкой."""

    index: int
    image: object


class FrameReader(abc.ABC):
    """Интерфейс чтения кадров пачками."""

    @abc.abstractmethod
    def read_batch(self, size=8):
        """Вернуть следующие кадры; пустой список — конец."""

    @abc.abstractmethod
    def release(self):
        """Освободить ресурсы."""


class DirectoryFrameReader(FrameReader):
    """Читает изображения из папки; номер кадра берётся из имени файла."""

    def __init__(self, folder):
        self.paths = sorted(
            path for path in Path(folder).rglob("*") if path.suffix.lower() in IMAGES
        )
        if not self.paths:
            raise ValueError(f"В папке нет изображений: {folder}")
        self.position = 0

    def read_batch(self, size=8):
        batch = self.paths[self.position : self.position + size]
        self.position += len(batch)
        frames = []
        for offset, path in enumerate(batch):
            match = re.search(r"(\d+)", path.stem)
            index = int(match.group(1)) if match else self.position - len(batch) + offset
            frames.append(Frame(index, read_image(path)))
        return frames

    def release(self):
        pass


class VideoFrameReader(FrameReader):
    """Читает кадры из видеофайла, нумеруя их подряд с нуля."""

    def __init__(self, path):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise ValueError(f"Не удалось открыть видео: {path}")
        self.index = 0

    def read_batch(self, size=8):
        frames = []
        while len(frames) < size:
            ok, image = self.capture.read()
            if not ok:
                break
            frames.append(Frame(self.index, image))
            self.index += 1
        return frames

    def release(self):
        self.capture.release()


def create_frame_reader(source):
    """Фабрика: папка или видеофайл."""
    source = Path(source)
    if source.is_dir():
        return DirectoryFrameReader(source)
    if source.suffix.lower() in VIDEOS:
        return VideoFrameReader(source)
    raise ValueError(f"Нужна папка с кадрами или видеофайл: {source}")


class FrameWriter(abc.ABC):
    """Интерфейс записи результатов: папка или видеофайл."""

    def __init__(self, output):
        self.output = Path(output)

    @abc.abstractmethod
    def write_batch(self, frames, drawn_frames):
        """Записать пачку кадров с отрисованными прямоугольниками."""

    def write_all(self, pairs):
        for frames, drawn_frames in pairs:
            self.write_batch(frames, drawn_frames)

    @abc.abstractmethod
    def release(self):
        """Освободить ресурсы."""

    @staticmethod
    def create(output, fps=25.0):
        """Фабрика: по расширению — видеофайл или папка."""
        if Path(output).suffix.lower() in VIDEOS:
            return VideoFrameWriter(output, fps)
        return DirectoryFrameWriter(output)


class DirectoryFrameWriter(FrameWriter):
    """Сохраняет кадры отдельными изображениями."""

    def __init__(self, output):
        super().__init__(output)
        self.output.mkdir(parents=True, exist_ok=True)

    def write_batch(self, frames, drawn_frames):
        for frame, drawn in zip(frames, drawn_frames):
            ok, encoded = cv2.imencode(".jpg", drawn)
            if not ok:
                raise ValueError(f"Не удалось закодировать кадр {frame.index}")
            (self.output / f"{frame.index:06d}.jpg").write_bytes(encoded.tobytes())

    def release(self):
        pass


class VideoFrameWriter(FrameWriter):
    """Пишет кадры в видеофайл."""

    def __init__(self, output, fps=25.0):
        super().__init__(output)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.writer = None

    def write_batch(self, frames, drawn_frames):
        for drawn in drawn_frames:
            if self.writer is None:
                height, width = drawn.shape[:2]
                self.writer = cv2.VideoWriter(
                    str(self.output), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height)
                )
                if not self.writer.isOpened():
                    raise ValueError(f"Не удалось открыть видео для записи: {self.output}")
            self.writer.write(drawn)

    def release(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
