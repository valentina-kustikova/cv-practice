"""Потоковое чтение и запись небольшими пачками; фабрики по типу пути."""
from abc import ABC, abstractmethod
from pathlib import Path
from itertools import islice
import cv2
from image import IMAGE_EXTENSIONS, read_image, write_image

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


class FrameReader(ABC):
    fps = 25.0  # Для каталога исходный FPS неизвестен.
    @staticmethod
    def create(path, start_id=0):
        if Path(path).is_dir():
            return DirectoryFrameReader(path)
        return VideoFrameReader(path, start_id)

    @abstractmethod
    def __iter__(self):
        """Выдаёт по одному (id кадра, BGR-изображение)."""
        raise NotImplementedError

    def read_batches(self, batch_size=8, step=1, limit=None):
        # islice выбирает каждый step-й кадр; limit — число выбранных кадров.
        iterator = islice(iter(self), 0, None, step)
        if limit is not None:
            iterator = islice(iterator, limit)
        while batch := list(islice(iterator, batch_size)):
            yield batch

    def release(self):
        pass


class DirectoryFrameReader(FrameReader):
    def __init__(self, path):
        self.files = sorted(p for p in Path(path).iterdir()
                            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.files:
            raise ValueError(f"Нет изображений в {path}")
        # Важно: числовой порядок 1,2,10 вместо строкового 1,10,2.
        self.numeric = all(p.stem.isdecimal() for p in self.files)
        if self.numeric:
            self.files.sort(key=lambda p: int(p.stem))
            if len({int(p.stem) for p in self.files}) != len(self.files):
                raise ValueError("Повторяющиеся числовые ID кадров.")

    def __iter__(self):
        for index, path in enumerate(self.files):
            frame_id = int(path.stem) if self.numeric else index
            yield frame_id, read_image(path)


class VideoFrameReader(FrameReader):
    def __init__(self, path, start_id):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            self.capture.release()
            raise OSError(f"Не удалось открыть видео: {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 25.0
        self.start_id = start_id

    def __iter__(self):
        frame_id = self.start_id
        while True:
            ok, frame = self.capture.read()
            if not ok:
                break
            yield frame_id, frame
            frame_id += 1

    def release(self):
        self.capture.release()


class FrameWriter(ABC):
    @staticmethod
    def create(path, fps=25):
        path = Path(path)
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return VideoFrameWriter(path, fps)
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write(self, frame_id, frame):
        raise NotImplementedError

    def write_batch(self, batch):
        for frame_id, frame in batch:
            self.write(frame_id, frame)

    def write_all(self, batches):
        try:
            for batch in batches:
                self.write_batch(batch)
        finally:
            self.release()

    def release(self):
        pass


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def write(self, frame_id, frame):
        write_image(self.path / f"{frame_id:06d}.jpg", frame)


class VideoFrameWriter(FrameWriter):
    def __init__(self, path, fps):
        self.path, self.fps, self.writer, self.size = Path(path), fps, None, None
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, frame_id, frame):
        size = (frame.shape[1], frame.shape[0])
        if self.writer is None:
            # Инициализация по первому кадру: размеры заранее не известны.
            codec = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, size)
            if not self.writer.isOpened():
                raise OSError(f"Не удалось открыть файл для записи: {self.path}")
            self.size = size
        if size != self.size:
            raise ValueError("Все кадры выходного видео должны иметь одинаковый размер.")
        self.writer.write(frame)

    def release(self):
        if self.writer is not None:
            self.writer.release()
