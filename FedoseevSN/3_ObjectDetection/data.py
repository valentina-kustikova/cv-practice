"""Чтение, предобработка и пакетный обмен кадрами."""
from abc import ABC, abstractmethod
from pathlib import Path
import re
import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def read_image(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix.lower(), image)
    if not ok:
        raise IOError(f"Не удалось сохранить: {path}")
    encoded.tofile(path)


def read_classnames(path):
    names = [s.strip() for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError("Неверный файл классов")
    return names


class Image:
    """Letterbox и обратное преобразование координат."""
    def __init__(self, frame):
        if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError("Ожидается непустое BGR-изображение")
        self.frame = frame
        self.height, self.width = frame.shape[:2]

    def to_tensor(self, size, scale=1 / 255, swap_rb=True, centered=True):
        ratio = min(size / self.width, size / self.height)
        w = max(1, round(self.width * ratio))
        h = max(1, round(self.height * ratio))
        self.sx, self.sy = w / self.width, h / self.height
        self.left = (size - w) // 2 if centered else 0
        self.top = (size - h) // 2 if centered else 0
        resized = cv2.resize(self.frame, (w, h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[self.top:self.top+h, self.left:self.left+w] = resized
        return cv2.dnn.blobFromImage(canvas, scalefactor=scale, swapRB=swap_rb)

    def to_original(self, boxes):
        """Перевод массива рамок (cx, cy, w, h) в исходные (x1,y1,x2,y2)."""
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        xy1 = boxes[:, :2] - boxes[:, 2:] / 2
        xy2 = boxes[:, :2] + boxes[:, 2:] / 2
        corners = np.concatenate((xy1, xy2), axis=1)
        corners -= np.array([self.left, self.top, self.left, self.top], dtype=np.float32)
        corners /= np.array([self.sx, self.sy, self.sx, self.sy], dtype=np.float32)
        corners[:, 0::2] = corners[:, 0::2].clip(0, self.width)
        corners[:, 1::2] = corners[:, 1::2].clip(0, self.height)
        return corners


class FrameReader(ABC):
    def __init__(self, batch_size=8):
        if batch_size < 1:
            raise ValueError("Размер пачки должен быть положительным")
        self.batch_size = batch_size

    @staticmethod
    def create(source, batch_size=8, first_frame_id=0):
        source = Path(source)
        if source.is_dir():
            return DirectoryFrameReader(source, batch_size, first_frame_id)
        if source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
            return VideoFrameReader(source, batch_size, first_frame_id)
        raise ValueError(f"Ожидается папка кадров или видеофайл: {source}")

    @abstractmethod
    def read_frame(self):
        """Возвращает (id, кадр) или None в конце."""

    def read_batch(self):
        batch = []
        for _ in range(self.batch_size):
            item = self.read_frame()
            if item is None:
                break
            batch.append(item)
        return batch

    def __iter__(self):
        while batch := self.read_batch():
            yield batch

    @abstractmethod
    def release(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class DirectoryFrameReader(FrameReader):
    def __init__(self, source, batch_size=8, first_frame_id=0):
        super().__init__(batch_size)
        paths = [p for p in Path(source).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if not paths:
            raise ValueError(f"Нет изображений в {source}")
        # Для кадров вида 000001.jpg номер соответствует разметке.
        numeric = all(p.stem.isdecimal() for p in paths)
        if numeric:
            paths.sort(key=lambda p: int(p.stem))
            ids = [int(p.stem) for p in paths]
        else:
            def natural(p):
                return [(0, int(x)) if x.isdecimal() else (1, x.lower())
                        for x in re.split(r"(\d+)", p.name)]
            paths.sort(key=natural)
            ids = list(range(first_frame_id, first_frame_id + len(paths)))
        if len(set(ids)) != len(ids):
            raise ValueError("Повторяющиеся идентификаторы кадров")
        self.items = iter(zip(ids, paths))
        self.fps = 25.0

    def read_frame(self):
        item = next(self.items, None)
        if item is None:
            return None
        frame_id, path = item
        return frame_id, read_image(path)

    def release(self):
        pass


class VideoFrameReader(FrameReader):
    def __init__(self, source, batch_size=8, first_frame_id=0):
        super().__init__(batch_size)
        self.capture = cv2.VideoCapture(str(source))
        if not self.capture.isOpened():
            self.capture.release()
            raise IOError(f"Не удалось открыть видео: {source}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 25.0
        self.frame_id = first_frame_id

    def read_frame(self):
        ok, frame = self.capture.read()
        if not ok:
            return None
        frame_id = self.frame_id
        self.frame_id += 1
        return frame_id, frame

    def release(self):
        self.capture.release()


class FrameWriter(ABC):
    @staticmethod
    def create(path, fps=25.0):
        path = Path(path)
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return VideoFrameWriter(path, fps)
        return DirectoryFrameWriter(path)

    @abstractmethod
    def write(self, frame_id, frame):
        pass

    def write_batch(self, batch):
        for frame_id, frame in batch:
            self.write(frame_id, frame)

    def write_all(self, batches):
        try:
            for batch in batches:
                self.write_batch(batch)
        finally:
            self.release()

    @abstractmethod
    def release(self):
        pass


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def write(self, frame_id, frame):
        save_image(self.path / f"{frame_id:06d}.jpg", frame)

    def release(self):
        pass


class VideoFrameWriter(FrameWriter):
    def __init__(self, path, fps):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.writer = None
        self.size = None

    def write(self, frame_id, frame):
        h, w = frame.shape[:2]
        if self.writer is None:
            self.size = (w, h)
            codec = "XVID" if self.path.suffix.lower() == ".avi" else "mp4v"
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, self.size)
            if not self.writer.isOpened():
                self.release()
                raise IOError(f"Не удалось открыть выходное видео: {self.path}")
        if (w, h) != self.size:
            raise ValueError("Все кадры выходного видео должны иметь один размер")
        self.writer.write(frame)

    def release(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
