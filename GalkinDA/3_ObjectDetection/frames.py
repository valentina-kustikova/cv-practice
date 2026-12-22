"""Потоковое чтение и запись изображений и видео."""
from itertools import islice

import cv2

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv"}


def read_image(path):
    """Читает цветное изображение средствами OpenCV."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Не удалось прочитать {path}")
    return image


class FrameReader:
    """Выбирает источник и выдаёт кадры небольшими пачками."""
    fps = 25.0

    @staticmethod
    def create(path):
        """Выбирает чтение из директории или видео."""
        return DirectoryFrameReader(path) if path.is_dir() else VideoFrameReader(path)

    def batches(self, limit=None):
        """Ограничивает число кадров и хранит в памяти до восьми кадров."""
        frames = islice(iter(self), limit)
        while batch := list(islice(frames, 8)):
            yield batch

    def release(self):
        """Освобождает ресурсы источника."""


class DirectoryFrameReader(FrameReader):
    """Читает пронумерованные файлы в порядке номеров кадров."""

    def __init__(self, path):
        files = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGES]
        if not files:
            raise ValueError(f"В {path} нет изображений")
        self.numbered = all(p.stem.isdecimal() for p in files)
        self.paths = sorted(files, key=lambda p: int(p.stem) if self.numbered else p.name)

    def __iter__(self):
        for index, path in enumerate(self.paths):
            yield int(path.stem) if self.numbered else index, path.name, read_image(path)


class VideoFrameReader(FrameReader):
    """Читает видеокадры начиная с номера 0."""

    def __init__(self, path):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise ValueError(f"Не удалось открыть видео {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 25.0

    def __iter__(self):
        index = 0
        while True:
            ok, frame = self.capture.read()
            if not ok:
                if index == 0:
                    raise ValueError("Не удалось прочитать первый кадр видео")
                return
            yield index, f"{index:06d}.jpg", frame
            index += 1

    def release(self):
        self.capture.release()


class FrameWriter:
    """Сохраняет обработанные кадры в выбранном формате."""

    @staticmethod
    def create(path, fps):
        """Выбирает видеофайл по расширению или директорию с изображениями."""
        if path.suffix.lower() in VIDEOS:
            return VideoFrameWriter(path, fps)
        return DirectoryFrameWriter(path)

    def write_batch(self, batch):
        """Записывает одну пачку пар (имя, изображение)."""
        for name, image in batch:
            self.write(name, image)

    def write_all(self, batches):
        """Последовательно записывает все пачки."""
        for batch in batches:
            self.write_batch(batch)

    def release(self):
        """Завершает запись."""


class DirectoryFrameWriter(FrameWriter):
    """Сохраняет каждое изображение под переданным именем."""

    def __init__(self, path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)

    def write(self, name, image):
        if not cv2.imwrite(str(self.path / name), image):
            raise OSError(f"Не удалось сохранить {name}")


class VideoFrameWriter(FrameWriter):
    """Записывает видеоролик с частотой кадров источника."""

    def __init__(self, path, fps):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.fps = path, fps
        self.writer = None

    def write(self, name, image):
        size = image.shape[1::-1]
        if self.writer is None:
            codec = "MJPG" if self.path.suffix.lower() == ".avi" else "mp4v"
            self.size = size
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, size)
            if not self.writer.isOpened():
                raise OSError(f"Не удалось создать видео {self.path}")
        if size != self.size:
            raise ValueError("Для записи видео все кадры должны иметь одинаковый размер")
        self.writer.write(image)

    def release(self):
        if self.writer is not None:
            self.writer.release()
