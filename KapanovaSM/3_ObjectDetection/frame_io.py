"""Чтение и запись кадров из каталогов или видеофайлов.

Модуль предоставляет единый пакетный интерфейс для кадров: номер кадра,
изображение и необязательный путь к исходному файлу.
"""

import re
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from image_utils import read_image


class FrameReader(ABC):
    """Базовый интерфейс пакетного чтения кадров. Абстрактный 
     наследники DirectoryFrameReader (папка) и VideoFrameReader (видео)"""

    def __init__(self, batch_size: int = 1) -> None:
        """Устанавливает размер батча, не допуская нулевого или отрицательного значения."""
        self.batch_size = max(1, batch_size)

    @abstractmethod
    def read_batch(self) -> List[Tuple[int, np.ndarray, Optional[str]]]:
        """Читает следующий пакет кадров и возвращает его элементы."""
        pass

    @abstractmethod
    def release(self) -> None:
        """Освобождает занятые reader-ом ресурсы."""
        pass

    def __iter__(self) -> "FrameReader":
        """Возвращает reader как итератор для прохода батчами."""
        return self

    def __next__(self) -> List[Tuple[int, np.ndarray, Optional[str]]]:
        """Возвращает следующий батч либо завершает итерацию при отсутствии кадров."""
        batch = self.read_batch()
        if not batch:
            raise StopIteration
        return batch


class DirectoryFrameReader(FrameReader):
    """Читает изображения из папки батчами."""

    def __init__(self, directory: str, batch_size: int = 1) -> None:
        """Проверяет каталог и создает отсортированный список поддерживаемых изображений."""
        super().__init__(batch_size)
        root = Path(directory)
        if not root.is_dir():
            raise ValueError("Image directory does not exist: {}".format(directory))
        # Сортируем по имени, чтобы порядок кадров совпадал с нумерацией ground-truth.
        self.paths = sorted(
            [
                path for path in root.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
            ],
            key=lambda path: path.name,
        )
        self.position = 0

    def read_batch(self) -> List[Tuple[int, np.ndarray, Optional[str]]]:
        """Считывает пакет изображений и определяет номер кадра по числу в имени."""
        batch: List[Tuple[int, np.ndarray, Optional[str]]] = []
        while len(batch) < self.batch_size and self.position < len(self.paths):
            path = self.paths[self.position]
            # Номер из имени согласован с форматом разметки ground-truth. (например, "000123.jpg" → frame_id=123)
            match = re.search(r"(\d+)", path.stem)
            frame_id = int(match.group(1)) if match else self.position
            batch.append((frame_id, read_image(str(path)), str(path)))
            self.position += 1
        return batch

    def reset(self) -> None:
        """Перемещает позицию чтения обратно на первое изображение.
        Нужно в main.py: после чтения первого батча для определения размера кадра
        мы возвращаемся в начало и читаем пайплайном снова."""
        self.position = 0

    def release(self) -> None:
        """Освобождает ресурсы; для каталогов дополнительное освобождение не нужно."""
        return


class VideoFrameReader(FrameReader):
    """Последовательно читает кадры ВИДЕОфайла через OpenCV."""

    def __init__(self, video_path: str, batch_size: int = 1) -> None:
        """Открывает видео, сохраняет FPS и инициализирует счетчик кадров."""
        super().__init__(batch_size)
        self.capture = cv2.VideoCapture(video_path)
        if not self.capture.isOpened():
            raise ValueError("Cannot open video: {}".format(video_path))
        self.frame_id = 0
        # FPS нужен, чтобы потом корректно записать видео с тем же темпом.
        # Frames Per Second — сколько кадров в секунду в видео.
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS)) or 25.0

    def read_batch(self) -> List[Tuple[int, np.ndarray, Optional[str]]]:
        """Читает из capture до заполнения пакета или конца видео."""
        batch: List[Tuple[int, np.ndarray, Optional[str]]] = []
        while len(batch) < self.batch_size:
            ok, frame = self.capture.read()
            if not ok:
                break
            batch.append((self.frame_id, frame, None))
            self.frame_id += 1
        return batch

    def release(self) -> None:
        """Закрывает открытый OpenCV-источник видео."""
        self.capture.release()

# ───────────────── ЗАПИСЬ ──────────
class FrameWriter(ABC):
    """Базовый интерфейс пакетной записи обработанных кадров."""

    @staticmethod
    def create(path: str, frame_width: int, frame_height: int, fps: float = 25.0) -> "FrameWriter":
        """Выбирает тип writer-а по расширению: изображения или видео."""
        destination = Path(path)
        if destination.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            return DirectoryFrameWriter(str(destination), frame_width, frame_height)
        if destination.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"}:
            return VideoFrameWriter(str(destination), frame_width, frame_height, fps)
        return DirectoryFrameWriter(str(destination), frame_width, frame_height)

    @abstractmethod
    def write_batch(self, items: Iterable[Tuple[int, np.ndarray]]) -> None:
        """Записывает пакет обработанных кадров в назначенный выход."""
        pass

    def write_all(self, items: Iterable[Tuple[int, np.ndarray]]) -> None:
        """Записывает все переданные элементы одним вызовом batch-интерфейса."""
        self.write_batch(items)

    @abstractmethod
    def release(self) -> None:
        """Завершает запись и освобождает ресурсы."""
        pass


class DirectoryFrameWriter(FrameWriter):
    """Сохраняет кадры отдельными JPEG-файлами в каталоге."""

    def __init__(self, directory: str, frame_width: int, frame_height: int) -> None:
        """Создает каталог назначения; размеры кадров для JPEG не нужны."""
        del frame_width, frame_height
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def write_batch(self, items: Iterable[Tuple[int, np.ndarray]]) -> None:
        """Сохраняет каждый кадр с шестизначным номером в имени."""
        for frame_id, frame in items:
            cv2.imwrite(str(self.directory / "{:06d}.jpg".format(frame_id)), frame)

    def release(self) -> None:
        """Освобождает ресурсы; отдельный файл для кадра закрывается автоматически."""
        return


class VideoFrameWriter(FrameWriter):
    """Записывает кадры в видеофайл с учетом формата MP4."""

    def __init__(self, path: str, frame_width: int, frame_height: int, fps: float = 25.0) -> None:
        """Создает временное AVI для MP4 либо непосредственно другой формат видео."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.destination = destination
        self.temporary_path: Optional[Path] = None

        # OpenCV VideoWriter на разных сборках не умеет надёжно писать mp4
        # (нет нужного кодека). Пишем MJPG в AVI, а потом перекодируем ffmpeg-ом.
        if destination.suffix.lower() == ".mp4":
            self.temporary_path = destination.with_name(destination.stem + "_temporary.avi")
            self.writer_path = str(self.temporary_path)
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        else:
            self.writer_path = str(destination)
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")

        self.writer = cv2.VideoWriter(self.writer_path, fourcc, fps, (frame_width, frame_height))
        if not self.writer.isOpened():
            raise ValueError("Cannot create video writer: {}".format(path))

    def write_batch(self, items: Iterable[Tuple[int, np.ndarray]]) -> None:
        """Передает все кадры пакета OpenCV VideoWriter."""
        for _, frame in items:
            self.writer.write(frame)

    def release(self) -> None:
        """Закрывает writer и перекодирует временный AVI в совместимый MP4."""
        self.writer.release()
        if self.temporary_path is not None:
            command = [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-i",
                str(self.temporary_path),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.destination),
            ]
            completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if completed.returncode != 0:
                error = completed.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError("Failed to encode MP4 video: {}".format(error))
            self.temporary_path.unlink(missing_ok=True)
