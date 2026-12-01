"""Загрузка набора достопримечательностей. Изображения хранятся по классам."""

from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
import logging
import re

import cv2
import numpy as np

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_image(path):
    """Читает фото как H×W×3 uint8 в порядке BGR, включая пути с кириллицей."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Нет изображения: {path}")
    # fromfile читает сжатые байты; imdecode превращает их в матрицу пикселей.
    # Такой способ поддерживает русские имена файлов и папок в Windows.
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if image is None:
        raise ValueError(f"Не удалось прочитать фото: {path}")
    return image


def class_id(folder):
    """Первые цифры имени — метка. 00_Other и 00_other → одна метка '00'."""
    match = re.match(r"^(\d{1,2})(?:[_\s-]|$)", folder)
    if match and 0 <= int(match.group(1)) <= 28:
        return match.group(1).zfill(2)
    return None


class DataLoader(ABC):
    """Интерфейс загрузчика: конкретный наследник знает структуру датасета."""

    @abstractmethod
    def list_samples(self, split):
        """Возвращает пары (путь, код класса) и словарь названий."""
        raise NotImplementedError

    def load(self, split):
        # zip(*) превращает список пар в отдельные списки путей и меток.
        samples, names = self.list_samples(split)
        if not samples:
            raise ValueError(f"Выборка {split} пуста.")
        paths, labels = zip(*samples)
        logger.info("%s: %d изображений, %d классов; %s",
                    split, len(paths), len(names), dict(sorted(Counter(labels).items())))
        return list(paths), np.array(labels), names


class LandmarksDataLoader(DataLoader):
    """Dataset/{trainval,test}/{NNSUDataset,ExtDataset}/NN_название/фото."""
    SOURCES = ("NNSUDataset", "ExtDataset")

    def __init__(self, root="Dataset"):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Нет папки {self.root}. Вставьте Dataset рядом с main.py.")

    def list_samples(self, split):
        # 'train' в CLI соответствует папке 'trainval', test — папке test.
        if split not in ("train", "test"):
            raise ValueError("split должен быть train или test.")
        directory = self.root / ("trainval" if split == "train" else "test")
        if not directory.is_dir():
            raise FileNotFoundError(f"Нет папки {directory}")
        samples, names = [], {}
        for source in self.SOURCES:
            source_dir = directory / source
            if not source_dir.is_dir():
                logger.warning("Пропущен отсутствующий источник: %s", source_dir)
                continue
            for folder in sorted(source_dir.iterdir()):
                if not folder.is_dir():
                    continue  # CSV с источниками, README и т.п. не являются классами.
                label = class_id(folder.name)
                if label is None:
                    continue
                # rglob ищет фото и во вложенных подпапках; расширение без учёта регистра.
                files = [p for p in sorted(folder.rglob("*"))
                         if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
                if files:
                    # Одинаковый числовой код из двух источников — один класс.
                    names.setdefault(label, "00_Other" if label == "00" else folder.name)
                    samples.extend((p, label) for p in files)
        return samples, names
