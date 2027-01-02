"""Загрузка изображений, в том числе из структуры набора ННГУ."""
from abc import ABC, abstractmethod
from pathlib import Path
import re

import cv2
import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_image(path):
    # imdecode корректно работает и с русскими именами файлов в Windows.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


class DataLoader(ABC):
    @abstractmethod
    def load(self):
        pass


class ArchitectureDataLoader(DataLoader):
    def __init__(self, directory):
        self.directory = Path(directory)

    def load(self):
        if not self.directory.is_dir():
            raise ValueError(f"Нет папки с данными: {self.directory}")
        paths, labels = [], []
        for path in sorted(self.directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            folders = path.relative_to(self.directory).parts[:-1]
            # В наборе ННГУ между выборкой и классом есть NNSUDataset/ExtDataset.
            classes = [folder for folder in folders if re.match(r"^\d{2}_", folder)]
            if not folders:
                raise ValueError("Изображения должны лежать в подпапках классов")
            label = classes[-1] if classes else folders[0]
            if label in {"train", "trainval", "test", "NNSUDataset", "ExtDataset"}:
                raise ValueError("Укажите папку одной выборки с подпапками классов")
            paths.append(path)
            labels.append(label)
        if not paths:
            raise ValueError("В папке не найдены изображения")
        return paths, np.array(labels)
