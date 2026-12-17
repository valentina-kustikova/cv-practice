"""Загрузка размеченных наборов данных."""
import logging
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class DataLoader(ABC):
    """Интерфейс загрузки размеченного набора данных.

    Наследник знает, как набор хранится на диске, и реализует два метода:
    find_classes (упорядоченные имена классов) и list_samples (пары путь - класс).
    Изображения не читаются: возвращаются только пути, чтобы не держать набор в памяти.
    """

    def __init__(self, root: str):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Каталог набора данных не найден: {self.root}")
        self.class_names: List[str] = self.find_classes()
        if not self.class_names:
            raise ValueError(f"В наборе данных {self.root} не найдено ни одного класса")

    @abstractmethod
    def find_classes(self) -> List[str]:
        """Упорядоченный список имён классов; номер класса - индекс в этом списке."""

    @abstractmethod
    def list_samples(self, split: str) -> List[Tuple[Path, str]]:
        """Пары (путь к изображению, имя класса) выборки split: 'train' или 'test'."""

    def load(self, split: str) -> Tuple[List[Path], np.ndarray]:
        """Пути к изображениям выборки и номера их классов."""
        samples = self.list_samples(split)
        if not samples:
            raise ValueError(f"Выборка '{split}' пуста")
        index = {name: i for i, name in enumerate(self.class_names)}
        unknown = sorted({name for _, name in samples} - set(index))
        if unknown:
            raise ValueError(f"В выборке '{split}' есть классы, которых нет в обучающей: {unknown}")
        paths = [p for p, _ in samples]
        labels = np.array([index[name] for _, name in samples])
        counts = Counter(name for _, name in samples)
        log.info("Выборка %s: %d изображений, %d классов, от %d до %d на класс",
                 split, len(paths), len(counts), min(counts.values()), max(counts.values()))
        return paths, labels


class LandmarksDataLoader(DataLoader):
    """Набор «достопримечательности городов РФ» (ННГУ).

    Исходная структура архива (имя папки = имя класса):

        Dataset/trainval/NNSUDataset/<класс>/*.jpg
        Dataset/trainval/ExtDataset/<класс>/*.jpg
        Dataset/test/NNSUDataset/<класс>/*.jpg
        Dataset/test/ExtDataset/<класс>/*.jpg

    Источники NNSUDataset и ExtDataset объединяются внутри класса. Поддерживается
    и «плоский» вариант trainval/<класс>/**/*.jpg. Корнем можно указать как Dataset,
    так и папку выше. Обучающая выборка (train) - это trainval.
    """

    SPLIT_DIRS = {"train": "trainval", "test": "test"}
    SOURCES = {"nnsudataset", "extdataset"}

    def __init__(self, root: str):
        root_path = Path(root)
        if (root_path / "Dataset" / "trainval").is_dir() and not (root_path / "trainval").is_dir():
            root_path = root_path / "Dataset"  # корень указан на уровень выше
        super().__init__(str(root_path))

    def _split_dir(self, split: str) -> Path:
        if split not in self.SPLIT_DIRS:
            raise ValueError("split должен быть 'train' или 'test'")
        directory = self.root / self.SPLIT_DIRS[split]
        if not directory.is_dir():
            raise FileNotFoundError(f"Не найден каталог выборки '{split}': {directory}")
        return directory

    def _class_dirs(self, split: str):
        """Пары (имя класса, каталог с картинками) с учётом подпапок-источников."""
        for child in sorted(p for p in self._split_dir(split).iterdir() if p.is_dir()):
            if child.name.lower() in self.SOURCES:
                for class_dir in sorted(p for p in child.iterdir() if p.is_dir()):
                    yield class_dir.name, class_dir
            else:
                yield child.name, child

    def find_classes(self) -> List[str]:
        return sorted({name for name, _ in self._class_dirs("train")})

    def list_samples(self, split: str) -> List[Tuple[Path, str]]:
        samples = []
        for name, class_dir in self._class_dirs(split):
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    samples.append((path, name))
        return samples


DATA_LOADERS = {"landmarks": LandmarksDataLoader}
