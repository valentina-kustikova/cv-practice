import logging
import os
from abc import ABC, abstractmethod
from collections import Counter

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def read_image(path: str) -> np.ndarray:
    """Читает цветное изображение (BGR) в исходном размере.

    Использует np.fromfile + cv2.imdecode для корректной работы с путями,
    содержащими кириллицу в Windows.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Файл изображения не найден: {path}')
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Не удалось декодировать изображение: {path}')
    return image


class DataLoader(ABC):
    """Абстрактный интерфейс загрузки размеченного набора данных."""

    def __init__(self, root: str):
        if not os.path.isdir(root):
            raise FileNotFoundError(f'Директория набора данных не найдена: {root}')
        self.root = root
        self.class_names = self.find_classes()
        if not self.class_names:
            raise ValueError(f'В директории {root} не найдено ни одного класса')

    @abstractmethod
    def find_classes(self) -> list[str]:
        """Возвращает отсортированный список имён классов."""

    @abstractmethod
    def list_samples(self, split: str) -> list[tuple[str, str]]:
        """Возвращает список пар (путь_к_файлу, имя_класса) для выборки split ('train' или 'test')."""

    def load(self, split: str) -> tuple[list[str], np.ndarray]:
        """Возвращает список путей к изображениям и массив числовых меток классов."""
        samples = self.list_samples(split)
        if not samples:
            raise ValueError(f'Выборка "{split}" не содержит изображений')

        class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        unknown = {name for _, name in samples if name not in class_to_idx}
        if unknown:
            raise ValueError(f'В выборке "{split}" найдены неизвестные классы: {sorted(unknown)}')

        paths = [path for path, _ in samples]
        labels = np.array([class_to_idx[name] for _, name in samples], dtype=np.int64)
        counts = Counter(name for _, name in samples)
        logger.info(
            'Выборка %s: %d изображений, %d классов (от %d до %d на класс)',
            split,
            len(paths),
            len(counts),
            min(counts.values()),
            max(counts.values()),
        )
        return paths, labels


def _list_images_in_dir(directory: str) -> list[str]:
    return sorted(
        os.path.join(directory, fname)
        for fname in os.listdir(directory)
        if fname.lower().endswith(SUPPORTED_EXTENSIONS)
    )


class LandmarksDataLoader(DataLoader):
    """Загрузчик набора фотографий достопримечательностей городов РФ.

    Поддерживает структуру:
      <root>/trainval/{NNSUDataset, ExtDataset}/<class_name>/*.jpg
      <root>/test/{NNSUDataset, ExtDataset}/<class_name>/*.jpg
    """

    SPLIT_DIRS = {'train': 'trainval', 'test': 'test'}
    SOURCE_DIRS = ('NNSUDataset', 'ExtDataset')

    def _get_source_dirs(self, split: str) -> list[str]:
        if split not in self.SPLIT_DIRS:
            raise ValueError(f'Неизвестная выборка: {split}. Ожидается: {list(self.SPLIT_DIRS)}')
        split_path = os.path.join(self.root, self.SPLIT_DIRS[split])
        if not os.path.isdir(split_path):
            raise FileNotFoundError(f'Директория выборки "{split}" не найдена: {split_path}')
        sources = [
            os.path.join(split_path, src)
            for src in self.SOURCE_DIRS
            if os.path.isdir(os.path.join(split_path, src))
        ]
        if not sources:
            return [split_path]
        return sources

    def find_classes(self) -> list[str]:
        classes: set[str] = set()
        for src_dir in self._get_source_dirs('train'):
            for entry in os.listdir(src_dir):
                if os.path.isdir(os.path.join(src_dir, entry)):
                    classes.add(entry)
        return sorted(classes)

    def list_samples(self, split: str) -> list[tuple[str, str]]:
        samples: list[tuple[str, str]] = []
        for src_dir in self._get_source_dirs(split):
            for class_name in sorted(os.listdir(src_dir)):
                class_dir = os.path.join(src_dir, class_name)
                if os.path.isdir(class_dir):
                    for img_path in _list_images_in_dir(class_dir):
                        samples.append((img_path, class_name))
        return samples


DATA_LOADERS: dict[str, type[DataLoader]] = {
    'landmarks': LandmarksDataLoader,
}
