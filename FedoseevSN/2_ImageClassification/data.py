from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from abc import ABC, abstractmethod

import cv2
import numpy as np


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as BGR; supports Windows paths containing Cyrillic characters."""
    path = str(path)
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int


class DataLoader(ABC):
    """Интерфейс источника размеченных изображений."""
    @abstractmethod
    def list_samples(self, split: str) -> list[Sample]:
        ...

    @abstractmethod
    def class_name(self, label: int) -> str:
        ...


class LandmarksDataLoader(DataLoader):
    """Dataset loader for trainval/test/{NNSUDataset,ExtDataset}/class/image."""

    SOURCES = ("NNSUDataset", "ExtDataset")

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        train_root = self.root / "trainval"
        test_root = self.root / "test"
        if not train_root.is_dir() or not test_root.is_dir():
            raise FileNotFoundError(
                f"Ожидается структура {self.root}/trainval и {self.root}/test"
            )
        self.classes = self._find_classes()
        if not self.classes:
            raise ValueError(f"В {train_root} и {test_root} не найдены классы")
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

    def _find_classes(self) -> list[str]:
        names: set[str] = set()
        for split in ("trainval", "test"):
            for source in self.SOURCES:
                base = self.root / split / source
                if base.is_dir():
                    names.update(p.name for p in base.iterdir() if p.is_dir())
        return sorted(names)

    def list_samples(self, split: str) -> list[Sample]:
        if split not in ("trainval", "test"):
            raise ValueError("split должен быть trainval или test")
        samples: list[Sample] = []
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        for source in self.SOURCES:
            base = self.root / split / source
            if not base.is_dir():
                continue
            for class_dir in sorted(p for p in base.iterdir() if p.is_dir()):
                if class_dir.name not in self.class_to_idx:
                    continue
                label = self.class_to_idx[class_dir.name]
                for path in sorted(class_dir.rglob("*")):
                    if path.is_file() and path.suffix.lower() in extensions:
                        samples.append(Sample(path, label))
        return samples

    def class_name(self, label: int) -> str:
        return self.classes[int(label)]
