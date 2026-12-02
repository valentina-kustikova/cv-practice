"""Загрузчик набора данных с чтением README.docx.

Структура набора:
    data/Dataset/
        README.docx
        trainval/<class_name>/*.jpg
        test/<class_name>/*.jpg
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class DataLoader(ABC):
    """Интерфейс загрузчика данных."""

    @abstractmethod
    def load(self, path: str) -> Tuple[List[str], List[str]]:
        raise NotImplementedError

    @abstractmethod
    def load_test(self, path: str) -> Tuple[List[str], List[str]]:
        raise NotImplementedError


class DatasetDataLoader(DataLoader):
    """Загрузчик для набора data/Dataset."""

    def __init__(
        self,
        train_subdir: str = "trainval",
        test_subdir: str = "test",
        readme_name: str = "README.docx",
    ):
        self.train_subdir = train_subdir
        self.test_subdir = test_subdir
        self.readme_name = readme_name

    # ---------- чтение README ----------

    def _read_readme(self, root: Path) -> str:
        readme_path = root / self.readme_name
        if not readme_path.exists():
            # на всякий случай ищем рекурсивно
            matches = list(root.rglob(self.readme_name))
            if not matches:
                raise FileNotFoundError(
                    f"{self.readme_name} не найден в {root}"
                )
            readme_path = matches[0]

        try:
            from docx import Document
        except ImportError as e:
            raise ImportError(
                "Для чтения README.docx установите python-docx: pip install python-docx"
            ) from e

        doc = Document(str(readme_path))
        text = "\n".join(p.text for p in doc.paragraphs)
        logger.info("README прочитан: %s (%d символов)", readme_path, len(text))
        return text

    # ---------- сбор изображений ----------

    @staticmethod
    def _resolve_split(root: Path, subdir: str) -> Path:
        candidate = root / subdir
        if candidate.is_dir():
            return candidate
        logger.warning("Папка '%s' не найдена в %s, использую корень", subdir, root)
        return root

    @staticmethod
    def _collect(split_dir: Path) -> Tuple[List[str], List[str]]:
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Директория не найдена: {split_dir}")

        class_dirs = sorted(d for d in split_dir.iterdir() if d.is_dir())
        if not class_dirs:
            raise RuntimeError(
                f"В {split_dir} нет подпапок с классами. "
                f"Ожидается <split>/<class_name>/*.jpg"
            )

        images: List[str] = []
        labels: List[str] = []
        for class_dir in class_dirs:
            label = class_dir.name
            for img_path in sorted(class_dir.rglob("*")):
                if img_path.is_file() and img_path.suffix.lower() in IMG_EXTS:
                    images.append(str(img_path))
                    labels.append(label)

        if not images:
            raise RuntimeError(f"В {split_dir} не найдено ни одного изображения")

        logger.info(
            "Загружено %d изображений, классов: %d (%s)",
            len(images),
            len(class_dirs),
            ", ".join(d.name for d in class_dirs),
        )
        return images, labels

    # ---------- публичный интерфейс ----------

    def load(self, path: str) -> Tuple[List[str], List[str]]:
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(f"Папка с данными не найдена: {root}")

        # читаем README (описание структуры / классов)
        readme_text = self._read_readme(root)
        logger.debug("Фрагмент README:\n%s", readme_text[:500])

        split_dir = self._resolve_split(root, self.train_subdir)
        return self._collect(split_dir)

    def load_test(self, path: str) -> Tuple[List[str], List[str]]:
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(f"Папка с данными не найдена: {root}")

        split_dir = self._resolve_split(root, self.test_subdir)
        return self._collect(split_dir)