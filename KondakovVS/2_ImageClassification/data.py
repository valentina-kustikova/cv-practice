"""Загрузка разметки: название папки означает класс фотографии."""

from abc import ABC, abstractmethod


class DataLoader(ABC):
    @abstractmethod
    def samples(self, split):
        """Вернуть пары (путь к фото, название класса) для указанной выборки."""


class NnsuDataLoader(DataLoader):
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    SOURCES = {"extdataset", "nnsudataset", "ext", "nnsu"}

    def __init__(self, root):
        self.root = root

    def samples(self, split):
        directory = self.root / split
        if not directory.is_dir():
            raise FileNotFoundError(f"Нет папки {directory}. Передайте --data с путём к папке trainval и test.")

        folders = sorted(path for path in directory.iterdir() if path.is_dir()) # папки источники
        class_folders = [path for path in folders if path.name.lower() not in self.SOURCES] # папки классы
        if not class_folders:
            for source in folders:
                if source.name.lower() in self.SOURCES:
                    class_folders.extend(sorted(path for path in source.iterdir() if path.is_dir()))

        samples = []
        for class_folder in class_folders:
            for path in sorted(class_folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in self.EXTENSIONS:
                    samples.append((path, class_folder.name))
        if not samples:
            raise ValueError(f"В папке {directory} нет размеченных изображений.")
        return samples