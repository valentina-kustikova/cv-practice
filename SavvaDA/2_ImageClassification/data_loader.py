
from abc import ABC, abstractmethod
from pathlib import Path


class DataLoader(ABC):
    """
    Абстрактный класс для загрузки наборов данных.
    """

    @abstractmethod
    def load(self, split):
        """
        Возвращает список путей к изображениям
        и соответствующих меток классов.
        """
        pass



class LandmarksDataLoader(DataLoader):
    """
    Загрузка набора изображений достопримечательностей.
    """

    IMAGE_EXTENSIONS = {
        ".jpg", ".jpeg", ".png", ".bmp",
        ".tiff", ".tif", ".webp"
    }

    def __init__(self, dataset_path, include_other=False):
        self.dataset_path = Path(dataset_path)
        self.include_other = include_other

    def load(self, split):

        if split not in ("trainval", "test"):
            raise ValueError(
                f"Неизвестная выборка: {split}"
            )

        split_path = self.dataset_path / split

        if not split_path.is_dir():
            raise FileNotFoundError(
                f"Директория не найдена: {split_path}"
            )

        samples = []

        for source in ("NNSUDataset", "ExtDataset"):

            source_path = split_path / source

            if not source_path.is_dir():
                raise FileNotFoundError(
                    f"Директория не найдена: {source_path}"
                )

            for class_dir in sorted(source_path.iterdir()):

                if not class_dir.is_dir():
                    continue

                class_name = class_dir.name.strip()

                if class_name == "00_Other":
                    if not self.include_other:
                        continue

                for image_path in sorted(class_dir.rglob("*")):

                    if not image_path.is_file():
                        continue

                    if image_path.suffix.lower() not in self.IMAGE_EXTENSIONS:
                        continue

                    samples.append(
                        (image_path, class_name)
                    )

        if not samples:
            raise ValueError(
                f"В выборке {split} не найдено изображений"
            )

        return samples
