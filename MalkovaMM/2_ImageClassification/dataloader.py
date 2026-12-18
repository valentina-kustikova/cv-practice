from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np
import logging
from utils import read_image

logger = logging.getLogger()

class DataLoader(ABC):
    def __init__(self, data_dir: str | Path, split: str | None):
        self.data_dir = Path(data_dir)
        self.split = split
    
    @abstractmethod
    def load_images(self) -> tuple[list[np.ndarray], list]:
        raise NotImplementedError

class LandmarkDataLoader(DataLoader):
    IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
    SUBSETS = ("NNSUDataset", "ExtDataset")
    
    def __init__(self, data_dir: str, split: str, include_other = False):
        super().__init__(data_dir=data_dir, split = split)
        self.include_other = include_other
    
    def load_images(self) -> tuple[list[np.ndarray], list]:
        if not self.split:
            raise ValueError("необходимо указать split (test/trainval)")
        split_dir = self.data_dir/self.split
        if not split_dir.exists():
            raise FileNotFoundError(f"директория {split_dir} не найдена")
        for subset in self.SUBSETS:
            subset_dir = split_dir/subset
            if not subset_dir.exists():
                continue
            for class_dir in sorted(subset_dir.iterdir()):
                if not class_dir.is_dir():
                    continue
                if not self.include_other and class_dir.name == "00_Other":
                    continue
                for imgpath in sorted(class_dir.iterdir()):
                    if imgpath.is_file() and imgpath.suffix.lower() in self.IMAGE_EXTENSIONS:
                        try:
                            image = read_image(imgpath)
                        except Exception as e:
                            logger.warning(f"пропущен файл {imgpath} : {e}")
                            continue
                        yield image, class_dir.name