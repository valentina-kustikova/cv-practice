from abc import ABC, abstractmethod
import utils
import os

class DataLoader(ABC):
    @abstractmethod
    def load(self, path):
        pass

class CitiesDataLoader(DataLoader):
    def load(self, path):
        images = []
        labels = []
        paths = []
        dataset = os.listdir(path)
        if dataset is None:
            raise ValueError(f"Не удалось прочитать датасет: {path}. Возможно, его не существует")
        dirs = [x for x in dataset if os.path.isdir(os.path.join(path, x))]
        for i in dirs:
            full_i = os.path.join(path, i)
            dir = os.listdir(full_i)
            for j in dir:
                if j.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img = utils.read_image(os.path.join(full_i, j))
                    images.append(img)
                    labels.append(i)
                    paths.append(os.path.join(full_i, j))
        return images, labels, paths


