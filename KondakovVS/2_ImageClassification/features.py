"""Чтение фото и способы описать его небольшие участки числами."""

from abc import ABC, abstractmethod

import cv2
import numpy as np

FEATURE_NAMES = ("sift", "orb", "resnet50", "efficientnet_b0")


def read_image(path):
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if data.size:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) # декод из байтов в пиксели
        if image is not None:
            return image
    raise ValueError(f"Не удалось прочитать изображение: {path}")


class FeatureExtractor(ABC): # класс для выбора способа извлечения признаков
    @abstractmethod
    def detect_and_compute(self, image):
        """Вернуть таблицу, в которой каждая строка описывает один участок фото."""

    @staticmethod
    def create(name, layer=None): # layer - имя слоя нейросети (None = слой по умолчанию)
        extractors = {
            "sift": SiftExtractor,
            "orb": OrbExtractor,
            "resnet50": ResNet50Extractor,
            "efficientnet_b0": EfficientNetExtractor,
        }
        extractor = extractors[name]
        if issubclass(extractor, CnnExtractorBase): # имя слоя задаётся только для нейросетей
            return extractor(layer)
        return extractor()


class ClassicalExtractor(FeatureExtractor): # перевод в оттенки серого для sift и orb, уменьшение размера до 640 пикселей по длинной стороне
    def gray_image(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        scale = 640 / max(height, width)
        if scale < 1:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        return gray


class SiftExtractor(ClassicalExtractor): # находим заметные точки с помощью SIFT
    # SIFT ищет детали на нескольких масштабах фото и с разным размытием
    # Так одну и ту же деталь легче найти на снимках с разного расстояния
    # Вокруг точки смотрим, в каких направлениях и насколько сильно меняется яркость
    # Для описания берём 16 участков вокруг точки и 8 направлений на участок (128 чисел получаем)
    def __init__(self):
        self.detector = cv2.SIFT_create(nfeatures=400) # nfeatures - макс. кол-во ключевых точек

    def detect_and_compute(self, image):
        _, descriptors = self.detector.detectAndCompute(self.gray_image(image), None) # None  для поиска по всему фото
        if descriptors is None:
            return np.empty((0, 128), dtype=np.float32)
        return descriptors.astype(np.float32)


class OrbExtractor(ClassicalExtractor): # ORB пишет результаты как 256 битов для одной точки
    # ORB ищет углы (угол это точка вокруг которой яркость меняется сразу в нескольких направлениях)
    # Для каждого угла определяем ориентацию по яркости вокруг него и поворачиваем шаблон сравнений (шаблон задан заранее алгоритмом)
    # Затем 256 раз сравниваем яркость в двух местах: каждый ответ — один бит (0 или 1)
    # OpenCV хранит эти 256 битов в 32 байтах. Распаковываем их, чтобы BoW сравнивал биты по отдельности.
    def __init__(self):
        self.detector = cv2.ORB_create(nfeatures=400)

    def detect_and_compute(self, image):
        _, descriptors = self.detector.detectAndCompute(self.gray_image(image), None)
        if descriptors is None:
            return np.empty((0, 256), dtype=np.float32)
        return np.unpackbits(descriptors, axis=1).astype(np.float32)


class CnnExtractorBase(FeatureExtractor): # класс для извлечения признаков при помощи ResNet50 or EfficientNet-B0
    layer_name = None # значение по умолчанию задаёт подкласс; можно переопределить в конструкторе

    def __init__(self, layer_name=None): # layer_name - имя слоя, с которого берём признаки
        import torch
        from torchvision.models.feature_extraction import create_feature_extractor

        self.torch = torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.layer_name = layer_name or self.layer_name # аргумент конструктора важнее слоя по умолчанию
        if not self.layer_name:
            raise ValueError("Не задано имя слоя для извлечения признаков.")
        model, weights = self.load_network()
        # Просим torchvision вернуть выход конкретного блока, а не ответ классификатора
        try:
            self.network = create_feature_extractor(model, return_nodes={self.layer_name: "feature_map"})
        except (KeyError, ValueError, RuntimeError) as error:
            raise ValueError(
                f"Слой {self.layer_name!r} не найден в сети. "
                "Проверьте --layer (например, layer4 или features.8)."
            ) from error
        self.network.eval()
        self.transform = weights.transforms()

    @abstractmethod
    def load_network(self):
        """Загрузить модель и вернуть её вместе с настройками предобученных весов."""

    def detect_and_compute(self, image):
        from PIL import Image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        batch = self.transform(Image.fromarray(rgb)).unsqueeze(0)  # пачка из одного фото [размер пачки, каналы, высота, ширина].
        with self.torch.inference_mode():
            feature_map = self.network(batch)["feature_map"][0]  # прямой проход по сети, получаем тензор из словаря, выкидываем ось батча
        channels, height, width = feature_map.shape
        # (C,H,W) -> (H,W,C)
        # переводим оси H,W в одну ось для передачи в BoW. было матрица 7 на 7 где в каждой клетке 2048 чисел (после permute), а стало 49 строк по 2048 чисел
        # каждая строка это дескриптор одного участка 
        descriptors = feature_map.permute(1, 2, 0).reshape(height * width, channels)
        return descriptors.cpu().numpy() # переводим в numpy


class ResNet50Extractor(CnnExtractorBase): # реснет50 но берем только часть которая вычисляет признаки
    layer_name = "layer4" # режем дальше потому что дальше идут слои avgpool, fc. avgpool схлопывает сетку 7 на 7 в один вектор, а fc делает класссификацию. 

    def load_network(self):
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V1 # веса полученные при обучении ResNet50 на ImageNet
        return resnet50(weights=weights), weights


class EfficientNetExtractor(CnnExtractorBase):
    layer_name = "features.8" # дальше avgpool, classifier 

    def load_network(self):
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        return efficientnet_b0(weights=weights), weights
