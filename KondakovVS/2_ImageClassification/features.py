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
    def create(name):
        extractors = {
            "sift": SiftExtractor,
            "orb": OrbExtractor,
            "resnet50": ResNet50Extractor,
            "efficientnet_b0": EfficientNetExtractor,
        }
        return extractors[name]()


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
    def __init__(self):
        import torch

        self.torch = torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.network, weights = self.load_network() # вычисляем признаки и инфу о весах
        self.network.eval() # переключаем в режим применения а не обучения
        self.transform = weights.transforms() # правила подготовки фото для подобранных весов

    @abstractmethod
    def load_network(self):
        """Вернуть часть сети до классификации и описание её готовых весов."""

    def detect_and_compute(self, image):
        from PIL import Image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # BGR -> RGB
        batch = self.transform(Image.fromarray(rgb)).unsqueeze(0) # создаем Pillow изображение, подготовливаем и добавляем размер 1 в начало (сеть ожидает размер в начале)
        with self.torch.inference_mode(): # режим использованиия
            feature_map = self.network(batch)[0] # пропускаем фото через сеть и берем резульат единств. фото ((2048 - кол-во чисел в каждой позиции, 7, 7 - сетка на выходе сети))
        channels = feature_map.shape[0] # кол-во карт которые вернула нейросеть (карта это отдельный канал признаков в виде сетки)
        return feature_map.permute(1, 2, 0).reshape(-1, channels).numpy() # делаем строка столбец канал, разворачиваем в обычную таблицу


class ResNet50Extractor(CnnExtractorBase): # реснет50 но берем только часть которая вычисляет признаки
    def load_network(self):
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V1 # веса полученные при обучении ResNet50 на ImageNet
        model = resnet50(weights=weights)
        return self.torch.nn.Sequential(*list(model.children())[:-2]), weights # откидываем оценки классов и возвращаем только признаки


class EfficientNetExtractor(CnnExtractorBase):
    def load_network(self):
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        return efficientnet_b0(weights=weights).features, weights