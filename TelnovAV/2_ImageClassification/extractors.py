"""Четыре метода извлечения локальных признаков: SIFT, ORB и две CNN."""

from abc import ABC, abstractmethod
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)
CLASSICAL = ("sift", "orb")


class FeatureExtractor(ABC):
    """Общий интерфейс; выход любого экстрактора — N×D float32."""
    @staticmethod
    def create(name, **params):
        # Фабрика создаёт конкретный класс. None означает «взять default».
        if name not in EXTRACTORS:
            raise ValueError(f"Неизвестный экстрактор: {name}")
        return EXTRACTORS[name](**{k: v for k, v in params.items() if v is not None})

    @abstractmethod
    def detect_and_compute(self, image):
        """Преобразует исходное BGR-фото в матрицу локальных дескрипторов."""

    @abstractmethod
    def get_params(self):
        """Возвращает параметры для восстановления того же экстрактора из модели."""


class ClassicalExtractor(FeatureExtractor):
    """Общая логика SIFT и ORB: масштабирование, серый цвет, ключевые точки."""
    def __init__(self, image_size=640, nfeatures=1000):
        if image_size < 32 or nfeatures < 1:
            raise ValueError("image_size >= 32, nfeatures >= 1")
        self.image_size, self.nfeatures = image_size, nfeatures
        self.detector = self.make_detector()

    @abstractmethod
    def make_detector(self):
        """Создаёт объект детектора OpenCV."""

    @abstractmethod
    def postprocess(self, descriptor):
        """Переводит дескрипторы в подходящую для K-means форму."""

    def detect_and_compute(self, image):
        h, w = image.shape[:2]
        # Обе стороны умножаем на один коэффициент; не растягиваем малые фото.
        scale = min(1.0, self.image_size / max(h, w))
        if scale < 1:
            image = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                               interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # У очень маленького изображения нет достаточной окрестности точек.
        if min(gray.shape) < 16:
            return np.empty((0, self.dim), np.float32)
        # None — без маски. Координаты KeyPoint не нужны обычному BoW.
        _, descriptors = self.detector.detectAndCompute(gray, None)
        return self.postprocess(descriptors) if descriptors is not None else np.empty((0, self.dim), np.float32)

    def get_params(self):
        return {"image_size": self.image_size, "nfeatures": self.nfeatures}


class SIFTExtractor(ClassicalExtractor):
    """SIFT: экстремумы DoG, ориентация и гистограммы градиентов 4×4×8."""
    name, dim = "sift", 128

    def make_detector(self):
        return cv2.SIFT_create(nfeatures=self.nfeatures)

    def postprocess(self, descriptor):
        # RootSIFT: p=d/sum(d), затем sqrt(p). L2-норма результата равна 1.
        d = descriptor.astype(np.float32)
        return np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1e-12))


class ORBExtractor(ClassicalExtractor):
    """ORB: ориентированные FAST-точки и бинарные BRIEF-признаки."""
    name, dim = "orb", 256

    def make_detector(self):
        return cv2.ORB_create(nfeatures=self.nfeatures, WTA_K=2, fastThreshold=10)

    def postprocess(self, descriptor):
        # 32 байта → 256 отдельных битов. Квадрат L2 между битовыми векторами
        # равен расстоянию Хэмминга, чего нельзя сказать об упакованных байтах.
        return np.unpackbits(descriptor, axis=1).astype(np.float32)


class CnnExtractorBase(FeatureExtractor):
    """Извлекает пространственную карту обученной CNN до заданного слоя."""
    MEAN = np.array([0.485, 0.456, 0.406], np.float32) # средние по каналам R, G, B
    STD = np.array([0.229, 0.224, 0.225], np.float32)  # стандартные отклонения по каналам R, G, B

    def __init__(self, layer=None, input_size=288, device="auto"):
        # Ленивый импорт: SIFT/ORB не требуют загрузки PyTorch в память.
        import torch
        from torchvision.models.feature_extraction import create_feature_extractor
        if input_size < 32:
            raise ValueError("Размер входа CNN должен быть >=32.")
        self.torch = torch
        self.layer = layer or self.default_layer # выбор слоя
        self.input_size = input_size
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                                   if device == "auto" else device) # выбор устройства cuda - если доступна, иначе cpu
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads())) # ограничение потоков cpu
        # ImageNet-веса скачиваются при первом запуске; случайные веса не применяются.
        model = self.build_model().eval() # Создание модели и перевод в eval(инференса)
        # FX оставляет граф до указанного узла и возвращает словарь с его выходом.
        # Если слой не существует, torchvision выдаёт ошибку.
        self.network = create_feature_extractor(model, return_nodes={self.layer: "features"}) # Обрезка сети до нужного слоя
        self.network.to(self.device).eval().requires_grad_(False)
        logger.info("%s: слой %s, устройство %s", self.name, self.layer, self.device)

    @abstractmethod
    def build_model(self):
        """Создаёт сеть с фиксированным набором предварительно обученных весов."""

    def preprocess(self, image):
        # Меньшая сторона становится 288; не делаем center crop, чтобы не
        # отрезать часть здания. У очень вытянутого фото длинная сторона <=1024.
        h, w = image.shape[:2]
        scale = min(self.input_size / min(h, w), 1024 / max(h, w))
        size = (max(1, round(w*scale)), max(1, round(h*scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(image, size, interpolation=interpolation), cv2.COLOR_BGR2RGB)
        # ImageNet mean/std: сначала перевод 0..255 → 0..1, затем (x-μ)/σ.
        normalized = (rgb.astype(np.float32)/255.0 - self.MEAN) / self.STD # Нормировка
        # HWC → CHW, добавляем batch 1; copy делает память непрерывной.
        # HWC - высота, ширина, каналы; CHW - каналы, высота, ширина; 
        # batch - ось, после CHW не хватает первой оси — размера батча N. Сеть всегда ждёт 4D тензор: (N, C, H, W)
        return self.torch.from_numpy(normalized.transpose(2, 0, 1).copy()).unsqueeze(0)

    def detect_and_compute(self, image):
        # inference_mode и eval отключают обучение, Dropout и обновление BatchNorm.
        with self.torch.inference_mode():
            output = self.network(self.preprocess(image).to(self.device))["features"]
        if output.ndim != 4:
            raise ValueError("Выберите свёрточный слой с выходом B×C×H×W.")
        # Убираем batch, меняем оси C,H,W → H,W,C, одна строка на ячейку карты.
        c = output.shape[1]
        d = output[0].permute(1, 2, 0).reshape(-1, c).cpu().float().numpy()
        # L2-нормировка: сравниваем направление векторов, а не их амплитуду.
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)

    def get_params(self):
        # Устройство не сохраняем: модель, обученную на GPU, можно читать на CPU.
        return {"layer": self.layer, "input_size": self.input_size}


class ResNet50Extractor(CnnExtractorBase):
    """ResNet-50: остаточные блоки, layer4 имеет 2048 каналов."""
    name, default_layer = "resnet50", "layer4"

    def build_model(self):
        from torchvision.models import ResNet50_Weights, resnet50
        return resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)


class EfficientNetB0Extractor(CnnExtractorBase):
    """EfficientNet-B0: MBConv-блоки, features.8 имеет 1280 каналов."""
    name, default_layer = "efficientnet_b0", "features.8"

    def build_model(self):
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        return efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)


EXTRACTORS = {cls.name: cls for cls in (SIFTExtractor, ORBExtractor, ResNet50Extractor, EfficientNetB0Extractor)}
