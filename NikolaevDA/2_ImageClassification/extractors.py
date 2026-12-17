import logging
from abc import ABC, abstractmethod

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    """Уменьшает изображение с сохранением пропорций, если большая сторона превышает max_side."""
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image
    scale = max_side / max(h, w)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


class FeatureExtractor(ABC):
    """Абстрактный базовый класс для извлечения локальных дескрипторов изображения."""

    name: str = ''

    @staticmethod
    def create(name: str, **params) -> 'FeatureExtractor':
        """Фабричный метод создания экстрактора признаков по его имени."""
        if name not in EXTRACTORS:
            available = ', '.join(EXTRACTORS)
            raise ValueError(f'Неизвестный экстрактор "{name}". Доступны: {available}')
        clean_params = {k: v for k, v in params.items() if v is not None}
        return EXTRACTORS[name](**clean_params)

    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        """Извлекает дескрипторы BGR-изображения в виде матрицы N x D (float32)."""

    @abstractmethod
    def get_params(self) -> dict:
        """Возвращает параметры экстрактора для сериализации в файл модели."""


class ClassicalExtractor(FeatureExtractor):
    """Базовый класс для классических детекторов и дескрипторов OpenCV."""

    descriptor_size: int = 0

    def __init__(self, image_size: int = 640, nfeatures: int = 1000):
        if image_size <= 0 or nfeatures <= 0:
            raise ValueError('Параметры image_size и nfeatures должны быть положительными')
        self.image_size = image_size
        self.nfeatures = nfeatures
        self.detector = self.create_detector()

    @abstractmethod
    def create_detector(self):
        """Создаёт и возвращает экземпляр детектора OpenCV."""

    def postprocess(self, keypoints, descriptors: np.ndarray) -> np.ndarray:
        """Постобработка дескрипторов OpenCV в вещественную матрицу float32."""
        return descriptors.astype(np.float32)

    def get_params(self) -> dict:
        return {'image_size': self.image_size, 'nfeatures': self.nfeatures}

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        resized = resize_max_side(image, self.image_size)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) == 0:
            return np.empty((0, self.descriptor_size), dtype=np.float32)
        return self.postprocess(keypoints, descriptors)


class SiftExtractor(ClassicalExtractor):
    """Экстрактор SIFT с преобразованием RootSIFT (L1-нормировка + квадратный корень)."""

    name = 'sift'
    descriptor_size = 128

    def create_detector(self):
        return cv2.SIFT_create(nfeatures=self.nfeatures)

    def postprocess(self, keypoints, descriptors: np.ndarray) -> np.ndarray:
        desc = descriptors.astype(np.float32)
        desc /= desc.sum(axis=1, keepdims=True) + 1e-7
        return np.sqrt(desc)


class AkazeExtractor(ClassicalExtractor):
    """Экстрактор AKAZE (нелинейное масштабное пространство, бинарный дескриптор MLDB).

    При превышении nfeatures отбираются ключевые точки с наибольшим откликом.
    Бинарные дескрипторы (61 байт = 488 бит) распаковываются в вещественные векторы из 0 и 1,
    благодаря чему квадрат евклидова расстояния в K-means совпадает с расстоянием Хэмминга.
    """

    name = 'akaze'
    descriptor_size = 488

    def __init__(self, image_size: int = 640, nfeatures: int = 1000, threshold: float = 0.001):
        if threshold <= 0:
            raise ValueError('Порог AKAZE (threshold) должен быть положительным')
        self.threshold = threshold
        super().__init__(image_size=image_size, nfeatures=nfeatures)

    def create_detector(self):
        return cv2.AKAZE_create(threshold=self.threshold)

    def get_params(self) -> dict:
        params = super().get_params()
        params['threshold'] = self.threshold
        return params

    def postprocess(self, keypoints, descriptors: np.ndarray) -> np.ndarray:
        if len(keypoints) > self.nfeatures:
            responses = np.array([kp.response for kp in keypoints], dtype=np.float32)
            top_idx = np.argpartition(responses, -self.nfeatures)[-self.nfeatures:]
            descriptors = descriptors[top_idx]
        return np.unpackbits(descriptors, axis=1).astype(np.float32)


class CnnExtractorBase(FeatureExtractor):
    """Базовый класс для извлечения локальных признаков с произвольного слоя CNN (PyTorch)."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, layer: str, input_size: int = 288):
        import torch
        from torchvision.models.feature_extraction import create_feature_extractor, get_graph_node_names

        if input_size < 32:
            raise ValueError('Параметр input_size должен быть не меньше 32')

        self.layer = layer
        self.input_size = input_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        base_model = self.build_model().eval()
        try:
            self.model = create_feature_extractor(base_model, return_nodes=[self.layer]).to(self.device)
        except ValueError as exc:
            _, eval_nodes = get_graph_node_names(base_model)
            sample_nodes = ', '.join(eval_nodes[-10:])
            raise ValueError(
                f'В модели "{self.name}" не найден слой "{self.layer}". '
                f'Примеры доступных слоёв: {sample_nodes}'
            ) from exc

        logger.info(
            'Загружена CNN %s (слой: %s, input_size: %d, устройство: %s)',
            self.name,
            self.layer,
            self.input_size,
            self.device,
        )

    @abstractmethod
    def build_model(self):
        """Создаёт и возвращает предобученную модель torchvision."""

    def get_params(self) -> dict:
        return {'layer': self.layer, 'input_size': self.input_size}

    def preprocess(self, image: np.ndarray):
        """Предобработка BGR-изображения для подачи в CNN.

        1. Масштабирование с сохранением пропорций так, чтобы меньшая сторона стала равна input_size.
        2. Преобразование BGR -> RGB.
        3. Масштабирование значений пикселей в [0, 1] и стандартизация по статистикам ImageNet.
        4. Перестановка осей HWC -> 1 x C x H x W.
        """
        import torch

        h, w = image.shape[:2]
        scale = self.input_size / min(h, w)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(image, new_size, interpolation=interp)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        norm = (rgb.astype(np.float32) / 255.0 - self.IMAGENET_MEAN) / self.IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1)))
        return tensor.unsqueeze(0)

    def extract_feature_map(self, image: np.ndarray) -> np.ndarray:
        """Выполняет прямой проход до слоя self.layer и возвращает выходной тензор как numpy-массив."""
        import torch

        batch = self.preprocess(image).to(self.device)
        with torch.no_grad():
            outputs = self.model(batch)
        return outputs[self.layer][0].cpu().numpy()

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        """Преобразует карту признаков слоя в матрицу L2-нормированных локальных дескрипторов N x C."""
        fmap = self.extract_feature_map(image)
        if fmap.ndim == 3:
            c, fh, fw = fmap.shape
            descriptors = fmap.reshape(c, fh * fw).T.astype(np.float32)
        elif fmap.ndim == 1:
            descriptors = fmap.reshape(1, -1).astype(np.float32)
        else:
            descriptors = fmap.reshape(-1, fmap.shape[-1]).astype(np.float32)

        norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
        descriptors /= norms + 1e-7
        return descriptors


class EfficientNetB0Extractor(CnnExtractorBase):
    """EfficientNet-B0 с весами IMAGENET1K_V1 (по умолчанию слой features.8, 1280 каналов)."""

    name = 'efficientnet_b0'

    def __init__(self, layer: str = 'features.8', input_size: int = 288):
        super().__init__(layer=layer, input_size=input_size)

    def build_model(self):
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        return efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)


class ConvNeXtTinyExtractor(CnnExtractorBase):
    """ConvNeXt-Tiny с весами IMAGENET1K_V1 (по умолчанию слой features.7, 768 каналов)."""

    name = 'convnext_tiny'

    def __init__(self, layer: str = 'features.7', input_size: int = 288):
        super().__init__(layer=layer, input_size=input_size)

    def build_model(self):
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        return convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)


EXTRACTORS: dict[str, type[FeatureExtractor]] = {
    cls.name: cls
    for cls in (SiftExtractor, AkazeExtractor, EfficientNetB0Extractor, ConvNeXtTinyExtractor)
}
CLASSICAL_EXTRACTORS = ('sift', 'akaze')
CNN_EXTRACTORS = ('efficientnet_b0', 'convnext_tiny')
