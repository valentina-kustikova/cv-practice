"""Извлечение локальных признаков: классические методы (OpenCV) и нейросети (PyTorch)."""
import logging
from abc import ABC, abstractmethod

import cv2
import numpy as np

from utils import resize_keep_aspect

log = logging.getLogger(__name__)


class FeatureExtractor(ABC):
    """Интерфейс извлечения локальных дескрипторов из изображения."""

    name = None
    default_classifier = "logreg"  # классификатор по умолчанию для этого типа признаков
    default_pca = None             # размерность PCA перед K-средними (None - без PCA)

    @staticmethod
    def create(name: str, **params) -> "FeatureExtractor":
        """Фабричный метод: создаёт экстрактор по имени. Параметры со значением None отбрасываются."""
        if name not in EXTRACTORS:
            raise ValueError(f"Неизвестный метод признаков '{name}'. Доступны: {', '.join(EXTRACTORS)}")
        params = {k: v for k, v in params.items() if v is not None}
        return EXTRACTORS[name](**params)

    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        """Принимает BGR-изображение, возвращает дескрипторы float32 размера N x D (N может быть 0)."""

    @abstractmethod
    def get_params(self) -> dict:
        """Параметры конструктора: сохраняются в файл модели, чтобы пересоздать такой же экстрактор."""


# ----------------------------------------------------------------------------
# Классические методы (OpenCV)
# ----------------------------------------------------------------------------
class ClassicalExtractor(FeatureExtractor, ABC):
    """Общая часть SIFT и ORB: уменьшение с сохранением пропорций, серое изображение, detectAndCompute."""

    descriptor_size = None

    def __init__(self, image_size: int = 640, nfeatures: int = 1000):
        if image_size <= 0 or nfeatures <= 0:
            raise ValueError("image_size и nfeatures должны быть положительными")
        self.image_size = image_size
        self.nfeatures = nfeatures
        self.detector = self.create_detector()

    @abstractmethod
    def create_detector(self):
        """Создаёт детектор OpenCV."""

    def postprocess(self, descriptors: np.ndarray) -> np.ndarray:
        """Приводит дескрипторы OpenCV к float32-матрице N x D."""
        return descriptors.astype(np.float32)

    def get_params(self) -> dict:
        return {"image_size": self.image_size, "nfeatures": self.nfeatures}

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(resize_keep_aspect(image, self.image_size), cv2.COLOR_BGR2GRAY)
        _, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None:  # на изображении не нашлось ни одной точки
            return np.empty((0, self.descriptor_size), dtype=np.float32)
        return self.postprocess(descriptors)


class SiftExtractor(ClassicalExtractor):
    """SIFT: экстремумы разности гауссиан, дескриптор из гистограмм градиентов 4x4x8 = 128.

    Дескрипторы переводятся в RootSIFT: L1-нормировка и квадратный корень. Евклидово
    расстояние между такими векторами соответствует ядру Хеллингера.
    """

    name = "sift"
    descriptor_size = 128

    def create_detector(self):
        return cv2.SIFT_create(nfeatures=self.nfeatures)

    def postprocess(self, descriptors):
        descriptors = descriptors.astype(np.float32)
        descriptors /= descriptors.sum(axis=1, keepdims=True) + 1e-7
        return np.sqrt(descriptors)


class OrbExtractor(ClassicalExtractor):
    """ORB: углы FAST на пирамиде масштабов и бинарный дескриптор rBRIEF (256 бит).

    Биты распаковываются в вектор из 0 и 1: квадрат евклидова расстояния между такими
    векторами равен расстоянию Хэмминга, поэтому K-средние в евклидовом пространстве
    корректно группируют эти дескрипторы.
    """

    name = "orb"
    descriptor_size = 256

    def create_detector(self):
        # Пониженный порог FAST (по умолчанию 20) нужен, чтобы находить точки на гладких фасадах
        return cv2.ORB_create(nfeatures=self.nfeatures, fastThreshold=10)

    def postprocess(self, descriptors):
        return np.unpackbits(descriptors, axis=1).astype(np.float32)


# ----------------------------------------------------------------------------
# Нейросетевые методы (PyTorch)
# ----------------------------------------------------------------------------
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # порядок RGB
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prepare_cnn_input(image: np.ndarray, input_size: int, max_side: int) -> np.ndarray:
    """Предобработка BGR-изображения для сети: тензор 1 x 3 x H x W (float32, без PyTorch).

    1. Меньшая сторона приводится к input_size с сохранением пропорций (без обрезки и
       искажения); если большая сторона при этом превысит max_side, берётся max_side.
    2. BGR -> RGB: OpenCV читает BGR, а сети обучены на RGB.
    3. Деление на 255 и нормировка по каналам статистикой ImageNet: (x - mean) / std.
    4. Раскладка H x W x 3 -> 1 x 3 x H x W.
    """
    h, w = image.shape[:2]
    scale = input_size / min(h, w)
    if max(h, w) * scale > max_side:
        scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    rgb = cv2.cvtColor(cv2.resize(image, size, interpolation=interpolation), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def tensor_to_descriptors(tensor: np.ndarray) -> np.ndarray:
    """Карта C x H x W превращается в H*W дескрипторов длины C."""
    if tensor.ndim == 3:
        channels, height, width = tensor.shape
        descriptors = tensor.reshape(channels, height * width).T
    elif tensor.ndim == 2:
        descriptors = tensor
    elif tensor.ndim == 1:
        log.warning("Выбран слой с одним дескриптором на изображение")
        descriptors = tensor.reshape(1, -1)
    else:
        raise ValueError(f"Неподдерживаемая форма выхода: {tensor.shape}")
    descriptors = descriptors.astype(np.float32)
    norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
    return descriptors / (norms + 1e-7)


class CnnExtractorBase(FeatureExtractor, ABC):
    """Извлекает признаки выбранного по имени слоя предобученной сети."""

    default_classifier = "linear_svm"
    default_pca = 128
    default_layer = None

    def __init__(self, layer: str = None, input_size: int = 288, max_side: int = 800, device: str = "auto"):
        try:
            import torch
        except ImportError as exc:
            raise ImportError("Для нейросетевых признаков нужны PyTorch и torchvision "
                              "(pip install torch torchvision)") from exc
        if input_size < 32:
            raise ValueError("input_size должен быть не меньше 32")
        self.layer = layer or self.default_layer
        self.input_size = input_size
        self.max_side = max(max_side, input_size)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device.startswith("cuda") and not torch.cuda.is_available():
            log.warning("CUDA недоступна, используется CPU")
            device = "cpu"
        self.device = torch.device(device)

        self.model = self.build_model().eval().to(self.device)
        modules = dict(self.model.named_modules())
        if not self.layer or self.layer not in modules:
            raise ValueError(f"Нет слоя '{self.layer}'. Посмотрите: python main.py layers -e {self.name}")
        self._features = None
        # PyTorch вызовет эту функцию после вычисления выбранного слоя.
        self._hook_handle = modules[self.layer].register_forward_hook(self._save_output)
        log.info("Сеть %s, слой '%s' (%s), устройство %s", self.name, self.layer,
                 type(modules[self.layer]).__name__, self.device)

    @abstractmethod
    def build_model(self):
        """Создаёт модель torchvision с весами ImageNet."""

    def _save_output(self, module, inputs, output):
        """Forward-хук: PyTorch вызывает его сразу после forward выбранного слоя."""
        if isinstance(output, (tuple, list)):
            output = output[0]
        # clone: следующий слой может изменить тензор «на месте» (inplace ReLU), копия этого не боится
        self._features = output.detach().clone()

    def get_params(self) -> dict:
        return {"layer": self.layer, "input_size": self.input_size, "max_side": self.max_side}

    def get_layer_output(self, image: np.ndarray) -> np.ndarray:
        """Прямой проход сети; возвращает выход выбранного слоя без батча."""
        import torch

        x = torch.from_numpy(prepare_cnn_input(image, self.input_size, self.max_side)).to(self.device)
        self._features = None
        with torch.no_grad():
            self.model(x)
        if self._features is None:
            raise RuntimeError(f"Слой '{self.layer}' не участвует в прямом проходе сети {self.name}")
        return self._features[0].cpu().numpy()

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        return tensor_to_descriptors(self.get_layer_output(image))

    def print_layers(self, depth: int = 2, size: tuple = (288, 384)) -> None:
        """Печатает имена слоёв, их тип и форму выхода (хуки на все модули, один тестовый проход)."""
        import torch

        shapes, handles = {}, []
        for name, module in self.model.named_modules():
            if name and name.count(".") + 1 <= depth:
                def hook(m, i, o, name=name):
                    out = o[0] if isinstance(o, (tuple, list)) else o
                    shapes[name] = tuple(out.shape)
                handles.append(module.register_forward_hook(hook))
        try:
            with torch.no_grad():
                self.model(torch.zeros(1, 3, *size, device=self.device))
        finally:
            for handle in handles:
                handle.remove()
        modules = dict(self.model.named_modules())
        print(f"Слои сети {self.name} (вход 1 x 3 x {size[0]} x {size[1]}, глубина до {depth}):")
        for name, shape in shapes.items():
            print(f"  {name:28s} {type(modules[name]).__name__:22s} {shape}")


class ResNet50Extractor(CnnExtractorBase):
    """ResNet-50 (веса IMAGENET1K_V2). По умолчанию layer4: 2048 каналов, шаг 32 пикселя.

    Промежуточные слои тоже доступны: layer3 (1024 канала, шаг 16) даёт в 4 раза больше дескрипторов.
    """

    name = "resnet50"
    default_layer = "layer4"

    def build_model(self):
        from torchvision.models import ResNet50_Weights, resnet50
        return resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)


class EfficientNetExtractor(CnnExtractorBase):
    """EfficientNet-B0: по умолчанию последняя пространственная карта features.8."""

    name = "efficientnet_b0"
    default_layer = "features.8"

    def build_model(self):
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        return efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)


EXTRACTORS = {
    "sift": SiftExtractor,
    "orb": OrbExtractor,
    "resnet50": ResNet50Extractor,
    "efficientnet_b0": EfficientNetExtractor,
}
