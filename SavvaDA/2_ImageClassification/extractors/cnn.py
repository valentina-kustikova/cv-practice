import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from torch import nn
from torch.nn import functional as F

from torchvision.models import (
    resnet18,
    ResNet18_Weights,
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
    efficientnet_b0,
    EfficientNet_B0_Weights
)

from .base import FeatureExtractor


class CnnExtractorBase(FeatureExtractor):

    def __init__(
        self,
        model: nn.Module,
        weights,
        device: str = "cpu",
        layer: str = "layer4",
        full_image: bool = False
    ):
        # Переносим сеть на нужное устройство и отключаем обучение
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()  # использует накопленные running mean/std, не обновляет их по батчу, все нейроны не обнуляются и те же самые
        
        self.model.requires_grad_(False)
        # поскольку обучения итак не происходит, то можно отключить вычисление градиентов 
        # для всех параметров сети, чтобы ускорить прямой проход и снизить потребление памяти

        self.layer = layer
        self.full_image = full_image

        # Находим нужный модуль по имени
        self.target_layer = self._find_layer(layer)

        # Размерность определим по количеству каналов при первом извлечении
        self.descriptor_size = None
        # настраиваем преобразования для входного изображения
        self.preprocess = self._build_preprocess(weights)


# возвращает список имён всех модулей сети, кроме пустого имени самой сети
    def get_layer_names(self) -> list[str]:
        # Пустое имя соответствует самой сети, его не включаем
        return [name for name, _ in self.model.named_modules() if name]

# Находит модуль по имени
    def _find_layer(self, layer: str) -> nn.Module:
        if not layer:
            raise ValueError("Layer name must not be empty")

        try:
            return self.model.get_submodule(layer)
        except AttributeError as error:
            raise ValueError(
                f"Unknown layer: {layer}. "
                f"Available layers: {', '.join(self.get_layer_names())}"
            ) from error

    
    def _build_preprocess(self, weights):
        # Берём стандартные преобразования для выбранных весов
        preprocess = weights.transforms()

        if not self.full_image:
            return preprocess

        # Для полного кадра меняем размер пропорционально, без центральной обрезки
        # Интерполяцию и параметры нормализации берём из настроек весов
        return transforms.Compose([
            transforms.Resize(
                size=256,
                max_size=512,
                interpolation=preprocess.interpolation,
                antialias=True
            ),
            transforms.ToTensor(),  # преобразует в тензор (C, H, W) и нормирует в [0, 1]
            transforms.Normalize(  # по цветовым каналам с известными средним и стандартным отклонением
                mean=preprocess.mean,
                std=preprocess.std
            )
        ])


# подготовливаем изображение, возвращаем его новую версию
    def _prepare_image(self, image: np.ndarray) -> torch.Tensor:
        # OpenCV хранит каналы в порядке BGR, сети нужен RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        tensor = self.preprocess(pil_image)

        # Добавляем размерность батча: (C, H, W) -> (1, C, H, W)
        tensor = tensor.unsqueeze(0)
        return tensor.to(self.device)

# Извлекаем выход (карту признаков) выбранного слоя с помощью hook
    def _extract_layer_features(self, tensor: torch.Tensor) -> torch.Tensor:
        # Сюда hook запишет выход выбранного слоя
        captured = {}
 
        def save_features(module, inputs, output):
            # Копируем тензор, чтобы следующие слои не изменили его in-place
            if isinstance(output, torch.Tensor):
                captured["output"] = output.detach().clone()
            else:
                captured["output"] = None

        # Hook срабатывает после выполнения выбранного модуля
        handle = self.target_layer.register_forward_hook(save_features)

        try:
            # Выполняем прямой проход через всю сеть
            # Итоговый ответ сети не нужен, нас интересует выход hook
            self.model(tensor)
        finally:
            # Удаляем hook даже при ошибке, чтобы они не накапливались
            handle.remove()

        if "output" not in captured:
            raise RuntimeError(f"Layer was not executed: {self.layer}")

        # Для Bag of Features нужны пространственные карты признаков
        features = captured["output"]
        if features is None or features.ndim != 4 or features.shape[0] != 1:
            raise ValueError(
                f"Layer {self.layer} must return a tensor of shape (1, C, H, W)"
            )

        # Если один модуль вызывается несколько раз, берём его последний выход
        return features

    def _postprocess(self, features: torch.Tensor) -> np.ndarray:
        # Убираем размерность батча и получаем форму (C, H, W)
        features = features.squeeze(0)
        channels, height, width = features.shape
        self.descriptor_size = channels

        # Для каждой пространственной позиции собираем значения всех каналов
        # (C, H, W) -> (H, W, C) -> (H * W, C)
        descriptors = features.permute(1, 2, 0).reshape(
            height * width, channels
        )

        # Нормализуем каждый дескриптор отдельно по L2-норме
        descriptors = F.normalize(descriptors, p=2, dim=1)

        # Возвращаем массив NumPy на CPU в формате float32
        return descriptors.cpu().numpy().astype(np.float32, copy=False)

    def detect_and_compute(
        self,
        image: np.ndarray
    ) -> tuple[list[cv2.KeyPoint], np.ndarray]:
        tensor = self._prepare_image(image)

        with torch.inference_mode():  # дополнительно отключает вычисление градиентов, хотя уже сделали на параметрах
            features = self._extract_layer_features(tensor)  # извлекаем карту признаков выбранного слоя
            descriptors = self._postprocess(features) # превращаем в нумпай массив дескрипторов

        # CNN не возвращает список ключевых точек OpenCV
        return [], descriptors


class ResNet18Extractor(CnnExtractorBase):

    def __init__(
        self,
        device: str = "cpu",
        layer: str = "layer4",
        full_image: bool = False
    ):
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)

        # Передаём полную сеть в общий класс, без Sequential и срезов
        super().__init__(
            model=model,
            weights=weights,
            device=device,
            layer=layer,
            full_image=full_image
        )

        # Для часто используемых слоёв заранее указываем известную размерность.
        # Для остальных слоёв она определяется автоматически при извлечении признаков.
        self.descriptor_size = {"layer3": 256, "layer4": 512}.get(layer)


class MobileNetV3SmallExtractor(CnnExtractorBase):

    def __init__(
        self,
        device: str = "cpu",
        layer: str = "features",
        full_image: bool = False
    ):
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = mobilenet_v3_small(weights=weights)

        super().__init__(
            model=model,
            weights=weights,
            device=device,
            layer=layer,
            full_image=full_image
        )

        if layer == "features":
            self.descriptor_size = 576


class EfficientNetB0Extractor(CnnExtractorBase):

    def __init__(
        self,
        device: str = "cpu",
        layer: str = "features.5",
        full_image: bool = False
    ):
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=weights)

        super().__init__(
            model=model,
            weights=weights,
            device=device,
            layer=layer,
            full_image=full_image
        )
