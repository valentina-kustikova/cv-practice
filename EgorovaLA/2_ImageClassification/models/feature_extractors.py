import hashlib
import os
import logging
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

logger = logging.getLogger(__name__)
MODEL_DIR = Path(__file__).resolve().parent


class FeatureExtractor(ABC):
    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        pass

    @property
    @abstractmethod
    def descriptor_dim(self) -> int:
        pass

    @staticmethod
    def create(method: str, **kwargs) -> "FeatureExtractor":
        name = method.lower()
        if name == "sift":
            return SIFTExtractor(**kwargs)
        elif name == "orb":
            return ORBExtractor(**kwargs)
        elif name == "akaze":
            return AKAZEExtractor(**kwargs)
        elif name == "resnet18":
            return ResNet18Extractor(**kwargs)
        elif name == "mobilenet_v2":
            return MobileNetV2Extractor(**kwargs)
        elif name == "efficientnet_b0":
            return EfficientNetB0Extractor(**kwargs)
        elif name == "efficientnet_v2_s":
            return EfficientNetV2SExtractor(**kwargs)
        else:
            raise ValueError(
                f"Неизвестный метод: '{method}'. "
                f"Доступны: sift, orb, akaze, resnet18, mobilenet_v2, efficientnet_b0, efficientnet_v2_s"
            )


class ClassicalExtractor(FeatureExtractor):
    def __init__(self, detector, dim: int):
        self._detector = detector
        self._dim = dim

    @property
    def descriptor_dim(self) -> int:
        return self._dim

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, descriptors = self._detector.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) == 0:
            return np.zeros((1, self._dim), dtype=np.float32)
        return descriptors.astype(np.float32)


class SIFTExtractor(ClassicalExtractor):
    def __init__(self, nfeatures: int = 500, **_):
        super().__init__(cv2.SIFT_create(nfeatures=nfeatures), dim=128)


class ORBExtractor(ClassicalExtractor):
    def __init__(self, nfeatures: int = 500, **_):
        super().__init__(cv2.ORB_create(nfeatures=nfeatures), dim=32)


class AKAZEExtractor(ClassicalExtractor):
    def __init__(self, **_):
        super().__init__(cv2.AKAZE_create(), dim=61)


class CnnExtractorBase(FeatureExtractor):
    def __init__(
        self,
        model: nn.Module,
        layer_name: str,
        input_size: int = 224,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layer_name = layer_name
        self.input_size = input_size
        self.model = model.to(self.device).eval()
        self._features: Optional[torch.Tensor] = None
        self._conv_layers = {}

        modules = dict(self.model.named_modules())
        if layer_name not in modules:
            available = [name for name in modules.keys() if name]
            raise ValueError(
                f"Слой '{layer_name}' не найден. "
                f"Доступно слоёв: {len(available)}. Примеры: {available[:15]}"
            )

        target_layer = modules[layer_name]
        target_layer.register_forward_hook(self._hook_fn)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self._dim = self._infer_descriptor_dim()
        logger.info("CNN слой '%s' подключен через хук (dim=%d)", layer_name, self._dim)

    def _hook_fn(self, _module, _inputs, output):
        # Следующий слой может изменить выход на месте (например, ReLU).
        self._features = output.detach().clone()

    def _infer_descriptor_dim(self) -> int:
        dummy = torch.zeros(1, 3, self.input_size, self.input_size, device=self.device)
        # Некоторые зарегистрированные модули обходятся в forward конкретного блока.
        called = set()
        def remember(module, _inputs, _output):
            called.add(module)

        handles = [m.register_forward_hook(remember) for m in self.model.modules()]
        try:
            with torch.no_grad():
                self.model(dummy)
        finally:
            for handle in handles:
                handle.remove()
        self._layers = [name for name, m in self.model.named_modules() if name and m in called]
        if self._features is None:
            raise ValueError(f"Модуль {self.layer_name} не вызывается в forward. Используйте --list_layers.")
        desc = self._tensor_to_descriptors(self._features)
        return int(desc.shape[1])

    @staticmethod
    def _tensor_to_descriptors(tensor: torch.Tensor) -> np.ndarray:
        if tensor.ndim == 4:
            fmap = tensor.squeeze(0)
            c, h, w = fmap.shape
            desc = fmap.permute(1, 2, 0).reshape(h * w, c)
        else:
            desc = tensor.reshape(1, -1)

        desc = desc.cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(desc, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return desc / norms

    def get_available_layers(self) -> List[str]:
        return self._layers.copy()

    def use_all_conv_layers(self, signature: dict) -> None:
        """Восстановить схему признаков обученных моделей all_conv_pool_l2_v1."""
        if signature.get("version") != "all_conv_pool_l2_v1":
            raise ValueError("Неизвестный формат многослойных признаков")
        layers = {name: m for name, m in self.model.named_modules() if isinstance(m, nn.Conv2d)}
        dim = sum(m.out_channels for m in layers.values())
        if (list(layers) != signature["layers"] or dim != signature["descriptor_dim"]
                or tuple(signature["grid_size"]) != (7, 7) or self.input_size != 224):
            raise ValueError("Слои, порядок каналов или сетка отличаются от использованных при обучении")

        weights_hash = hashlib.sha256()
        for name, tensor in self.model.state_dict().items():
            weights_hash.update(name.encode("utf-8"))
            weights_hash.update(tensor.cpu().numpy().tobytes())
        if weights_hash.hexdigest() != signature["weights_hash"]:
            raise ValueError("Веса CNN отличаются от весов, использованных при обучении")

        self._conv_layers = layers
        self._dim = dim
        logger.info("Восстановлены признаки %d свёрток, размерность 49 × %d", len(layers), dim)

    def _all_conv_descriptors(self, image: np.ndarray) -> np.ndarray:
        maps = {}
        handles = []

        def pool(module, _inputs, output):
            pooled = F.adaptive_avg_pool2d(output.detach(), (7, 7))
            maps[module] = F.normalize(pooled, p=2, dim=1)

        try:
            for layer in self._conv_layers.values():
                handles.append(layer.register_forward_hook(pool))
            self._forward(image)
        finally:
            for handle in handles:
                handle.remove()

        # Порядок каналов должен совпадать с порядком при обучении K-Means.
        combined = torch.cat([maps[layer] for layer in self._conv_layers.values()], dim=1)
        return combined[0].permute(1, 2, 0).reshape(49, self._dim).cpu().numpy()

    @property
    def descriptor_dim(self) -> int:
        return self._dim

    def _forward(self, image: np.ndarray) -> None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        self._features = None
        with torch.no_grad():
            _ = self.model(tensor)
        if self._features is None:
            raise RuntimeError(f"Модуль {self.layer_name} не был вызван.")

    def extract_tensors(self, image: np.ndarray, all_layers: bool = False):
        """Снимки выходов модулей за один проход по изображению."""
        if not all_layers:
            self._forward(image)
            return {self.layer_name: self._features.cpu().numpy()}

        outputs = {}
        handles = []

        def capture(name):
            def hook(_module, _inputs, output):
                # В ResNet один и тот же ReLU может вызываться несколько раз.
                key = name
                index = 1
                while key in outputs:
                    index += 1
                    key = f"{name}#{index}"
                outputs[key] = output.detach().cpu().numpy().copy()
            return hook

        try:
            for name, module in self.model.named_modules():
                if name:
                    handles.append(module.register_forward_hook(capture(name)))
            self._forward(image)
        finally:
            for handle in handles:
                handle.remove()
        return outputs

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        if self._conv_layers:
            return self._all_conv_descriptors(image)
        self._forward(image)
        return self._tensor_to_descriptors(self._features)


def _load_weights(model: nn.Module, weights_path: str) -> None:
    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict, strict=True)
        logger.info("Загружены локальные веса: %s", weights_path)
    else:
        logger.warning("Локальный файл весов %s не найден.", weights_path)


class EfficientNetB0Extractor(CnnExtractorBase):
    def __init__(
        self,
        layer_name: Optional[str] = None,
        weights_path: str = str(MODEL_DIR / "efficientnet_b0.pth"),
        device: Optional[str] = None,
        **_,
    ):
        if weights_path and os.path.exists(weights_path):
            model = models.efficientnet_b0(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        super().__init__(model=model, layer_name=layer_name or "features.8", input_size=320, device=device)


class EfficientNetV2SExtractor(CnnExtractorBase):
    def __init__(
        self,
        layer_name: Optional[str] = None,
        weights_path: str = str(MODEL_DIR / "efficientnet_v2_s.pth"),
        device: Optional[str] = None,
        **_,
    ):
        if weights_path and os.path.exists(weights_path):
            model = models.efficientnet_v2_s(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        super().__init__(model=model, layer_name=layer_name or "features.7", input_size=384, device=device)


class ResNet18Extractor(CnnExtractorBase):
    def __init__(
        self,
        layer_name: Optional[str] = None,
        weights_path: str = str(MODEL_DIR / "resnet18.pth"),
        device: Optional[str] = None,
        **_,
    ):
        if weights_path and os.path.exists(weights_path):
            model = models.resnet18(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        super().__init__(model=model, layer_name=layer_name or "layer4", input_size=224, device=device)


class MobileNetV2Extractor(CnnExtractorBase):
    def __init__(
        self,
        layer_name: Optional[str] = None,
        weights_path: str = str(MODEL_DIR / "mobilenet_v2.pth"),
        device: Optional[str] = None,
        **_,
    ):
        if weights_path and os.path.exists(weights_path):
            model = models.mobilenet_v2(weights=None)
            _load_weights(model, weights_path)
        else:
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        super().__init__(model=model, layer_name=layer_name or "features.18", input_size=224, device=device)
