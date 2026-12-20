from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np
import torch
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet50,
)


def resize_keep_aspect(image: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale == 1.0:
        return image
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


class FeatureExtractor(ABC):
    def __init__(self, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Запрошен CUDA, но torch.cuda.is_available() == False")
        self.device = torch.device(device)

    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def get_params(self) -> dict:
        pass

    @staticmethod
    def create(name: str, **params) -> "FeatureExtractor":
        table = {
            "sift": SiftExtractor,
            "orb": OrbExtractor,
            "resnet50": ResNet50Extractor,
            "efficientnet_b0": EfficientNetB0Extractor,
        }
        if name not in table:
            raise ValueError(f"Неизвестный экстрактор: {name}")
        return table[name](**params)


class ClassicalExtractor(FeatureExtractor):
    def __init__(self, image_size: int = 640, nfeatures: int = 1000, device: str = "cpu"):
        super().__init__(device)
        self.image_size = int(image_size)
        self.nfeatures = int(nfeatures)

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        image = resize_keep_aspect(image, self.image_size)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def get_params(self) -> dict:
        return {"image_size": self.image_size, "nfeatures": self.nfeatures, "device": "cpu"}


class SiftExtractor(ClassicalExtractor):
    def __init__(self, image_size: int = 640, nfeatures: int = 1000, device: str = "cpu"):
        super().__init__(image_size, nfeatures, device)
        self.detector = cv2.SIFT_create(nfeatures=self.nfeatures)

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        _, desc = self.detector.detectAndCompute(self._prepare(image), None)
        if desc is None:
            return np.empty((0, 128), dtype=np.float32)
        # RootSIFT
        desc = desc.astype(np.float32)
        desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-12)
        return np.sqrt(desc)


class OrbExtractor(ClassicalExtractor):
    def __init__(self, image_size: int = 640, nfeatures: int = 1000, device: str = "cpu"):
        super().__init__(image_size, nfeatures, device)
        self.detector = cv2.ORB_create(nfeatures=self.nfeatures, fastThreshold=10)

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        _, desc = self.detector.detectAndCompute(self._prepare(image), None)
        if desc is None:
            return np.empty((0, 256), dtype=np.float32)
        # Expand binary descriptors to 0/1 float vectors. Euclidean squared distance
        # between these vectors equals Hamming distance.
        bits = np.unpackbits(desc, axis=1).astype(np.float32)
        return bits


class CnnExtractorBase(FeatureExtractor):
    def __init__(self, input_size: int = 288, device: str = "auto"):
        super().__init__(device)
        self.input_size = int(input_size)
        self.model = None
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def _input_tensor(self, image: np.ndarray) -> torch.Tensor:
        h, w = image.shape[:2]
        scale = self.input_size / min(h, w)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        image = cv2.resize(image, (nw, nh), interpolation=interpolation)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        arr = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        tensor = torch.from_numpy(arr).to(self.device, dtype=torch.float32).unsqueeze(0) / 255.0
        return (tensor - self.mean) / self.std

    @torch.inference_mode()
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        self.model.eval()
        x = self._input_tensor(image)
        features = self._forward_features(x).squeeze(0)  # C,H,W
        desc = features.flatten(1).transpose(0, 1).contiguous()
        desc = torch.nn.functional.normalize(desc, p=2, dim=1)
        return desc.float().cpu().numpy()

    @abstractmethod
    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def get_params(self) -> dict:
        return {"input_size": self.input_size, "device": "auto"}


class EfficientNetB0Extractor(CnnExtractorBase):
    def __init__(self, input_size: int = 288, device: str = "auto"):
        super().__init__(input_size, device)
        self.model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT).to(self.device).eval()

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # features[8] is the final 1280-channel convolutional feature map.
        for layer in list(self.model.features)[:9]:
            x = layer(x)
        return x


class ResNet50Extractor(CnnExtractorBase):
    def __init__(self, input_size: int = 288, device: str = "auto"):
        super().__init__(input_size, device)
        self.model = resnet50(weights=ResNet50_Weights.DEFAULT).to(self.device).eval()

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        return m.layer4(x)
