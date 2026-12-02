"""Четыре способа получить локальные дескрипторы изображения."""
from abc import ABC, abstractmethod

import cv2
import numpy as np


class FeatureExtractor(ABC):
    @abstractmethod
    def detect_and_compute(self, image):
        pass

    @staticmethod
    def create(name, nfeatures=500):
        extractors = {"sift": SiftExtractor, "orb": OrbExtractor,
                      "resnet18": ResNet18Extractor, "mobilenet_v2": MobileNetExtractor}
        if name not in extractors:
            raise ValueError(f"Неизвестный метод: {name}")
        return extractors[name](nfeatures)


class ClassicalExtractor(FeatureExtractor):
    @abstractmethod
    def __init__(self, nfeatures=500):
        pass

    def detect_and_compute(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scale = min(1.0, 640 / max(gray.shape))
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale)
        _, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None:
            return np.empty((0, self.dimension), dtype=np.float32)
        if self.binary:
            # ORB хранит 256 бит в 32 байтах. Распаковываем их для K-средних.
            descriptors = np.unpackbits(descriptors, axis=1)
        return descriptors.astype(np.float32)


class SiftExtractor(ClassicalExtractor):
    def __init__(self, nfeatures=500):
        self.detector = cv2.SIFT_create(nfeatures=nfeatures)
        self.dimension = 128
        self.binary = False


class OrbExtractor(ClassicalExtractor):
    def __init__(self, nfeatures=500):
        self.detector = cv2.ORB_create(nfeatures=nfeatures)
        self.dimension = 256
        self.binary = True


class CnnExtractorBase(FeatureExtractor):
    @abstractmethod
    def __init__(self, nfeatures=500):
        pass

    def detect_and_compute(self, image):
        import torch
        from PIL import Image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self.transform(Image.fromarray(rgb)).unsqueeze(0)
        with torch.inference_mode():
            feature_map = self.network(tensor)[0]
        # Каждый участок карты признаков — отдельное визуальное описание.
        descriptors = feature_map.permute(1, 2, 0).reshape(-1, feature_map.shape[0])
        descriptors = descriptors.numpy()
        lengths = np.linalg.norm(descriptors, axis=1, keepdims=True)
        return (descriptors / np.maximum(lengths, 1e-8)).astype(np.float32)


class ResNet18Extractor(CnnExtractorBase):
    def __init__(self, nfeatures=500):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        network = resnet18(weights=weights)
        self.network = torch.nn.Sequential(*list(network.children())[:-2]).eval()
        self.transform = weights.transforms()


class MobileNetExtractor(CnnExtractorBase):
    def __init__(self, nfeatures=500):
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        weights = MobileNet_V2_Weights.IMAGENET1K_V2
        self.network = mobilenet_v2(weights=weights).features.eval()
        self.transform = weights.transforms()
