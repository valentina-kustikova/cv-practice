
from abc import ABC, abstractmethod

import cv2
import numpy as np

class FeatureExtractor(ABC):

    @abstractmethod
    def detect_and_compute(
        self,
        image: np.ndarray
    ) -> tuple[list[cv2.KeyPoint], np.ndarray]:

        pass

    @staticmethod
    def create(
        method: str,
        **kwargs
    ) -> "FeatureExtractor":

        method = method.strip().lower()

        if method in ("sift", "kaze"):

            from .classical import ClassicalExtractor

            return ClassicalExtractor(
                method=method,
                **kwargs
            )

        if method == "resnet18":

            from .cnn import ResNet18Extractor

            return ResNet18Extractor(
                **kwargs
            )

        if method == "mobilenet_v3_small":

            from .cnn import MobileNetV3SmallExtractor

            return MobileNetV3SmallExtractor(
                **kwargs
            )

        # Извлечение признаков с помощью EfficientNet-B0
        if method == "efficientnet_b0":

            from .cnn import EfficientNetB0Extractor

            return EfficientNetB0Extractor(
                **kwargs
            )

        raise ValueError(
            f"Unknown feature extraction method: {method}"
        )