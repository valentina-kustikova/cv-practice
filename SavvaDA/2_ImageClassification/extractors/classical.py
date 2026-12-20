
import cv2
import numpy as np

from .base import FeatureExtractor


class ClassicalExtractor(FeatureExtractor):

    def __init__(
        self,
        method: str = "sift",
        max_features: int = 400,
        max_side: int = 800
    ):

        if max_features <= 0:
            raise ValueError("max_features must be positive")

        if max_side <= 0:
            raise ValueError("max_side must be positive")

        self.method = method.lower()
        self.max_features = max_features
        self.max_side = max_side

        if self.method == "sift":

            self.detector = cv2.SIFT_create(
                nfeatures=self.max_features
            )

        elif self.method == "kaze":

            self.detector = cv2.KAZE_create(
                extended=False,
                upright=False  // устойчивость к поворотам
            )

        else:

            raise ValueError(
                f"Unknown classical method: {method}"
            )

        self.descriptor_size = (
            self.detector.descriptorSize()
        )

    def _prepare_image(
        self,
        image: np.ndarray
    ) -> np.ndarray:

        height, width = image.shape[:2]

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        scale = min(
            1.0,
            self.max_side / max(height, width)
        )

        if scale < 1.0:

            new_width = max(1, round(width * scale))
            new_height = max(1, round(height * scale))

            gray = cv2.resize(
                gray,
                (new_width, new_height),
                interpolation=cv2.INTER_AREA
            )

        return gray

    def detect_and_compute(
        self,
        image: np.ndarray
    ) -> tuple[list[cv2.KeyPoint], np.ndarray]:

        gray = self._prepare_image(image)

        keypoints, descriptors = (
            self.detector.detectAndCompute(
                gray,
                None  # нет маски, так как мы хотим найти ключевые точки по всему изображению
            )
        )

        if descriptors is None or len(keypoints) == 0:

            return [], np.empty(
                (0, self.descriptor_size),
                dtype=np.float32
            )

        keypoints = list(keypoints)

        if len(keypoints) > self.max_features:

            responses = np.array(
                [kp.response for kp in keypoints]
            )

            indices = np.argsort(
                -responses
            )[:self.max_features]

            keypoints = [
                keypoints[i] for i in indices
            ]

            descriptors = descriptors[indices]

        # Convert keypoint coordinates back
        # to the original image scale.

        original_h, original_w = image.shape[:2]
        resized_h, resized_w = gray.shape[:2]

        scale_x = original_w / resized_w
        scale_y = original_h / resized_h

        for kp in keypoints:

            x, y = kp.pt

            kp.pt = (
                x * scale_x,
                y * scale_y
            )

            kp.size *= (scale_x + scale_y) / 2

        return keypoints, descriptors.astype(
            np.float32,
            copy=False  # не копировать данные, если они уже в нужном формате
        )
