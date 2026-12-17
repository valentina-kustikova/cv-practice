
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from media import Image


@dataclass
class Detection:
    box: tuple
    class_id: int
    class_name: str
    confidence: float


class ModelWrapper(ABC):
    def __init__(
        self,
        model_path,
        class_names,
        input_size=640,
        confidence_threshold=0.25,
        nms_threshold=0.45,
        target_class_ids=(2,)
    ):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        if not class_names:
            raise ValueError("Class names are empty")

        self.class_names = class_names
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.target_class_ids = set(target_class_ids)

        if not self.target_class_ids:
            raise ValueError("Target classes are empty")

        if any(
            class_id < 0 or class_id >= len(class_names)
            for class_id in self.target_class_ids
        ):
            raise ValueError("Invalid target class ID")

        self.net = cv2.dnn.readNetFromONNX(
            str(self.model_path)
        )

        self.prepared_image = None

    def set_input(self, image):
        self.prepared_image = Image(
            image,
            self.input_size
        )

        self.net.setInput(
            self.prepared_image.tensor
        )

    def inference(self):
        if self.prepared_image is None:
            raise RuntimeError("Input image is not set")

        return self.net.forward()

    @abstractmethod
    def process_output(self, output):
        pass

    def detect(self, image):
        self.set_input(image)

        output = self.inference()

        return self.process_output(output)

    def _create_detections(
        self,
        boxes,
        class_ids,
        confidences
    ):
        candidate_boxes = []
        candidate_scores = []
        candidate_class_ids = []

        for box, class_id, confidence in zip(
            boxes,
            class_ids,
            confidences
        ):
            class_id = int(class_id)
            confidence = float(confidence)

            if class_id not in self.target_class_ids:
                continue

            if not np.isfinite(confidence):
                continue

            if confidence < self.confidence_threshold:
                continue

            if not np.isfinite(box).all():
                continue

            restored_box = self.prepared_image.restore_box(
                *box
            )

            if restored_box is None:
                continue

            x1, y1, x2, y2 = restored_box

            candidate_boxes.append([
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ])

            candidate_scores.append(confidence)
            candidate_class_ids.append(class_id)

        if not candidate_boxes:
            return []

        detections = []

        for class_id in self.target_class_ids:
            class_indices = [
                index
                for index, current_class in enumerate(
                    candidate_class_ids
                )
                if current_class == class_id
            ]

            if not class_indices:
                continue

            class_boxes = [
                candidate_boxes[index]
                for index in class_indices
            ]

            class_scores = [
                candidate_scores[index]
                for index in class_indices
            ]

            indices = cv2.dnn.NMSBoxes(
                class_boxes,
                class_scores,
                self.confidence_threshold,
                self.nms_threshold
            )

            if indices is None or len(indices) == 0:
                continue

            for index in np.asarray(indices).flatten():
                original_index = class_indices[index]

                x, y, width, height = candidate_boxes[
                    original_index
                ]

                detections.append(
                    Detection(
                        box=(
                            x,
                            y,
                            x + width,
                            y + height
                        ),
                        class_id=class_id,
                        class_name=self.class_names[
                            class_id
                        ].upper(),
                        confidence=candidate_scores[
                            original_index
                        ]
                    )
                )

        return detections


class YOLOv8Detector(ModelWrapper):
    def process_output(self, output):
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError(
                f"Unexpected YOLOv8 output shape: {output.shape}"
            )

        predictions = output[0]

        expected_features = 4 + len(self.class_names)

        if predictions.shape[0] == expected_features:
            predictions = predictions.T

        elif predictions.shape[1] != expected_features:
            raise ValueError(
                f"Unexpected YOLOv8 output shape: {output.shape}"
            )

        boxes = predictions[:, :4]
        class_scores = predictions[:, 4:]

        class_ids = np.argmax(
            class_scores,
            axis=1
        )

        confidences = np.max(
            class_scores,
            axis=1
        )

        return self._create_detections(
            boxes,
            class_ids,
            confidences
        )


class YOLOv5Detector(ModelWrapper):
    def process_output(self, output):
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError(
                f"Unexpected YOLOv5 output shape: {output.shape}"
            )

        predictions = output[0]

        expected_features = 5 + len(self.class_names)

        if predictions.shape[1] == expected_features:
            pass

        elif predictions.shape[0] == expected_features:
            predictions = predictions.T

        else:
            raise ValueError(
                f"Unexpected YOLOv5 output shape: {output.shape}"
            )

        boxes = predictions[:, :4]

        objectness = predictions[:, 4:5]
        class_scores = predictions[:, 5:] * objectness

        class_ids = np.argmax(
            class_scores,
            axis=1
        )

        confidences = np.max(
            class_scores,
            axis=1
        )

        return self._create_detections(
            boxes,
            class_ids,
            confidences
        )


def create_detector(
    model_name,
    model_path,
    class_names,
    input_size=640,
    confidence_threshold=0.25,
    nms_threshold=0.45
):
    model_types = {
        "yolov8n": YOLOv8Detector,
        "yolov8s": YOLOv8Detector,
        "yolov5s": YOLOv5Detector
    }

    model_name = model_name.lower()

    if model_name not in model_types:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return model_types[model_name](
        model_path=model_path,
        class_names=class_names,
        input_size=input_size,
        confidence_threshold=confidence_threshold,
        nms_threshold=nms_threshold
    )
