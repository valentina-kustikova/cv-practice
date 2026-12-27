"""Единая обёртка OpenCV DNN для трёх форматов выхода YOLO."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from data import Image


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    box: tuple  # x1, y1, x2, y2 (координаты исходного изображения)


def output_rows(output, columns):
    """Проверяем форму выхода и приводим её к N x columns."""
    rows = np.asarray(output)
    if rows.ndim == 3 and rows.shape[0] == 1:
        rows = rows[0]
    if rows.ndim != 2:
        raise ValueError(f"Неожиданная форма ONNX-выхода: {rows.shape}")
    if rows.shape[1] == columns:
        return rows
    if rows.shape[0] == columns:
        return rows.T
    raise ValueError(f"Неожиданная форма ONNX-выхода: {rows.shape}; нужно {columns} признаков")


class ModelWrapper(ABC):
    size = 640
    scale = 1 / 255
    swap_rb = True
    centered = True

    def __init__(self, weights, classes, confidence=0.25, nms_iou=0.45):
        if "car" not in classes:
            raise ValueError("В списке классов должен быть класс car (COCO)")
        if not (0 < confidence <= 1 and 0 < nms_iou <= 1):
            raise ValueError("Пороги должны принадлежать (0, 1]")
        self.classes = classes
        self.car_id = classes.index("car")
        self.confidence = confidence
        self.nms_iou = nms_iou
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Не найден ONNX-файл: {weights}")
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(weights, dtype=np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    @staticmethod
    def create(name, weights, classes, confidence=0.25, nms_iou=0.45):
        wrappers = {"yolov5": YOLOv5, "yolov8": YOLOv8, "yolox": YOLOX}
        if name not in wrappers:
            raise ValueError(f"Неизвестная модель: {name}")
        return wrappers[name](weights, classes, confidence, nms_iou)

    def set_input(self, frame):
        self.image = Image(frame)
        blob = self.image.to_tensor(self.size, self.scale, self.swap_rb, self.centered)
        self.net.setInput(blob)

    def inference(self):
        return self.net.forward()

    @abstractmethod
    def decode(self, output):
        """Возвращает рамки cx,cy,w,h и матрицу уверенности по классам."""

    def process_output(self, output):
        boxes, scores = self.decode(output)
        if not len(boxes):
            return []
        best_classes = np.argmax(scores, axis=1)
        confidences = scores[:, self.car_id]
        keep = (best_classes == self.car_id) & (confidences >= self.confidence)
        keep &= np.isfinite(boxes).all(axis=1) & np.isfinite(confidences)
        boxes = self.image.to_original(boxes[keep])
        confidences = confidences[keep]
        sizes = boxes[:, 2:] - boxes[:, :2]
        valid = (sizes[:, 0] > 0) & (sizes[:, 1] > 0)
        boxes, confidences, sizes = boxes[valid], confidences[valid], sizes[valid]
        if not len(boxes):
            return []
        # NMSBoxes принимает x,y,width,height, а не x1,y1,x2,y2.
        xywh = np.column_stack((boxes[:, :2], sizes))
        indices = cv2.dnn.NMSBoxes(xywh.tolist(), confidences.tolist(), self.confidence, self.nms_iou)
        return [Detection("car", float(confidences[i]), tuple(float(x) for x in boxes[i]))
                for i in np.asarray(indices, dtype=int).reshape(-1)]

    def detect(self, frame):
        self.set_input(frame)
        return self.process_output(self.inference())


class YOLOv5(ModelWrapper):
    def decode(self, output):
        # 4 координаты, objectness, 80 оценок классов.
        rows = output_rows(output, 5 + len(self.classes))
        return rows[:, :4], rows[:, 4:5] * rows[:, 5:]


class YOLOv8(ModelWrapper):
    def decode(self, output):
        # 4 координаты, 80 оценок классов; отдельного objectness нет.
        rows = output_rows(output, 4 + len(self.classes))
        return rows[:, :4], rows[:, 4:]


class YOLOX(ModelWrapper):
    scale = 1.0
    swap_rb = False
    centered = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grid, self.strides = self.make_grid(self.size)

    @staticmethod
    def make_grid(size):
        grids, strides = [], []
        for stride in (8, 16, 32):
            h = w = size // stride
            yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            grids.append(np.stack((xx, yy), axis=-1).reshape(-1, 2))
            strides.append(np.full((h*w, 1), stride, dtype=np.float32))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides)

    def decode(self, output):
        rows = output_rows(output, 5 + len(self.classes))
        if len(rows) != len(self.grid):
            raise ValueError("YOLOX: нужен исходный ONNX с недекодированными рамками и входом 640x640")
        boxes = np.empty((len(rows), 4), dtype=np.float32)
        boxes[:, :2] = (rows[:, :2] + self.grid) * self.strides
        boxes[:, 2:] = np.exp(np.clip(rows[:, 2:4], -20, 20)) * self.strides
        return boxes, rows[:, 4:5] * rows[:, 5:]
