"""Детектирование автомобилей через OpenCV DNN."""
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np


def read_classnames(path):
    """Читает названия классов в порядке выходов сети."""
    return Path(path).read_text(encoding="utf-8").splitlines()


class Image:
    """Масштабирует кадр с сохранением пропорций и дополняет его справа и снизу."""

    def __init__(self, frame, size):
        self.height, self.width = frame.shape[:2]
        self.scale = size / max(self.height, self.width)
        width = max(1, int(self.width * self.scale))
        height = max(1, int(self.height * self.scale))
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[:height, :width] = cv2.resize(frame, (width, height))
        self.blob = cv2.dnn.blobFromImage(canvas)


class ModelWrapper(ABC):
    """Объединяет предобработку, прямой проход и постобработку."""

    def __init__(self, net):
        self.net = net

    @abstractmethod
    def set_input(self, frame):
        """Подготавливает входной тензор."""

    @abstractmethod
    def process_output(self, output):
        """Переводит выход сети в рамки исходного кадра."""

    def inference(self, frame):
        """Возвращает найденные автомобили с оценками достоверности."""
        self.set_input(frame)
        return self.process_output(self.net.forward())


class YoloX(ModelWrapper):
    """Декодирует выходы YOLOX-Tiny."""

    def __init__(self, weights, size, classes, threshold):
        super().__init__(cv2.dnn.readNetFromONNX(str(weights)))
        self.size = size
        self.car = classes.index("car")
        self.threshold = threshold
        grids, strides = [], []
        for stride in (8, 16, 32):
            side = size // stride
            y, x = np.indices((side, side))
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            strides.append(np.full((side * side, 1), stride))
        self.grid = np.vstack(grids)
        self.strides = np.vstack(strides)

    def set_input(self, frame):
        """Подаёт на вход BGR-тензор типа float32."""
        self.image = Image(frame, self.size)
        self.net.setInput(self.image.blob)

    def process_output(self, output):
        """Декодирует координаты, отбирает класс car и подавляет дубли по IoU."""
        rows = output.reshape(-1, output.shape[-1])
        classes = rows[:, 5:]
        scores = rows[:, 4] * classes[:, self.car]
        keep = (classes.argmax(axis=1) == self.car) & (scores >= self.threshold)
        rows, scores = rows[keep], scores[keep]
        center = (rows[:, :2] + self.grid[keep]) * self.strides[keep]
        size = np.exp(rows[:, 2:4]) * self.strides[keep]
        bounds = [self.image.width, self.image.height]
        lo = np.clip((center - size / 2) / self.image.scale, 0, bounds)
        hi = np.clip((center + size / 2) / self.image.scale, 0, bounds)
        boxes = np.column_stack((lo, hi - lo))
        valid = np.all(boxes[:, 2:] > 0, axis=1)
        boxes, scores = boxes[valid], scores[valid]
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.0, 0.45)
        detections = []
        for i in np.asarray(indices, dtype=int).ravel():
            x, y, w, h = boxes[i]
            detections.append(((x, y, x + w, y + h), float(scores[i])))
        return detections


class TensorFlowDetector(ModelWrapper):
    """Обрабатывает выход DetectionOutput у SSD и Faster R-CNN."""

    def __init__(self, weights, config, size, car_id, threshold):
        super().__init__(cv2.dnn.readNetFromTensorflow(str(weights), str(config)))
        self.size = size
        self.car_id = car_id
        self.threshold = threshold

    def set_input(self, frame):
        """Преобразует BGR в RGB и масштабирует кадр до входного размера модели."""
        self.height, self.width = frame.shape[:2]
        self.net.setInput(cv2.dnn.blobFromImage(frame, size=self.size, swapRB=True))

    def process_output(self, output):
        """Отбирает рамки car и переводит их в пиксели исходного кадра."""
        rows = output.reshape(-1, 7)
        keep = (rows[:, 0] == 0) & (rows[:, 1] == self.car_id) & (rows[:, 2] >= self.threshold)
        rows = rows[keep]
        bounds = [self.width, self.height, self.width, self.height]
        boxes = np.clip(rows[:, 3:7], 0, 1) * bounds
        return [
            ((x1, y1, x2, y2), float(score))
            for (x1, y1, x2, y2), score in zip(boxes, rows[:, 2])
            if x1 < x2 and y1 < y2
        ]


def draw_rectangles(frame, detections, color=(30, 200, 30)):
    """Рисует рамки и подписи CAR с достоверностью на цветном фоне."""
    result = frame.copy()
    for box, score in detections:
        x, y, right, bottom = map(int, box)
        cv2.rectangle(result, (x, y), (right, bottom), color, 2)
        label = f"CAR {score:.2f}"
        (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y - height - baseline - 2)
        cv2.rectangle(result, (x, top), (x + width + 2, top + height + baseline + 2), color, -1)
        cv2.putText(result, label, (x + 1, top + height + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return result
