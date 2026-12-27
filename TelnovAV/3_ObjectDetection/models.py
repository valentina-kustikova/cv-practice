"""Обёртки для трёх предобученных COCO ONNX-сетей, вывод через OpenCV DNN."""
from abc import ABC, abstractmethod
from pathlib import Path
import cv2
import numpy as np
from image import Image


class ModelWrapper(ABC):
    """Общий интерфейс. Результат — N×6: x1,y1,x2,y2,confidence,class_id."""
    size, padding, center = 640, 114, True

    def __init__(self, weights, names, confidence=0.25, nms=0.45):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Нет ONNX-файла: {weights}")
        # Читаем бинарный ONNX в память: поддерживаются Unicode-пути.
        self.net = cv2.dnn.readNetFromONNX(np.fromfile(weights, dtype=np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.names, self.car = names, names.index("car")
        self.confidence, self.nms = confidence, nms

    @staticmethod
    def create(model, *args):
        return {"yolov5n": YOLOv5, "yolox": YOLOX, "nanodet": NanoDet}[model](*args)

    def preprocess(self):
        return self.image.blob(scale=1/255)  # Стандартный вход YOLOv5.

    def set_input(self, image):
        self.image = Image(image, self.size, self.padding, self.center)
        self.net.setInput(self.preprocess())

    def inference(self):
        # forward запускает все слои до выходных тензоров.
        return self.net.forward(self.net.getUnconnectedOutLayersNames())

    @abstractmethod
    def process_output(self, outputs):
        """Декодирует координаты и вероятности для всех кандидатов."""
        raise NotImplementedError

    def detect(self, image):
        self.set_input(image)
        return self.process_output(self.inference())

    def finish(self, boxes, scores):
        # Сначала выбираем класс-победитель. BUS и все остальные исключаются.
        labels = scores.argmax(axis=1)
        confidence = scores[np.arange(len(scores)), labels]
        keep = (labels == self.car) & (confidence > self.confidence)
        boxes = self.image.restore(boxes[keep])
        confidence = confidence[keep]
        # Удаляем вырожденные и некорректные прямоугольники.
        good = np.isfinite(boxes).all(axis=1) & ((boxes[:, 2:] - boxes[:, :2]) > 0).all(axis=1)
        boxes, confidence = boxes[good], confidence[good]
        if not len(boxes):
            return np.empty((0, 6), dtype=np.float32)
        # Для NMS OpenCV нужны x,y,width,height, а не x1,y1,x2,y2.
        xywh = boxes.copy()
        xywh[:, 2:] -= xywh[:, :2]
        ids = cv2.dnn.NMSBoxes(xywh.tolist(), confidence.tolist(), self.confidence, self.nms)
        ids = np.asarray(ids, dtype=int).reshape(-1)
        return np.column_stack((boxes[ids], confidence[ids], np.full(len(ids), self.car))).astype(np.float32)


def center_to_corners(boxes):
    # Из центра и размеров: x1=cx-w/2, y1=cy-h/2, x2=cx+w/2, y2=cy+h/2.
    return np.column_stack((boxes[:, :2] - boxes[:, 2:]/2, boxes[:, :2] + boxes[:, 2:]/2))


class YOLOv5(ModelWrapper):
    """Экспорт v7.0: 25200 кандидатов × (4 координаты + objectness + 80 классов)."""
    def process_output(self, outputs):
        pred = outputs[0].reshape(-1, 85)
        # Экспорт уже декодировал координаты и sigmoid, повторять не нужно.
        boxes = center_to_corners(pred[:, :4])
        scores = pred[:, 4:5] * pred[:, 5:]  # P(объект) × P(класс|объект).
        return self.finish(boxes, scores)


class YOLOX(ModelWrapper):
    """OpenCV Zoo YOLOX-S: 8400 точек сетки на уровнях stride 8,16,32."""
    center = False  # Изображение в левом верхнем углу, поля справа и снизу.

    def preprocess(self):
        return self.image.blob()  # RGB float32 в диапазоне [0,255] (не /255).

    def process_output(self, outputs):
        pred = outputs[0].reshape(-1, 85)
        grids, strides = [], []
        for s in (8, 16, 32):
            x, y = np.meshgrid(np.arange(self.size//s), np.arange(self.size//s))
            grid = np.column_stack((x.ravel(), y.ravel()))
            grids.append(grid)
            strides.append(np.full((len(grid), 1), s))
        grid, stride = np.vstack(grids), np.vstack(strides)
        # Сырые смещения относительно ячейки и логарифмы размеров.
        center = (pred[:, :2] + grid) * stride
        wh = np.exp(pred[:, 2:4]) * stride
        boxes = center_to_corners(np.column_stack((center, wh)))
        return self.finish(boxes, pred[:, 4:5] * pred[:, 5:])


class NanoDet(ModelWrapper):
    """NanoDet-Plus: распределения расстояний до четырёх сторон."""
    size, padding = 416, 0

    def preprocess(self):
        # Порядок и значения нормировки соответствуют демо OpenCV Zoo.
        return self.image.blob(mean=(103.53, 116.28, 123.675), std=(57.375, 57.12, 58.395))

    def process_output(self, outputs):
        boxes, scores = [], []
        for cls, reg in zip(outputs[::2], outputs[1::2]):
            cls, reg = cls.reshape(-1, 80), reg.reshape(-1, 4, 8)
            # 2704=52², 676=26², 169=13²: уровни сетки с шагами 8,16,32.
            side = int(np.sqrt(len(cls)))
            s = self.size // side
            x, y = np.meshgrid(np.arange(side), np.arange(side))
            points = np.column_stack((x.ravel(), y.ravel())) * s + (s-1)/2
            # Softmax 8 логитов для каждой из четырёх сторон.
            prob = np.exp(reg - reg.max(axis=2, keepdims=True))
            prob /= prob.sum(axis=2, keepdims=True)
            # Математическое ожидание расстояния E[d] = Σ(k × p_k) × stride.
            distances = (prob @ np.arange(8)) * s
            boxes.append(np.column_stack((points-distances[:, :2], points+distances[:, 2:])))
            scores.append(cls)  # Здесь нет отдельного objectness.
        return self.finish(np.vstack(boxes), np.vstack(scores))
