"""Детектор YOLOv8: препроцессинг кадра, прямой проход ONNX и постобработка."""

import abc
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    """Найденный объект в координатах исходного кадра."""

    class_name: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2)


def read_image(path):
    """Прочитать изображение (через байты, чтобы работали русские пути)."""
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


def read_classnames(path):
    """Прочитать имена классов: по одному в строке."""
    names = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise ValueError(f"Пустой файл классов: {path}")
    return names


class Image:
    """Letterbox: вписать кадр в 640×640, получить RGB-блоб (1, 3, 640, 640)."""

    def __init__(self, image, size=640, pad=114):
        self.image = image
        height, width = image.shape[:2]
        self.ratio = min(size / width, size / height) # коэф. с которым изображение влезет в квадрат
        resized = cv2.resize(image, (round(width * self.ratio), round(height * self.ratio)))
        self.canvas = np.full((size, size, 3), pad, np.uint8) # создаем серый квадрат 640 на 640
        self.canvas[: resized.shape[0], : resized.shape[1]] = resized # кладем в левый верхний угол

    def blob(self): # bgr -> rgb, normalize
        rgb = self.canvas[:, :, ::-1].astype(np.float32) / 255.0
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]) # HWC -> CHW, раскладываем по каналам (матрица для р, для г, для б), добавляем батч

    def to_original(self, box):
        """Перевести прямоугольник из координат сети в координаты кадра."""
        x1, y1, x2, y2 = (value / self.ratio for value in box)
        height, width = self.image.shape[:2]
        return (
            max(0, int(x1)),
            max(0, int(y1)),
            min(width - 1, int(x2)),
            min(height - 1, int(y2)),
        )


class ModelWrapper(abc.ABC):
    """Абстрактная обёртка: set_input -> inference -> process_output."""

    def __init__(self, model_path, class_names, conf=0.25, nms=0.45):
        model_bytes = np.frombuffer(Path(model_path).read_bytes(), dtype=np.uint8)
        self.net = cv2.dnn.readNetFromONNX(model_bytes)
        self.class_names = class_names
        self.conf = conf
        self.nms = nms
        self.prepared = None

    @abc.abstractmethod
    def set_input(self, image):
        """Подготовить вход и передать его в сеть."""
 
    @abc.abstractmethod
    def inference(self):
        """Прямой проход сети."""

    @abc.abstractmethod
    def process_output(self, output):
        """Декодировать выход: классы, достоверности, NMS, координаты кадра."""

    def predict(self, image):
        self.set_input(image)
        return self.process_output(self.inference())


class YoloV8Model(ModelWrapper):
    """YOLOv8 ONNX: выход (1, 4 + число классов, 8400(число кандидатов))."""

    def set_input(self, image):
        self.prepared = Image(image)
        self.net.setInput(self.prepared.blob()) # передаем кадр на вход модели в виде тензора (1, 3, 640, 640)

    def inference(self): # прямой проход сети
        return self.net.forward() # массив с предсказаниями (координаты боксов и вероятности классов, 1 84 8400)

    def process_output(self, output):
        predictions = np.asarray(output)[0] # убираем батч
        if predictions.shape[0] < predictions.shape[1]: # делаем так чтобы было (8400, 4 + C). 8400 рамок с 84 оценками в каждом
            predictions = predictions.T # переворачиваем массив чтобы чтобы каждая строка описывала одну рамку
        boxes, scores = predictions[:, :4], predictions[:, 4:] # cx,cy,w,h 640x640, вероятности классов
        class_ids = scores.argmax(axis=1) # номер самого вероятного класса для каждой рамки
        confidences = scores[np.arange(len(scores)), class_ids] # увренность выбранного класса
        keep = confidences >= self.conf # отсекаем все что ниже заданной уверенности (0,25)
        boxes, class_ids, confidences = boxes[keep], class_ids[keep], confidences[keep]
        if not len(boxes):
            return []

        cx, cy, width, height = boxes.T # сцентры, ширина,выоста боксов
        xyxy = np.stack(
            [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2], axis=1
        ) # переводим в формат с двумя углами (левый верхний и правый нижний)
        detections = []
        for class_id in np.unique(class_ids):
            mask = class_ids == class_id # маска где сравниваем все классы с текущим классом
            subset, subset_conf = xyxy[mask], confidences[mask] # отставлчем только его боксы и конфиденс
            xywh = [[*box[:2], box[2] - box[0], box[3] - box[1]] for box in subset.tolist()] # смена формата по opencv
            indices = cv2.dnn.NMSBoxes(xywh, subset_conf.tolist(), self.conf, self.nms) # сортируем боксы по уверенности, берем самый уверенный, отбрасываем те которые пересекаются с ним больше чем на nms
            for index in np.array(indices).reshape(-1): # привоим к одномерному массиву
                box = self.prepared.to_original(subset[index]) # возвращаем корды к исходным
                detections.append(
                    Detection(self.class_names[int(class_id)], float(subset_conf[index]), box)
                )
        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections
