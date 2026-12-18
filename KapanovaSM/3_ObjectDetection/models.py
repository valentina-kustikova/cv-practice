"""Модели детектирования и обработка выходов YOLO.

Модуль загружает ONNX-модели через OpenCV DNN, выполняет инференс
и переводит выходные тензоры в прямоугольники с метками и confidence.
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from image_utils import Image, read_classnames

# алиасы типов.
# Rectangle — кортеж из 4 целых: (x1, y1, x2, y2) — левый верхний и правый нижний углы.
# Detection — кортеж из трёх: (прямоугольник, имя класса строкой, уверенность float).
Rectangle = Tuple[int, int, int, int]
Detection = Tuple[Rectangle, str, float]


class ModelWrapper(ABC):
    """Базовый адаптер модели детектирования для OpenCV DNN."""

    def __init__(
        self,
        model_path: str,
        class_names_path: Optional[str] = None,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        input_size: Tuple[int, int] = (640, 640),
        device: str = "cpu",
    ) -> None:
        """Загружает сеть, пороги и имена классов и выбирает CPU/CUDA backend."""
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.device = device
         # read_classnames читает файл вроде coco.names, где на каждой строке имя класса.
        self.class_names: Dict[int, str] = read_classnames(class_names_path) if class_names_path else {}
        self.net = cv2.dnn.readNet(model_path) # загружает ONNX-файл в память.
        
        if device.lower() == "cuda":
            try:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                logging.info("Configured OpenCV DNN for CUDA")
            except AttributeError as error:
                raise RuntimeError("This OpenCV build does not expose CUDA DNN support") from error
            except cv2.error as error:
                raise RuntimeError("CUDA DNN backend is unavailable; install an OpenCV build with CUDA support") from error
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    @abstractmethod
    def set_input(self, image: np.ndarray) -> None:
        """Подготавливает изображение в формат входа конкретной модели."""
        pass

    @abstractmethod
    def inference(self) -> List[np.ndarray]:
        """Запускает прямой проход сети и возвращает выходные тензоры."""
        pass

    @abstractmethod
    def process_output(self, output: Sequence[np.ndarray], frame_shape: Tuple[int, int]) -> List[Detection]:
        """Преобразует выход сети в список детекций исходного разрешения."""
        pass

    def detect(self, image: np.ndarray) -> List[Detection]:
        """Последовательно выполняет подготовку входа, инференс и обработку выхода."""
        self.set_input(image)
        output = self.inference()
        return self.process_output(output, tuple(image.shape[:2]))


class YoloModel(ModelWrapper):
    """Реализация обработки выхода моделей YOLOv5, YOLOv8 и YOLO11."""

    def __init__(
        self,
        model_path: str,
        model_type: str,
        class_names_path: Optional[str] = None,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
        input_size: Tuple[int, int] = (640, 640),
        device: str = "cpu",
    ) -> None:
        """Инициализирует сетевую оболочку и запоминает тип формата YOLO."""
        super().__init__(model_path, class_names_path, confidence_threshold, nms_threshold, input_size, device)
        # От типа зависит, как декодировать строки выхода (см. process_output).
        self.model_type = model_type.lower()

    def set_input(self, image: np.ndarray) -> None:
        """Масштабирует кадр до входного размера сети и передает его в DNN.
        Image(image).to_blob(...) делает resize + нормализацию + swapRB."""
        self.net.setInput(Image(image).to_blob(self.input_size))

    def inference(self) -> List[np.ndarray]:
        """Получает все выходные тензоры сети после прямого прохода.
        net.forward() запускает вычисления и возвращает выход последнего слоя
        в виде np.ndarray или списка массивов (если у сети несколько выходов).
        Мы принудительно приводим к list, чтобы дальше работать одинаково."""
        return list(self.net.forward())

    def process_output(self, output: Sequence[np.ndarray], frame_shape: Tuple[int, int]) -> List[Detection]:
        """Нормализует формат выхода YOLO и оставляет только автомобили после NMS."""
        if not output:
            return []
        # Берём первый выход (у стандартных YOLO он один).
        predictions = np.asarray(output[0])
        # Если форма выхода (1, N, C) — убираем batch-ось и получаем (N, C).
        if predictions.ndim == 3:
            predictions = predictions[0] # убираем batch-ось
        # Приводим строки модели к виду [количество_предсказаний, параметры] путем транспонирования тк YOLOv5/v8 отдают [N_params, N_anchors]
        if predictions.ndim == 2 and predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T

         # Размер исходного кадра (высота, ширина).
        frame_height, frame_width = frame_shape
        # Размер входа сети (ширина, высота), к которому масштабированы координаты.
        input_width, input_height = self.input_size

        boxes: List[Rectangle] = []
        confidences: List[float] = []
        class_ids: List[int] = []

        for row in predictions:  # Идём по всем 8400 (или 25200) строкам-предсказаниям.
            # Минимально в строке 6 чисел: cx, cy, w, h, class_score, ... (v8)
            # или cx, cy, w, h, objectness, class_score, ... (v5).
            # Если строка короче — что-то не так с форматом выхода, пропускаем.
            if row.size < 6:
                continue
            if self.model_type == "yolov5":
                # YOLOv5: первые 5 чисел — cx, cy, w, h, objectness,
                # дальше — 80 вероятностей классов.
                # Финальный confidence = objectness * вероятность класса.
                center_x, center_y, box_width, box_height, objectness = row[:5]
                scores = row[5:]                              # 80 вероятностей классов
                class_id = int(np.argmax(scores))             # самый вероятный класс
                confidence = float(objectness * scores[class_id])
            else:# YOLOv8/YOLO11: первые 4 — cx, cy, w, h,
                # дальше сразу 80 вероятностей классов. Objectness нет.
                center_x, center_y, box_width, box_height = row[:4]
                scores = row[4:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])

            # COCO class_id = 2 — это "car". Остальные классы отбрасываем.
            # confidence ниже порога — тоже отбрасываем.
            if class_id != 2 or confidence < self.confidence_threshold:
                continue

            # Масштабируем координаты из сетевого размера к размеру исходного кадра.
            x1 = int((center_x - box_width / 2.0) * frame_width / input_width)
            y1 = int((center_y - box_height / 2.0) * frame_height / input_height)
            x2 = int((center_x + box_width / 2.0) * frame_width / input_width)
            y2 = int((center_y + box_height / 2.0) * frame_height / input_height)
            # max(0, x1) не даёт уйти в минус, min(frame_width-1, x2) не даёт выйти за правый край.
            # Иначе при отрисовке/обрезке можно получить координаты за пределами массива.
            boxes.append((max(0, x1), max(0, y1), min(frame_width - 1, x2), min(frame_height - 1, y2)))
            confidences.append(confidence)
            class_ids.append(class_id)

        # ─── NMS (Non-Maximum Suppression) ───
        # После фильтра по confidence на один объект может остаться несколько
        # почти одинаковых боксов (разные якоря «увидели» одну машину).
        # NMS оставляет самый уверенный и удаляет перекрывающиеся.
        #
        # cv2.dnn.NMSBoxes ждёт боксы в формате (x, y, width, height), левый верхний угол + размеры. 
        # cv2.dnn.NMSBoxes ждёт боксы в формате (x, y, width, height), левый верхний угол + размеры. 
        # а не (x1, y1, x2, y2) . Поэтому пересчитываем:
        #     x = x1,  y = y1,  width = x2 - x1,  height = y2 - y1.
        indices = cv2.dnn.NMSBoxes(
            [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes],
            confidences,
            self.confidence_threshold,
            self.nms_threshold,
        ) # возвращает: индексы (позиции в списке bboxes) боксов, которые выжили после NMS.

        detections: List[Detection] = []
        # NMSBoxes возвращает индексы оставшихся боксов.
        # На разных версиях OpenCV это может быть:
        #   - пустой tuple ();
        #   - np.ndarray формы (N,) — например, [0, 3, 7];
        #   - np.ndarray формы (N, 1) — например, [[0], [3], [7]].
        # flatten сворачивает многомерный массив в одномерную копию по которому можно безопасно итерироваться в любом случае
        for index in np.array(indices).flatten():
            box = boxes[int(index)]
            class_id = class_ids[int(index)]
            detections.append((box, self.class_names.get(class_id, "CAR"), confidences[int(index)]))
        return detections
