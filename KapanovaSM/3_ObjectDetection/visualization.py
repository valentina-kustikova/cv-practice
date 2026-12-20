"""Отрисовка результатов детектирования на кадрах.

Модуль копирует исходное изображение и рисует на копии рамки и подписи
классов без изменения входного массива.
"""

from typing import Sequence

import cv2
import numpy as np

from models import Detection


def draw_rectangles(frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Копирует кадр и рисует на каждой детекции рамку с названием класса и confidence."""
    output = frame.copy()
    for (x1, y1, x2, y2), class_name, confidence in detections:
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = "{} {:.2f}".format(class_name, confidence)
        # Размеры текста нужны для размещения подложки над рамкой.
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        y = max(y1, text_height + baseline + 4)
        cv2.rectangle(output, (x1, y - text_height - baseline - 4), (x1 + text_width + 4, y), (0, 255, 0), cv2.FILLED)
        cv2.putText(output, label, (x1 + 2, y - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return output
