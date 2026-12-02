"""Вспомогательные утилиты для BoW-классификатора."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def resize_keep_aspect(image: np.ndarray, max_side: int, interpolation: int = cv2.INTER_CUBIC) -> np.ndarray:
    """Масштабировать изображение с сохранением пропорций.

    :param image: BGR-изображение (np.ndarray)
    :param max_side: максимальная сторона после масштабирования
    :param interpolation: метод интерполяции cv2
    :return: масштабированное изображение
    """
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    new_size = (int(w * scale), int(h * scale))
    resized = cv2.resize(image, new_size, interpolation=interpolation)
    logger.debug("Image resized from %dx%d to %dx%d", w, h, new_size[0], new_size[1])
    return resized


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Преобразовать BGR-изображение в оттенки серого.

    :param image: BGR-изображение (np.ndarray)
    :return: полутоновое изображение
    """
    if len(image.shape) == 2:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


def save_model(obj: Any, path: str) -> None:
    """Сохранить объект в файл с помощью joblib.

    :param obj: объект для сохранения
    :param path: путь к файлу
    """
    import joblib
    joblib.dump(obj, path)
    logger.info("Model saved to %s", path)


def load_model(path: str) -> Any:
    """Загрузить объект из файла с помощью joblib.

    :param path: путь к файлу
    :return: загруженный объект
    """
    import joblib
    obj = joblib.load(path)
    logger.info("Model loaded from %s", path)
    return obj