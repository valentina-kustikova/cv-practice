"""Вспомогательные функции для работы с изображениями."""
from pathlib import Path
from typing import Union

import cv2
import numpy as np


def read_image(path: Union[str, Path]) -> np.ndarray:
    """Читает цветное изображение (BGR, uint8, H x W x 3) в исходном размере.

    cv2.imread на Windows не открывает пути с кириллицей, поэтому файл читается
    как массив байт и декодируется через cv2.imdecode.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Изображение не найдено: {path}")
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось декодировать изображение: {path}")
    return image


def resize_keep_aspect(image: np.ndarray, max_side: int) -> np.ndarray:
    """Уменьшает изображение так, чтобы большая сторона не превышала max_side.

    Пропорции сохраняются, маленькие изображения не увеличиваются.
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)  # INTER_AREA не даёт муара
