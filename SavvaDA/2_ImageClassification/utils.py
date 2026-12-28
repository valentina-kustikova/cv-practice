
from pathlib import Path

import cv2
import numpy as np


def read_image(image_path):
    """
    Чтение изображения по указанному пути.
    Возвращает изображение в формате BGR.
    """

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Изображение не найдено: {image_path}"
        )

    data = np.fromfile(str(image_path), dtype=np.uint8)

    if data.size == 0:
        raise ValueError(f"Пустой файл: {image_path}")

    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(
            f"Не удалось прочитать изображение: {image_path}"
        )

    return image
