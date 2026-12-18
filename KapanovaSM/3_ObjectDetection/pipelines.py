"""Сценарии инференса для одного изображения и потоков кадров.

Модуль объединяет модель, чтение кадров, визуализацию и запись выходных данных.
"""

import logging
from typing import List, Optional

import cv2
import numpy as np

from frame_io import FrameReader, FrameWriter
from image_utils import read_image
from models import Detection
from visualization import draw_rectangles


def image_inference_pipeline(model, image_path: str, output_path: Optional[str] = None) -> List[Detection]:
    """Обрабатывает одно изображение, показывает или сохраняет результат."""
    frame = read_image(image_path)
    detections = model.detect(frame)
    rendered = draw_rectangles(frame, detections)
    logging.info("Detected %d objects", len(detections))
    for (x1, y1, x2, y2), class_name, confidence in detections:
        logging.info("%s confidence=%.3f box=(%d,%d,%d,%d)", class_name, confidence, x1, y1, x2, y2)
    if output_path:
        # При указанном пути сохраняем отрисованный кадр и сообщаем в лог файл выхода.
        if not cv2.imwrite(output_path, rendered):
            raise ValueError("Cannot save output image: {}".format(output_path))
        logging.info("Saved result to %s", output_path)
    else:
        cv2.imshow("Object detection", rendered)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return detections


def video_inference_pipeline(model, reader: FrameReader, writer: Optional[FrameWriter] = None) -> None:
    """Обрабатывает каталог кадров или видео пакетами и записывает/показывает кадры."""
    for batch in reader:
        output_items = []
        for frame_id, frame, _ in batch:
            detections = model.detect(frame)
            output_items.append((frame_id, draw_rectangles(frame, detections)))
        if writer is not None:
            writer.write_batch(output_items)
        else:
            for _, frame in output_items:
                cv2.imshow("Object detection", frame)
                # Q в окне предварительного просмотра прерывает обработку.
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return
    if writer is None:
        cv2.destroyAllWindows()
