from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from .image_utils import Detection


def draw_rectangles(
    image: np.ndarray,
    detections: Sequence[Detection],
    box_color: tuple[int, int, int] = (0, 220, 0),
    text_color: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes, filled label backgrounds, and '<class>: <conf>' labels."""
    canvas = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1

    for det in detections:
        x1 = int(round(det.x1))
        y1 = int(round(det.y1))
        x2 = int(round(det.x2))
        y2 = int(round(det.y2))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness)

        label = f"{det.class_name.upper()}: {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )
        pad = 3
        top = y1 - text_h - baseline - 2 * pad
        if top < 0:
            top = y1
        bottom = top + text_h + baseline + 2 * pad
        right = x1 + text_w + 2 * pad

        cv2.rectangle(canvas, (x1, top), (right, bottom), box_color, cv2.FILLED)
        cv2.putText(
            canvas,
            label,
            (x1 + pad, bottom - baseline - pad),
            font,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )

    return canvas
