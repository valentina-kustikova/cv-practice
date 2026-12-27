from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


def read_image(path: str | Path) -> np.ndarray:
    """Read a BGR image from disk, safely handling Unicode paths on Windows."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    buffer = np.fromfile(str(file_path), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode image: {file_path}")
    return image


def save_image(path: str | Path, image: np.ndarray) -> None:
    """Save a BGR image to disk, safely handling Unicode paths on Windows."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    ext = file_path.suffix or ".jpg"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Failed to encode image for path: {file_path}")
    encoded.tofile(str(file_path))


def read_classnames(path: str | Path) -> list[str]:
    """Read class names (one per line) from a text file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Class names file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    if not names:
        raise ValueError(f"Class names file is empty: {file_path}")
    return names


class Image:
    """Wrapper around a BGR image providing preprocessing and coordinate unprojection."""

    def __init__(self, data: np.ndarray) -> None:
        if data is None or data.ndim != 3 or data.shape[2] != 3:
            raise ValueError("Image expects a 3-channel BGR numpy array (H, W, 3).")
        self.data = data
        self.orig_height, self.orig_width = data.shape[:2]

    def preprocess(
        self,
        input_size: tuple[int, int],
        keep_aspect: bool = True,
        center_pad: bool = True,
        pad_value: int = 114,
        swap_rb: bool = True,
        scale: float = 1.0 / 255.0,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Resize/pad, normalize, and convert image to 4D NCHW float32 tensor."""
        target_w, target_h = input_size

        if keep_aspect:
            ratio = min(target_w / self.orig_width, target_h / self.orig_height)
            new_w = max(1, int(round(self.orig_width * ratio)))
            new_h = max(1, int(round(self.orig_height * ratio)))
            resized = cv2.resize(
                self.data, (new_w, new_h), interpolation=cv2.INTER_LINEAR
            )
            scale_x = new_w / self.orig_width
            scale_y = new_h / self.orig_height

            if center_pad:
                pad_left = (target_w - new_w) // 2
                pad_top = (target_h - new_h) // 2
            else:
                pad_left = 0
                pad_top = 0

            pad_right = target_w - new_w - pad_left
            pad_bottom = target_h - new_h - pad_top
            canvas = cv2.copyMakeBorder(
                resized,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=(pad_value, pad_value, pad_value),
            )
        else:
            canvas = cv2.resize(
                self.data, (target_w, target_h), interpolation=cv2.INTER_LINEAR
            )
            scale_x = target_w / self.orig_width
            scale_y = target_h / self.orig_height
            pad_left = 0
            pad_top = 0

        if swap_rb:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

        tensor = canvas.astype(np.float32)
        if scale != 1.0:
            tensor *= scale
        if mean is not None:
            tensor -= np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        if std is not None:
            tensor /= np.array(std, dtype=np.float32).reshape(1, 1, 3)

        blob = np.ascontiguousarray(
            tensor.transpose(2, 0, 1)[np.newaxis, ...], dtype=np.float32
        )
        meta: dict[str, Any] = {
            "scale_x": scale_x,
            "scale_y": scale_y,
            "pad_left": float(pad_left),
            "pad_top": float(pad_top),
            "orig_width": self.orig_width,
            "orig_height": self.orig_height,
        }
        return blob, meta

    @staticmethod
    def unproject_boxes(boxes: np.ndarray, meta: dict[str, Any]) -> np.ndarray:
        """Map [x1, y1, x2, y2] boxes from network input space back to original image space."""
        if boxes.size == 0:
            return boxes.reshape(0, 4).astype(np.float32)

        out = boxes.astype(np.float32).copy()
        out[:, [0, 2]] = (out[:, [0, 2]] - meta["pad_left"]) / meta["scale_x"]
        out[:, [1, 3]] = (out[:, [1, 3]] - meta["pad_top"]) / meta["scale_y"]

        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(meta["orig_width"]))
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(meta["orig_height"]))
        return out
