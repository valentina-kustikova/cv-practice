from __future__ import annotations

import logging
from pathlib import Path
import urllib.request

logger = logging.getLogger(__name__)

MODEL_FILES: dict[str, tuple[str, str]] = {
    "yolov5s": (
        "yolov5s.onnx",
        "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.onnx",
    ),
    "yolox_s": (
        "yolox_s.onnx",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
    ),
    "nanodet": (
        "object_detection_nanodet_2022nov.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx",
    ),
}


def get_weights_path(
    model_name: str,
    weights_path: str | Path | None = None,
    models_dir: Path | None = None,
) -> Path:
    """Return local path to ONNX weights, downloading automatically if needed."""
    if weights_path is not None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Weights file not found: {path}")
        return path

    key = model_name.lower()
    if key not in MODEL_FILES:
        supported = ", ".join(sorted(MODEL_FILES))
        raise ValueError(f"Unknown model '{model_name}'. Supported: {supported}")

    filename, url = MODEL_FILES[key]
    base_dir = models_dir if models_dir is not None else Path(__file__).resolve().parent.parent / "models"
    base_dir.mkdir(parents=True, exist_ok=True)
    target = base_dir / filename

    if target.is_file() and target.stat().st_size > 0:
        return target

    tmp_path = target.with_suffix(".onnx.part")
    logger.info("Downloading weights for '%s' from %s ...", key, url)
    try:
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    logger.info("Saved weights to %s (%.2f MB)", target, target.stat().st_size / (1024 * 1024))
    return target
