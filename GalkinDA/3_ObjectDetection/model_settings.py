"""Имена моделей, размеры входа и файлы весов."""
from pathlib import Path


MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL = "yolox"
MODELS = {
    "yolox": {
        "name": "YOLOX-Tiny",
        "input_size": (416, 416),
        "weights": "yolox_tiny.onnx",
    },
    "ssd": {
        "name": "SSD MobileNet V2",
        "input_size": (300, 300),
        "weights": "ssd_mobilenet_v2_coco_2018_03_29.pb",
        "car_id": 3,
    },
    "faster-rcnn": {
        "name": "Faster R-CNN Inception V2",
        "input_size": (800, 600),
        "weights": "faster_rcnn_inception_v2_coco_2018_01_28.pb",
        "car_id": 2,
    },
}
