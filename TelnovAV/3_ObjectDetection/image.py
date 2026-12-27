"""Чтение, предобработка и визуализация изображений."""
from pathlib import Path
import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def read_image(path):
    # imdecode + fromfile читают даже пути с кириллицей в Windows.
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix.lower(), image)
    if not ok:
        raise OSError(f"Не удалось сохранить кадр: {path}")
    data.tofile(path)


def read_classnames(path):
    # Порядок строк важен: COCO car имеет индекс 2 (нумерация от нуля).
    names = [s.strip().lower() for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(names) != 80 or len(set(names)) != 80 or "car" not in names:
        raise ValueError("Нужны 80 классов COCO в порядке индексов модели (coco.names).")
    return names


class Image:
    """Letterbox: масштабирование без изменения пропорций и дополнение полями."""
    def __init__(self, image, size, padding=114, center=True):
        self.height, self.width = image.shape[:2]
        ratio = min(size / self.width, size / self.height)
        w, h = max(1, int(self.width * ratio)), max(1, int(self.height * ratio))
        # Сохраняем реальные коэффициенты после округления размеров до целых.
        self.sx, self.sy = w / self.width, h / self.height
        self.left = (size - w) // 2 if center else 0
        self.top = (size - h) // 2 if center else 0
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV читает BGR.
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        self.pixels = np.full((size, size, 3), padding, dtype=np.uint8)
        self.pixels[self.top:self.top+h, self.left:self.left+w] = rgb

    def blob(self, scale=1.0, mean=None, std=None):
        """H×W×3 → 1×3×H×W (NCHW), float32."""
        pixels = self.pixels.astype(np.float32) * scale
        if mean is not None:
            pixels = (pixels - np.array(mean, np.float32)) / np.array(std, np.float32)
        # Каналы уже RGB, повторно менять их местами не нужно.
        return cv2.dnn.blobFromImage(pixels)

    def restore(self, boxes):
        """Обратный letterbox: x=(x'-left)/sx, y=(y'-top)/sy."""
        boxes = boxes.copy()
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - self.left) / self.sx, 0, self.width)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - self.top) / self.sy, 0, self.height)
        return boxes


def draw_rectangles(image, detections, names):
    result = image.copy()
    for x1, y1, x2, y2, score, cls in detections:
        x1, y1, x2, y2 = np.rint([x1, y1, x2, y2]).astype(int)
        # Координаты для рисования лежат внутри массива; IoU считает по float.
        x2, y2 = min(x2, image.shape[1]-1), min(y2, image.shape[0]-1)
        label = f"{names[int(cls)].upper()} {score:.2f}"
        cv2.rectangle(result, (x1, y1), (x2, y2), (40, 225, 40), 2)
        (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        top = max(0, y1-h-base-4)
        cv2.rectangle(result, (x1, top), (x1+w+4, top+h+base+4), (40, 225, 40), -1)
        cv2.putText(result, label, (x1+2, top+h+2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return result
