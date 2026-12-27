"""IoU, сопоставление прямоугольников и оценка детектирования CAR."""
from collections import defaultdict
from pathlib import Path
import numpy as np


def load_ground_truth(path):
    result = defaultdict(list)
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        frame, cls, x1, y1, x2, y2 = line.split()
        if cls.upper() != "CAR":
            continue  # BUS не считается эталонным объектом класса CAR.
        box = tuple(map(float, (x1, y1, x2, y2)))
        if not np.isfinite(box).all() or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError(f"Некорректный прямоугольник в строке {number}")
        result[int(frame)].append(box)
    return dict(result)


def iou(box, boxes):
    """IoU=площадь пересечения / площадь объединения; векторно со всеми GT."""
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    inter = np.maximum(bottom_right-top_left, 0).prod(axis=1)
    area1 = np.prod(box[2:]-box[:2])
    area2 = (boxes[:, 2:]-boxes[:, :2]).prod(axis=1)
    return inter / np.maximum(area1+area2-inter, 1e-12)


def calculate_frame_stats(detections, truth, threshold=0.5):
    gt = np.asarray(truth, dtype=np.float32).reshape(-1, 4)
    matched = np.zeros(len(gt), dtype=bool)
    tp = 0
    # Сначала самые уверенные прогнозы; каждый GT разрешено использовать один раз.
    for det in detections[np.argsort(-detections[:, 4])]:
        if len(gt) and not matched.all():
            overlaps = iou(det[:4], gt)
            overlaps[matched] = -1
            best = overlaps.argmax()
            if overlaps[best] >= threshold:
                matched[best] = True
                tp += 1
    # Дубликат одного объекта — FP, а не ещё один TP.
    return tp, len(detections)-tp, len(gt)-tp


def calculate_metrics(tp, fp, fn):
    tpr = tp/(tp+fn) if tp+fn else 0.0
    fdr = fp/(tp+fp) if tp+fp else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TPR": tpr, "FDR": fdr}


def evaluate_dataset(results, ground_truth, threshold=0.5):
    """results — поток (id, Nx6); кадры без CAR тоже участвуют в оценке."""
    totals = np.zeros(3, dtype=np.int64)
    count = 0
    for frame_id, detections in results:
        totals += calculate_frame_stats(detections, ground_truth.get(frame_id, []), threshold)
        count += 1
    if not count:
        raise ValueError("Нет обработанных кадров для оценки.")
    return {"frames": count, **calculate_metrics(*map(int, totals))}
