"""IoU и оценка детекций по разметке класса CAR."""
from dataclasses import dataclass
from pathlib import Path
import math


@dataclass
class Stats:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other):
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn


def load_ground_truth(path):
    """Словарь: номер кадра -> список рамок CAR."""
    ground_truth = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(f"Строка {number}: ожидается id класс x1 y1 x2 y2")
        frame_id, class_name, *coords = parts
        frame_id = int(frame_id)
        box = tuple(map(float, coords))
        if (frame_id < 0 or not all(map(math.isfinite, box))
                or box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError(f"Некорректная рамка в строке {number}")
        if class_name.upper() == "CAR":
            ground_truth.setdefault(frame_id, []).append(box)
    if not ground_truth:
        raise ValueError("В разметке нет объектов CAR")
    return ground_truth


def iou(a, b):
    """Площадь пересечения / площадь объединения."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def calculate_frame_stats(detections, ground_truth, threshold=0.5):
    """Однозначное сопоставление: одну рамку разметки нельзя засчитать дважды."""
    if not 0 < threshold <= 1:
        raise ValueError("IoU должен принадлежать (0,1]")
    unmatched = set(range(len(ground_truth)))
    stats = Stats()
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if det.class_name.lower() != "car":
            continue
        candidates = [(iou(det.box, ground_truth[i]), i) for i in unmatched]
        best_iou, best_id = max(candidates, default=(0.0, -1))
        if best_iou >= threshold:
            stats.tp += 1
            unmatched.remove(best_id)
        else:
            stats.fp += 1
    stats.fn = len(unmatched)
    return stats


def evaluate_dataset(frame_stats):
    total = Stats()
    for stats in frame_stats:
        total.add(stats)
    return total


def calculate_metrics(stats):
    tpr = stats.tp / (stats.tp + stats.fn) if stats.tp + stats.fn else 0.0
    fdr = stats.fp / (stats.tp + stats.fp) if stats.tp + stats.fp else 0.0
    f1 = 2*stats.tp / (2*stats.tp + stats.fp + stats.fn) if 2*stats.tp + stats.fp + stats.fn else 0.0
    return tpr, fdr, f1
