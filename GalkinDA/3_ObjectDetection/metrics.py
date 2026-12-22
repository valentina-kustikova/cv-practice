"""Оценка детектирования автомобилей по размеченным кадрам."""
from collections import defaultdict


def load_ground_truth(path):
    """Группирует рамки CAR по номерам кадров."""
    truth = defaultdict(list)
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                frame, label, x1, y1, x2, y2 = line.split()
                if label.upper() == "CAR":
                    truth[int(frame)].append(tuple(map(float, (x1, y1, x2, y2))))
    return truth


def iou(a, b):
    """Вычисляет отношение площади пересечения к площади объединения рамок."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def calculate_frame_stats(detections, truth, threshold=0.5):
    """Сопоставляет предсказания по убыванию достоверности, каждую пару учитывает один раз."""
    remaining = list(truth)
    tp = 0
    for box, _ in sorted(detections, key=lambda item: item[1], reverse=True):
        if not remaining:
            break
        overlaps = [iou(box, target) for target in remaining]
        best = max(range(len(overlaps)), key=overlaps.__getitem__)
        if overlaps[best] >= threshold:
            remaining.pop(best)
            tp += 1
    return tp, len(detections) - tp, len(remaining)


def calculate_metrics(tp, fp, fn):
    """Вычисляет полноту и долю ложных обнаружений."""
    return tp / (tp + fn) if tp + fn else 0.0, fp / (tp + fp) if tp + fp else 0.0


def evaluate_dataset(results, truth):
    """Суммирует TP, FP и FN по всем обработанным кадрам, включая пустые."""
    tp = fp = fn = 0
    for frame, detections in results:
        correct, false, missed = calculate_frame_stats(detections, truth.get(frame, []))
        tp += correct
        fp += false
        fn += missed
    return tp, fp, fn
