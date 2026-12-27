"""Оценка качества: разметка, IoU, TP/FP/FN, TPR и FDR."""
"""TPR - сколько нашли, FDR - сколько ложных срабатываний."""

from pathlib import Path


def load_ground_truth(path, target_class="CAR"):
    """Прочитать разметку `<кадр> <класс> <x1> <y1> <x2> <y2>` для одного класса."""
    ground_truth = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 6:
            raise ValueError(f"Строка {number}: ожидается 6 полей.")
        frame_id, class_name = int(parts[0]), parts[1]
        if class_name.upper() == target_class.upper():
            ground_truth.setdefault(frame_id, []).append(tuple(int(v) for v in parts[2:6]))
    if not ground_truth:
        raise ValueError(f"В разметке нет объектов класса {target_class}.")
    return ground_truth


def iou(box_a, box_b):
    """Пересечение над объединением для прямоугольников (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union > 0 else 0.0


def calculate_frame_stats(ground_truth_boxes, detections, iou_threshold=0.5):
    """TP, FP, FN для одного кадра: жадное сопоставление по IoU."""
    remaining = list(ground_truth_boxes)
    tp = fp = 0
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        best_index, best_iou = -1, 0.0
        for index, box in enumerate(remaining):
            value = iou(detection.box, box)
            if value > best_iou:
                best_index, best_iou = index, value
        if best_index >= 0 and best_iou >= iou_threshold:
            tp += 1
            remaining.pop(best_index)
        else:
            fp += 1
    return {"tp": tp, "fp": fp, "fn": len(remaining)}


def evaluate_dataset(ground_truth, predictions, iou_threshold=0.5):
    """Суммировать TP/FP/FN по всем кадрам разметки и предсказаний."""
    totals = {"tp": 0, "fp": 0, "fn": 0, "frames": 0}
    for frame_id in sorted(set(ground_truth) | set(predictions)):
        stats = calculate_frame_stats(
            ground_truth.get(frame_id, []), predictions.get(frame_id, []), iou_threshold
        )
        for key in ("tp", "fp", "fn"):
            totals[key] += stats[key]
    totals["frames"] = len(set(ground_truth) | set(predictions))
    return totals


def calculate_metrics(stats):
    """TPR = TP / (TP + FN), FDR = FP / (TP + FP)."""
    tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
    return {
        "tpr": tp / (tp + fn) if tp + fn else 0.0,
        "fdr": fp / (tp + fp) if tp + fp else 0.0,
    }
