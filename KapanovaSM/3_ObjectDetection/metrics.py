"""Загрузка разметки и вычисление метрик детектирования.

Модуль сопоставляет предсказанные прямоугольники с ground-truth по IoU
и формирует счетчики TP, FP и FN.
"""

from typing import Dict, List, Sequence, Tuple

from models import Rectangle


def load_ground_truth(path: str) -> Dict[int, List[Rectangle]]:
    """Читает разметку кадров и оставляет только объекты класса CAR."""
    ground_truth: Dict[int, List[Rectangle]] = {}
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            fields = line.strip().split()
            # Формат строки: <frame_id> <class> <x1> <y1> <x2> <y2>.
            if len(fields) != 6:
                continue
            frame_id = int(fields[0])
            if fields[1].upper() != "CAR":
                continue
            x1, y1, x2, y2 = (int(float(value)) for value in fields[2:])
            ground_truth.setdefault(frame_id, []).append((x1, y1, x2, y2))
    return ground_truth


def calculate_iou(first: Rectangle, second: Rectangle) -> float:
    """Вычисляет пересечение прямоугольников относительно их объединения."""
    # Координаты пересечения.
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    # max(0, ...) — потому что пересечения может не быть вовсе.
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def calculate_frame_stats(detections: Sequence[Rectangle], ground_truth: Sequence[Rectangle], iou_threshold: float = 0.5) -> Tuple[int, int, int]:
    """Сопоставляет детекции с разметкой кадра и считает TP, FP и FN."""
    matched_truth = set()
    true_positives = 0
    for detection in detections:
        best_index = -1
        best_iou = iou_threshold
        for index, truth in enumerate(ground_truth):
            if index in matched_truth:
                continue
            iou = calculate_iou(detection, truth)
            if iou > best_iou:
                # Храним лучший не использованный прямоугольник разметки.
                best_iou = iou
                best_index = index
        if best_index >= 0:
            true_positives += 1
            matched_truth.add(best_index)
    return true_positives, len(detections) - true_positives, len(ground_truth) - true_positives


def evaluate_dataset(model, reader, ground_truth, iou_threshold=0.5, writer=None) -> Dict[str, int]:
    """Обрабатывает пакетами весь набор кадров и суммирует результаты."""
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    for batch in reader:
        output_items = []
        for frame_id, frame, _ in batch:
            detections = model.detect(frame)
            # Из Detection берём только прямоугольники — метки и confidence метрикам не нужны,
            # так как все оставшиеся детекции и так класса CAR (фильтр в process_output).
            tp, fp, fn = calculate_frame_stats([item[0] for item in detections], ground_truth.get(frame_id, []), iou_threshold)
            true_positives += tp
            false_positives += fp
            false_negatives += fn
            if writer is not None:
                from visualization import draw_rectangles
                output_items.append((frame_id, draw_rectangles(frame, detections)))
        if writer is not None:
            writer.write_batch(output_items)
    return {"TP": true_positives, "FP": false_positives, "FN": false_negatives}


def calculate_metrics(stats: Dict[str, int]) -> Tuple[float, float]:
    """Вычисляет долю истинно найденных объектов и долю ложных детекций."""
    tp, fp, fn = stats["TP"], stats["FP"], stats["FN"]
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fdr = fp / (tp + fp) if tp + fp else 0.0
    return tpr, fdr
