from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from .image_utils import Detection

BBox = tuple[float, float, float, float]


def load_ground_truth(
    annotations_path: str | Path, target_class: str = "CAR"
) -> dict[int, list[BBox]]:
    """Load ground-truth bounding boxes filtered by target_class from mov03478_bboxes.txt."""
    file_path = Path(annotations_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Annotations file not found: {file_path}")

    target_upper = target_class.upper()
    gt: dict[int, list[BBox]] = defaultdict(list)

    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(
                    f"Invalid annotation format at line {line_no}: '{line}'"
                )
            frame_id = int(parts[0])
            cls_name = parts[1].upper()
            if cls_name != target_upper:
                continue
            x1, y1, x2, y2 = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            gt[frame_id].append((x1, y1, x2, y2))

    return dict(gt)


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Compute Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def calculate_frame_stats(
    detections: Sequence[Detection],
    gt_boxes: Sequence[BBox],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    """Compute (TP, FP, FN) for a single frame using greedy confidence-ordered IoU matching."""
    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    matched_gt: set[int] = set()
    tp = 0
    fp = 0

    for det in sorted_dets:
        det_box: BBox = (det.x1, det.y1, det.x2, det.y2)
        best_iou = 0.0
        best_gt_idx = -1
        for idx, gt_box in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou = compute_iou(det_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_gt_idx)
            tp += 1
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def evaluate_dataset(
    predictions_by_frame: Mapping[int, Sequence[Detection]],
    ground_truth: Mapping[int, Sequence[BBox]],
    frame_ids: Sequence[int],
    iou_threshold: float = 0.5,
) -> tuple[dict[str, int], list[dict[str, int]]]:
    """Aggregate TP, FP, FN across all evaluated frames and build per-frame rows."""
    total_tp = 0
    total_fp = 0
    total_fn = 0
    per_frame: list[dict[str, int]] = []

    for frame_id in frame_ids:
        preds = predictions_by_frame.get(frame_id, ())
        gts = ground_truth.get(frame_id, ())
        tp, fp, fn = calculate_frame_stats(preds, gts, iou_threshold=iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        per_frame.append(
            {
                "frame_id": frame_id,
                "ground_truth": len(gts),
                "predictions": len(preds),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    totals = {"tp": total_tp, "fp": total_fp, "fn": total_fn}
    return totals, per_frame


def calculate_metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute TPR, FDR, Precision, and F1 from aggregated TP, FP, FN counts."""
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    denom_f1 = 2 * tp + fp + fn
    f1 = (2 * tp / denom_f1) if denom_f1 > 0 else 0.0
    return {
        "tpr": tpr,
        "fdr": fdr,
        "precision": precision,
        "f1": f1,
    }
