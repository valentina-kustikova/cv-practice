
import csv
import time
from pathlib import Path

from media import DirectoryFrameReader


def load_ground_truth(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Annotations file not found: {path}"
        )

    annotations = {}

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 6:
                raise ValueError(
                    f"Invalid annotation at line {line_number}"
                )

            frame_id, class_name, x1, y1, x2, y2 = parts

            if class_name.upper() != "CAR":
                continue

            box = tuple(
                map(int, (x1, y1, x2, y2))
            )

            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(
                    f"Invalid bounding box at line {line_number}"
                )

            annotations.setdefault(
                int(frame_id), []
            ).append(box)

    return annotations


def calculate_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = (
        intersection_width * intersection_height
    )

    area_a = (
        max(0, box_a[2] - box_a[0])
        * max(0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0, box_b[2] - box_b[0])
        * max(0, box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def calculate_frame_stats(
    detections,
    ground_truth,
    iou_threshold=0.5
):
    unmatched_ground_truth = set(
        range(len(ground_truth))
    )

    matches = []

    detection_order = sorted(
        range(len(detections)),
        key=lambda index: detections[index].confidence,
        reverse=True
    )

    for detection_id in detection_order:
        best_gt_id = None
        best_iou = 0.0

        for gt_id in unmatched_ground_truth:
            iou = calculate_iou(
                detections[detection_id].box,
                ground_truth[gt_id]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_id = gt_id

        if (
            best_gt_id is not None
            and best_iou >= iou_threshold
        ):
            matches.append(
                (detection_id, best_gt_id, best_iou)
            )

            unmatched_ground_truth.remove(best_gt_id)

    tp = len(matches)
    fp = len(detections) - tp
    fn = len(ground_truth) - tp

    return tp, fp, fn, matches


def calculate_metrics(tp, fp, fn):
    tpr = (
        tp / (tp + fn)
        if tp + fn > 0 else 0.0
    )

    fdr = (
        fp / (tp + fp)
        if tp + fp > 0 else 0.0
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0.0
    )

    f1 = (
        2 * precision * tpr / (precision + tpr)
        if precision + tpr > 0 else 0.0
    )

    return {
        "tpr": tpr,
        "fdr": fdr,
        "precision": precision,
        "f1": f1
    }


def evaluate_dataset(
    model,
    images_path,
    annotations_path,
    output_path,
    model_name="MODEL",
    batch_size=8,
    iou_threshold=0.5
):
    if not 0 <= iou_threshold <= 1:
        raise ValueError("IoU threshold must be between 0 and 1")

    ground_truth = load_ground_truth(
        annotations_path
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    total_detections = 0
    total_ground_truth = 0

    total_matched_iou = 0.0
    total_matches = 0

    processed_frames = 0
    empty_frames = 0

    start_time = time.perf_counter()

    with DirectoryFrameReader(
        images_path,
        batch_size=batch_size
    ) as reader:

        if not reader.image_paths:
            raise FileNotFoundError(
                f"No images found in {images_path}"
            )

        total_frames = len(reader.image_paths)

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "frame_id",
                "ground_truth",
                "detections",
                "TP",
                "FP",
                "FN",
                "mean_IoU"
            ])

            for batch in reader:
                for frame_id, image in batch:
                    frame_id = int(frame_id)

                    detections = model.detect(image)

                    frame_gt = ground_truth.get(
                        frame_id, []
                    )

                    tp, fp, fn, matches = calculate_frame_stats(
                        detections,
                        frame_gt,
                        iou_threshold
                    )

                    total_tp += tp
                    total_fp += fp
                    total_fn += fn

                    total_detections += len(detections)
                    total_ground_truth += len(frame_gt)

                    total_matched_iou += sum(
                        match[2] for match in matches
                    )

                    total_matches += len(matches)

                    if not frame_gt:
                        empty_frames += 1

                    frame_mean_iou = (
                        sum(match[2] for match in matches)
                        / len(matches)
                        if matches else 0.0
                    )

                    writer.writerow([
                        frame_id,
                        len(frame_gt),
                        len(detections),
                        tp,
                        fp,
                        fn,
                        round(frame_mean_iou, 4)
                    ])

                    processed_frames += 1

                if (
                    processed_frames % 100 == 0
                    or processed_frames == total_frames
                ):
                    elapsed = (
                        time.perf_counter() - start_time
                    )

                    average_time = (
                        elapsed / processed_frames
                    )

                    remaining = (
                        total_frames - processed_frames
                    )

                    eta = remaining * average_time

                    print(
                        f"[{processed_frames}/{total_frames}] "
                        f"Time: {elapsed / 60:.1f} min | "
                        f"ETA: {eta / 60:.1f} min | "
                        f"TP: {total_tp} | "
                        f"FP: {total_fp} | "
                        f"FN: {total_fn}"
                    )

                file.flush()

    elapsed = time.perf_counter() - start_time

    metrics = calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    mean_iou = (
        total_matched_iou / total_matches
        if total_matches else 0.0
    )

    results = {
        "model": model_name,
        "processed_frames": processed_frames,
        "empty_frames": empty_frames,
        "ground_truth": total_ground_truth,
        "detections": total_detections,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "mean_iou": mean_iou,
        **metrics,
        "elapsed": elapsed,
        "average_time": elapsed / processed_frames,
        "output_path": output_path
    }

    print("\n" + "=" * 45)
    print(f"{model_name.upper()} DATASET EVALUATION")
    print("=" * 45)

    print(f"Processed frames: {processed_frames}")
    print(f"Frames without CAR: {empty_frames}")

    print(f"Ground truth objects: {total_ground_truth}")
    print(f"Total detections: {total_detections}")

    print(f"\nTP: {total_tp}")
    print(f"FP: {total_fp}")
    print(f"FN: {total_fn}")

    print(f"\nTPR: {metrics['tpr']:.4f} ({metrics['tpr'] * 100:.2f}%)")
    print(f"FDR: {metrics['fdr']:.4f} ({metrics['fdr'] * 100:.2f}%)")

    print(f"Precision: {metrics['precision']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")

    print(f"Mean IoU: {mean_iou:.4f}")

    print(f"\nTotal time: {elapsed / 60:.2f} minutes")
    print(
        f"Average time per frame: "
        f"{elapsed / processed_frames:.3f} sec"
    )

    print(f"\nResults saved to: {output_path}")

    return results
