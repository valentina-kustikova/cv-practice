from __future__ import annotations

import csv
import logging
from pathlib import Path
import time

from .detectors import ModelWrapper
from .frame_io import FrameReader, FrameWriter
from .image_utils import Detection, read_image, save_image
from .metrics import calculate_metrics, evaluate_dataset, load_ground_truth
from .visualization import draw_rectangles

logger = logging.getLogger(__name__)


def image_inference_pipeline(
    image_path: str | Path,
    detector: ModelWrapper,
    output_path: str | Path | None = None,
) -> list[Detection]:
    """Run object detection on a single image and optionally save annotated output."""
    frame = read_image(image_path)
    t0 = time.perf_counter()
    detections = detector.detect(frame)
    elapsed = time.perf_counter() - t0

    logger.info(
        "Processed image '%s' in %.3f s: %d detections",
        image_path,
        elapsed,
        len(detections),
    )

    if output_path is not None:
        out = Path(output_path)
        if out.suffix == "":
            out = out / Path(image_path).name
        annotated = draw_rectangles(frame, detections)
        save_image(out, annotated)
        logger.info("Saved annotated image to '%s'", out)

    return detections


def video_inference_pipeline(
    input_path: str | Path,
    detector: ModelWrapper,
    output_path: str | Path | None = None,
    batch_size: int = 8,
    max_frames: int | None = None,
    stride: int = 1,
) -> tuple[dict[int, list[Detection]], list[int], float]:
    """Run object detection on a video file or directory of frames in batches."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be >= 1")

    predictions: dict[int, list[Detection]] = {}
    processed_ids: list[int] = []
    seen = 0

    t0 = time.perf_counter()
    with FrameReader.create(input_path, batch_size=batch_size) as reader:
        writer = (
            FrameWriter.create(output_path, fps=reader.fps)
            if output_path is not None
            else None
        )
        try:
            for batch in reader.batches():
                annotated_batch: list[tuple[int, any]] = []
                for frame_id, frame in batch:
                    current_idx = seen
                    seen += 1
                    if current_idx % stride != 0:
                        continue
                    if max_frames is not None and len(processed_ids) >= max_frames:
                        break

                    dets = detector.detect(frame)
                    predictions[frame_id] = dets
                    processed_ids.append(frame_id)

                    if writer is not None:
                        annotated_batch.append((frame_id, draw_rectangles(frame, dets)))

                    if len(processed_ids) % 500 == 0:
                        elapsed_so_far = time.perf_counter() - t0
                        logger.info(
                            "Processed %d frames (%.2f FPS)...",
                            len(processed_ids),
                            len(processed_ids) / max(elapsed_so_far, 1e-6),
                        )

                if writer is not None and annotated_batch:
                    writer.write_batch(annotated_batch)

                if max_frames is not None and len(processed_ids) >= max_frames:
                    break
        finally:
            if writer is not None:
                writer.release()

    elapsed = time.perf_counter() - t0
    fps = len(processed_ids) / elapsed if elapsed > 0 else 0.0
    logger.info(
        "Processed %d frames in %.2f s (%.2f FPS)",
        len(processed_ids),
        elapsed,
        fps,
    )
    return predictions, processed_ids, elapsed


def validation_pipeline(
    input_path: str | Path,
    annotations_path: str | Path,
    detector: ModelWrapper,
    iou_threshold: float = 0.5,
    target_class: str = "CAR",
    output_path: str | Path | None = None,
    save_results_path: str | Path | None = None,
    batch_size: int = 8,
    max_frames: int | None = None,
    stride: int = 1,
) -> dict[str, float | int]:
    """Run detection on a labeled sequence and compute TP, FP, FN, TPR, FDR, and F1."""
    ground_truth = load_ground_truth(annotations_path, target_class=target_class)
    predictions, processed_ids, elapsed = video_inference_pipeline(
        input_path=input_path,
        detector=detector,
        output_path=output_path,
        batch_size=batch_size,
        max_frames=max_frames,
        stride=stride,
    )

    totals, per_frame = evaluate_dataset(
        predictions_by_frame=predictions,
        ground_truth=ground_truth,
        frame_ids=processed_ids,
        iou_threshold=iou_threshold,
    )
    metrics = calculate_metrics(totals["tp"], totals["fp"], totals["fn"])

    if save_results_path is not None:
        csv_path = Path(save_results_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["frame_id", "ground_truth", "predictions", "tp", "fp", "fn"]
            )
            writer.writeheader()
            writer.writerows(per_frame)
        logger.info("Saved per-frame validation results to '%s'", csv_path)

    fps = len(processed_ids) / elapsed if elapsed > 0 else 0.0
    summary: dict[str, float | int] = {
        "frames": len(processed_ids),
        "tp": totals["tp"],
        "fp": totals["fp"],
        "fn": totals["fn"],
        "tpr": metrics["tpr"],
        "fdr": metrics["fdr"],
        "precision": metrics["precision"],
        "f1": metrics["f1"],
        "elapsed_sec": elapsed,
        "fps": fps,
    }
    return summary
