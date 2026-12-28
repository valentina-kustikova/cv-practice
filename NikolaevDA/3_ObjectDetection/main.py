from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

from object_detection.detectors import ModelWrapper
from object_detection.image_utils import read_classnames
from object_detection.pipelines import (
    image_inference_pipeline,
    validation_pipeline,
    video_inference_pipeline,
)
from object_detection.weights import MODEL_FILES, get_weights_path

DEFAULT_CLASSES = Path(__file__).resolve().parent / "models" / "coco.names"


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input image, video file, or directory of frames.",
    )
    parser.add_argument(
        "--model",
        default="yolov5s",
        choices=sorted(MODEL_FILES.keys()),
        help="Detection model to use (default: yolov5s).",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional path to local ONNX weights file (auto-downloaded if omitted).",
    )
    parser.add_argument(
        "--classes",
        default=str(DEFAULT_CLASSES),
        help="Path to text file with class names (one per line).",
    )
    parser.add_argument(
        "--target",
        default="CAR",
        help="Target class name to detect/evaluate (default: CAR; use ALL for all classes in image/video).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.20,
        help="Confidence threshold in (0, 1] (default: 0.20).",
    )
    parser.add_argument(
        "--nms",
        type=float,
        default=0.45,
        help="NMS IoU threshold in (0, 1] (default: 0.45).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path (image file/dir for image mode; video file or dir for video/validate).",
    )


def cli_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Object detection application using OpenCV DNN (ONNX models)."
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )

    subparsers = parser.add_subparsers(dest="mode", required=True)

    # 1. Single image mode
    p_image = subparsers.add_parser(
        "image", help="Run detection on a single image."
    )
    _add_common_arguments(p_image)

    # 2. Video or frame directory mode
    p_video = subparsers.add_parser(
        "video", help="Run detection on a video file or directory of frames."
    )
    _add_common_arguments(p_video)
    p_video.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of frames to read per batch (default: 8).",
    )
    p_video.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit on number of processed frames.",
    )
    p_video.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Process every N-th frame (default: 1).",
    )

    # 3. Validation mode
    p_val = subparsers.add_parser(
        "validate",
        help="Run detection on a labeled dataset and calculate TPR and FDR.",
    )
    _add_common_arguments(p_val)
    p_val.add_argument(
        "--annotations",
        required=True,
        help="Path to ground-truth annotations file (e.g. mov03478_bboxes.txt).",
    )
    p_val.add_argument(
        "--iou",
        type=float,
        default=0.50,
        help="IoU threshold for matching predictions to ground truth (default: 0.50).",
    )
    p_val.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of frames to read per batch (default: 8).",
    )
    p_val.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit on number of evaluated frames.",
    )
    p_val.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Evaluate every N-th frame (default: 1).",
    )
    p_val.add_argument(
        "--save-results",
        default=None,
        help="Optional path to save per-frame validation CSV.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = cli_argument_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("main")

    try:
        if not (0.0 < args.confidence <= 1.0):
            raise ValueError("--confidence must be in (0, 1].")
        if not (0.0 < args.nms <= 1.0):
            raise ValueError("--nms must be in (0, 1].")

        classnames = read_classnames(args.classes)
        weights_path = get_weights_path(args.model, args.weights)
        target_class = None if args.target.upper() == "ALL" else args.target

        if args.mode == "validate" and target_class is None:
            raise ValueError("In 'validate' mode, --target must specify a single class (e.g. CAR).")

        detector = ModelWrapper.create(
            model_name=args.model,
            weights_path=weights_path,
            classnames=classnames,
            conf_threshold=args.confidence,
            nms_threshold=args.nms,
            target_class=target_class,
        )

        if args.mode == "image":
            detections = image_inference_pipeline(
                image_path=args.input,
                detector=detector,
                output_path=args.output,
            )
            for det in detections:
                print(
                    f"0 {det.class_name.upper()} {det.confidence:.4f} "
                    f"{det.x1:.1f} {det.y1:.1f} {det.x2:.1f} {det.y2:.1f}"
                )
        elif args.mode == "video":
            predictions, frame_ids, elapsed = video_inference_pipeline(
                input_path=args.input,
                detector=detector,
                output_path=args.output,
                batch_size=args.batch_size,
                max_frames=args.max_frames,
                stride=args.stride,
            )
            total_dets = sum(len(v) for v in predictions.values())
            print(
                json.dumps(
                    {
                        "mode": "video",
                        "model": args.model,
                        "frames": len(frame_ids),
                        "detections": total_dets,
                        "elapsed_sec": round(elapsed, 3),
                        "fps": round(len(frame_ids) / elapsed, 2) if elapsed > 0 else 0.0,
                    },
                    ensure_ascii=False,
                )
            )
        elif args.mode == "validate":
            if not (0.0 < args.iou <= 1.0):
                raise ValueError("--iou must be in (0, 1].")
            summary = validation_pipeline(
                input_path=args.input,
                annotations_path=args.annotations,
                detector=detector,
                iou_threshold=args.iou,
                target_class=args.target,
                output_path=args.output,
                save_results_path=args.save_results,
                batch_size=args.batch_size,
                max_frames=args.max_frames,
                stride=args.stride,
            )
            result_payload = {
                "mode": "validate",
                "model": args.model,
                "confidence": args.confidence,
                "nms": args.nms,
                "iou": args.iou,
                "frames": summary["frames"],
                "tp": summary["tp"],
                "fp": summary["fp"],
                "fn": summary["fn"],
                "tpr": round(float(summary["tpr"]), 6),
                "fdr": round(float(summary["fdr"]), 6),
                "f1": round(float(summary["f1"]), 6),
                "elapsed_sec": round(float(summary["elapsed_sec"]), 2),
                "fps": round(float(summary["fps"]), 2),
            }
            print(json.dumps(result_payload, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        logger.error("Execution failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
