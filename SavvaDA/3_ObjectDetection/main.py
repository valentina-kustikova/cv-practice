
import argparse
import logging
from pathlib import Path

import cv2

from media import (
    read_image,
    read_classnames,
    DirectoryFrameReader,
    VideoFrameReader,
    FrameWriter
)
from detectors import create_detector
from drawing import draw_rectangles
from evaluation import evaluate_dataset


ROOT = Path(__file__).resolve().parent

MODEL_PATHS = {
    "yolov8n": ROOT / "models" / "yolov8n.onnx",
    "yolov8s": ROOT / "models" / "yolov8s.onnx",
    "yolov5s": ROOT / "models" / "yolov5s.onnx"
}

DEFAULT_ANNOTATIONS = (
    ROOT / "data" / "car_detection_dataset"
    / "mov03478_bboxes.txt"
)


def add_model_arguments(parser):
    parser.add_argument(
        "--model",
        choices=MODEL_PATHS.keys(),
        default="yolov8s"
    )

    parser.add_argument(
        "--weights",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--classes",
        type=Path,
        default=ROOT / "classes.txt"
    )

    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--nms-threshold",
        type=float,
        default=0.45
    )


def cli_argument_parser():
    parser = argparse.ArgumentParser(
        description="Vehicle detection using OpenCV DNN"
    )

    subparsers = parser.add_subparsers(
        dest="mode",
        required=True
    )

    image_parser = subparsers.add_parser(
        "image",
        help="Detect objects in one image"
    )

    image_parser.add_argument(
        "--input",
        type=Path,
        required=True
    )

    image_parser.add_argument(
        "--output",
        type=Path
    )

    add_model_arguments(image_parser)

    directory_parser = subparsers.add_parser(
        "directory",
        help="Process a directory of images"
    )

    directory_parser.add_argument(
        "--input",
        type=Path,
        required=True
    )

    directory_parser.add_argument(
        "--output",
        type=Path
    )

    directory_parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    add_model_arguments(directory_parser)

    video_parser = subparsers.add_parser(
        "video",
        help="Process a video file"
    )

    video_parser.add_argument(
        "--input",
        type=Path,
        required=True
    )

    video_parser.add_argument(
        "--output",
        type=Path
    )

    video_parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    add_model_arguments(video_parser)

    validation_parser = subparsers.add_parser(
        "validate",
        help="Evaluate model on annotated dataset"
    )

    validation_parser.add_argument(
        "--input",
        type=Path,
        required=True
    )

    validation_parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS
    )

    validation_parser.add_argument(
        "--output",
        type=Path
    )

    validation_parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    validation_parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5
    )

    add_model_arguments(validation_parser)

    return parser


def load_model(args):
    if not 0 <= args.confidence_threshold <= 1:
        raise ValueError(
            "Confidence threshold must be between 0 and 1"
        )

    if not 0 <= args.nms_threshold <= 1:
        raise ValueError(
            "NMS threshold must be between 0 and 1"
        )

    model_path = args.weights or MODEL_PATHS[args.model]

    class_names = read_classnames(args.classes)

    logging.info("Loading model: %s", args.model)

    model = create_detector(
        model_name=args.model,
        model_path=model_path,
        class_names=class_names,
        confidence_threshold=args.confidence_threshold,
        nms_threshold=args.nms_threshold
    )

    return model


def print_detections(frame_id, detections):
    print(f"\nFrame {frame_id}: {len(detections)} detections")

    for detection in detections:
        print(
            f"{detection.class_name}: "
            f"box={detection.box}, "
            f"confidence={detection.confidence:.3f}"
        )


def image_inference_pipeline(
    image_path,
    model,
    output_path=None
):
    image = read_image(image_path)

    detections = model.detect(image)

    print_detections(
        Path(image_path).name,
        detections
    )

    if output_path is not None:
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        result = draw_rectangles(
            image,
            detections
        )

        if not cv2.imwrite(str(output_path), result):
            raise IOError(
                f"Cannot save image: {output_path}"
            )

        logging.info("Saved: %s", output_path)

    return detections



def video_inference_pipeline(
    reader,
    model,
    writer=None
):
    processed_frames = 0
    next_report = 100

    for batch in reader:
        output_batch = []

        for frame_id, frame in batch:
            detections = model.detect(frame)

            print_detections(frame_id, detections)

            if writer is not None:
                result = draw_rectangles(
                    frame,
                    detections
                )

                output_batch.append(
                    (frame_id, result)
                )

            processed_frames += 1

        if writer is not None:
            writer.write_batch(output_batch)

        if processed_frames >= next_report:
            logging.info(
                "Processed frames: %d",
                processed_frames
            )

            next_report += 100

    logging.info(
        "Processing completed. Frames: %d",
        processed_frames
    )

    return processed_frames


def run_directory(args, model):
    reader = DirectoryFrameReader(
        args.input,
        batch_size=args.batch_size
    )

    writer = None

    try:
        if args.output is not None:
            if args.output.suffix.lower() in FrameWriter.VIDEO_EXTENSIONS:
                raise ValueError(
                    "Directory output must be a directory path"
                )

            writer = FrameWriter.create(args.output)

        video_inference_pipeline(
            reader,
            model,
            writer
        )

    finally:
        if writer is not None:
            writer.release()

        reader.release()


def run_video(args, model):
    if (
        args.output is not None
        and args.output.suffix.lower()
        not in FrameWriter.VIDEO_EXTENSIONS
    ):
        raise ValueError(
            "Video output must have a supported video extension"
        )

    reader = VideoFrameReader(
        args.input,
        batch_size=args.batch_size
    )

    writer = None

    try:
        if args.output is not None:
            writer = FrameWriter.create(
                args.output,
                fps=reader.fps,
                frame_size=(
                    reader.width,
                    reader.height
                )
            )

        video_inference_pipeline(
            reader,
            model,
            writer
        )

    finally:
        if writer is not None:
            writer.release()

        reader.release()


def run_validation(args, model):
    output_path = args.output or (
        ROOT / "output"
        / f"evaluation_results_{args.model}.csv"
    )

    return evaluate_dataset(
        model=model,
        images_path=args.input,
        annotations_path=args.annotations,
        output_path=output_path,
        model_name=args.model,
        batch_size=args.batch_size,
        iou_threshold=args.iou_threshold
    )


def main():
    parser = cli_argument_parser()

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s"
    )

    model = load_model(args)

    if args.mode == "image":
        image_inference_pipeline(
            args.input,
            model,
            args.output
        )

    elif args.mode == "directory":
        run_directory(args, model)

    elif args.mode == "video":
        run_video(args, model)

    elif args.mode == "validate":
        run_validation(args, model)


if __name__ == "__main__":
    try:
        main()

    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        logging.error("Error: %s", error)
        raise SystemExit(1)
