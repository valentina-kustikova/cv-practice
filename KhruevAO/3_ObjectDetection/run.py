"""Run object detection on images, frame sequences, or annotated video."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import logging
import math
import os
import sys
from pathlib import Path
from time import monotonic

import cv2

from frames import IMAGE_EXTENSIONS, FrameReader, FrameWriter, read_image, write_image
from metrics import evaluate_dataset, load_ground_truth
from models import MODELS, read_classnames


LAB_DIR = Path(__file__).resolve().parent


def cli_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("input", type=Path, help="input image, video, or folder with frames")
    common.add_argument("--model", required=True, choices=MODELS)
    common.add_argument("--weights", type=Path, help="defaults to models/<model>.onnx")
    common.add_argument("--classes", type=Path, default=LAB_DIR / "coco.names", help="class names file")
    common.add_argument("--class-name", help="limit detections to one class (case-insensitive)")
    common.add_argument("--confidence", type=float, default=0.25, help="minimum confidence")
    common.add_argument("--nms-iou", type=float, default=0.45, help="IoU threshold for NMS")
    common.add_argument("--output", type=Path, help="path for annotated results")
    common.add_argument("--show", action="store_true", help="preview detections (Esc or Q to stop)")
    common.add_argument("--threads", type=int, default=2, help="number of OpenCV threads")

    sequence = argparse.ArgumentParser(add_help=False)
    sequence.add_argument("--frame-start", type=int, default=1,
                          help="first frame ID for video or a directory of unnumbered files")
    sequence.add_argument("--batch-size", type=int, default=4, help="number of frames to read at a time")
    sequence.add_argument("--fps", type=float, help="output video FPS (default: source FPS or 25)")

    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("image", parents=[common], help="process a single image")
    modes.add_parser("video", parents=[common, sequence], help="process a video or a directory")
    validate = modes.add_parser("validate", parents=[common, sequence], help="evaluate TPR and FDR")
    validate.add_argument("--annotations", type=Path, required=True, help="text file with ground truth")
    validate.add_argument("--match-iou", type=float, default=0.5, help="IoU for a correct detection")

    args = parser.parse_args()
    if args.mode == "validate" and args.class_name is None:
        args.class_name = "car"
    for option in ("confidence", "nms_iou", "match_iou"):
        if hasattr(args, option) and not 0 < getattr(args, option) <= 1:
            parser.error(f"--{option.replace('_', '-')} must be in (0, 1]")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.mode != "image":
        if args.batch_size < 1 or args.frame_start < 0:
            parser.error("--batch-size must be positive and --frame-start must be nonnegative")
        if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
            parser.error("--fps must be positive and finite")
    return args


class PreviewStopped(Exception):
    """Playback ended before the complete input was evaluated."""


def show_frame(pixels, delay_ms=None):
    title = "Object detection"
    cv2.imshow(title, pixels)
    # Poll on still images too, so the window close button works without a keypress.
    while True:
        key = cv2.waitKey(50 if delay_ms is None else delay_ms)
        if key in (27, ord("q"), ord("Q")):
            return False
        try:
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            return False  # Some backends discard the window immediately on close.
        if delay_ms is not None or key >= 0:
            return True


def image_inference_pipeline(model, source, output, show=False):
    pixels = read_image(source)
    detections = model.detect(pixels)
    if show or output is not None:
        annotated = model.draw_rectangles(pixels, detections)
    if output is not None:
        if output.is_dir() or not output.suffix:
            output = output / source.name
        if output.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Image output must be an image file or a directory.")
        if output.resolve() == source.resolve():
            raise ValueError("Input and output must have different paths.")
        write_image(output, annotated)
    if show:
        show_frame(annotated)
    return detections


def video_inference_pipeline(model, reader, writer, batch_size, show=False):
    processed = 0
    for batch in reader.read_batches(1 if show else batch_size):
        for frame in batch:
            start = monotonic()
            detections = model.detect(frame.pixels)
            if show or writer is not None:
                annotated = model.draw_rectangles(frame.pixels, detections)
                if writer is not None:
                    writer.write(frame, annotated)
            if show:
                remaining = 1 / reader.fps - (monotonic() - start)
                playing = show_frame(annotated, max(1, round(remaining * 1000)))
            processed += 1
            yield frame, detections
            if show and not playing:
                raise PreviewStopped
            if processed % 100 == 0:
                logging.info("Processed %d frames", processed)
    if not processed:
        raise ValueError("No frames could be read from the input.")
    logging.info("Processed %d frames in total", processed)


def print_detections(detections, name, number=None):
    result = {"file": name, "detections": [asdict(item) for item in detections]}
    if number is not None:
        result["frame_id"] = number
    print(json.dumps(result, ensure_ascii=False))


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = cli_argument_parser()
    if args.show:
        if not cv2.currentUIFramework():
            logging.error("--show requires the GUI build of OpenCV. See README.md for installation.")
            return 1
        if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            logging.error("--show requires a graphical desktop session.")
            return 1
    cv2.setNumThreads(args.threads)
    weights = args.weights or LAB_DIR / "models" / f"{args.model}.onnx"
    try:
        classnames = read_classnames(args.classes)
        ground_truth = (load_ground_truth(args.annotations, args.class_name)
                        if args.mode == "validate" else None)
        logging.info("Loading %s from %s", args.model, weights)
        model = MODELS[args.model](weights, classnames, args.confidence, args.nms_iou, args.class_name)
        if args.mode == "image":
            detections = image_inference_pipeline(model, args.input, args.output, args.show)
            print_detections(detections, args.input.name)
            return 0

        with FrameReader.create(args.input, args.frame_start) as reader:
            fps = reader.fps if args.fps is None else args.fps
            writer_context = (FrameWriter.create(args.output, args.input, fps)
                              if args.output is not None else nullcontext())
            with writer_context as writer:
                results = video_inference_pipeline(model, reader, writer, args.batch_size, args.show)
                if args.mode == "validate":
                    stats = evaluate_dataset(results, ground_truth, args.match_iou)
                    print(json.dumps({"model": args.model, "class_name": args.class_name,
                                      "confidence": args.confidence, "nms_iou": args.nms_iou,
                                      "match_iou": args.match_iou, **stats}, ensure_ascii=False))
                else:
                    for frame, detections in results:
                        print_detections(detections, frame.name, frame.number)
    except PreviewStopped:
        logging.info("Preview stopped by user.")
    except (OSError, ValueError, cv2.error) as error:
        logging.error("%s", error)
        return 1
    finally:
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
