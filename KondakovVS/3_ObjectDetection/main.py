"""Детектирование объектов на изображениях и кадрах видео средствами OpenCV DNN."""

import argparse
import logging
from pathlib import Path

import cv2

from detector import YoloV8Model, read_classnames, read_image
from frames import FrameWriter, create_frame_reader
from metrics import calculate_metrics, evaluate_dataset, load_ground_truth

COLORS = (
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
    (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
    (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132),
)


def draw_rectangles(image, detections):
    """Нарисовать прямоугольники, подписи класса и достоверности."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = (int(value) for value in detection.box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        color = COLORS[sum(map(ord, detection.class_name)) % len(COLORS)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_y = y1 - 6 if y1 - text_h - 6 > 0 else y1 + text_h + 6
        cv2.rectangle(canvas, (x1, text_y - text_h - 4), (x1 + text_w + 4, text_y + baseline), color, cv2.FILLED)
        cv2.putText(canvas, label, (x1 + 2, text_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_image(image, path):
    """Сохранить изображение (через байты, чтобы работали русские пути)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise ValueError(f"Не удалось сохранить изображение: {path}")
    path.write_bytes(encoded.tobytes())


def image_inference_pipeline(detector, image_path, output_path=None):
    """Прочитать изображение, выполнить детектирование и (опционально) сохранить результат."""
    image = read_image(image_path)
    detections = detector.predict(image)
    if output_path is not None:
        save_image(draw_rectangles(image, detections), output_path)
    return image, detections


def video_inference_pipeline(detector, reader, writer=None, target_class=None, batch_size=8, limit=None):
    """Последовательный инференс видео или папки с кадрами."""
    results, processed = {}, 0
    while True:
        frames = reader.read_batch(batch_size)
        if not frames:
            break
        if limit is not None and processed + len(frames) > limit:
            frames = frames[: limit - processed]
        drawn_frames = []
        for frame in frames:
            detections = detector.predict(frame.image)
            if target_class:
                detections = [item for item in detections if item.class_name.lower() == target_class.lower()]
            results[frame.index] = detections
            if writer is not None:
                drawn_frames.append(draw_rectangles(frame.image, detections))
        if writer is not None:
            writer.write_batch(frames, drawn_frames)
        processed += len(frames)
        if processed % 100 < batch_size:
            logging.info("Обработано кадров: %d", processed)
        if limit is not None and processed >= limit:
            break
    logging.info("Всего обработано кадров: %d", processed)
    return results


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Детектирование объектов методом OpenCV DNN")
    modes = parser.add_subparsers(dest="mode", required=True)

    def add_model_arguments(subparser):
        subparser.add_argument("--model", type=Path, required=True, help="ONNX-модель YOLOv8")
        subparser.add_argument("--classes", type=Path, default=Path("models") / "coco.names")
        subparser.add_argument("--conf", type=float, default=0.25, help="Порог достоверности")
        subparser.add_argument("--nms", type=float, default=0.45, help="Порог подавления не-максимумов")

    image = modes.add_parser("image", help="Детектирование на одном изображении")
    add_model_arguments(image)
    image.add_argument("--input", type=Path, required=True)
    image.add_argument("--output", type=Path, default=None)

    video = modes.add_parser("video", help="Видео или папка кадров")
    add_model_arguments(video)
    video.add_argument("--input", type=Path, required=True)
    video.add_argument("--output", type=Path, default=None)
    video.add_argument("--target-class", default=None)
    video.add_argument("--batch", type=int, default=8)
    video.add_argument("--limit", type=int, default=None)

    validate = modes.add_parser("validate", help="Проверка на размеченном наборе (TPR и FDR)")
    add_model_arguments(validate)
    validate.add_argument("--input", type=Path, required=True)
    validate.add_argument("--gt", type=Path, required=True)
    validate.add_argument("--target-class", default="CAR")
    validate.add_argument("--iou", type=float, default=0.5)
    validate.add_argument("--output", type=Path, default=None)
    validate.add_argument("--batch", type=int, default=8)
    validate.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def build_detector(args):
    class_names = read_classnames(args.classes)
    logging.info("Классов в файле: %d", len(class_names))
    return YoloV8Model(args.model, class_names, conf=args.conf, nms=args.nms)


def run_image(args):
    detector = build_detector(args) # создаем модель
    image, detections = image_inference_pipeline(detector, args.input, args.output)
    print(f"Изображение: {args.input} ({image.shape[1]}x{image.shape[0]})")
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        print(f"  {detection.class_name:12s} {detection.confidence:.3f}  [{x1}, {y1}, {x2}, {y2}]")
    print(f"Найдено объектов: {len(detections)}")
    if args.output:
        logging.info("Результат сохранён: %s", Path(args.output).resolve())


def run_video(args):
    detector = build_detector(args)
    reader = create_frame_reader(args.input) # источник кадров
    writer = FrameWriter.create(args.output) if args.output else None
    try:
        results = video_inference_pipeline(
            detector, reader, writer, args.target_class, args.batch, args.limit
        )
    finally:
        reader.release()
        if writer is not None:
            writer.release()
    total = sum(len(items) for items in results.values())
    print(f"Обработано кадров: {len(results)}; найдено объектов: {total}")
    if args.output:
        logging.info("Результат сохранён: %s", Path(args.output).resolve())


def run_validate(args):
    detector = build_detector(args)
    ground_truth = load_ground_truth(args.gt, args.target_class)
    reader = create_frame_reader(args.input)
    writer = FrameWriter.create(args.output) if args.output else None
    try:
        predictions = video_inference_pipeline(
            detector, reader, writer, args.target_class, args.batch, args.limit
        )
    finally:
        reader.release()
        if writer is not None:
            writer.release()
    if args.limit is not None:  # при ограничении оцениваем только обработанные кадры
        ground_truth = {key: value for key, value in ground_truth.items() if key in predictions}
    stats = evaluate_dataset(ground_truth, predictions, args.iou)
    metrics = calculate_metrics(stats)
    print(f"TP: {stats['tp']}  FP: {stats['fp']}  FN: {stats['fn']}  кадров: {stats['frames']}")
    print(f"TPR: {metrics['tpr']:.2%}")
    print(f"FDR: {metrics['fdr']:.2%}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = cli_argument_parser()
    handlers = {"image": run_image, "video": run_video, "validate": run_validate}
    try:
        cv2.setNumThreads(4)
        handlers[args.mode](args)
    except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
