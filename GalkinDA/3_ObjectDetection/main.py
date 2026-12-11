"""Запускает детектор автомобилей и оценивает качество по разметке."""
import argparse
import logging
from pathlib import Path

import cv2

from detector import YoloX, draw_rectangles, read_classnames
from frames import FrameReader, FrameWriter, IMAGES, read_image
from metrics import calculate_metrics, evaluate_dataset, load_ground_truth

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/car_detection_dataset"
SIZES = {"nano": 416, "tiny": 416, "s": 640}


def cli_argument_parser():
    """Разбирает параметры запуска детектора."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["test", "validate"])
    parser.add_argument("source", nargs="?", type=Path, default=DATA / "imgs_MOV03478")
    parser.add_argument("--model", choices=SIZES, default="nano")
    parser.add_argument("--weights", type=Path, help="Свой файл ONNX для выбранной модели")
    parser.add_argument("--classes", type=Path, default=ROOT / "coco.names")
    parser.add_argument("--annotations", type=Path, default=DATA / "mov03478_bboxes.txt")
    parser.add_argument("--output", type=Path, help="Папка для кадров или путь к видео")
    parser.add_argument("--limit", type=int, help="Обработать первые N кадров")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    if not 0 < args.confidence <= 1:
        parser.error("--confidence должен быть в интервале (0, 1]")
    return args


def image_inference_pipeline(path, model, writer):
    """Обрабатывает одно изображение и при необходимости сохраняет результат."""
    frame = read_image(path)
    detections = model.inference(frame)
    if writer:
        writer.write(path.name, draw_rectangles(frame, detections))
    yield 0, detections


def video_inference_pipeline(reader, model, writer, limit):
    """Обрабатывает кадры по порядку и отдаёт результаты для оценки."""
    for batch in reader.batches(limit):
        for index, name, frame in batch:
            detections = model.inference(frame)
            if writer:
                writer.write(name, draw_rectangles(frame, detections))
            yield index, detections


def main():
    """Запускает тест или валидацию и закрывает файлы после обработки."""
    args = cli_argument_parser()
    weights = args.weights or ROOT / "models" / f"yolox_{args.model}.onnx"
    if not weights.is_file():
        raise ValueError(f"Нет весов {weights}. Запустите python prepare.py {args.model}")
    single = args.source.is_file() and args.source.suffix.lower() in IMAGES
    if args.mode == "validate" and single:
        raise ValueError("Для валидации укажите папку с кадрами или видео")
    if args.output and args.output.resolve() == args.source.resolve():
        raise ValueError("Выберите отдельный путь для результата")
    logging.info("YOLOX-%s, источник %s", args.model, args.source)
    model = YoloX(weights, SIZES[args.model], read_classnames(args.classes), args.confidence)
    reader = writer = None
    try:
        if not single:
            reader = FrameReader.create(args.source)
        if args.output:
            writer = FrameWriter.create(args.output, reader.fps if reader else 1)
        if single:
            results = image_inference_pipeline(args.source, model, writer)
        else:
            results = video_inference_pipeline(reader, model, writer, args.limit)
        if args.mode == "validate":
            tp, fp, fn = evaluate_dataset(results, load_ground_truth(args.annotations))
            tpr, fdr = calculate_metrics(tp, fp, fn)
            print(f"TP={tp} FP={fp} FN={fn}  TPR={tpr:.4f} FDR={fdr:.4f}")
        else:
            for index, detections in results:
                print(f"Кадр {index}, автомобилей: {len(detections)}")
                for box, score in detections:
                    print("  CAR", f"{score:.3f}", *map(round, box))
    finally:
        if writer:
            writer.release()
        if reader:
            reader.release()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        main()
    except (OSError, ValueError, cv2.error) as error:
        logging.error("%s", error)
        raise SystemExit(1)
