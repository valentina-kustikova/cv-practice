"""Практическая №3: image, video, validate; только вывод ONNX через OpenCV."""
import argparse
import csv
import json
import logging
from pathlib import Path
from time import perf_counter

import cv2
from image import read_image, write_image, read_classnames, draw_rectangles, IMAGE_EXTENSIONS
from models import ModelWrapper
from frames import FrameReader, FrameWriter, DirectoryFrameReader
from metrics import load_ground_truth, evaluate_dataset

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "car_detection_dataset"
logger = logging.getLogger(__name__)


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Детектирование CAR с помощью OpenCV DNN")
    parser.add_argument("mode", choices=["image", "video", "validate"])
    parser.add_argument("-i", "--input", type=Path, help="Фото, каталог кадров или видео")
    parser.add_argument("-e", "--model-type", choices=["yolov5n", "yolox", "nanodet"], default="yolox")
    parser.add_argument("-m", "--model", type=Path, help="ONNX; иначе models/<model-type>.onnx")
    parser.add_argument("-c", "--classes", type=Path, default=ROOT / "coco.names")
    parser.add_argument("-g", "--ground-truth", type=Path, default=DATASET / "mov03478_bboxes.txt")
    parser.add_argument("-o", "--output", type=Path, help="Куда сохранить визуальный результат")
    parser.add_argument("--predictions", type=Path, help="CSV предсказаний")
    parser.add_argument("--report", type=Path, help="JSON метрик")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.5, help="Порог совпадения с GT")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--step", type=int, default=1, help="Обрабатывать каждый N-й кадр")
    parser.add_argument("--limit", type=int, help="Максимум обрабатываемых кадров")
    parser.add_argument("--start-id", type=int, default=0, help="ID первого кадра видео")
    parser.add_argument("--fps", type=float, help="FPS выходного видео")
    parser.add_argument("--show", action="store_true", help="Показать одиночное изображение")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.input is None:
        args.input = DATASET / "imgs_MOV03478"
        if args.mode == "image":
            args.input /= "000000.jpg"
    if args.model is None:
        args.model = ROOT / "models" / f"{args.model_type}.onnx"
    if args.predictions is None:
        args.predictions = Path("results") / f"{args.model_type}_{args.mode}.csv"
    if args.report is None:
        args.report = Path("results") / f"{args.model_type}_metrics.json"
    if not all(0 < x <= 1 for x in (args.confidence, args.nms, args.iou)):
        parser.error("Пороги должны быть в интервале (0,1].")
    if min(args.batch_size, args.step, args.threads) < 1 or args.start_id < 0:
        parser.error("Некорректный размер пачки, шаг, число потоков или start-id.")
    if (args.limit is not None and args.limit < 1) or (args.fps is not None and args.fps <= 0):
        parser.error("limit и fps должны быть положительными.")
    if args.output and args.output.resolve() == args.input.resolve():
        parser.error("Входной и выходной путь не должны совпадать.")
    return args


def write_predictions(writer, frame_id, detections, names):
    # CSV хранит исходные координаты float, класс и оценку уверенности.
    for *box, score, cls in detections:
        writer.writerow([frame_id, names[int(cls)].upper(), f"{score:.6f}",
                         *[f"{x:.3f}" for x in box]])


def image_inference_pipeline(model, args, writer):
    image = read_image(args.input)
    detections = model.detect(image)
    frame_id = int(args.input.stem) if args.input.stem.isdecimal() else 0
    write_predictions(writer, frame_id, detections, model.names)
    for *box, score, cls in detections:
        print(f"{model.names[int(cls)].upper()} {score:.3f}: " + " ".join(f"{v:.1f}" for v in box))
    print(f"Найдено CAR: {len(detections)}")
    if args.output or args.show:
        result = draw_rectangles(image, detections, model.names)
        if args.output:
            path = args.output
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                path = path / args.input.name
            if path.resolve() == args.input.resolve():
                raise ValueError("Нельзя перезаписать исходное изображение.")
            write_image(path, result)
        if args.show:
            cv2.imshow("Detection", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def video_inference_pipeline(model, args, csv_writer):
    """Генератор результатов: один набор детекций на кадр; не держим всё видео в RAM."""
    reader = FrameReader.create(args.input, args.start_id)
    writer = None
    count, start = 0, perf_counter()
    try:
        if args.mode == "validate" and isinstance(reader, DirectoryFrameReader) and not reader.numeric:
            raise ValueError("Для валидации нужны числовые имена кадров, совпадающие с GT.")
        if args.output:
            writer = FrameWriter.create(args.output, args.fps or reader.fps / args.step)
        for batch in reader.read_batches(args.batch_size, args.step, args.limit):
            annotated = []
            for frame_id, image in batch:
                detections = model.detect(image)
                write_predictions(csv_writer, frame_id, detections, model.names)
                if writer:
                    annotated.append((frame_id, draw_rectangles(image, detections, model.names)))
                count += 1
                if count == 1 or count % 50 == 0:
                    logger.info("Кадров: %d; ID: %d; %.1f FPS", count, frame_id, count/(perf_counter()-start))
                yield frame_id, detections
            if writer:
                writer.write_batch(annotated)
        if not count:
            raise ValueError("Не прочитан ни один кадр.")
        logger.info("Обработано %d кадров за %.1f с", count, perf_counter()-start)
    finally:
        reader.release()
        if writer:
            writer.release()


def main():
    args = cli_argument_parser()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    cv2.setNumThreads(args.threads)
    try:
        names = read_classnames(args.classes)
        gt = load_ground_truth(args.ground_truth) if args.mode == "validate" else None
        model = ModelWrapper.create(args.model_type, args.model, names, args.confidence, args.nms)
        logger.info("Модель %s, OpenCV %s, CPU", args.model_type, cv2.__version__)
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(["frame_id", "class", "confidence", "x1", "y1", "x2", "y2"])
            if args.mode == "image":
                image_inference_pipeline(model, args, writer)
            else:
                results = video_inference_pipeline(model, args, writer)
                if args.mode == "validate":
                    stats = evaluate_dataset(results, gt, args.iou)
                    print(json.dumps(stats, ensure_ascii=False, indent=2))
                    print(f"TPR = {stats['TPR']:.2%}, FDR = {stats['FDR']:.2%}")
                    report = dict(model=args.model_type, confidence=args.confidence,
                                  nms=args.nms, iou=args.iou, step=args.step, limit=args.limit, **stats)
                    args.report.parent.mkdir(parents=True, exist_ok=True)
                    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
                else:
                    for _ in results:
                        pass  # Исчерпываем генератор, не накапливая кадры.
        logger.info("Прогнозы: %s", args.predictions)
        return 0
    except Exception as error:
        logger.error("%s", error, exc_info=args.debug)
        return 1
    except KeyboardInterrupt:
        logger.warning("Остановлено пользователем.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
