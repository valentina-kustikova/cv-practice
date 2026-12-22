"""Запускает детектор автомобилей и оценивает качество по разметке."""
import argparse
import logging
from pathlib import Path
from time import monotonic

import cv2

from detector import TensorFlowDetector, YoloX, draw_rectangles, read_classnames
from frames import FrameReader, FrameWriter, IMAGES, read_image
from metrics import calculate_metrics, evaluate_dataset, load_ground_truth
from model_settings import DEFAULT_MODEL, MODELS, MODELS_DIR

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/car_detection_dataset"
BOX_COLORS = {
    "yolox": (30, 200, 30),       # зелёный
    "ssd": (255, 170, 45),        # голубой
    "faster-rcnn": (25, 145, 255),  # оранжевый
}


def cli_argument_parser():
    """Разбирает параметры запуска детектора."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["test", "validate"])
    parser.add_argument("source", nargs="?", type=Path, default=DATA / "imgs_MOV03478")
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL, help="По умолчанию YOLOX-Tiny")
    parser.add_argument("--weights", type=Path, help="Свой файл весов выбранной модели (.onnx или .pb)")
    parser.add_argument("--config", type=Path, help="Свой текстовый граф (.pbtxt) для SSD или Faster R-CNN")
    parser.add_argument("--classes", type=Path, help="Список классов YOLOX (по умолчанию coco.names)")
    parser.add_argument("--annotations", type=Path, default=DATA / "mov03478_bboxes.txt")
    parser.add_argument("--output", type=Path, help="Папка для кадров или путь к видео")
    parser.add_argument("--limit", type=int, help="Обработать первые N кадров")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    if not 0 < args.confidence <= 1:
        parser.error("--confidence должен быть в интервале (0, 1]")
    if args.config is not None and args.model == "yolox":
        parser.error("--config используется только для SSD и Faster R-CNN")
    if args.classes is not None and args.model != "yolox":
        parser.error("--classes используется только для YOLOX")
    return args


def load_detector(args):
    """Загружает выбранный детектор и его входные параметры."""
    settings = MODELS[args.model]
    default_weights = MODELS_DIR / settings["weights"]
    weights = args.weights or default_weights
    if not weights.is_file():
        message = f"Нет весов {weights}"
        if args.weights is None:
            message += f". Файлы модели загружаются командой python prepare.py {args.model}"
        raise ValueError(message)
    if args.model == "yolox":
        classes = read_classnames(args.classes or ROOT / "coco.names")
        return YoloX(weights, settings["input_size"][0], classes, args.confidence)
    config = args.config or default_weights.with_suffix(".pbtxt")
    if not config.is_file():
        message = f"Нет текстового графа {config}"
        if args.config is None:
            message += f". Файлы модели загружаются командой python prepare.py {args.model}"
        raise ValueError(message)
    return TensorFlowDetector(weights, config, settings["input_size"], settings["car_id"], args.confidence)


def image_inference_pipeline(path, model):
    """Отдаёт единственный кадр с результатом детекции как пачку."""
    frame = read_image(path)
    yield [(0, path.name, frame, model.inference(frame))]


def video_inference_pipeline(reader, model, limit):
    """Обрабатывает кадры по одному и отдаёт результаты пачками."""
    for batch in reader.batches(limit):
        yield [(index, name, frame, model.inference(frame)) for index, name, frame in batch]


def render_batch(batch, model_name):
    """Отдаёт имена файлов и изображения с рамками для записи."""
    color = BOX_COLORS[model_name]
    for _, name, frame, detections in batch:
        path = Path(name)
        output_name = f"{path.stem}_{model_name}{path.suffix}"
        yield output_name, draw_rectangles(frame, detections, color)


def validation_results(batches, writer, model_name):
    """Сохраняет каждую пачку по запросу и отдаёт её результаты для расчёта метрик."""
    processed = 0
    last_log = monotonic()
    for batch in batches:
        if writer:
            writer.write_batch(render_batch(batch, model_name))
        for index, _, _, detections in batch:
            yield index, detections
        processed += len(batch)
        now = monotonic()
        if now - last_log >= 30:
            logging.info("Валидация продолжается. Обработано кадров: %d", processed)
            last_log = now


def print_detections(batch):
    """Выводит координаты и достоверность рамок в консоль."""
    for index, _, _, detections in batch:
        print(f"Кадр {index}, автомобилей: {len(detections)}")
        for box, score in detections:
            print("  CAR", f"{score:.3f}", *map(round, box))


def test_output_batches(batches, model_name):
    """Передаёт пачки на запись и выводит результаты после сохранения каждой пачки."""
    for batch in batches:
        yield render_batch(batch, model_name)
        print_detections(batch)


def main():
    """Запускает тест или валидацию и закрывает файлы после обработки."""
    args = cli_argument_parser()
    single = args.source.is_file() and args.source.suffix.lower() in IMAGES
    if args.mode == "validate" and single:
        raise ValueError("Для валидации укажите папку с кадрами или видео")
    if args.output and args.output.resolve() == args.source.resolve():
        raise ValueError("Выберите отдельный путь для результата")
    logging.info("%s, источник %s", MODELS[args.model]["name"], args.source)
    model = load_detector(args)
    reader = writer = None
    try:
        if not single:
            reader = FrameReader.create(args.source)
        if args.output:
            writer = FrameWriter.create(args.output, reader.fps if reader else 1)
        if single:
            batches = image_inference_pipeline(args.source, model)
        else:
            batches = video_inference_pipeline(reader, model, args.limit)
        if args.mode == "validate":
            results = validation_results(batches, writer, args.model)
            tp, fp, fn = evaluate_dataset(results, load_ground_truth(args.annotations))
            tpr, fdr = calculate_metrics(tp, fp, fn)
            print(f"TP={tp} FP={fp} FN={fn}  TPR={tpr:.4f} FDR={fdr:.4f}")
        elif writer:
            writer.write_all(test_output_batches(batches, args.model))
        else:
            for batch in batches:
                print_detections(batch)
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
