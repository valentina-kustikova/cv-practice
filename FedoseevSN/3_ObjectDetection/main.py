"""Практическая работа №3: детектирование автомобилей."""
import argparse
import logging
from pathlib import Path
import time
import cv2
from data import read_image, save_image, read_classnames, FrameReader, FrameWriter, IMAGE_EXTENSIONS
from models import ModelWrapper
from metrics import load_ground_truth, calculate_frame_stats, evaluate_dataset, calculate_metrics
from visualization import draw_rectangles

DEFAULT_WEIGHTS = {
    "yolov5": "models/yolov5s.onnx",
    "yolov8": "models/yolov8s.onnx",
    "yolox": "models/yolox_s.onnx",
}


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Детектирование автомобилей с OpenCV DNN")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-i", "--input", required=True, help="Изображение, видео или папка кадров")
    common.add_argument("-m", "--model", choices=DEFAULT_WEIGHTS, default="yolov8")
    common.add_argument("-w", "--weights", help="Путь к файлу ONNX; по умолчанию models/<имя>.onnx")
    common.add_argument("-c", "--classes", default="coco.names", help="Имена классов COCO")
    common.add_argument("-o", "--output", help="Путь изображения, папка или выходное видео")
    common.add_argument("--conf", type=float, default=0.25, help="Порог уверенности")
    common.add_argument("--nms", type=float, default=0.45, help="Порог IoU для NMS")
    common.add_argument("--show", action="store_true", help="Показывать кадры в окне")
    common.add_argument("--threads", type=int, default=4, help="Потоки OpenCV")
    sub.add_parser("image", parents=[common], help="Одно изображение")
    for mode in ("test", "video", "validate"):
        p = sub.add_parser(mode, parents=[common], help="Изображение, видео или папка" if mode == "test" else "Видео или папка кадров")
        p.add_argument("-b", "--batch-size", type=int, default=8, help="Число кадров за чтение")
        p.add_argument("--first-frame-id", type=int, default=0, help="Начальный ID видео/нечисловых имён")
        if mode == "validate":
            p.add_argument("-g", "--ground-truth", required=True, help="Текстовый файл разметки")
            p.add_argument("--iou", type=float, default=0.5, help="Порог IoU для сопоставления")
    return parser


def print_detections(frame_id, detections):
    for det in detections:
        coords = " ".join(str(round(x)) for x in det.box)
        print(f"{frame_id} {det.class_name.upper()} {det.confidence:.3f} {coords}")


def image_inference_pipeline(model, args):
    frame = read_image(args.input)
    started = time.perf_counter()
    detections = model.detect(frame)
    print(f"Найдено автомобилей: {len(detections)}")
    print_detections(0, detections)
    print(f"Время обработки: {time.perf_counter()-started:.3f} с")
    if args.output or args.show:
        result = draw_rectangles(frame, detections)
        if args.output:
            output = Path(args.output)
            if output.suffix.lower() not in IMAGE_EXTENSIONS:
                output /= Path(args.input).name
            if output.resolve() == Path(args.input).resolve():
                raise ValueError("Нельзя перезаписывать входное изображение")
            save_image(output, result)
            logging.info("Результат сохранён: %s", output)
        if args.show:
            cv2.imshow("CAR detection", result)
            cv2.waitKey(0)


def video_inference_pipeline(model, args, ground_truth=None):
    """Единый цикл для видео, папки кадров и валидации."""
    source = Path(args.input).resolve()
    if args.output:
        output = Path(args.output).resolve()
        if output == source or (source.is_dir() and output.is_relative_to(source)):
            raise ValueError("Выход должен находиться вне входного файла или папки")
    frame_stats = []
    seen = set()
    started = time.perf_counter()
    with FrameReader.create(source, args.batch_size, args.first_frame_id) as reader:
        writer = FrameWriter.create(args.output, reader.fps) if args.output else None
        try:
            for batch in reader:
                rendered = []
                stopped = False
                for frame_id, frame in batch:
                    detections = model.detect(frame)
                    seen.add(frame_id)
                    if ground_truth is None:
                        print_detections(frame_id, detections)
                    else:
                        frame_stats.append(calculate_frame_stats(detections, ground_truth.get(frame_id, []), args.iou))
                    if writer or args.show:
                        result = draw_rectangles(frame, detections)
                        if writer:
                            rendered.append((frame_id, result))
                        if args.show:
                            cv2.imshow("CAR detection", result)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                stopped = True
                    if len(seen) % 100 == 0:
                        logging.info("Обработано кадров: %d", len(seen))
                    if stopped:
                        break
                if writer:
                    writer.write_batch(rendered)
                if stopped:
                    if ground_truth is not None:
                        raise RuntimeError("Валидация прервана, итоговые метрики не рассчитываются")
                    break
        finally:
            if writer:
                writer.release()
    elapsed = time.perf_counter() - started
    if not seen:
        raise ValueError("Не удалось прочитать ни одного кадра")
    print(f"Обработано кадров: {len(seen)}; время: {elapsed:.2f} с; FPS: {len(seen)/max(elapsed, 1e-9):.2f}")
    if ground_truth is not None:
        missing = ground_truth.keys() - seen
        if missing:
            raise ValueError(f"В последовательности отсутствуют {len(missing)} размеченных кадров; первый ID: {min(missing)}")
        stats = evaluate_dataset(frame_stats)
        tpr, fdr, f1 = calculate_metrics(stats)
        print(f"TP={stats.tp}, FP={stats.fp}, FN={stats.fn}")
        print(f"TPR: {tpr:.4f} ({tpr:.2%})")
        print(f"FDR: {fdr:.4f} ({fdr:.2%})")
        print(f"F1: {f1:.4f}")


def main():
    args = cli_argument_parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        if args.threads < 1:
            raise ValueError("Число потоков должно быть положительным")
        if args.mode == "validate" and not 0 < args.iou <= 1:
            raise ValueError("Порог IoU должен принадлежать (0, 1]")
        cv2.setNumThreads(args.threads)
        weights = args.weights or DEFAULT_WEIGHTS[args.model]
        model = ModelWrapper.create(args.model, weights, read_classnames(args.classes), args.conf, args.nms)
        logging.info("Модель: %s; веса: %s; OpenCV DNN CPU", args.model, weights)
        if args.mode == "image" or (args.mode == "test" and Path(args.input).is_file()
                                    and Path(args.input).suffix.lower() in IMAGE_EXTENSIONS):
            image_inference_pipeline(model, args)
        elif args.mode in ("test", "video"):
            video_inference_pipeline(model, args)
        else:
            video_inference_pipeline(model, args, load_ground_truth(args.ground_truth))
        return 0
    except Exception as error:
        logging.error("%s", error, exc_info=args.log_level == "DEBUG")
        return 1
    finally:
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
