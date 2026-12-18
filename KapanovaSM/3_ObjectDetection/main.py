"""Точка входа для детектирования объектов и оценки качества.

Модуль объединяет чтение входных данных, загрузку модели, инференс, запись
результатов и расчет метрик TPR/FDR.
"""

import logging
import os
from pathlib import Path
from typing import Optional

import cv2

from cli import cli_argument_parser
from frame_io import DirectoryFrameReader, FrameReader, FrameWriter, VideoFrameReader
from metrics import calculate_metrics, evaluate_dataset, load_ground_truth
from models import YoloModel
from pipelines import image_inference_pipeline, video_inference_pipeline


def main() -> int:
    """Разбирает аргументы, запускает выбранный режим и возвращает код завершения."""
    args = cli_argument_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        # Проверяем модель до создания объекта, чтобы избежать запуска без входного файла.
        if not os.path.isfile(args.model):
            raise ValueError("Model file does not exist: {}".format(args.model))
        
        # ───  СОЗДАНИЕ МОДЕЛИ ───
        # YoloModel — это обёртка над ONNX-сетью.
        # Внутри: cv2.dnn.readNet(model_path) + настройка backend/target + пороги.
        # Все параметры берутся из CLI: --confidence, --iou, --device, --classes, --model-type.
        model = YoloModel(
            args.model, args.model_type, args.classes,
            confidence_threshold=args.confidence,
            nms_threshold=args.iou,
            device=args.device,
        )

        input_path = Path(args.input)
        # Если на входе — файл с расширением картинки, то это «одиночный» режим.
        # Он не требует FrameReader-а: просто читаем один файл, прогоняем через модель,рисуем боксы
        if input_path.is_file() and input_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
            # Валидация на одном изображении бессмысленна
            if args.mode == "evaluate":
                raise ValueError("Evaluation mode requires a directory or video")
            image_inference_pipeline(model, str(input_path), args.output)
            # Успешное завершение → код возврата 0.
            return 0


        # Каталоги кадры читают по именам; файлы читают как последовательность видео.
        if input_path.is_dir():
            reader: FrameReader = DirectoryFrameReader(str(input_path), args.batch_size)
        elif input_path.is_file():
            reader = VideoFrameReader(str(input_path), args.batch_size)
        else:
            raise ValueError("Input does not exist: {}".format(args.input))

        
        # ПОДГОТОВКА WRITER-А (ЕСЛИ УКАЗАН --output) ───
        # writer = None → результаты не сохраняются (только показ или подсчёт метрик).
        # writer ≠ None → кадры с нарисованными боксами будут сохранены.
        writer: Optional[FrameWriter] = None
        # FPS по умолчанию. Если reader — видео, возьмём реальный FPS из видео,
        # чтобы записать результат с тем же темпом 
        fps = 25.0
        if isinstance(reader, VideoFrameReader):
            fps = reader.fps

        # Читаем первый пакет, чтобы узнать frame_height / frame_width.
        # VideoWriter нужно создать с ТОЧНЫМ размером кадров
        if args.output:
            first_batch = reader.read_batch()
            if not first_batch:
                raise ValueError("Input contains no frames")

            # first_batch[0] — первый кортеж (frame_id, image, path).
            # [1] — это image (np.ndarray).
            # .shape[:2] — (высота, ширина), потому что NumPy-массивы хранят
            # сначала высоту (строки), потом ширину (столбцы).
            frame_height, frame_width = first_batch[0][1].shape[:2]
            writer = FrameWriter.create(args.output, frame_width, frame_height, fps) # Фабрика сама выберет класс writer-а по расширению:
            
            # прочитали 1 пакет из reader-а чтоб взять размер Надо «перемотать» reader в начало,
            # чтобы основной пайплайн прочитал все кадры с самого начала.
            if isinstance(reader, DirectoryFrameReader):
                # У папки есть reset() — просто обнуляет позицию.
                reader.reset()
            else:
                reader.release()
                reader = VideoFrameReader(str(input_path), args.batch_size)

        # ─── 8. ВЫБОР РЕЖИМА ───
        if args.mode == "evaluate":
            # Валидационный режим: считаем метрики по разметке.
            if not args.ground_truth:
                # Без файла разметки валидация невозможна.
                raise ValueError("--ground-truth is required in evaluate mode")
            
            # evaluate_dataset прогоняет модель по всем кадрам reader-а,
            # сравнивает детекции с ground-truth по IoU (args.iou_metric)
            # и возвращает {"TP": ..., "FP": ..., "FN": ...}.
            # Если writer не None — заодно пишет кадры с боксами.
            stats = evaluate_dataset(model, reader, load_ground_truth(args.ground_truth), args.iou_metric, writer)
            tpr, fdr = calculate_metrics(stats)  # превращает TP/FP/FN в TPR и FDR.
            logging.info("TP=%d FP=%d FN=%d", stats["TP"], stats["FP"], stats["FN"])
            logging.info("TPR=%.6f FDR=%.6f", tpr, fdr)
        else:
            video_inference_pipeline(model, reader, writer)

        reader.release() # reader — закрывает видео-поток 
        if writer is not None:  # writer — закрывает видео-файл, 
            writer.release()
        return 0
    except (ValueError, RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
