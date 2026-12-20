"""Конфигурация аргументов командной строки приложения.

Этот модуль описывает все параметры запуска и предназначен для раздельного
хранения интерфейса командной строки и основной логики программы.
"""

import argparse


def cli_argument_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов и задает допустимые параметры запуска."""
    parser = argparse.ArgumentParser(description="Object detection with OpenCV DNN")
    # Источник данных: файл изображения, видеофайл или каталог с кадрами.
    parser.add_argument("--input", required=True, help="Image, video, or frame directory")
    # Путь к ONNX-файлу нейронной сети, которая выполняет детектирование.
    parser.add_argument("--model", required=True, help="ONNX model path")
    # Формат выходного тензора выбранной YOLO-модели.
    # Определяет, как декодировать сырой выход сети (см. models.py).
    parser.add_argument("--model-type", choices=["yolov5", "yolov8", "yolo11"], default="yolov8")
    # Необязательный текстовый файл с именами классов набора COCO.
    parser.add_argument("--classes", help="Optional COCO class names text file")
    # test показывает или сохраняет детекции; evaluate дополнительно считает метрики.
    parser.add_argument("--mode", choices=["test", "evaluate"], default="test")
    # Файл разметки, обязательный для режима evaluate.
    parser.add_argument("--ground-truth", help="Ground-truth text file")
    # Путь для сохранения изображения, последовательности кадров или видео.
    parser.add_argument("--output", help="Output image, video, or directory")
    # Минимальная достоверность детекции; прямоугольники ниже порога отбрасываются.
    parser.add_argument("--confidence", type=float, default=0.25)
    # Порог IoU для подавления не-максимумов (NMS) перекрывающихся рамок.
    parser.add_argument("--iou", type=float, default=0.45)
    # Порог IoU для сопоставления детекции с объектом в ground-truth.
    parser.add_argument("--iou-metric", type=float, default=0.5)
    # Количество кадров, считываемых и обрабатываемых одним пакетом.
    parser.add_argument("--batch-size", type=int, default=4)
    # Вычислительное устройство для выполнения инференса: CPU или CUDA.
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser
