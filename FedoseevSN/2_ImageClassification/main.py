from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from bow import BagOfWords
from config import SUPPORTED_CLASSIFIERS, SUPPORTED_EXTRACTORS
from data import LandmarksDataLoader, read_image
from visualization import visualize_image_with_histogram


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Классификация достопримечательностей методом BoW")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    sub = parser.add_subparsers(dest="mode", required=True)

    train = sub.add_parser("train", help="Построить словарь и обучить классификатор")
    train.add_argument("-d", "--data", required=True)
    train.add_argument("-e", "--extractor", required=True, choices=SUPPORTED_EXTRACTORS)
    train.add_argument("-m", "--model", required=True)
    train.add_argument("-c", "--classifier", default="linear_svm", choices=SUPPORTED_CLASSIFIERS)
    train.add_argument("-k", "--vocab-size", type=int, default=1000)
    train.add_argument("--vocab-images", type=int, default=500)
    train.add_argument("--max-descriptors", type=int, default=100_000)
    train.add_argument("--pca", type=int, default=128)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--image-size", type=int, default=640)
    train.add_argument("--nfeatures", type=int, default=1000)
    train.add_argument("--input-size", type=int, default=288)
    train.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))

    test = sub.add_parser("test", help="Оценить сохранённую модель на тестовой выборке")
    test.add_argument("-d", "--data", required=True)
    test.add_argument("-m", "--model", required=True)
    test.add_argument("-o", "--output", default=None, help="CSV с истинными и предсказанными классами")
    test.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))

    predict = sub.add_parser("predict", help="Классифицировать одно изображение")
    predict.add_argument("-m", "--model", required=True)
    predict.add_argument("-i", "--image", required=True)
    predict.add_argument("-s", "--save-dir", default=None)
    predict.add_argument("--no-show", action="store_true")
    predict.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    return parser


def run_train(args):
    loader = LandmarksDataLoader(args.data)
    samples = loader.list_samples("trainval")
    if not samples:
        raise RuntimeError("В trainval не найдено изображений")
    logger = logging.getLogger(__name__)
    logger.info("Классов: %d; обучающих изображений: %d", len(loader.classes), len(samples))
    cnn = args.extractor in ("efficientnet_b0", "resnet50")
    extractor_params = ({"input_size": args.input_size, "device": args.device} if cnn else
                        {"image_size": args.image_size, "nfeatures": args.nfeatures, "device": "cpu"})
    model = BagOfWords(args.extractor, extractor_params, args.vocab_size, args.pca,
                       args.classifier, args.seed)
    model.train(samples, loader.classes, args.vocab_images, args.max_descriptors)
    model.save_model(args.model)
    logger.info("Обучение завершено. Модель: %s", args.model)


def run_test(args):
    loader = LandmarksDataLoader(args.data)
    model = BagOfWords.load_model(args.model, args.device)
    if model.classes != loader.classes:
        raise ValueError("Набор классов модели не совпадает с классами датасета")
    samples = loader.list_samples("test")
    if not samples:
        raise RuntimeError("В test не найдено изображений")
    x = model.transform_paths(samples, "Тестовая выборка")
    y_true = np.asarray([s.label for s in samples], dtype=np.int32)
    y_pred = model.classifier.predict(x)
    print(f"\nAccuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("\nОтчёт по классам:")
    print(classification_report(y_true, y_pred, labels=np.arange(len(loader.classes)),
                                target_names=loader.classes, zero_division=0, digits=4))
    print("Матрица ошибок (строки — истинный класс, столбцы — предсказанный):")
    print(confusion_matrix(y_true, y_pred, labels=np.arange(len(loader.classes))))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(("path", "true", "predicted"))
            for sample, true, pred in zip(samples, y_true, y_pred):
                writer.writerow((str(sample.path.relative_to(loader.root)), loader.class_name(true), loader.class_name(pred)))
        print(f"CSV сохранён: {out}")


def run_predict(args):
    model = BagOfWords.load_model(args.model, args.device)
    image = read_image(args.image)
    label, hist = model.predict_image(image)
    class_name = model.classes[label]
    print(f"Предсказанный класс: {class_name}")
    save_path = None
    if args.save_dir:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_path = out_dir / f"{Path(args.image).stem}_with_histogram.png"
    visualize_image_with_histogram(image, class_name, hist, save_path, show=not args.no_show)
    if save_path:
        print(f"Визуализация сохранена: {save_path}")


def main():
    parser = cli_argument_parser()
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    try:
        if args.mode == "train":
            run_train(args)
        elif args.mode == "test":
            run_test(args)
        elif args.mode == "predict":
            run_predict(args)
    except KeyboardInterrupt:
        logging.error("Операция прервана пользователем")
        return 130
    except Exception:
        logging.exception("Ошибка выполнения")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
