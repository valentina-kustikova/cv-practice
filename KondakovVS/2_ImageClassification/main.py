"""Запуск практической работы: train, test и predict."""

import argparse
import logging
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

from bow import BagOfWords
from data import NnsuDataLoader
from features import FEATURE_NAMES, FeatureExtractor, read_image


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Классификация достопримечательностей методом BoW")
    modes = parser.add_subparsers(dest="mode", required=True)

    train = modes.add_parser("train", help="Обучить модель на trainval")
    train.add_argument("--data", type=Path, required=True, help="Папка с выборками")
    train.add_argument("--model", type=Path, default=Path("model.joblib"))
    train.add_argument("--feature", choices=FEATURE_NAMES, default="sift")
    train.add_argument("--words", type=int, default=128, help="Размер словаря")
    train.add_argument("--classifier", choices=("svm", "forest"), default="svm")
    train.add_argument("--layer", default=None,
                       help="Слой нейросети для извлечения признаков (по умолчанию layer4 / features.8)")

    test = modes.add_parser("test", help="Посчитать долю верных ответов на test")
    test.add_argument("--data", type=Path, required=True, help="Папка с выборками")
    test.add_argument("--model", type=Path, default=Path("model.joblib"))

    predict = modes.add_parser("predict", help="Распознать одно фото")
    predict.add_argument("--image", type=Path, required=True, help="Путь к фото")
    predict.add_argument("--model", type=Path, default=Path("model.joblib"))
    predict.add_argument("--output", type=Path, default=Path("prediction.png"))
    predict.add_argument("--show", action="store_true", help="Также открыть окно с графиком")
    return parser.parse_args()


def plot_histogram(histogram, axis=None, output=None):
    if axis is None:
        _, axis = plt.subplots()
    axis.bar(range(len(histogram)), histogram, width=1)
    axis.set(title="BoW-гистограмма", xlabel="Номер визуального слова", ylabel="Доля участков")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        axis.figure.savefig(output, bbox_inches="tight")
    return axis


def visualize_image_with_histogram(image, histogram, label, output, show):
    figure, (photo_axis, histogram_axis) = plt.subplots(1, 2, figsize=(12, 5))
    photo_axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    photo_axis.set_title(f"Класс: {label}")
    photo_axis.axis("off")
    plot_histogram(histogram, histogram_axis)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=130)
    if show:
        plt.show()
    plt.close(figure)


def extract_samples(samples, extractor): # пара признак фото
    for number, (path, label) in enumerate(samples, start=1):
        image = read_image(path)
        if number % 100 == 0 or number == len(samples):
            logging.info("Обрабатываем фото %d из %d.", number, len(samples))
        yield extractor.detect_and_compute(image), label


def run_train(args):
    if args.words < 2:
        raise ValueError("Укажите --words не меньше 2.")
    if args.layer and args.feature not in ("resnet50", "efficientnet_b0"):
        logging.warning("--layer применим только к resnet50 и efficientnet_b0: для классических признаков он игнорируется.")
    samples = NnsuDataLoader(args.data).samples("trainval") # получаем путь к фото и класс
    extractor = FeatureExtractor.create(args.feature, args.layer)
    if getattr(extractor, "layer_name", None):
        logging.info("Признаки берутся с слоя: %s", extractor.layer_name)
    descriptors = [] # признаки
    labels = [] # правиотные ответы
    for rows, label in extract_samples(samples, extractor):
        descriptors.append(rows)
        labels.append(label)
    model = BagOfWords(args.feature, args.words, args.classifier, args.layer)
    model.fit(descriptors, labels)
    model.save_model(args.model)
    logging.info("Модель сохранена: %s", args.model.resolve())


def run_test(args): # проверяем обученную модель на фото новых
    model = BagOfWords.load_model(args.model)
    samples = NnsuDataLoader(args.data).samples("test")
    unknown = {label for _, label in samples} - set(model.classifier.classes_)
    if unknown:
        raise ValueError(f"В тестовой выборке есть классы, которых не было при обучении: {sorted(unknown)}")
    extractor = FeatureExtractor.create(model.feature, model.layer)
    with threadpool_limits(limits=4):
        histograms, labels = [], []
        for rows, label in extract_samples(samples, extractor):
            histograms.append(model.histogram(rows))
            labels.append(label)
    predictions = model.predict(histograms)
    correct = sum(predicted == actual for predicted, actual in zip(predictions, labels))
    print(f"Точность (accuracy): {correct / len(labels):.2%} ({correct} из {len(labels)})")


def run_predict(args):
    model = BagOfWords.load_model(args.model)
    extractor = FeatureExtractor.create(model.feature, model.layer) # способ извлечения признаков и слой
    image = read_image(args.image)
    descriptors = extractor.detect_and_compute(image) # описания участков
    if not len(descriptors):
        logging.warning("Не найдено деталей: гистограмма нулевая, ответ может быть ненадёжным.")
    histogram = model.histogram(descriptors)
    label = model.predict([histogram])[0]
    print(f"Предсказанный класс: {label}")
    visualize_image_with_histogram(image, histogram, label, args.output, args.show)
    logging.info("Фото и гистограмма сохранены: %s", args.output.resolve())


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = cli_argument_parser()
    handlers = {"train": run_train, "test": run_test, "predict": run_predict}
    try:
        cv2.setNumThreads(4)
        handlers[args.mode](args)
    except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
