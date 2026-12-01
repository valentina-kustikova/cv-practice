"""CLI: train — обучение, test — оценка, predict — одно фото и гистограмма."""

import argparse
import csv
import logging
from pathlib import Path
import time

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from bow import BagOfWords, CLASSIFIERS
from data import LandmarksDataLoader, read_image
from extractors import FeatureExtractor, EXTRACTORS, CLASSICAL

logger = logging.getLogger("bow")


def cli_argument_parser(argv=None):
    parser = argparse.ArgumentParser(description="Классификация достопримечательностей BoW")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    modes = parser.add_subparsers(dest="mode", required=True)  # Обязательная подкоманда.
    # Родительский парсер: общие параметры не нужно повторять трижды.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-m", "--model", help="Файл модели; по умолчанию models/efficientnet_b0.joblib")
    common.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("-d", "--data", "--dataset", default="Dataset")
    train = modes.add_parser("train", parents=[common, data], help="Обучить модель")
    train.add_argument("-e", "--extractor", choices=EXTRACTORS, default="efficientnet_b0")
    train.add_argument("-c", "--classifier", choices=CLASSIFIERS, default="linear_svm")
    train.add_argument("-k", "--vocab-size", type=int, default=1000)
    train.add_argument("--vocab-images", type=int, default=500)
    train.add_argument("--max-descriptors", type=int, default=50000)
    train.add_argument("--pca", type=int, default=None, help="CNN: 128; классика: 0")
    train.add_argument("--kmeans", choices=["mini", "full"], default="mini")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--image-size", type=int, default=640)
    train.add_argument("--nfeatures", type=int, default=1000)
    train.add_argument("--layer", default=None)
    train.add_argument("--input-size", type=int, default=288)
    test = modes.add_parser("test", parents=[common, data], help="Оценить точность")
    test.add_argument("-o", "--output", default="results/predictions.csv")
    pred = modes.add_parser("predict", parents=[common], help="Распознать фото")
    pred.add_argument("-i", "--image", "--input", required=True)
    pred.add_argument("-s", "--save-dir", default="results/predict")
    pred.add_argument("--no-show", action="store_true")
    return parser.parse_args(argv)


def extract_all(extractor, paths):
    """Генератор выдаёт по одному результату, а не хранит все фото в RAM."""
    start = time.perf_counter()
    for i, path in enumerate(paths, 1):
        yield extractor.detect_and_compute(read_image(path))
        if i == 1 or i % 50 == 0 or i == len(paths):
            logger.info("Обработано %d/%d; %.1f с", i, len(paths), time.perf_counter()-start)


def compute_histograms(model, paths):
    """Преобразует фото с любым N локальных точек в строки одинаковой длины K."""
    return np.stack([model.compute_histogram(d) for d in extract_all(model.extractor, paths)])


def run_train(args):
    if min(args.vocab_images, args.max_descriptors) < 1 or args.seed < 0:
        raise ValueError("Положительные лимиты словаря и неотрицательный seed обязательны.")
    paths, labels, names = LandmarksDataLoader(args.data).load("train")
    # Фабрика принимает только параметры соответствующего семейства методов.
    classical = args.extractor in CLASSICAL
    params = ({"image_size": args.image_size, "nfeatures": args.nfeatures} if classical else
              {"layer": args.layer, "input_size": args.input_size, "device": args.device})
    extractor = FeatureExtractor.create(args.extractor, **params)
    pca = args.pca if args.pca is not None else (0 if classical else 128)
    model = BagOfWords(extractor, args.vocab_size, args.classifier, pca, args.seed)

    # Случайная подвыборка только обучающих фото для словаря.
    rng = np.random.default_rng(args.seed)
    n = min(args.vocab_images, len(paths), args.max_descriptors)
    selected = rng.choice(len(paths), n, replace=False)
    per_image = max(1, args.max_descriptors // n)
    sampled = []
    logger.info("1/3: извлечение локальных признаков для словаря")
    for d in extract_all(extractor, [paths[i] for i in selected]):
        if len(d) > per_image:
            d = d[rng.choice(len(d), per_image, replace=False)]
        sampled.append(d)
    if not any(len(d) for d in sampled):
        raise ValueError("Ни на одном выбранном фото не найдено признаков.")
    # vstack соединяет матрицы N_i×D по вертикали; D одинаковое у одного метода.
    model.build_vocabulary(np.vstack(sampled), method=args.kmeans)
    sampled.clear()

    logger.info("2/3: гистограммы всех обучающих фото")
    histograms = compute_histograms(model, paths)
    logger.info("3/3: обучение классификатора %s", args.classifier)
    model.train(histograms, labels, names)
    print(f"Train accuracy (не итоговая): {accuracy_score(labels, model.predict_histograms(histograms)):.4f}")
    model.save_model(args.model)


def run_test(args):
    """Только инференс: PCA, словарь и классификатор здесь НЕ переобучаются."""
    model = BagOfWords.load_model(args.model, args.device)
    paths, labels, names = LandmarksDataLoader(args.data).load("test")
    predictions = model.predict_histograms(compute_histograms(model, paths))
    accuracy = accuracy_score(labels, predictions)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy:.2%})")
    # Неизвестные при train классы нельзя предсказать; не удаляем их из метрики.
    unknown = sorted(set(labels) - set(model.class_names))
    if unknown:
        logger.warning("Неизвестные обученной модели классы: %s; учитываются как ошибки.", unknown)
    codes = sorted(set(labels) | set(model.class_names))
    titles = {**model.class_names, **names}
    report = classification_report(labels, predictions, labels=codes,
                                   target_names=[titles[c] for c in codes], zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=codes)
    print(report)
    print("Матрица ошибок (строки — истинный класс, столбцы — прогноз):")
    print(matrix)

    output = Path(args.output).with_suffix(".csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 BOM позволяет Excel правильно открывать кириллицу; одна строка на фото.
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["path", "true", "predicted", "correct"])
        for path, y, yhat in zip(paths, labels, predictions):
            writer.writerow([path.relative_to(args.data), names[y], model.class_names[yhat], int(y == yhat)])
    output.with_suffix(".txt").write_text(
        f"Accuracy: {accuracy:.6f} ({accuracy:.2%})\n\n{report}\nМатрица ошибок:\n{matrix}\n",
        encoding="utf-8")
    logger.info("Отчёт: %s и %s", output, output.with_suffix(".txt"))


def run_predict(args):
    # Задаём backend до импорта pyplot: с --no-show графический дисплей не нужен.
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    from visualization import plot_histogram, visualize_image_with_histogram
    model = BagOfWords.load_model(args.model, args.device)
    image = read_image(args.image)
    label, histogram = model.predict(image)
    print(f"Predicted class: {label}; сумма BoW = {histogram.sum():.4f}")
    if not histogram.any():
        logger.warning("Нет локальных признаков: предсказание ненадёжно.")
    folder = Path(args.save_dir)
    stem = Path(args.image).stem
    plot_histogram(histogram, folder / f"{stem}_histogram.png")
    visualize_image_with_histogram(image, histogram, label,
                                   folder / f"{stem}_with_histogram.png", show=not args.no_show)


def main(argv=None):
    args = cli_argument_parser(argv)
    if args.model is None:
        args.model = f"models/{args.extractor}.joblib" if args.mode == "train" else "models/efficientnet_b0.joblib"
    logging.basicConfig(level=args.log_level, format="%(asctime)s [%(levelname)s] %(message)s")
    cv2.setNumThreads(4)
    # Ограничение потоков защищает от перегрузки CPU в BLAS и sklearn.
    try:
        with threadpool_limits(limits=4):
            {"train": run_train, "test": run_test, "predict": run_predict}[args.mode](args)
        return 0
    except Exception as error:
        logger.error("%s", error, exc_info=args.log_level == "DEBUG")
        return 1
    except KeyboardInterrupt:
        logger.warning("Остановлено пользователем.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
