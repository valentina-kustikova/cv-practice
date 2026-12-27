"""Пайплайны обучения, тестирования и распознавания."""
import csv
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from bow import BagOfWords
from data import DATA_LOADERS
from extractors import EXTRACTORS, CnnExtractorBase, FeatureExtractor
from utils import read_image

log = logging.getLogger("lab2")
LOG_EVERY = 100

def extractor_params(args) -> dict:
    """Параметры экстрактора из аргументов: для классических методов и для сетей свои."""
    if issubclass(EXTRACTORS[args.extractor], CnnExtractorBase):
        return {"layer": args.layer, "input_size": args.input_size, "device": args.device}
    return {"image_size": args.image_size, "nfeatures": args.nfeatures}


def log_progress(index, total, start):
    if index % LOG_EVERY == 0 or index == total:
        log.info("  обработано %d/%d снимков (%.0f с)", index, total, time.time() - start)


def compute_histograms(model, paths):
    """Одна строка матрицы — гистограмма одного изображения."""
    histograms = np.zeros((len(paths), model.vocab_size), dtype=np.float32)
    start = time.time()
    for i, path in enumerate(paths):
        image = read_image(path)
        descriptors = model.extractor.detect_and_compute(image)
        histograms[i] = model.compute_histogram(descriptors)
        log_progress(i + 1, len(paths), start)
    return histograms


def pick_vocab_images(labels: np.ndarray, count: int, rng) -> list:
    """Индексы снимков для словаря: классы обходятся по кругу, чтобы редкие классы не выпали."""
    queues = [list(rng.permutation(np.flatnonzero(labels == c))) for c in np.unique(labels)]
    chosen = []
    while len(chosen) < min(count, len(labels)):
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(int(queue.pop()))
    return chosen


def run_train(args) -> None:
    """Дескрипторы подвыборки -> PCA и K-средние -> гистограммы обучающей выборки -> классификатор."""
    if min(args.vocab_size, args.vocab_images, args.max_descriptors) <= 0:
        raise ValueError("--vocab-size, --vocab-images и --max-descriptors должны быть положительными")
    if args.pca is not None and args.pca < 0:
        raise ValueError("--pca не может быть отрицательным")
    loader = DATA_LOADERS[args.dataset](args.data)
    paths, labels = loader.load("train")

    extractor = FeatureExtractor.create(args.extractor, **extractor_params(args))
    classifier = args.classifier or extractor.default_classifier
    pca = extractor.default_pca if args.pca is None else args.pca
    model = BagOfWords(extractor, args.vocab_size, classifier, pca or None, args.seed)

    rng = np.random.default_rng(args.seed)
    vocab_idx = pick_vocab_images(labels, args.vocab_images, rng)
    vocab_idx = vocab_idx[:args.max_descriptors]
    per_image = max(1, args.max_descriptors // len(vocab_idx))  # одинаковый вклад каждого снимка
    sampled = []

    log.info("Шаг 1/3: дескрипторы для словаря (%d снимков, метод %s)", len(vocab_idx), extractor.name)
    start = time.time()
    for i, index in enumerate(vocab_idx):
        image = read_image(paths[index])
        descriptors = extractor.detect_and_compute(image)
        if len(descriptors) > per_image:
            indices = rng.choice(len(descriptors), per_image, replace=False)
            descriptors = descriptors[indices]
        sampled.append(descriptors)
        log_progress(i + 1, len(vocab_idx), start)
    if not any(len(d) for d in sampled):
        raise ValueError("Не найдено ни одного дескриптора - словарь построить нельзя")
    model.build_vocabulary(np.vstack(sampled))
    sampled.clear()

    log.info("Шаг 2/3: BoW-гистограммы обучающей выборки (%d снимков)", len(paths))
    histograms = compute_histograms(model, paths)

    log.info("Шаг 3/3: обучение классификатора")
    model.train(histograms, labels, loader.class_names)
    log.info("Точность на обучающей выборке: %.4f", accuracy_score(labels, model.predict_histograms(histograms)))

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    model.save_model(args.model)


def run_test(args) -> None:
    """Точность, отчёт по классам и частые ошибки на тестовой выборке; по желанию CSV с ответами."""
    model = BagOfWords.load_model(args.model, device=args.device)
    loader = DATA_LOADERS[args.dataset](args.data)
    if loader.class_names != model.class_names:
        raise ValueError(f"Классы набора данных не совпадают с классами модели. "
                         f"Только в наборе: {sorted(set(loader.class_names) - set(model.class_names))}, "
                         f"только в модели: {sorted(set(model.class_names) - set(loader.class_names))}")
    paths, labels = loader.load("test")

    log.info("BoW-гистограммы тестовой выборки (%d снимков)", len(paths))
    predictions = model.predict_histograms(compute_histograms(model, paths))

    names = model.class_names
    print(f"\nAccuracy: {accuracy_score(labels, predictions):.4f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(labels, predictions):.4f}")
    print(f"Macro F1: {f1_score(labels, predictions, average='macro', zero_division=0):.4f}\n")
    print(classification_report(labels, predictions, labels=range(len(names)), target_names=names,
                                digits=4, zero_division=0))
    errors = Counter((names[t], names[p]) for t, p in zip(labels, predictions) if t != p)
    if errors:
        print("Самые частые ошибки (истинный класс -> предсказанный: число):")
        for (true, pred), n in errors.most_common(5):
            print(f"  {true} -> {pred}: {n}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "true", "predicted"])
            for path, true, pred in zip(paths, labels, predictions):
                writer.writerow([path.relative_to(loader.root).as_posix(), names[true], names[pred]])
        log.info("Результаты классификации сохранены: %s", args.output)


def run_predict(args) -> None:
    """Класс одного изображения, его BoW-гистограмма и визуализация."""
    from visualize import plot_histogram, visualize_image_with_histogram

    model = BagOfWords.load_model(args.model, device=args.device)
    image = read_image(args.image)
    label, histogram = model.predict(image)
    print(f"Предсказанный класс: {label}")

    hist_path = joint_path = None
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        stem = Path(args.image).stem
        hist_path = str(Path(args.save_dir) / f"{stem}_histogram.png")
        joint_path = str(Path(args.save_dir) / f"{stem}_with_histogram.png")
        plot_histogram(histogram, f"BoW-гистограмма ({model.extractor.name}, K = {model.vocab_size})",
                       save_path=hist_path, show=False)
    visualize_image_with_histogram(image, histogram, label, save_path=joint_path, show=not args.no_show)
    if args.save_dir:
        log.info("Графики сохранены: %s, %s", hist_path, joint_path)


def run_layers(args) -> None:
    """Печатает слои сети: имя для --layer, тип модуля и форму выходного тензора."""
    extractor = FeatureExtractor.create(args.extractor, device=args.device)
    extractor.print_layers(depth=args.depth)


