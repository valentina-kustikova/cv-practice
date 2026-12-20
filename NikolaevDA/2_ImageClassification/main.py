import argparse
import csv
import logging
import os
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from bow import CLASSIFIERS, BagOfWords
from data import DATA_LOADERS, read_image
from extractors import CLASSICAL_EXTRACTORS, EXTRACTORS, FeatureExtractor
from visualization import plot_histogram, visualize_image_with_histogram

logger = logging.getLogger('bow_classifier')
PROGRESS_STEP = 500


def cli_argument_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Классификация изображений методом мешка визуальных слов (Bag-of-Words)'
    )
    parser.add_argument(
        '--log-level',
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='уровень логирования',
    )
    subparsers = parser.add_subparsers(dest='mode', required=True)

    dataset_parent = argparse.ArgumentParser(add_help=False)
    dataset_parent.add_argument('-d', '--data', required=True, help='путь к корневой директории датасета')
    dataset_parent.add_argument(
        '--dataset',
        default='landmarks',
        choices=list(DATA_LOADERS),
        help='формат набора данных',
    )

    train_cmd = subparsers.add_parser('train', parents=[dataset_parent], help='обучение модели BoW')
    train_cmd.add_argument(
        '-e', '--extractor', required=True, choices=list(EXTRACTORS), help='метод извлечения признаков'
    )
    train_cmd.add_argument('-m', '--model', required=True, help='путь для сохранения файла модели')
    train_cmd.add_argument('-k', '--vocab-size', type=int, default=1000, help='размер визуального словаря K')
    train_cmd.add_argument(
        '-c', '--classifier', default='linear_svm', choices=CLASSIFIERS, help='алгоритм классификации'
    )
    train_cmd.add_argument(
        '--vocab-images',
        type=int,
        default=500,
        help='количество случайных обучающих изображений для построения словаря',
    )
    train_cmd.add_argument(
        '--max-descriptors',
        type=int,
        default=200000,
        help='максимальное число дескрипторов для кластеризации K-means',
    )
    train_cmd.add_argument(
        '--pca',
        type=int,
        help='размерность PCA перед K-means (0 отключает; по умолчанию 128 для CNN, 0 для классических)',
    )
    train_cmd.add_argument(
        '--tfidf',
        action='store_true',
        help='применять TF-IDF взвешивание BoW-гистограмм',
    )
    train_cmd.add_argument('--seed', type=int, default=42, help='зерно генератора случайных чисел')

    ext_group = train_cmd.add_argument_group('параметры экстракторов')
    ext_group.add_argument(
        '--image-size',
        type=int,
        help='SIFT/AKAZE: максимальный размер большей стороны изображения (по умолчанию 640)',
    )
    ext_group.add_argument(
        '--nfeatures',
        type=int,
        help='SIFT/AKAZE: максимальное число ключевых точек на изображение (по умолчанию 1000)',
    )
    ext_group.add_argument(
        '--akaze-threshold',
        type=float,
        help='AKAZE: порог отклика детектора (по умолчанию 0.001)',
    )
    ext_group.add_argument(
        '--layer',
        help='CNN: имя слоя для извлечения карты признаков (features.8 для efficientnet_b0, features.7 для convnext_tiny)',
    )
    ext_group.add_argument(
        '--input-size',
        type=int,
        help='CNN: размер меньшей стороны входного изображения (по умолчанию 288)',
    )

    test_cmd = subparsers.add_parser('test', parents=[dataset_parent], help='оценка модели на тестовой выборке')
    test_cmd.add_argument('-m', '--model', required=True, help='путь к файлу обученной модели')
    test_cmd.add_argument('-o', '--output', help='путь для сохранения CSV-файла с предсказаниями')

    predict_cmd = subparsers.add_parser('predict', help='классификация одного изображения')
    predict_cmd.add_argument('-m', '--model', required=True, help='путь к файлу обученной модели')
    predict_cmd.add_argument('-i', '--image', required=True, help='путь к входному изображению')
    predict_cmd.add_argument('-s', '--save-dir', help='директория для сохранения графиков визуализации')
    predict_cmd.add_argument('--no-show', action='store_true', help='не открывать интерактивное окно matplotlib')

    return parser.parse_args()


def _extract_for_paths(extractor: FeatureExtractor, paths: list[str], callback) -> None:
    t0 = time.time()
    total = len(paths)
    for idx, img_path in enumerate(paths):
        descriptors = extractor.detect_and_compute(read_image(img_path))
        callback(idx, descriptors)
        if (idx + 1) % PROGRESS_STEP == 0 or idx + 1 == total:
            logger.info('  обработано %d/%d изображений (%.1f с)', idx + 1, total, time.time() - t0)


def _compute_histograms(model: BagOfWords, paths: list[str]) -> np.ndarray:
    histograms = np.zeros((len(paths), model.vocab_size), dtype=np.float32)

    def _on_descriptors(idx: int, descriptors: np.ndarray) -> None:
        histograms[idx] = model.compute_histogram(descriptors)

    _extract_for_paths(model.extractor, paths, _on_descriptors)
    return histograms


def _collect_extractor_params(args: argparse.Namespace) -> dict:
    if args.extractor in CLASSICAL_EXTRACTORS:
        params = {'image_size': args.image_size, 'nfeatures': args.nfeatures}
        if args.extractor == 'akaze':
            params['threshold'] = args.akaze_threshold
        return params
    return {'layer': args.layer, 'input_size': args.input_size}


def run_train(args: argparse.Namespace) -> None:
    """Пайплайн обучения: извлечение дескрипторов -> словарь K-means -> гистограммы -> классификатор."""
    if args.vocab_images <= 0 or args.max_descriptors <= 0:
        raise ValueError('--vocab-images и --max-descriptors должны быть положительными')
    if args.pca is not None and args.pca < 0:
        raise ValueError('--pca не может быть отрицательным')

    t_start = time.time()
    loader = DATA_LOADERS[args.dataset](args.data)
    paths, labels = loader.load('train')

    extractor = FeatureExtractor.create(args.extractor, **_collect_extractor_params(args))
    pca_dim = args.pca if args.pca is not None else (0 if args.extractor in CLASSICAL_EXTRACTORS else 128)
    model = BagOfWords(
        extractor=extractor,
        vocab_size=args.vocab_size,
        classifier=args.classifier,
        pca_dim=pca_dim or None,
        use_tfidf=args.tfidf,
        seed=args.seed,
    )

    rng = np.random.default_rng(args.seed)
    n_vocab_images = min(args.vocab_images, len(paths))
    vocab_indices = rng.choice(len(paths), size=n_vocab_images, replace=False)
    vocab_paths = [paths[i] for i in vocab_indices]
    per_image_limit = max(1, args.max_descriptors // len(vocab_paths))

    sampled_descriptors: list[np.ndarray] = []

    def _sample_descriptors(_: int, descriptors: np.ndarray) -> None:
        if len(descriptors) > per_image_limit:
            chosen = rng.choice(len(descriptors), size=per_image_limit, replace=False)
            descriptors = descriptors[chosen]
        if len(descriptors) > 0:
            sampled_descriptors.append(descriptors)

    logger.info('Этап 1/3: сбор дескрипторов для словаря (%d изображений, %s)', len(vocab_paths), extractor.name)
    _extract_for_paths(extractor, vocab_paths, _sample_descriptors)
    if not sampled_descriptors:
        raise RuntimeError('Не удалось извлечь ни одного дескриптора для построения словаря')
    model.build_vocabulary(np.vstack(sampled_descriptors))
    sampled_descriptors.clear()

    logger.info('Этап 2/3: вычисление BoW-гистограмм обучающей выборки (%d изображений)', len(paths))
    train_histograms = _compute_histograms(model, paths)

    logger.info('Этап 3/3: обучение классификатора')
    model.train(train_histograms, labels, loader.class_names)
    train_acc = accuracy_score(labels, model.predict_histograms(train_histograms))
    logger.info('Точность на обучающей выборке: %.4f (общее время: %.1f с)', train_acc, time.time() - t_start)

    out_dir = os.path.dirname(args.model)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    model.save_model(args.model)


def run_test(args: argparse.Namespace) -> None:
    """Пайплайн тестирования: оценка точности, отчёт по классам, матрица ошибок и CSV."""
    t_start = time.time()
    model = BagOfWords.load_model(args.model)
    loader = DATA_LOADERS[args.dataset](args.data)
    if loader.class_names != model.class_names:
        raise ValueError(
            f'Классы датасета ({len(loader.class_names)}) не совпадают с классами модели ({len(model.class_names)})'
        )

    paths, labels = loader.load('test')
    logger.info('Вычисление BoW-гистограмм тестовой выборки (%d изображений)', len(paths))
    test_histograms = _compute_histograms(model, paths)
    predictions = model.predict_histograms(test_histograms)

    acc = accuracy_score(labels, predictions)
    logger.info('Точность на тестовой выборке: %.4f (время: %.1f с)', acc, time.time() - t_start)

    class_indices = list(range(len(model.class_names)))
    print(f'\nAccuracy: {acc:.4f}\n')
    print(
        classification_report(
            labels,
            predictions,
            labels=class_indices,
            target_names=model.class_names,
            digits=4,
            zero_division=0,
        )
    )
    print('Матрица ошибок (строки — истинный класс, столбцы — предсказанный):')
    print(confusion_matrix(labels, predictions, labels=class_indices))

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['path', 'true', 'predicted'])
            for path, true_idx, pred_idx in zip(paths, labels, predictions):
                writer.writerow([
                    os.path.relpath(path, args.data),
                    model.class_names[true_idx],
                    model.class_names[pred_idx],
                ])
        logger.info('Предсказания сохранены в CSV: %s', args.output)


def run_predict(args: argparse.Namespace) -> None:
    """Пайплайн предсказания для одного изображения с визуализацией BoW-гистограммы."""
    model = BagOfWords.load_model(args.model)
    image = read_image(args.image)
    predicted_class, histogram = model.predict(image)
    print(f'Predicted class: {predicted_class}')

    hist_path = None
    joint_path = None
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.image))[0]
        hist_path = os.path.join(args.save_dir, f'{stem}_histogram.png')
        joint_path = os.path.join(args.save_dir, f'{stem}_with_histogram.png')
        plot_histogram(
            histogram,
            title=f'BoW-гистограмма ({model.extractor.name}, K = {model.vocab_size})',
            save_path=hist_path,
            show=False,
        )

    visualize_image_with_histogram(
        image,
        histogram,
        predicted_class,
        save_path=joint_path,
        show=not args.no_show,
    )
    if args.save_dir:
        logger.info('Графики сохранены: %s, %s', hist_path, joint_path)


def main() -> None:
    args = cli_argument_parser()
    logging.basicConfig(
        level=args.log_level,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%H:%M:%S',
    )
    handlers = {'train': run_train, 'test': run_test, 'predict': run_predict}
    try:
        logger.info('Запуск в режиме: %s', args.mode)
        handlers[args.mode](args)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error('%s', exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning('Выполнение прервано пользователем')
        sys.exit(130)
    except Exception:
        logger.exception('Непредвиденная ошибка')
        sys.exit(1)


if __name__ == '__main__':
    main()
