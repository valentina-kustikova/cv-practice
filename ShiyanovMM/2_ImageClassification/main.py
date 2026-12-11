import argparse
import logging
import utils
import os
import time

from feature_extractions import FeatureExtractor
from DataLoader import CitiesDataLoader
from bow import BagOfWords

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def run_train(args):
    logging.info(f"Загрузка тренировочных данных из {args.train_dir}...")
    loader = CitiesDataLoader()
    images, labels, paths = loader.load(args.train_dir)
    
    logging.info(f"Найдено {len(images)} изображений. Классы: {set(labels)}")
    if not images:
        logging.error("Тренировочная выборка пуста!")
        return

    logging.info(f"Создание экстрактора {args.feature}...")
    kwargs = {}
    if args.feature in ["resnet18", "alexnet"]:
        kwargs["device"] = args.device
    if args.feature in ["sift", "orb"]:
        kwargs["nfeatures"] = args.nfeatures
    extractor = FeatureExtractor.create(args.feature, **kwargs)
    
    model = BagOfWords(extractor, cluster_method=args.cluster_method, n_clusters=args.n_clusters)

    time_start = time.time()
    logging.info("Начало обучения...")
    model.train(images, labels)
    
    logging.info(f"Сохранение модели в {args.model_path}...")
    model.save_model(args.model_path)
    time_end = time.time()
    time_train = time_end - time_start
    logging.info(f"Обучение успешно завершено! Затраченное время: {time_train:.1f} секунд.")

def run_test(args):
    logging.info(f"Загрузка тестовых данных из {args.test_dir}...")
    loader = CitiesDataLoader()
    images, labels, paths = loader.load(args.test_dir)
    
    if not images:
        logging.error("Тестовая выборка пуста!")
        return

    logging.info(f"Загрузка модели из {args.model_path}...")
    kwargs = {}
    if args.feature in ["resnet18", "alexnet"]:
        kwargs["device"] = args.device
    extractor = FeatureExtractor.create(args.feature, **kwargs)
    model = BagOfWords(extractor)
    model.load_model(args.model_path)
    
    logging.info("Начало тестирования...")
    correct = 0
    for img, true_label in zip(images, labels):
        pred = model.predict(img)
        if pred == true_label:
            correct += 1
            
    accuracy = correct / len(images) * 100
    logging.info(f"Полученная точность: {accuracy:.1f}%. ({correct} из {len(images)})")

def run_predict(args):
    logging.info(f"Чтение изображения {args.image_path}...")
    img = utils.read_image(args.image_path)
    
    logging.info(f"Загрузка модели из {args.model_path}...")
    kwargs = {}
    if args.feature in ["resnet18", "alexnet"]:
        kwargs["device"] = args.device
    extractor = FeatureExtractor.create(args.feature, **kwargs)
    model = BagOfWords(extractor)
    model.load_model(args.model_path)
    
    logging.info("Выполнение предсказания...")
    pred_class = model.predict(img)
    hist = model._build_histogram(img)

    logging.info(f"Предсказан класс: {pred_class}")
    
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        visual_path = os.path.join(args.out_dir, "result.png")
    else:
        visual_path = "result.png"
    utils.visualize_image_with_histogram(img, hist, predicted_class=pred_class, save_path=visual_path)
    logging.info(f"Гистограмма сохранена в {visual_path}")

def cli_argument_parser():
    parser = argparse.ArgumentParser(description="BoW Classifier")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--feature", required=True, choices=["sift", "orb", "resnet18", "alexnet"], help="Метод извлечения признаков")
    common.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Устройство для нейросетей (cpu или cuda)")
    common.add_argument("--nfeatures", default=500, type=int, help="Максимальное количество ключевых точек (для методов машинного обучения)")
    common.add_argument("--model-path", required=True, help="Путь к файлу модели для сохранения/загрузки модели и ее использования")

    # train
    parser_train = subparsers.add_parser("train", parents=[common], help="Обучение модели")
    parser_train.add_argument("--train-dir", required=True, help="Папка с тренировочными данными")
    parser_train.add_argument("--cluster-method", default="kmeans", choices=["kmeans", "birch", "kmedoids", "minibatch"], help="Алгоритм кластеризации")
    parser_train.add_argument("--n-clusters", type=int, default=100, help="Количество визуальных слов (по умолчанию 100)")
    parser_train.set_defaults(func=run_train)

    # test
    parser_test = subparsers.add_parser("test", parents=[common], help="Тестирование модели")
    parser_test.add_argument("--test-dir", required=True, help="Папка с тестовыми данными")
    parser_test.set_defaults(func=run_test)

    # predict
    parser_predict = subparsers.add_parser("predict", parents=[common], help="Предсказание для одного изображения")
    parser_predict.add_argument("--image-path", required=True, help="Путь к изображению")
    parser_predict.add_argument("--out-dir", default=".", help="Папка для сохранения результата предсказания (картинки, вердикта и гистограммы). По умолчанию текущая.")
    parser_predict.set_defaults(func=run_predict)

    return parser

if __name__ == "__main__":
    parser = cli_argument_parser()
    args = parser.parse_args()
    args.func(args)