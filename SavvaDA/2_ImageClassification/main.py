import argparse
import logging

from pathlib import Path

from extractors import FeatureExtractor
from feature_cache import DEFAULT_CNN_LAYERS
from pipelines import (
    PROJECT_PATH,
    BEST_PARAMS,
    run_train,
    run_test,
    run_predict,
    run_inspect
)


def main():
    # Настраиваем формат сообщений в консоли.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S"
    )

    # Получаем проверенные параметры командной строки.
    args = cli_argument_parser()

    try:
        # Выбираем нужный сценарий работы программы.
        if args.mode == "train":
            _run_training(args)  # здесь запускаем обёртку над обучением из piplines.py
        elif args.mode == "test":
            run_test(dataset_path=args.dataset, model_path=args.model)
        elif args.mode == "predict":
            run_predict(
                image_path=args.image,
                model_path=args.model,
                output_path=args.output,
                show=not args.no_show
            )
        elif args.mode == "layers":
            _show_layers(args.method)
            # если нужно вывести имена модулей CNN
        elif args.mode == "inspect":
            run_inspect(
                method=args.method,
                layer=args.layer,
                image_path=args.image,
                full_image=args.full_image)

        return 0

    except Exception:
        # Выводим сообщение об ошибке 
        logging.exception("Program execution failed")
        return 1


def cli_argument_parser():
    # Общий парсер и обязательный выбор режима работы.
    parser = argparse.ArgumentParser(
        description="Landmark image classification"  # для help
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    # required=True делает параметр обязателным, иначе при отсутствии режима программа просто выводит help и завершает работу.

    # У каждого режима свой набор аргументов.
    _add_train_parser(subparsers)
    _add_test_parser(subparsers)
    _add_predict_parser(subparsers)
    _add_layers_parser(subparsers)
    _add_inspect_parser(subparsers)

    # здесь считываем аргументы, введенные пользователем и вызывается соответсвующий парсер в зависимости от режима mode
    args = parser.parse_args()

    if args.mode == "train":
        _validate_train_arguments(parser, args) # доп проверка аргументов для режима train

    return args

def _add_inspect_parser(subparsers):
    parser = subparsers.add_parser(
        "inspect",
        help="Extract features from a selected CNN layer"
    )

    parser.add_argument(
        "--method",
        choices=list(DEFAULT_CNN_LAYERS),
        required=True
    )

    parser.add_argument(
        "--layer",
        type=str,
        required=True
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--full-image",
        action="store_true"
    )

def _add_train_parser(subparsers):
    parser = subparsers.add_parser("train", help="Train a model")
    # создаём парсер для режима train, help - описание режима, выводится при запуске программы без аргументов

    # Путь к датасету и метод извлечения признаков.
    parser.add_argument(
        "--dataset", type=Path, default=PROJECT_PATH / "data" / "dataset"
    )
    # Все поддерживаемые методы имеют параметры по умолчанию в pipelines.py.
    parser.add_argument("--method", choices=list(BEST_PARAMS), default="resnet18")

    # Если путь или гиперпараметры не заданы, их подберет pipeline.
    parser.add_argument("--model", type=Path)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument(
        "--classifier",
        choices=["svm", "linear_svm", "random_forest", "logistic_regression"],
        default="svm"
    )
    parser.add_argument("--C", type=float)
    parser.add_argument("--gamma", choices=["scale", "auto"])

    # Ограничения для классических экстракторов.
    parser.add_argument("--max-features", type=int, default=400)
    parser.add_argument("--max-side", type=int, default=800)

    # При наличии флага его значение True, иначе False.
    parser.add_argument("--include-other", action="store_true")
    parser.add_argument("--full-image", action="store_true")

    # Имя модуля передаем строкой, в том числе с точками.
    # Слой по умолчанию зависит от выбранной архитектуры.
    parser.add_argument("--layer", type=str, help="CNN module name (see layers)")

    # Преобразования гистограмм перед классификацией.
    parser.add_argument("--exponent", type=float, default=1.0)
    parser.add_argument("--standardize", action="store_true")


def _add_test_parser(subparsers):
    parser = subparsers.add_parser("test", help="Test a saved model")

    # Для тестирования нужны датасет и уже обученная модель.
    parser.add_argument(
        "--dataset", type=Path, default=PROJECT_PATH / "data" / "dataset"
    )
    parser.add_argument("--model", type=Path, required=True)


def _add_predict_parser(subparsers):
    parser = subparsers.add_parser("predict", help="Classify an image")

    # Путь к изображению и модели обязательно задаем при запуске.
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)

    # По умолчанию сохраняем визуализацию и открываем окно с результатом.
    parser.add_argument(
        "--output", type=Path, default=PROJECT_PATH / "results" / "prediction.png"
    )
    parser.add_argument("--no-show", action="store_true")


def _add_layers_parser(subparsers):
    # Просмотр имен модулей нужен только для нейросетевых методов.
    parser = subparsers.add_parser("layers", help="List CNN module names")
    parser.add_argument(
        "--method", choices=list(DEFAULT_CNN_LAYERS), default="resnet18"
    )


def _validate_train_arguments(parser, args):
    # Проверяем числовые параметры до начала обучения.
    if args.vocab_size is not None and args.vocab_size <= 0:
        parser.error("Vocabulary size must be positive")
    if args.C is not None and args.C <= 0:
        parser.error("C must be positive")
    if args.max_features <= 0:
        parser.error("Max features must be positive")
    if args.max_side <= 0:
        parser.error("Max side must be positive")
    if not 0 < args.exponent <= 1:
        parser.error("Exponent must be in (0, 1]")

    # Для CNN можно задать слой и режим полного кадра.
    if args.method in DEFAULT_CNN_LAYERS:
        if args.layer is None:
            args.layer = DEFAULT_CNN_LAYERS[args.method]
        else:
            args.layer = args.layer.strip()
            if not args.layer:
                parser.error("Layer name must not be empty")
    elif args.layer is not None or args.full_image:
        parser.error("--layer and --full-image require a CNN method")

    # В текущей реализации преобразования поддерживаются для SVM.
    if args.classifier not in ("svm", "linear_svm"):
        if args.exponent != 1.0 or args.standardize:
            parser.error("Histogram transformations require an SVM classifier")


def _run_training(args):
    # Передаем параметры в pipelines.py, само обучение здесь не выполняем.
    run_train(
        dataset_path=args.dataset,
        method=args.method,
        model_path=args.model,
        vocab_size=args.vocab_size, # для методов SIFT и KAZE
        classifier_type=args.classifier,  # тип классификатора
        C=args.C,
        gamma=args.gamma,
        max_features=args.max_features,  # максимальное число признаков для классических экстракторов
        max_side=args.max_side,
        include_other=args.include_other,  # включаем ли класс other
        full_image=args.full_image,  # true - извлекать признаки с полного кадра
        layer=args.layer, # имя слоя
        exponent=args.exponent,  # для преобразования гистограмм перед классификацией
        standardize=args.standardize   # флаг стандартизации гистограмм
    )


def _show_layers(method):
    # создаём экстрактор признаков для указанной архитектуры на процессоре
    extractor = FeatureExtractor.create(method, device="cpu")

    # get_layer_names возвращает строковые имена слоёв
    print(f"Available modules for {method}:")
    for name in extractor.get_layer_names():
        print(name)

    # выбирать модули возвращающие пространственные карты признаков
    print("\nChoose a module with a spatial output (1, C, H, W).")


if __name__ == "__main__":
    raise SystemExit(main())
# если запускается непосредственно этот файл, вызываем main() и передаем его код возврата в SystemExit, операционной системе
