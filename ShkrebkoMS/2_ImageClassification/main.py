"""Практическая работа №2. Классификация изображений методом «мешок визуальных слов».

    python main.py train   -d Dataset -e sift -m models/sift.joblib
    python main.py test    -d Dataset -m models/sift.joblib -o results/sift.csv
    python main.py predict -m models/sift.joblib -i photo.jpg -s results
    python main.py layers  -e efficientnet_b0            # имена слоёв сети для --layer
"""
import argparse
import logging
import sys

from bow import CLASSIFIERS
from data import DATA_LOADERS
from extractors import EXTRACTORS, CnnExtractorBase
from pipelines import run_train, run_test, run_predict, run_layers

log = logging.getLogger("lab2")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Классификация изображений методом мешка визуальных слов")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    modes = parser.add_subparsers(dest="mode", required=True)

    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("-d", "--data", required=True, help="корневая директория набора данных")
    data.add_argument("--dataset", default="landmarks", choices=sorted(DATA_LOADERS), help="формат набора данных")

    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"],
                        help="устройство PyTorch (только для нейросетевых признаков)")

    train = modes.add_parser("train", parents=[data, device], help="обучение модели")
    train.add_argument("-e", "--extractor", required=True, choices=list(EXTRACTORS), help="метод признаков")
    train.add_argument("-m", "--model", required=True, help="куда сохранить модель")
    train.add_argument("-k", "--vocab-size", type=int, default=1000, help="число визуальных слов")
    train.add_argument("-c", "--classifier", choices=CLASSIFIERS,
                       help="классификатор (по умолчанию: logreg для SIFT/ORB, linear_svm для сетей)")
    train.add_argument("--vocab-images", type=int, default=500, help="число снимков для построения словаря")
    train.add_argument("--max-descriptors", type=int, default=200_000, help="максимум дескрипторов для K-средних")
    train.add_argument("--pca", type=int, help="размерность PCA перед K-средними, 0 - выключить "
                                                "(по умолчанию 128 для сетей, без PCA для SIFT/ORB)")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--image-size", type=int, help="SIFT/ORB: макс. большая сторона снимка (640)")
    train.add_argument("--nfeatures", type=int, help="SIFT/ORB: макс. число точек (1000)")
    train.add_argument("--layer", help="сеть: ИМЯ любого слоя, с которого берётся тензор признаков "
                                       "(layer3, features.5, ...; список: команда layers)")
    train.add_argument("--input-size", type=int, help="сеть: меньшая сторона входа (288)")

    test = modes.add_parser("test", parents=[data, device], help="тестирование модели")
    test.add_argument("-m", "--model", required=True, help="файл обученной модели")
    test.add_argument("-o", "--output", help="CSV с результатами классификации тестовых снимков")

    predict = modes.add_parser("predict", parents=[device], help="классификация одного изображения")
    predict.add_argument("-m", "--model", required=True, help="файл обученной модели")
    predict.add_argument("-i", "--image", required=True, help="путь к изображению")
    predict.add_argument("-s", "--save-dir", help="директория для сохранения графиков")
    predict.add_argument("--no-show", action="store_true", help="не открывать окно с результатом")

    layers = modes.add_parser("layers", parents=[device], help="показать имена слоёв сети и формы их выходов")
    layers.add_argument("-e", "--extractor", required=True,
                        choices=[n for n, c in EXTRACTORS.items() if issubclass(c, CnnExtractorBase)])
    layers.add_argument("--depth", type=int, default=2, help="глубина вложенности имён слоёв (по умолчанию 2)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    if getattr(args, "no_show", False) or args.mode != "predict":
        import matplotlib
        matplotlib.use("Agg")
    try:
        log.info("Режим: %s", args.mode)
        if args.mode == "train":
            run_train(args)
        elif args.mode == "test":
            run_test(args)
        elif args.mode == "predict":
            run_predict(args)
        elif args.mode == "layers":
            run_layers(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.warning("Прервано пользователем")
        return 130
    except Exception:
        log.exception("Непредвиденная ошибка")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
