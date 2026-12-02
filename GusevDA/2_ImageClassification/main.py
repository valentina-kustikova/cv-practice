import argparse
import csv
import logging
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report

from bow import BagOfWords
from data import ArchitectureDataLoader, read_image


def plot_histogram(histogram, ax=None, output=None):
    if ax is None:
        _, ax = plt.subplots()
    ax.bar(range(len(histogram)), histogram)
    ax.set_xlabel("Номер визуального слова")
    ax.set_ylabel("Доля дескрипторов")
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(output, dpi=140)
    return ax


def visualize_image_with_histogram(image, histogram, label, output, method=None,
                                   true_class=None, input_name=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    title = [f"Метод: {method}" if method else "Результат классификации"]
    color = "black"
    if true_class is not None:
        correct = label == true_class
        title.append(f"Класс по разметке: {true_class}")
        title.append("Ответ совпал с разметкой" if correct else "ОШИБКА: ответ не совпал с разметкой")
        color = "darkgreen" if correct else "firebrick"
    fig.suptitle("\n".join(title), fontsize=12)
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Предсказание модели:\n{label}", fontsize=10, color=color)
    axes[0].axis("off")
    plot_histogram(histogram, axes[1])
    axes[1].set_title("Гистограмма визуальных слов", fontsize=11)
    if input_name:
        fig.text(0.5, 0.015, f"Исходный файл: {input_name}", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def run_train(args):
    paths, labels = ArchitectureDataLoader(args.data).load()
    logging.info("Обучение: %d изображений, %d классов", len(paths), len(set(labels)))
    model = BagOfWords(args.method, args.words, args.classifier, args.nfeatures,
                       args.normalization, args.kernel, args.svm_c)
    model.fit(paths, labels)
    model.save_model(args.model)
    logging.info("Модель сохранена: %s", args.model)


def run_test(args):
    paths, labels = ArchitectureDataLoader(args.data).load()
    model = BagOfWords.load_model(args.model)
    unknown = set(labels) - set(model.classifier.classes_)
    if unknown:
        raise ValueError(f"В тесте есть классы, отсутствующие в обучении: {sorted(unknown)}")
    predicted = [model.predict(read_image(path))[0] for path in paths]
    print(f"Accuracy: {accuracy_score(labels, predicted):.4f} ({len(paths)} images)")
    print(classification_report(labels, predicted, zero_division=0))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["image", "true_class", "predicted_class"])
            writer.writerows(zip(map(str, paths), labels, predicted))


def run_predict(args):
    model = BagOfWords.load_model(args.model)
    image = read_image(args.input)
    label, histogram = model.predict(image)
    print(f"Predicted class: {label}")
    visualize_image_with_histogram(image, histogram, label, args.output,
                                   method=model.method, true_class=args.true_class,
                                   input_name=Path(args.input).name)
    logging.info("Изображение и гистограмма: %s", args.output)


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Классификация архитектуры методом BoW")
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("--data", required=True, help="Папка trainval")
    train.add_argument("--method", choices=["sift", "orb", "resnet18", "mobilenet_v2"], default="resnet18")
    train.add_argument("--words", type=int, default=256)
    train.add_argument("--nfeatures", type=int, default=500)
    train.add_argument("--classifier", choices=["svm", "forest"], default="svm")
    train.add_argument("--normalization", choices=["l1", "hellinger", "l2"], default="l1",
                       help="Преобразование гистограммы перед классификацией")
    train.add_argument("--kernel", choices=["linear", "rbf"], default="rbf", help="Ядро SVM")
    train.add_argument("--svm-c", type=float, default=10.0, help="Параметр регуляризации SVM")
    test = modes.add_parser("test")
    test.add_argument("--data", required=True, help="Папка test")
    test.add_argument("--output", help="CSV с предсказаниями")
    predict = modes.add_parser("predict")
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", default="output/prediction.png")
    predict.add_argument("--true-class", help="Известный класс для сравнения на рисунке; на предсказание не влияет")
    for mode in (train, test, predict):
        mode.add_argument("--model", default="models/resnet18.joblib")
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = cli_argument_parser()
    args = parser.parse_args()
    if args.mode == "train" and (args.words < 2 or args.nfeatures < 1 or args.svm_c <= 0):
        parser.error("--words должен быть не меньше 2, --nfeatures и --svm-c — положительными")
    try:
        {"train": run_train, "test": run_test, "predict": run_predict}[args.mode](args)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
