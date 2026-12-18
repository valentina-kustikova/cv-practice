import argparse
import sys
import logging
import numpy as np
import cv2
from pathlib import Path
from dataloader import LandmarkDataLoader
from feature_extractor import FeatureExtractor
from bow import BagOfWords, visualize_image_with_histogram, plot_histogram

logging.basicConfig(level=logging.INFO, format='[ %(levelname)s ] %(message)s')
logger = logging.getLogger()

def cli_argument_parser():
    parser = argparse.ArgumentParser(description = "классификация изображений")
    parser.add_argument('-m', '--mode',
                        help='режим работы: train (обучение), test (тестирование), predict (предсказание)',
                        type=str,
                        required=True,
                        choices = ['train', 'test','predict'],
                        dest='mode')
    parser.add_argument('-d', '--data_dir',
                        help='путь к директории с датасетом',
                        type=str,
                        dest='data_dir')
    parser.add_argument('-i', '--image_path',
                        help='путь к изображению для классификации',
                        type=str,
                        dest='image_path')
    parser.add_argument( '--method',
                        help='метод извлечения признаков',
                        type=str,
                        default = 'sift',
                        choices = ['sift', 'orb', 'resnet18', 'alexnet'])
    parser.add_argument( '-mp', '--model-path',
                        help='путь к файлу сохраненной модели',
                        type=str,
                        default = 'model.pkl')
    parser.add_argument( '-s', '--save_dir',
                        help='директория для сохранения визуализаций',
                        type=str,
                        default = None)
    args = parser.parse_args()
    return args

def run_train(data_dir:str, method_name: str, model_path: str):
    extractor = FeatureExtractor.create(method_name)
    loader = LandmarkDataLoader(data_dir = data_dir, split = "trainval")
    train_answers = []
    train_descriptors = []
    for image, answer in loader.load_images():
        _, descriptors = extractor.detect_and_compute(image)
        train_descriptors.append(descriptors)
        train_answers.append(answer)
    bow = BagOfWords(feature_extractor=extractor)
    bow.build_vocabulary(train_descriptors)
    bow.train_classifier(train_descriptors, train_answers)
    bow.save_model(model_path)
    logger.info("модель успешно сохранена")

def run_test(data_dir:str, method_name: str, model_path: str):
    extractor = FeatureExtractor.create(method_name)
    bow = BagOfWords(feature_extractor=extractor)
    bow.load_model(model_path)
    loader = LandmarkDataLoader(data_dir = data_dir, split = "test")
    correct = 0
    total = 0
    for image, true_answer in loader.load_images():
        _, descriptors = extractor.detect_and_compute(image)
        pred_answer = bow.predict(descriptors)
        if pred_answer == true_answer:
            correct += 1
        total += 1
    accuracy = correct/total if total else 0.0
    logger.info(f"точность на тестовой выборке: {accuracy: 4f}")

def run_predict(image_path: str, method_name: str, model_path: str, save_dir: str):
    image = read_image(image_path)
    extractor = FeatureExtractor.create(method_name)
    bow = BagOfWords(feature_extractor=extractor)
    bow.load_model(model_path)
    _, descriptors = extractor.detect_and_compute(image)
    histogram = bow.compute_histogram(descriptors)
    pred_answer = bow.predict(descriptors)
    logger.info(f"предсказанный класс: {pred_answer}")
    vis_path = f"{save_dir}/prediction.png" if save_dir else None
    hist_path = f"{save_dir}/histogram.png" if save_dir else None
    visualize_image_with_histogram( image=image, histogram = histogram, title=f"Predicted: {pred_answer}", save_path = vis_path)
    if hist_path is not None:
        plot_histogram(histogram = histogram, title=f"Histogram({pred_answer})", save_path = hist_path)


def main():
    args = cli_argument_parser()
    try:
        if args.mode == 'train':
            if not args.data_dir:
                raise ValueError("для режима train необходимо указать --data_dir")
            logger.info("запущен режим обучения")
            logger.info(f"данные для обучения берутся из {args.data_dir}")
            run_train(args.data_dir, args.method, args.model_path)
        elif args.mode == 'test':
            if not args.data_dir:
                raise ValueError("для режима test необходимо указать --data_dir")
            logger.info("запущен режим тестирования")
            logger.info(f"данные для тестирования берутся из {args.data_dir}")
            run_test(args.data_dir, args.method, args.model_path)
        elif args.mode == 'predict':
            if not args.image_path:
                raise ValueError("для режима predict необходимо указать --image_path")
            logger.info("запущен режим классификации изображения")
            logger.info(f"берется изображение {args.image_path}")
            run_predict(args.image_path, args.method, args.model_path, args.save_dir)
    except Exception as ex:
        logger.exception(ex)


if __name__=='__main__':
    sys.exit(main() or 0)







