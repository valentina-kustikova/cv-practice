import argparse
import sys
import os
import numpy as np
import logging
import cv2 as cv
import pandas as pd
import json
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from torchvision import datasets
from FeatureExtractor import FeatureExtractor
from BoW import BagOfWords, NeuralFeatureClassifier, save_model, load_model

logging.basicConfig(level=logging.INFO, format='[ %(levelname)s ] %(message)s')
logger = logging.getLogger()

def cli_argument_parser():
    parser = argparse.ArgumentParser(description='Bag of visual words image classifier')
    subparsers = parser.add_subparsers(dest='mode', required=True)

    p_train = subparsers.add_parser('train', help='Train vocabulary and classifier')
    p_train.add_argument('-d', '--data', required=True, type=str, help='Path to dataset')
    p_train.add_argument('-s', '--split', required=True, type=str, help='Path to split.json')
    p_train.add_argument('-f', '--features', required=True, type=str, help='Choice features SIFT or AlexNet')
    p_train.add_argument('-m', '--model', required=True, type=str, help='Where to save the model file')
    p_train.add_argument('-k', default=500, type=int, help='Number of visual words')

    p_test = subparsers.add_parser('test', help='Evaluate the model on the test split')
    p_test.add_argument('-d', '--data', required=True, type=str, help='Path to dataset')
    p_test.add_argument('-s', '--split', required=True, type=str)
    p_test.add_argument('-m', '--model', required=True, type=str, help='Path to saved model')
    p_test.add_argument('-o', '--output', type=str, default=None, help='Optional file to save classification results')

    p_predict = subparsers.add_parser('predict', help='Classify a single image')
    p_predict.add_argument('-m', '--model', required=True, type=str, help='Path to saved model')
    p_predict.add_argument('-i', '--image', required=True, type=str, help='Path to the image')
    p_predict.add_argument('-o', '--output', type=str, default=None, help='Optional path to save the BoW histogram plot (e.g. hist.png)')
    
    return parser.parse_args()

def read_image(img_path):
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f'File not found: {img_path}')
    img = cv.imread(img_path, cv.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Failed to read the image: {img_path}')
    return img

def load_split(data_root, split_path, part):
    with open(split_path) as f:
        idx_list = json.load(f)[part]
    ds = datasets.Caltech101(root=data_root, download=False)
    logger.info('Loading %d %s images from %s', len(idx_list), part, data_root)
    images, labels = [], []
    for i in idx_list:
        img, label = ds[i]
        images.append(np.array(img.convert('L')))
        labels.append(label)
    return images, labels, ds.categories

def main():
    args = cli_argument_parser()
    try:
        if args.mode == "train":
            extractor = FeatureExtractor.get_features(args.__dict__)
            images, labels, class_names = load_split(args.data, args.split, 'train')
            logger.info('Extracting %s features...', args.features)
            des_list = []
            for n, img in enumerate(images, 1):
                des_list.append(extractor.detect_and_compute(img))
                if n % 200 == 0 or n == len(images):
                    logger.info('Extracted features for %d/%d images', n, len(images))

            if args.features == 'AlexNet':
                bow = NeuralFeatureClassifier(C=0.001)
            else:
                bow = BagOfWords(args.k)
            bow.fit(des_list, labels, class_names, extractor)
            save_model(bow, args.model)
            logger.info('Model saved to %s', args.model)

        elif args.mode == "test":
            images, labels, class_names = load_split(args.data, args.split, 'test')
            bow = load_model(args.model)
            extractor = bow.extractor

            preds = []
            for img in images:
                des = extractor.detect_and_compute(img)
                if des is None or len(des) == 0:
                    preds.append(-1)
                else:
                    _, pred = bow.predict(des)
                    preds.append(pred)
            preds = np.array(preds)
            labels = np.array(labels)
            acc = accuracy_score(labels, preds)
            mean_class_acc = balanced_accuracy_score(labels, preds)
            print(f'Accuracy: {acc:.4f}')
            print(f'Balanced (mean per-class) accuracy: {mean_class_acc:.4f}')

            if args.output:
                pd.DataFrame({
                    'true_class': [class_names[t] for t in labels],
                    'predicted_class': [class_names[p] if p >= 0 else 'none' for p in preds],
                }).to_csv(args.output, index_label='index')

        elif args.mode == "predict":
            bow = load_model(args.model)
            extractor = bow.extractor

            img = read_image(args.image)
            img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            des = extractor.detect_and_compute(img)
            if des is None or len(des) == 0:
                raise ValueError('No features found in the image')

            hist, pred = bow.predict(des)
            class_name = bow.class_names[pred]
            print(f'Predicted class: {class_name}')

            if args.output and hasattr(bow, 'visual_hist'):
                bow.visual_hist(hist, class_name, args.output)

    except Exception as ex:
        logger.exception((f'{str(ex)}'))
        return 1

if __name__ == '__main__':
    sys.exit(main() or 0)
