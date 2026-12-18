import argparse
import logging
import os
import sys
from sklearn.metrics import accuracy_score
from bow import BagOfWords
from data_loader import ArchitectureDataLoader
from feature_extractors import FeatureExtractor
from utils import read_image
from visualization import plot_histogram, visualize_image_with_histogram


logging.basicConfig(level=logging.INFO, format='[ %(levelname)s ] %(message)s')
logger = logging.getLogger(__name__)


def cli_argument_parser():
    parser = argparse.ArgumentParser(description='Image Classification with Bag of Visual Words')

    parser.add_argument('-m', '--mode',
                        type=str,
                        required=True,
                        choices=['train', 'test', 'predict'],
                        help='Execution mode: train, test, or predict')
    parser.add_argument('-d', '--data_dir',
                        type=str,
                        default='data',
                        help='Path to dataset directory')
    parser.add_argument('-i', '--image_path',
                        type=str,
                        default=None,
                        help='Path to single image for predict mode')
    parser.add_argument('--model_path',
                        type=str,
                        default='models/bow_model.pkl',
                        help='Path to save or load trained model')
    parser.add_argument('-e', '--extractor',
                        type=str,
                        default='sift',
                        choices=['sift', 'orb', 'resnet18', 'mobilenet_v2', 'vgg16'],
                        help='Feature extraction method')
    parser.add_argument('--layer',
                        type=str,
                        default=None,
                        help='Target layer name for CNN feature extractor')
    parser.add_argument('-c', '--classifier',
                        type=str,
                        default='svm',
                        choices=['svm', 'knn', 'rf'],
                        help='Classifier type: svm, knn, or rf')
    parser.add_argument('-k', '--n_clusters',
                        type=int,
                        default=100,
                        help='Number of visual words for K-Means')
    parser.add_argument('-o', '--output_dir',
                        type=str,
                        default='results',
                        help='Directory to save results and visualizations')

    return parser.parse_args()


def run_train(args):
    logger.info(f"Loading training data from '{args.data_dir}'...")
    loader = ArchitectureDataLoader(args.data_dir)
    image_paths, labels, class_names = loader.load_data('train')
    logger.info(f"Found {len(image_paths)} images across {len(class_names)} classes.")

    logger.info(f"Extracting features using '{args.extractor}'...")
    extractor = FeatureExtractor.create(args.extractor, layer_name=args.layer)
    descriptors_list = []
    valid_labels = []
    for idx, (path, label) in enumerate(zip(image_paths, labels), start=1):
        try:
            img = read_image(path)
        except ValueError as ex:
            logger.warning(f"Skipping corrupted image: {str(ex)}")
            continue
        descriptors_list.append(extractor.detect_and_compute(img))
        valid_labels.append(label)
        if idx % 100 == 0 or idx == len(image_paths):
            logger.info(f"Processed {idx}/{len(image_paths)} images...")

    logger.info(f"Training BagOfWords (K={args.n_clusters}, classifier='{args.classifier}')...")
    bow = BagOfWords(n_clusters=args.n_clusters, classifier_type=args.classifier)
    bow.fit(descriptors_list, valid_labels, class_names, args.extractor, layer_name=args.layer)

    bow.save_model(args.model_path)
    logger.info(f"Model saved to '{args.model_path}'.")


def run_test(args):
    logger.info(f"Loading model from '{args.model_path}'...")
    bow = BagOfWords.load_model(args.model_path)

    logger.info(f"Loading test data from '{args.data_dir}'...")
    loader = ArchitectureDataLoader(args.data_dir)
    image_paths, true_labels, _ = loader.load_data('test')

    logger.info(f"Extracting features using '{bow.extractor_name}'...")
    extractor = FeatureExtractor.create(bow.extractor_name, layer_name=bow.layer_name)

    valid_true_labels = []
    pred_labels = []
    for path, label in zip(image_paths, true_labels):
        try:
            img = read_image(path)
        except ValueError as ex:
            logger.warning(f"Skipping corrupted image: {str(ex)}")
            continue
        descriptors = extractor.detect_and_compute(img)
        pred_idx, _, _ = bow.predict(descriptors)
        valid_true_labels.append(label)
        pred_labels.append(pred_idx)

    accuracy = accuracy_score(valid_true_labels, pred_labels)
    logger.info(f"Test accuracy: {accuracy * 100:.2f}% ({accuracy:.4f})")


def run_predict(args):
    if not args.image_path:
        raise ValueError("Error: '--image_path' is required in predict mode.")

    logger.info(f"Loading model from '{args.model_path}'...")
    bow = BagOfWords.load_model(args.model_path)

    image = read_image(args.image_path)
    extractor = FeatureExtractor.create(bow.extractor_name, layer_name=bow.layer_name)
    descriptors = extractor.detect_and_compute(image)
    _, pred_label, histogram = bow.predict(descriptors)

    logger.info(f"Predicted class: {pred_label}")

    base_name = os.path.splitext(os.path.basename(args.image_path))[0]
    hist_path = os.path.join(args.output_dir, f'{base_name}_histogram.png')
    combined_path = os.path.join(args.output_dir, f'{base_name}_prediction.png')

    plot_histogram(histogram, save_path=hist_path, title=f'BoW Histogram ({pred_label})')
    visualize_image_with_histogram(image, histogram, pred_label, save_path=combined_path)
    logger.info(f"Visualizations saved to '{args.output_dir}'.")


def main():
    args = cli_argument_parser()
    try:
        if args.mode == 'train':
            run_train(args)
        elif args.mode == 'test':
            run_test(args)
        elif args.mode == 'predict':
            run_predict(args)
    except Exception as ex:
        logger.error(f'{str(ex)}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)