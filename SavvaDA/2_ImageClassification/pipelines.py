
import json
import logging

from pathlib import Path
from time import perf_counter
from feature_cache import get_full_image_descriptors
import numpy as np


from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from data_loader import LandmarksDataLoader
from feature_cache import (
    get_descriptors,
    get_extractor_kwargs,
    CNN_METHODS
)
from extractors import FeatureExtractor
from bag_of_words import BagOfWords
from visualization import visualize_image_with_histogram
from utils import read_image

logger = logging.getLogger(__name__)

PROJECT_PATH = Path(__file__).resolve().parent

BEST_PARAMS = {
    "sift": {
        "vocab_size": 512,
        "C": 10,
        "gamma": "scale"
    },
    "kaze": {
        "vocab_size": 512,
        "C": 10,
        "gamma": "scale"
    },
    "resnet18": {
        "vocab_size": 256,
        "C": 1,
        "gamma": "scale"
    },
    "mobilenet_v3_small": {
        "vocab_size": 256,
        "C": 10,
        "gamma": "scale"
    }
}


def run_train(
    dataset_path,
    method,
    model_path=None,
    vocab_size=None,
    classifier_type="svm",
    C=None,
    gamma=None,
    max_features=400,
    max_side=800,
    include_other=False,
    full_image=False,
    layer="layer4",
    exponent=1.0,
    standardize=False
):

    if full_image and method != "resnet18":
        raise ValueError(
            "Full-image mode is supported only for ResNet18"
        )

    if layer == "layer3" and (
        method != "resnet18" or not full_image
    ):
        raise ValueError(
            "layer3 requires ResNet18 with full-image mode"
        )

    params = BEST_PARAMS[method]

    if vocab_size is None:
        vocab_size = params["vocab_size"]

    if C is None:
        C = params["C"]

    if gamma is None:
        gamma = params["gamma"]

    if model_path is None:

        suffix = f"_full_{layer}" if full_image else ""

        model_path = (
            PROJECT_PATH
            / "models"
            / f"final_{method}{suffix}.joblib"
        )

    start = perf_counter()

    loader = LandmarksDataLoader(
        dataset_path=dataset_path,
        include_other=include_other
    )

    samples = loader.load("trainval")

    labels = [
        label for _, label in samples
    ]

    logger.info("Method: %s", method)
    logger.info("Training images: %d", len(samples))
    logger.info("Classes: %d", len(set(labels)))
    logger.info("Vocabulary size: %d", vocab_size)
    logger.info("Classifier: %s", classifier_type)
    logger.info("Full image: %s", full_image)
    logger.info("Histogram exponent: %s", exponent)
    logger.info("Standardization: %s", standardize)

    if method == "resnet18":
        logger.info("CNN layer: %s", layer)

    if classifier_type in ("svm", "linear_svm"):
        logger.info("C: %s", C)

    if classifier_type == "svm":
        logger.info("Gamma: %s", gamma)

    if full_image:

        descriptors_list = get_full_image_descriptors(
            samples=samples,
            cache_dir=PROJECT_PATH / "data" / "cache",
            layer=layer
        )

        extractor_kwargs = {
            "device": "cpu",
            "layer": layer,
            "full_image": True
        }

    else:

        descriptors_list = get_descriptors(
            samples=samples,
            method=method,
            cache_dir=PROJECT_PATH / "data" / "cache",
            max_features=max_features,
            max_side=max_side
        )

        extractor_kwargs = get_extractor_kwargs(
            method,
            max_features,
            max_side
        )

    bow = BagOfWords(
        vocab_size=vocab_size,
        max_descriptors_per_image=100,
        random_state=42,
        clustering_method="minibatch"
    )

    logger.info("Training vocabulary...")

    bow.fit_vocabulary(descriptors_list)

    logger.info(
        "Vocabulary shape: %s",
        bow.kmeans.cluster_centers_.shape
    )

    logger.info("Computing histograms...")

    histograms = bow.transform(descriptors_list)

    logger.info(
        "Histograms shape: %s",
        histograms.shape
    )

    logger.info("Training classifier...")

    bow.fit_classifier(
        histograms,
        labels,
        classifier_type=classifier_type,
        C=C,
        gamma=gamma,
        exponent=exponent,
        standardize=standardize
    )

    predictions = bow.predict(histograms)

    train_accuracy = accuracy_score(
        labels,
        predictions
    )

    bow.extractor_config = {
        "method": method,
        **extractor_kwargs,
        "include_other": include_other
    }

    bow.training_config = {
        "classifier": classifier_type,
        "vocab_size": vocab_size,
        "C": C if classifier_type in (
            "svm", "linear_svm"
        ) else None,
        "gamma": gamma if classifier_type == "svm" else None,
        "exponent": exponent,
        "standardize": standardize,
        "train_images": len(samples),
        "train_accuracy": float(train_accuracy)
    }

    bow.save(model_path)

    logger.info(
        "Train accuracy: %.4f",
        train_accuracy
    )

    logger.info("Model saved: %s", model_path)

    logger.info(
        "Total training time: %.4f s",
        perf_counter() - start
    )

    return bow


def run_test(
    dataset_path,
    model_path
):

    start = perf_counter()

    bow = BagOfWords.load(model_path)

    config = bow.extractor_config

    method = config["method"]

    loader = LandmarksDataLoader(
        dataset_path=dataset_path,
        include_other=config.get(
            "include_other",
            False
        )
    )

    samples = loader.load("test")

    labels = [
        label for _, label in samples
    ]

    logger.info("Method: %s", method)
    logger.info("Test images: %d", len(samples))

    
    if config.get("full_image", False):

        descriptors_list = get_full_image_descriptors(
            samples=samples,
            cache_dir=PROJECT_PATH / "data" / "cache" / "test",
            layer=config.get("layer", "layer4")
        )

    else:

        descriptors_list = get_descriptors(
            samples=samples,
            method=method,
            cache_dir=PROJECT_PATH / "data" / "cache" / "test",
            max_features=config.get("max_features", 400),
            max_side=config.get("max_side", 800)
        )


    logger.info("Computing test histograms...")

    histograms = bow.transform(
        descriptors_list
    )

    predictions = bow.predict(
        histograms
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    correct = int(
        np.sum(
            np.asarray(labels) == predictions
        )
    )

    elapsed = perf_counter() - start

    print("\n" + "=" * 70)
    print("TEST RESULTS")
    print("=" * 70)

    print("Method:", method)
    print("Test images:", len(samples))
    print("Correct predictions:", correct)
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test Macro F1: {macro_f1:.4f}")
    print(f"Testing time: {elapsed:.4f} s")

    print("\nClassification report:")

    print(
        classification_report(
            labels,
            predictions,
            zero_division=0
        )
    )

    results = {
        "method": method,
        "model": str(model_path),
        "test_images": len(samples),
        "correct_predictions": correct,
        "test_accuracy": float(accuracy),
        "test_macro_f1": float(macro_f1),
        "testing_time": elapsed,
        "classification_report": classification_report(
            labels,
            predictions,
            zero_division=0,
            output_dict=True
        )
    }



    source_names = np.array([
        image_path.relative_to(
            Path(dataset_path) / "test"
        ).parts[0]
        for image_path, _ in samples
    ])

    true_labels = np.asarray(labels)

    source_metrics = {}

    print("\nRESULTS BY SOURCE")

    for source in sorted(set(source_names)):

        mask = source_names == source

        source_accuracy = accuracy_score(
            true_labels[mask],
            predictions[mask]
        )

        source_correct = int(np.sum(
            true_labels[mask] == predictions[mask]
        ))

        source_metrics[source] = {
            "images": int(mask.sum()),
            "correct_predictions": source_correct,
            "accuracy": float(source_accuracy)
        }

        print(
            f"{source}: "
            f"{source_correct}/{mask.sum()} | "
            f"accuracy={source_accuracy:.4f}"
        )


    results["source_metrics"] = source_metrics

    results_path = (
        PROJECT_PATH
        / "results"
        / f"test_{Path(model_path).stem}.json"
    )

    results_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with results_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info(
        "Test results saved: %s",
        results_path
    )

    return results




def run_predict(
    image_path,
    model_path,
    output_path=None,
    show=True
):

    bow = BagOfWords.load(
        model_path
    )

    config = bow.extractor_config.copy()

    method = config.pop("method")

    config.pop(
        "include_other",
        None
    )

    if method in CNN_METHODS:

        import torch

        torch.set_num_threads(2)

    extractor = FeatureExtractor.create(
        method,
        **config
    )

    image = read_image(
        image_path
    )

    start = perf_counter()

    _, descriptors = extractor.detect_and_compute(
        image
    )

    if len(descriptors) == 0:

        raise ValueError(
            "No descriptors found in the image"
        )

    histogram = bow.compute_histogram(
        descriptors
    )

    prediction = bow.predict(
        histogram.reshape(1, -1)
    )[0]

    elapsed = perf_counter() - start

    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)

    print("Method:", method)
    print("Image:", image_path)
    print("Predicted class:", prediction)
    print("Descriptors shape:", descriptors.shape)
    print("Histogram shape:", histogram.shape)
    print("Histogram sum:", histogram.sum())
    print(f"Prediction time: {elapsed:.4f} s")

    visualize_image_with_histogram(
        image=image,
        histogram=histogram,
        predicted_class=prediction,
        output_path=output_path,
        show=show
    )

    if output_path is not None:

        logger.info(
            "Visualization saved: %s",
            output_path
        )

    return prediction