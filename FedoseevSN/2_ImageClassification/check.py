"""Проверка сохранённой модели и форматов признаков без обучения."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
from torchvision.models import resnet50

from bow import BagOfWords
from classifiers import create_classifier
from config import SUPPORTED_CLASSIFIERS
from data import read_image
from extractors import FeatureExtractor
from main import cli_argument_parser
from visualization import visualize_image_with_histogram


def check():
    args = cli_argument_parser().parse_args(
        "train -d Dataset -e efficientnet_b0 -m new.joblib".split())
    for name in SUPPORTED_CLASSIFIERS:
        create_classifier(name)
    model = BagOfWords.load_model("models/efficientnet_b0.joblib", "cpu")
    assert model.vocabulary.shape == (args.vocab_size, args.pca)
    assert len(model.classes) == 29
    for filename in ("photo1.jpg", "photo2.jpg", "photo3.jpeg"):
        path = Path("data") / filename
        image = read_image(path)
        label, hist = model.predict_image(image)
        assert model.predict(image) == label
        assert np.isclose(hist.sum(), 1) and len(hist) == args.vocab_size
        assert np.all(hist >= 0)
        print(path, model.classes[label], np.count_nonzero(hist))
        output = Path("results") / (path.stem + "_with_histogram.png")
        visualize_image_with_histogram(image, model.classes[label], hist, output, False)

    # Проверяем размерность выхода ResNet без скачивания весов.
    with patch("extractors.resnet50", lambda weights: resnet50(weights=None)):
        for name, size in (("sift", 128), ("orb", 256), ("resnet50", 2048)):
            extractor = FeatureExtractor.create(name, device="cpu")
            descriptors = extractor.detect_and_compute(image)
            assert len(descriptors) and descriptors.shape[1] == size
            print(name, descriptors.shape)


if __name__ == "__main__":
    check()
