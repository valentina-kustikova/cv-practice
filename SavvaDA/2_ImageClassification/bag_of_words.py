from pathlib import Path

import joblib
import numpy as np
from histogram_classifier import create_histogram_classifier
from sklearn.cluster import KMeans, MiniBatchKMeans

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class BagOfWords:

    def __init__(
        self,
        vocab_size: int = 128,
        ## максимальное число дескрипторов с каждого изображения
        max_descriptors_per_image: int = 100,
        random_state: int = 42,
        clustering_method: str = "minibatch",
    ):

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if max_descriptors_per_image <= 0:
            raise ValueError("max_descriptors_per_image must be positive")

        self.vocab_size = vocab_size
        self.max_descriptors_per_image = max_descriptors_per_image
        self.random_state = random_state
        self.clustering_method = clustering_method

        self.kmeans = None
        self.classifier = None
        self.descriptor_size = None

    def fit_vocabulary(self, descriptors_list: list[np.ndarray]) -> None:
        # передаём список массивов дескрипторов с каждой картинки

        rng = np.random.default_rng(self.random_state)

        selected_descriptors = []
        # новый более короткий список массивов дескрипторов

        for descriptors in descriptors_list:

            if descriptors is None or len(descriptors) == 0:
                continue

            if len(descriptors) > self.max_descriptors_per_image:

                indices = rng.choice(
                    len(descriptors), size=self.max_descriptors_per_image, replace=False
                )
                

                descriptors = descriptors[indices]

            selected_descriptors.append(descriptors.astype(np.float32, copy=False))

        if not selected_descriptors:
            raise ValueError("No descriptors for vocabulary training")

        all_descriptors = np.vstack(selected_descriptors)
        # вертикальная склейка чтобы получить массив размерности число отобранных дескрипторов
        # на размерность дескрипторов

        if len(all_descriptors) < self.vocab_size:
            raise ValueError("Number of descriptors is smaller than vocabulary size")

        if self.clustering_method == "minibatch":

            kmeans = MiniBatchKMeans(
                n_clusters=self.vocab_size,
                batch_size=1024,
                random_state=self.random_state,
                n_init=3,
                max_iter=100,
            )

        elif self.clustering_method == "kmeans":

            kmeans = KMeans(
                n_clusters=self.vocab_size,
                random_state=self.random_state,
                n_init=3,
                max_iter=100,
            )

        else:

            raise ValueError(f"Unknown clustering method: " f"{self.clustering_method}")

        kmeans.fit(all_descriptors)

        self.kmeans = kmeans
        self.descriptor_size = all_descriptors.shape[1]
        self.classifier = None

    def compute_histogram(self, descriptors: np.ndarray) -> np.ndarray:

        if self.kmeans is None:
            raise RuntimeError("Vocabulary is not trained")

        if descriptors is None or len(descriptors) == 0:

            return np.zeros(self.vocab_size, dtype=np.float32)

        if descriptors.ndim != 2 or descriptors.shape[1] != self.descriptor_size:
            raise ValueError("Invalid descriptor dimensions")

        descriptors = descriptors.astype(np.float32, copy=False)

        visual_words = self.kmeans.predict(descriptors)
        # каждый дескриптор - > индекс визуального слова

        histogram = np.bincount(visual_words, minlength=self.vocab_size).astype(
            np.float32
        )
        # считает вхождения целых чисел от 0 до minlength - 1

        histogram /= histogram.sum()

        return histogram

    def transform(self, descriptors_list: list[np.ndarray]) -> np.ndarray:

        if self.kmeans is None:
            raise RuntimeError("Vocabulary is not trained")

        if not descriptors_list:

            return np.empty((0, self.vocab_size), dtype=np.float32)
            # пустой np.ndarray

        histograms = [
            self.compute_histogram(descriptors) for descriptors in descriptors_list
        ]

        return np.vstack(histograms)
    # размерность: количество кратинок на 128


    
    def fit_classifier(
        self,
        histograms: np.ndarray,
        labels: list[str],
        classifier_type: str = "svm",
        C: float = 10,
        gamma: str | float = "scale",
        exponent: float = 1.0,
        standardize: bool = False
    ) -> None:

        if self.kmeans is None:
            raise RuntimeError("Vocabulary is not trained")

        if not 0 < exponent <= 1:
            raise ValueError("Exponent must be in (0, 1]")

        if classifier_type in ("svm", "linear_svm"):

            classifier = create_histogram_classifier(
                classifier_type=classifier_type,
                C=C,
                exponent=exponent,
                standardize=standardize,
                gamma=gamma,
                random_state=self.random_state
            )

        elif classifier_type == "random_forest":

            if exponent != 1.0 or standardize:
                raise ValueError(
                    "Histogram transformations are supported only for SVM"
                )

            classifier = RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=2
            )

        elif classifier_type == "logistic_regression":

            if exponent != 1.0 or standardize:
                raise ValueError(
                    "Histogram transformations are supported only for SVM"
                )

            classifier = LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=self.random_state
            )

        else:

            raise ValueError(
                f"Unknown classifier: {classifier_type}"
            )

        classifier.fit(histograms, labels)

        self.classifier = classifier


    def predict(self, histograms: np.ndarray) -> np.ndarray:

        if self.classifier is None:
            raise RuntimeError("Classifier is not trained")

        return self.classifier.predict(histograms)

    def save(self, model_path: str | Path) -> None:

        model_path = Path(model_path)

        model_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self, model_path)

    # аналог static метода

    @classmethod
    def load(cls, model_path: str | Path) -> "BagOfWords":
        # cls подсатвляется атвоматически

        model = joblib.load(model_path)

        if not isinstance(model, cls):
            raise TypeError("Invalid BagOfWords model")

        return model
