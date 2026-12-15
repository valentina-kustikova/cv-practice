from __future__ import annotations

import logging
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.decomposition import PCA

from classifiers import create_classifier
from data import read_image
from extractors import FeatureExtractor

logger = logging.getLogger(__name__)


class BagOfWords:
    def __init__(self, extractor_name: str, extractor_params: dict, vocab_size: int = 500,
                 pca_dim: int = 128, classifier_name: str = "linear_svm", seed: int = 42):
        self.extractor_name = extractor_name
        self.extractor_params = dict(extractor_params)
        self.extractor = FeatureExtractor.create(extractor_name, **extractor_params)
        self.vocab_size = int(vocab_size)
        self.pca_dim = int(pca_dim) if extractor_name in ("efficientnet_b0", "resnet50") else 0
        self.classifier_name = classifier_name
        self.seed = int(seed)
        self.pca: PCA | None = None
        self.vocabulary: np.ndarray | None = None
        self.classifier = None
        self.classes: list[str] = []

    def _project(self, descriptors: np.ndarray) -> np.ndarray:
        if self.pca is not None and len(descriptors):
            return self.pca.transform(descriptors).astype(np.float32, copy=False)
        return descriptors.astype(np.float32, copy=False)

    def build_vocabulary(self, samples, vocab_images: int = 500, max_descriptors: int = 100_000):
        rng = np.random.default_rng(self.seed)
        if len(samples) > vocab_images:
            chosen = rng.choice(len(samples), size=vocab_images, replace=False)
            chosen_samples = [samples[int(i)] for i in chosen]
        else:
            chosen_samples = list(samples)
        per_image = max(1, max_descriptors // max(1, len(chosen_samples)))
        collected: list[np.ndarray] = []
        logger.info("Извлечение дескрипторов для словаря: %d изображений", len(chosen_samples))
        for i, sample in enumerate(chosen_samples, 1):
            try:
                desc = self.extractor.detect_and_compute(read_image(sample.path))
            except Exception as exc:
                logger.warning("Пропуск %s: %s", sample.path, exc)
                continue
            if len(desc) > per_image:
                idx = rng.choice(len(desc), size=per_image, replace=False)
                desc = desc[idx]
            if len(desc):
                collected.append(desc.astype(np.float32, copy=False))
            if i % 50 == 0 or i == len(chosen_samples):
                logger.info("Словарь: обработано %d/%d", i, len(chosen_samples))
        if not collected:
            raise RuntimeError("Не удалось извлечь дескрипторы для словаря")
        descriptors = np.concatenate(collected, axis=0).astype(np.float32, copy=False)
        if len(descriptors) < self.vocab_size:
            raise RuntimeError(f"Дескрипторов ({len(descriptors)}) меньше K={self.vocab_size}")

        if self.pca_dim:
            n_components = min(self.pca_dim, descriptors.shape[1], len(descriptors) - 1)
            self.pca = PCA(n_components=n_components, svd_solver="randomized", random_state=self.seed)
            # Fit on a bounded random subset to keep peak RAM reasonable.
            fit_n = min(len(descriptors), 20_000)
            fit_idx = rng.choice(len(descriptors), size=fit_n, replace=False)
            self.pca.fit(descriptors[fit_idx])
            descriptors = self._project(descriptors)
            logger.info("PCA: %d -> %d признаков", self.pca.n_features_in_, self.pca.n_components_)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
        compactness, labels, centers = cv2.kmeans(
            descriptors, self.vocab_size, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
        self.vocabulary = centers.astype(np.float32)
        logger.info("Словарь построен: K=%d, compactness=%.3f", self.vocab_size, compactness)

    def assign_words(self, descriptors: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
        if self.vocabulary is None:
            raise RuntimeError("Словарь ещё не построен")
        if len(descriptors) == 0:
            return np.empty(0, dtype=np.int32)
        x = self._project(descriptors)
        centers = self.vocabulary
        center_norm = np.sum(centers * centers, axis=1)[None, :]
        words = np.empty(len(x), dtype=np.int32)
        for start in range(0, len(x), chunk_size):
            part = x[start:start + chunk_size]
            # ||x-c||^2 = ||c||^2 - 2*x.c + ||x||^2; last term is constant per row.
            scores = center_norm - 2.0 * (part @ centers.T)
            words[start:start + len(part)] = np.argmin(scores, axis=1)
        return words

    def compute_histogram(self, descriptors: np.ndarray) -> np.ndarray:
        hist = np.zeros(self.vocab_size, dtype=np.float32)
        if len(descriptors):
            words = self.assign_words(descriptors)
            hist = np.bincount(words, minlength=self.vocab_size).astype(np.float32)
            hist /= max(1, len(words))
        return hist

    def transform_paths(self, samples, description: str = "Изображения") -> np.ndarray:
        features = np.zeros((len(samples), self.vocab_size), dtype=np.float32)
        for i, sample in enumerate(samples, 1):
            try:
                image = read_image(sample.path)
                desc = self.extractor.detect_and_compute(image)
                features[i - 1] = self.compute_histogram(desc)
            except Exception as exc:
                raise RuntimeError(f"Ошибка обработки {sample.path}") from exc
            if i % 50 == 0 or i == len(samples):
                logger.info("%s: %d/%d", description, i, len(samples))
        return features

    def train(self, train_samples, classes: list[str], vocab_images: int = 500,
              max_descriptors: int = 100_000):
        self.classes = list(classes)
        self.build_vocabulary(train_samples, vocab_images, max_descriptors)
        x = self.transform_paths(train_samples, "Обучающая выборка")
        y = np.asarray([s.label for s in train_samples], dtype=np.int32)
        self.classifier = create_classifier(self.classifier_name, self.seed)
        logger.info("Обучение классификатора %s на матрице %s", self.classifier_name, x.shape)
        self.classifier.fit(x, y)
        return x, y

    def predict_image(self, image: np.ndarray) -> tuple[int, np.ndarray]:
        if self.classifier is None:
            raise RuntimeError("Классификатор не обучен")
        desc = self.extractor.detect_and_compute(image)
        hist = self.compute_histogram(desc)
        prediction = int(self.classifier.predict(hist.reshape(1, -1))[0])
        return prediction, hist

    def predict(self, image: np.ndarray) -> int:
        """Вернуть индекс класса для изображения BGR."""
        return self.predict_image(image)[0]

    def save_model(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "extractor_name": self.extractor_name,
            "extractor_params": self.extractor_params,
            "vocab_size": self.vocab_size,
            "pca_dim": self.pca_dim,
            "pca": self.pca,
            "vocabulary": self.vocabulary,
            "classifier_name": self.classifier_name,
            "classifier": self.classifier,
            "classes": self.classes,
            "seed": self.seed,
        }
        joblib.dump(payload, path, compress=3)
        logger.info("Модель сохранена: %s", path)

    @classmethod
    def load_model(cls, path: str | Path, device: str = "auto") -> "BagOfWords":
        payload = joblib.load(path)
        params = dict(payload["extractor_params"])
        if "device" in params:
            params["device"] = device if payload["extractor_name"] in ("efficientnet_b0", "resnet50") else "cpu"
        model = cls(payload["extractor_name"], params, payload["vocab_size"], payload["pca_dim"],
                    payload["classifier_name"], payload["seed"])
        model.pca = payload["pca"]
        model.vocabulary = payload["vocabulary"]
        model.classifier = payload["classifier"]
        model.classes = payload["classes"]
        return model
