import os
import logging
from typing import List, Optional, Tuple

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from models.feature_extractors import CnnExtractorBase, FeatureExtractor
from utils.image_utils import read_image

logger = logging.getLogger(__name__)


class BagOfWords:
    def __init__(
        self,
        extractor_name: str = "efficientnet_b0",
        n_clusters: int = 100,
        classifier_name: str = "svm",
        max_descriptors: int = 200_000,
        weights_path: Optional[str] = None,
        layer_name: Optional[str] = None,
    ):
        self.extractor_name = extractor_name
        self.n_clusters = n_clusters
        self.classifier_name = classifier_name
        self.max_descriptors = max_descriptors
        self.weights_path = weights_path
        self.layer_name = layer_name
        self.feature_signature = None

        extractor_kwargs = {}
        if weights_path:
            extractor_kwargs["weights_path"] = weights_path
        if layer_name:
            extractor_kwargs["layer_name"] = layer_name
        self.extractor = FeatureExtractor.create(extractor_name, **extractor_kwargs)

        self.pca: Optional[PCA] = None
        self.kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=42,
            batch_size=2048,
            n_init=10,
        )
        self.classifier = self._build_classifier(classifier_name)
        self.class_names: List[str] = []
        self.is_fitted = False

    @staticmethod
    def _build_classifier(name: str) -> Pipeline:
        clf_name = name.lower()
        if clf_name == "svm":
            clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
        elif clf_name == "rf":
            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        elif clf_name == "logreg":
            clf = LogisticRegression(max_iter=1000, C=10.0, random_state=42)
        else:
            raise ValueError(f"Неизвестный классификатор: '{name}'. Доступны: svm, rf, logreg")
        return Pipeline([
            ("tfidf", TfidfTransformer(norm="l2")),
            ("clf", clf),
        ])

    def _extract_all_descriptors(self, image_paths: List[str]) -> List[np.ndarray]:
        per_img_desc: List[np.ndarray] = []
        for idx, path in enumerate(image_paths):
            try:
                img = read_image(path)
                desc = self.extractor.detect_and_compute(img)
            except Exception as e:
                logger.warning("Ошибка чтения/извлечения для %s: %s", path, e)
                desc = np.zeros((1, self.extractor.descriptor_dim), dtype=np.float32)
            per_img_desc.append(desc)

            if (idx + 1) % 200 == 0 or (idx + 1) == len(image_paths):
                logger.info("Извлечено признаков: %d / %d", idx + 1, len(image_paths))
        return per_img_desc

    def compute_histogram(self, image: np.ndarray) -> np.ndarray:
        descriptors = self.extractor.detect_and_compute(image)
        return self._descriptors_to_histogram(descriptors)

    def _descriptors_to_histogram(self, descriptors: np.ndarray) -> np.ndarray:
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(self.n_clusters, dtype=np.float32)
        if self.pca is not None:
            descriptors = self.pca.transform(descriptors)
        words = self.kmeans.predict(descriptors)
        hist, _ = np.histogram(words, bins=np.arange(self.n_clusters + 1))
        hist = hist.astype(np.float32)
        # В all_conv_pool_l2_v1 SVM обучен на частотах с L2, без квадратного корня.
        if self.feature_signature is None:
            hist = np.sqrt(hist)
        norm = np.linalg.norm(hist)
        if norm > 0:
            hist /= norm
        return hist

    def fit(
        self,
        image_paths: List[str],
        labels: List[int],
        class_names: List[str],
    ) -> None:
        self.class_names = class_names
        logger.info("Шаг 1/3: Извлечение дескрипторов (%s)...", self.extractor_name)
        per_img_desc = self._extract_all_descriptors(image_paths)

        all_desc = np.vstack(per_img_desc)
        logger.info("Всего дескрипторов: %d (размерность %d)", len(all_desc), all_desc.shape[1])

        if len(all_desc) > self.max_descriptors:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(all_desc), size=self.max_descriptors, replace=False)
            sample_desc = all_desc[idx]
            logger.info("Подвыборка для K-Means: %d дескрипторов", len(sample_desc))
        else:
            sample_desc = all_desc

        if len(sample_desc) < self.n_clusters:
            raise ValueError(f"Для {self.n_clusters} слов мало дескрипторов ({len(sample_desc)}). Уменьшите --n_clusters.")
        if sample_desc.shape[1] > 128:
            n_components = min(128, len(sample_desc))
            logger.info("Сжатие через PCA: %d -> %d", sample_desc.shape[1], n_components)
            self.pca = PCA(n_components=n_components, random_state=42)
            sample_desc = self.pca.fit_transform(sample_desc)

        logger.info("Шаг 2/3: Построение словаря визуальных слов (K=%d)...", self.n_clusters)
        self.kmeans.fit(sample_desc)

        logger.info("Шаг 3/3: Построение гистограмм и обучение классификатора (%s)...", self.classifier_name)
        X_hist = np.array(
            [self._descriptors_to_histogram(d) for d in per_img_desc],
            dtype=np.float32,
        )
        self.classifier.fit(X_hist, labels)
        self.is_fitted = True
        logger.info("Обучение BagOfWords успешно завершено.")

    def predict_batch(self, image_paths: List[str]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена. Сначала вызовите fit() или load_model().")
        if not image_paths:
            return np.empty(0, dtype=int)
        # Для MobileNetV2 одна карта занимает около 3,2 МиБ. Храним только гистограммы.
        X_hist = np.empty((len(image_paths), self.n_clusters), dtype=np.float32)
        for i, path in enumerate(image_paths):
            X_hist[i] = self.compute_histogram(read_image(path))
            if (i + 1) % 200 == 0 or i + 1 == len(image_paths):
                logger.info("Обработано изображений: %d / %d", i + 1, len(image_paths))
        return self.classifier.predict(X_hist)

    def predict(self, image: np.ndarray) -> Tuple[int, str, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена.")
        hist = self.compute_histogram(image)
        pred_id = int(self.classifier.predict(hist.reshape(1, -1))[0])
        pred_name = (
            self.class_names[pred_id]
            if 0 <= pred_id < len(self.class_names)
            else str(pred_id)
        )
        return pred_id, pred_name, hist

    def save_model(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "extractor_name": self.extractor_name,
            "n_clusters": self.n_clusters,
            "classifier_name": self.classifier_name,
            "weights_path": self.weights_path,
            "layer_name": self.layer_name,
            "feature_signature": self.feature_signature,
            "max_descriptors": self.max_descriptors,
            "pca": self.pca,
            "kmeans": self.kmeans,
            "classifier": self.classifier,
            "class_names": self.class_names,
            "is_fitted": self.is_fitted,
        }
        joblib.dump(payload, path)
        logger.info("Модель сохранена: %s", os.path.abspath(path))

    @classmethod
    def load_model(cls, path: str) -> "BagOfWords":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Файл модели не найден: {path}")
        payload = joblib.load(path)
        obj = cls(
            extractor_name=payload["extractor_name"],
            n_clusters=payload["n_clusters"],
            classifier_name=payload["classifier_name"],
            max_descriptors=payload.get("max_descriptors", 200_000),
            weights_path=payload.get("weights_path"),
            layer_name=payload.get("layer_name"),
        )
        obj.feature_signature = payload.get("feature_signature")
        if obj.feature_signature is not None:
            if not isinstance(obj.extractor, CnnExtractorBase):
                raise ValueError("Многослойные признаки требуют CNN")
            obj.extractor.use_all_conv_layers(obj.feature_signature)
        obj.pca = payload.get("pca")
        obj.kmeans = payload["kmeans"]
        dim = obj.extractor.descriptor_dim
        if obj.pca is not None:
            if obj.pca.n_features_in_ != dim:
                raise ValueError("Размерность признаков не совпадает с входом PCA")
            dim = obj.pca.n_components_
        if obj.kmeans.n_features_in_ != dim:
            raise ValueError("Размерность признаков не совпадает с обученным словарём")
        obj.classifier = payload["classifier"]
        obj.class_names = payload["class_names"]
        obj.is_fitted = payload["is_fitted"]
        logger.info("Модель загружена: %s", os.path.abspath(path))
        return obj
