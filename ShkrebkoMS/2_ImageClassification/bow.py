"""Мешок визуальных слов: словарь (K-средние), BoW-гистограммы и классификатор."""
import logging
from typing import Optional, Sequence, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from extractors import CnnExtractorBase, FeatureExtractor, EXTRACTORS

log = logging.getLogger(__name__)


CLASSIFIERS = ("linear_svm", "logreg", "rf")


def create_classifier(name, seed):
    """Создаёт классификатор и необходимые преобразования гистограмм."""
    if name == "rf":
        return RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed)

    if name == "linear_svm":
        classifier = LinearSVC(C=0.01, max_iter=5000, random_state=seed)
    elif name == "logreg":
        classifier = LogisticRegression(C=0.1, max_iter=3000)
    else:
        raise ValueError(f"Неизвестный классификатор: {name}")

    return make_pipeline(StandardScaler(), classifier)


class BagOfWords:
    """Модель «мешок визуальных слов»: экстрактор, PCA (необязательно), словарь, классификатор."""

    def __init__(self, extractor: FeatureExtractor, vocab_size: int = 1000, classifier: str = "linear_svm",
                 pca_dim: Optional[int] = None, seed: int = 42):
        if vocab_size < 2:
            raise ValueError("Размер словаря должен быть не меньше 2")
        if classifier not in CLASSIFIERS:
            raise ValueError(f"Неизвестный классификатор '{classifier}'. Доступны: {', '.join(CLASSIFIERS)}")
        self.extractor = extractor
        self.vocab_size = vocab_size
        self.classifier_name = classifier
        self.pca_dim = pca_dim
        self.seed = seed

        self.vocabulary: Optional[np.ndarray] = None  # K x D'
        self.pca_mean = None
        self.pca_vectors = None
        self.classifier = None
        self.class_names = None

    # ---- словарь -------------------------------------------------------------
    def project(self, descriptors: np.ndarray) -> np.ndarray:
        """Проекция на главные компоненты y = E (x - mean); без PCA возвращает вход как есть."""
        if self.pca_vectors is None or len(descriptors) == 0:
            return descriptors
        return cv2.PCAProject(descriptors, self.pca_mean, self.pca_vectors)

    def build_vocabulary(self, descriptors: np.ndarray) -> None:
        """Строит словарь из vocab_size слов методом K-средних по матрице дескрипторов M x D.

        Начальные центры выбираются по k-means++, из 3 запусков берётся лучший.
        Для сетей перед кластеризацией размерность понижается PCA (pca_dim).
        """
        descriptors = np.ascontiguousarray(descriptors, dtype=np.float32)
        if len(descriptors) < self.vocab_size:
            raise ValueError(f"Дескрипторов ({len(descriptors)}) меньше, чем слов в словаре ({self.vocab_size})")
        self.pca_mean = None
        self.pca_vectors = None
        if self.pca_dim and self.pca_dim < descriptors.shape[1]:
            self.pca_mean, self.pca_vectors, _ = cv2.PCACompute2(descriptors, mean=None, maxComponents=self.pca_dim)
            log.info("PCA: размерность %d -> %d", descriptors.shape[1], self.pca_dim)
            descriptors = np.ascontiguousarray(self.project(descriptors), dtype=np.float32)

        log.info("K-средние: %d дескрипторов размерности %d, K = %d", *descriptors.shape, self.vocab_size)
        cv2.setRNGSeed(self.seed)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
        _, _, centers = cv2.kmeans(descriptors, self.vocab_size, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        self.vocabulary = centers.astype(np.float32)

    # ---- гистограмма ---------------------------------------------------------
    def assign_words(self, descriptors: np.ndarray) -> np.ndarray:
        """Находит ближайший центр кластера для каждого дескриптора."""
        if self.vocabulary is None:
            raise RuntimeError("Словарь не построен")
        if len(descriptors) == 0:
            return np.empty(0, dtype=np.int64)

        descriptors = self.project(np.ascontiguousarray(descriptors, dtype=np.float32))
        descriptors = np.ascontiguousarray(descriptors, dtype=np.float32)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        matches = matcher.match(descriptors, self.vocabulary)
        return np.array([match.trainIdx for match in matches], dtype=np.int64)

    def compute_histogram(self, descriptors: np.ndarray) -> np.ndarray:
        """Нормализованная BoW-гистограмма: доля дескрипторов в каждом слове (сумма = 1).

        Нормировка на число дескрипторов делает снимки с разным числом точек сравнимыми.
        Изображение без дескрипторов даёт нулевой вектор.
        """
        words = self.assign_words(descriptors)
        histogram = np.bincount(words, minlength=self.vocab_size).astype(np.float32)
        total = histogram.sum()
        if total > 0:
            histogram /= total
        return histogram

    # ---- классификатор -------------------------------------------------------
    def train(self, histograms: np.ndarray, labels: Sequence[int], class_names: Sequence[str]) -> None:
        """Обучает выбранный классификатор на матрице гистограмм обучающей выборки."""
        self.class_names = list(class_names)
        log.info("Обучение классификатора '%s' на %d гистограммах", self.classifier_name, len(histograms))
        self.classifier = create_classifier(self.classifier_name, self.seed)
        self.classifier.fit(histograms, labels)

    def predict_histograms(self, histograms: np.ndarray) -> np.ndarray:
        """Номера классов для матрицы гистограмм."""
        if self.classifier is None:
            raise RuntimeError("Классификатор не обучен: сначала train или load_model")
        return self.classifier.predict(histograms)

    def predict(self, image: np.ndarray) -> Tuple[str, np.ndarray]:
        """Классифицирует BGR-изображение: дескрипторы -> гистограмма -> класс. Возвращает (класс, гистограмма)."""
        descriptors = self.extractor.detect_and_compute(image)
        histogram = self.compute_histogram(descriptors)
        labels = self.predict_histograms(histogram.reshape(1, -1))
        label = int(labels[0])
        return self.class_names[label], histogram

    # ---- сохранение ----------------------------------------------------------
    def save_model(self, path: str) -> None:
        """Сохраняет в один файл параметры экстрактора, PCA, словарь, классификатор и имена классов."""
        if self.vocabulary is None or self.classifier is None:
            raise RuntimeError("Нечего сохранять: модель не обучена")
        joblib.dump({
            "extractor": self.extractor.name,
            "extractor_params": self.extractor.get_params(),
            "vocab_size": self.vocab_size,
            "classifier_name": self.classifier_name,
            "pca_dim": self.pca_dim,
            "seed": self.seed,
            "vocabulary": self.vocabulary,
            "pca_mean": self.pca_mean,
            "pca_vectors": self.pca_vectors,
            "classifier": self.classifier,
            "class_names": self.class_names,
        }, path)
        log.info("Модель сохранена: %s", path)

    @classmethod
    def load_model(cls, path: str, device: Optional[str] = None) -> "BagOfWords":
        """Загружает модель; экстрактор создаётся заново фабрикой с сохранёнными параметрами.

        device переопределяет устройство только для нейросетевых экстракторов.
        """
        state = joblib.load(path)
        params = dict(state["extractor_params"])
        if device and issubclass(EXTRACTORS[state["extractor"]], CnnExtractorBase):
            params["device"] = device
        extractor = FeatureExtractor.create(state["extractor"], **params)
        model = cls(extractor, state["vocab_size"], state["classifier_name"], state["pca_dim"], state["seed"])
        for key in ("vocabulary", "pca_mean", "pca_vectors", "classifier", "class_names"):
            setattr(model, key, state[key])
        log.info("Модель загружена: %s (метод %s, K = %d)", path, extractor.name, model.vocab_size)
        return model
