"""Bag of Visual Words: PCA, K-means, гистограммы и классификация."""

from pathlib import Path
import logging

import cv2
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC

from extractors import FeatureExtractor

logger = logging.getLogger(__name__)
CLASSIFIERS = ("linear_svm", "svm", "logreg", "rf", "knn")


class BagOfWords:
    """Обученная модель: экстрактор, необязательная PCA, словарь, ML."""
    def __init__(self, extractor, vocab_size=1000, classifier="linear_svm", pca=128, seed=42):
        if vocab_size < 2 or pca < 0 or classifier not in CLASSIFIERS:
            raise ValueError("Проверьте K>=2, PCA>=0 и имя классификатора.")
        self.extractor, self.vocab_size = extractor, vocab_size
        self.classifier_name, self.pca, self.seed = classifier, pca, seed
        self.mean = self.components = self.vocabulary = self.classifier = None
        self.class_names = {}

    def project(self, descriptors):
        # PCA: y=E(x-μ); если PCA отключена или уже минимальная D — без изменений.
        # np.ascontiguousarray -  преобразовать входной массив в непрерывное представление в памяти.
        d = np.ascontiguousarray(descriptors, dtype=np.float32)
        if self.components is None:
            return d
        if not len(d):
            return np.empty((0, len(self.components)), dtype=np.float32)
        return cv2.PCAProject(d, self.mean, self.components)

    def build_vocabulary(self, descriptors, method="mini"):
        """Обучает PCA и словарь ТОЛЬКО на локальных признаках trainval."""
        d = np.ascontiguousarray(descriptors, dtype=np.float32)
        if d.ndim != 2 or len(d) < 2: # ndim - проверка количества изменений осей
            raise ValueError("Для словаря надо минимум два дескриптора.")
        self.mean = self.components = None
        # PCACompute2 находит среднее, собственные векторы и собственные числа. Нужны первые 2.
        # Ограничиваем число компонент размерностью и количеством наблюдений.
        if 0 < self.pca < d.shape[1]:
            self.mean, self.components, _ = cv2.PCACompute2(d, mean=None,
                                         maxComponents=min(self.pca, len(d)))
            d = self.project(d)
        self.vocab_size = min(self.vocab_size, len(d))
        logger.info("K-means: %s, K=%d; матрица %s", method, self.vocab_size, d.shape)
        if method == "full":
            # Классический алгоритм: назначение ближайших центров и пересчёт
            # средних. Остановка: до 100 итераций или изменение <1e-4.
            cv2.setRNGSeed(self.seed % (2**31 - 1))
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
            _, _, centers = cv2.kmeans(d, self.vocab_size, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        else:
            # MiniBatch оптимизирует тот же критерий, но маленькими порциями.
            km = MiniBatchKMeans(n_clusters=self.vocab_size, batch_size=2048,
                                 n_init=3, random_state=self.seed, max_iter=100)
            centers = km.fit(d).cluster_centers_
        self.vocabulary = centers.astype(np.float32)
        self.classifier = None

    def assign_words(self, descriptors):
        """Квантование: для каждого локального вектора индекс ближайшего центра."""
        if self.vocabulary is None:
            raise RuntimeError("Словарь не обучен.")
        x = self.project(descriptors)
        # ||x-c||² = ||x||²+||c||²-2*x·c. ||x||² не зависит от номера c,
        # поэтому его можно не вычислять; матрица расстояний N×K.
        centers = self.vocabulary
        if x.shape[1] != centers.shape[1]:
            raise ValueError("Размерность дескрипторов не совпадает со словарём.")
        distances = (centers**2).sum(axis=1) - 2.0*(x @ centers.T)
        return distances.argmin(axis=1)

    def compute_histogram(self, descriptors):
        """Подсчитывает частоты визуальных слов, нормирует к сумме 1."""
        counts = np.bincount(self.assign_words(descriptors), minlength=self.vocab_size).astype(np.float32)
        # Пустое изображение даёт нулевую гистограмму, не NaN.
        return counts / counts.sum() if counts.sum() else counts

    def train(self, histograms, labels, class_names):
        # sqrt(h) — преобразование Хеллингера. StandardScaler стандартизирует
        # каждый столбец по train; Pipeline сохраняет эти параметры для test.
        root = FunctionTransformer(np.sqrt)
        name = self.classifier_name
        if name == "linear_svm":
            model = make_pipeline(root, StandardScaler(), LinearSVC(C=0.01, max_iter=5000, random_state=self.seed))
        elif name == "svm":
            model = make_pipeline(root, StandardScaler(), SVC(C=10, kernel="rbf", gamma="scale"))
        elif name == "logreg":
            model = make_pipeline(root, StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        elif name == "knn":
            model = make_pipeline(root, KNeighborsClassifier(n_neighbors=min(7, len(labels)), weights="distance"))
        else:
            model = RandomForestClassifier(n_estimators=300, random_state=self.seed, n_jobs=2)
        if len(set(labels)) < 2:
            raise ValueError("Для обучения необходимо минимум два класса.")
        self.classifier = model.fit(histograms, labels) # Запускает обучение модели
        self.class_names = {label: class_names[label] for label in sorted(set(labels))}

    def predict_histograms(self, histograms):
        if self.classifier is None:
            raise RuntimeError("Классификатор не обучен.")
        return self.classifier.predict(histograms)

    def predict(self, image):
        # Один снимок: дескрипторы → BoW → метка. [None,:] добавляет ось batch.
        h = self.compute_histogram(self.extractor.detect_and_compute(image))
        label = str(self.predict_histograms(h[None, :])[0])
        return self.class_names[label], h

    def save_model(self, path):
        # Сохраняем только необходимые для воспроизведения параметры;
        # объект CNN не сериализуем: известны архитектура, слой и ImageNet-веса.
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": 1, "extractor": self.extractor.name,
                     "params": self.extractor.get_params(), "k": self.vocab_size,
                     "name": self.classifier_name, "pca": self.pca, "seed": self.seed,
                     "mean": self.mean, "components": self.components,
                     "vocabulary": self.vocabulary, "classifier": self.classifier,
                     "class_names": self.class_names}, path, compress=3)
        logger.info("Модель: %s", path)

    @classmethod
    def load_model(cls, path, device="auto"):
        # joblib может исполнять код: загружаем только свои доверенные модели.
        state = joblib.load(path)
        if state.get("version") != 1:
            raise ValueError("Несовместимая модель; обучите её в этом проекте.")
        params = state["params"].copy()
        if state["extractor"] not in ("sift", "orb"):
            params["device"] = device
        extractor = FeatureExtractor.create(state["extractor"], **params)
        model = cls(extractor, state["k"], state["name"], state["pca"], state["seed"])
        for key in ("mean", "components", "vocabulary", "classifier", "class_names"):
            setattr(model, key, state[key])
        return model
