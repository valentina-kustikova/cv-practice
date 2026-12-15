import logging

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC

from extractors import FeatureExtractor

logger = logging.getLogger(__name__)


def _hellinger_transform():
    """Поэлементный квадратный корень из L1-гистограммы (ядро Хеллингера)."""
    return FunctionTransformer(np.sqrt)


def build_classifier(name: str, seed: int):
    """Создаёт пайплайн классификатора scikit-learn по имени."""
    if name == 'linear_svm':
        return make_pipeline(
            _hellinger_transform(),
            StandardScaler(),
            LinearSVC(C=0.01, max_iter=5000, random_state=seed),
        )
    if name == 'logreg':
        # В scikit-learn >= 1.10 параметр C заменён на alpha = 1 / C
        if 'alpha' in LogisticRegression().get_params():
            logreg = LogisticRegression(alpha=10.0, max_iter=3000, random_state=seed)
        else:
            logreg = LogisticRegression(C=0.1, max_iter=3000, random_state=seed)
        return make_pipeline(_hellinger_transform(), StandardScaler(), logreg)
    if name == 'svm':
        return make_pipeline(
            _hellinger_transform(),
            StandardScaler(),
            SVC(kernel='rbf', C=10.0, gamma='scale', random_state=seed),
        )
    if name == 'rf':
        return RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
    if name == 'knn':
        return make_pipeline(
            _hellinger_transform(),
            KNeighborsClassifier(n_neighbors=7, weights='distance'),
        )
    raise ValueError(f'Неизвестный классификатор "{name}". Доступны: {", ".join(CLASSIFIERS)}')


CLASSIFIERS = ('linear_svm', 'logreg', 'svm', 'rf', 'knn')


class BagOfWords:
    """Классификатор изображений на основе модели мешка визуальных слов (Bag-of-Words)."""

    def __init__(
        self,
        extractor: FeatureExtractor,
        vocab_size: int = 1000,
        classifier: str = 'linear_svm',
        pca_dim: int | None = None,
        use_tfidf: bool = False,
        seed: int = 42,
    ):
        if vocab_size < 2:
            raise ValueError('Размер словаря (vocab_size) должен быть не меньше 2')
        if classifier not in CLASSIFIERS:
            raise ValueError(f'Неизвестный классификатор "{classifier}". Доступны: {", ".join(CLASSIFIERS)}')

        self.extractor = extractor
        self.vocab_size = vocab_size
        self.classifier_name = classifier
        self.pca_dim = pca_dim
        self.use_tfidf = use_tfidf
        self.seed = seed

        self.vocabulary: np.ndarray | None = None
        self.pca_mean: np.ndarray | None = None
        self.pca_vectors: np.ndarray | None = None
        self.idf_weights: np.ndarray | None = None
        self.classifier = None
        self.class_names: list[str] | None = None

    def project_descriptors(self, descriptors: np.ndarray) -> np.ndarray:
        """Проецирует дескрипторы на главные компоненты, если PCA включён."""
        if self.pca_vectors is None or len(descriptors) == 0:
            return descriptors
        return cv2.PCAProject(descriptors, self.pca_mean, self.pca_vectors)

    def build_vocabulary(self, descriptors: np.ndarray) -> None:
        """Строит визуальный словарь из vocab_size слов методом K-means."""
        data = np.ascontiguousarray(descriptors, dtype=np.float32)
        if len(data) < self.vocab_size:
            raise ValueError(
                f'Число дескрипторов ({len(data)}) меньше размера словаря ({self.vocab_size})'
            )

        if self.pca_dim and self.pca_dim < data.shape[1]:
            orig_dim = data.shape[1]
            self.pca_mean, self.pca_vectors, _ = cv2.PCACompute2(
                data, mean=None, maxComponents=self.pca_dim
            )
            data = self.project_descriptors(data)
            logger.info('PCA: снижение размерности дескрипторов %d -> %d', orig_dim, self.pca_dim)

        logger.info(
            'Построение словаря K-means: %d дескрипторов размерности %d, K = %d',
            data.shape[0],
            data.shape[1],
            self.vocab_size,
        )
        cv2.setRNGSeed(self.seed)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
        _, _, centers = cv2.kmeans(
            data,
            self.vocab_size,
            None,
            criteria,
            attempts=3,
            flags=cv2.KMEANS_PP_CENTERS,
        )
        self.vocabulary = centers.astype(np.float32)

    def quantize(self, descriptors: np.ndarray) -> np.ndarray:
        """Сопоставляет каждому дескриптору индекс ближайшего визуального слова.

        Использует матричное разложение ||x - c||^2 = ||x||^2 - 2 x*c^T + ||c||^2,
        где слагаемое ||x||^2 не влияет на argmin по центрам c.
        """
        if self.vocabulary is None:
            raise RuntimeError('Визуальный словарь ещё не построен')
        if len(descriptors) == 0:
            return np.empty(0, dtype=np.int64)

        proj = self.project_descriptors(np.asarray(descriptors, dtype=np.float32))
        vocab_sq = np.sum(self.vocabulary ** 2, axis=1)
        distances = vocab_sq - 2.0 * (proj @ self.vocabulary.T)
        return np.argmin(distances, axis=1)

    def compute_histogram(self, descriptors: np.ndarray) -> np.ndarray:
        """Вычисляет L1-нормированную BoW-гистограмму по дескрипторам изображения."""
        words = self.quantize(descriptors)
        counts = np.bincount(words, minlength=self.vocab_size).astype(np.float32)
        total = counts.sum()
        return counts / total if total > 0 else counts

    def _apply_tfidf(self, histograms: np.ndarray) -> np.ndarray:
        if not self.use_tfidf or self.idf_weights is None:
            return histograms
        weighted = histograms * self.idf_weights
        row_sums = weighted.sum(axis=1, keepdims=True)
        return np.divide(weighted, row_sums, out=np.zeros_like(weighted), where=row_sums > 0)

    def train(self, histograms: np.ndarray, labels: np.ndarray, class_names: list[str]) -> None:
        """Обучает выбранный классификатор на матрице BoW-гистограмм."""
        self.class_names = list(class_names)
        if self.use_tfidf:
            n_docs = len(histograms)
            doc_freq = np.count_nonzero(histograms > 0, axis=0)
            self.idf_weights = np.log((n_docs + 1.0) / (doc_freq + 1.0)).astype(np.float32) + 1.0
        else:
            self.idf_weights = None

        features = self._apply_tfidf(histograms)
        self.classifier = build_classifier(self.classifier_name, self.seed)
        logger.info(
            'Обучение классификатора "%s" на %d гистограммах (K = %d, TF-IDF = %s)',
            self.classifier_name,
            len(features),
            self.vocab_size,
            self.use_tfidf,
        )
        self.classifier.fit(features, labels)

    def predict_histograms(self, histograms: np.ndarray) -> np.ndarray:
        """Предсказывает индексы классов для матрицы BoW-гистограмм."""
        if self.classifier is None:
            raise RuntimeError('Классификатор не обучен')
        features = self._apply_tfidf(histograms)
        return self.classifier.predict(features)

    def predict(self, image: np.ndarray) -> tuple[str, np.ndarray]:
        """Классифицирует одно изображение. Возвращает (имя_класса, BoW-гистограмма)."""
        descriptors = self.extractor.detect_and_compute(image)
        histogram = self.compute_histogram(descriptors)
        class_idx = int(self.predict_histograms(histogram[None, :])[0])
        return self.class_names[class_idx], histogram

    def save_model(self, path: str) -> None:
        """Сохраняет обученную модель BoW в файл joblib."""
        payload = {
            'extractor_name': self.extractor.name,
            'extractor_params': self.extractor.get_params(),
            'vocab_size': self.vocab_size,
            'classifier_name': self.classifier_name,
            'pca_dim': self.pca_dim,
            'use_tfidf': self.use_tfidf,
            'seed': self.seed,
            'vocabulary': self.vocabulary,
            'pca_mean': self.pca_mean,
            'pca_vectors': self.pca_vectors,
            'idf_weights': self.idf_weights,
            'classifier': self.classifier,
            'class_names': self.class_names,
        }
        joblib.dump(payload, path, compress=3)
        logger.info('Модель сохранена: %s', path)

    @staticmethod
    def load_model(path: str) -> 'BagOfWords':
        """Загружает сохранённую модель и воссоздаёт экстрактор через фабричный метод."""
        state = joblib.load(path)
        extractor = FeatureExtractor.create(state['extractor_name'], **state['extractor_params'])
        model = BagOfWords(
            extractor=extractor,
            vocab_size=state['vocab_size'],
            classifier=state['classifier_name'],
            pca_dim=state['pca_dim'],
            use_tfidf=state.get('use_tfidf', False),
            seed=state['seed'],
        )
        model.vocabulary = state['vocabulary']
        model.pca_mean = state['pca_mean']
        model.pca_vectors = state['pca_vectors']
        model.idf_weights = state.get('idf_weights')
        model.classifier = state['classifier']
        model.class_names = state['class_names']
        logger.info(
            'Модель загружена: %s (экстрактор=%s, K=%d, классификатор=%s)',
            path,
            extractor.name,
            model.vocab_size,
            model.classifier_name,
        )
        return model
