"""Словарь K-средних, гистограммы и простой классификатор."""
from pathlib import Path
import logging

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from data import read_image
from features import FeatureExtractor


class BagOfWords:
    def __init__(self, method="sift", words=256, classifier="svm", nfeatures=500,
                 normalization="hellinger", kernel="linear", svm_c=1.0):
        self.method = method
        self.words = words
        self.nfeatures = nfeatures
        self.normalization = normalization
        self.kernel = kernel
        self.svm_c = svm_c
        self.extractor = FeatureExtractor.create(method, nfeatures)
        self.dictionary = MiniBatchKMeans(n_clusters=words, random_state=42,
                                         batch_size=1024, n_init=3)
        self.classifier = (SVC(kernel=kernel, C=svm_c, gamma="scale", class_weight="balanced")
                           if classifier == "svm" else
                           RandomForestClassifier(n_estimators=100, random_state=42,
                                                  class_weight="balanced"))

    def histogram(self, descriptors):
        if len(descriptors) == 0:
            return np.zeros(self.words, dtype=np.float32)
        nearest = self.dictionary.predict(descriptors)
        counts = np.bincount(nearest, minlength=self.words).astype(np.float32)
        return counts / counts.sum()

    def image_histogram(self, image):
        return self.histogram(self.extractor.detect_and_compute(image))

    def classifier_features(self, histograms):
        # Корень уменьшает влияние часто повторяющихся деталей, например окон.
        # Для графика остаются исходные частоты с суммой 1.
        if self.normalization == "hellinger":
            return np.sqrt(histograms)
        if self.normalization == "l2":
            return normalize(histograms)
        return histograms

    def fit(self, paths, labels):
        if len(set(labels)) < 2:
            raise ValueError("Для обучения нужны хотя бы два класса")
        rng = np.random.default_rng(42)
        samples = []
        image_descriptors = []
        # Ограничиваем объём данных для словаря. Каждый снимок даёт свою часть.
        per_image = max(1, min(200, 50000 // len(paths)))
        for index, path in enumerate(paths):
            descriptors = self.extractor.detect_and_compute(read_image(path))
            image_descriptors.append(descriptors)
            if len(descriptors):
                selected = rng.choice(len(descriptors), min(per_image, len(descriptors)), replace=False)
                samples.append(descriptors[selected])
            else:
                logging.warning("Нет ключевых точек: %s", path)
            if (index + 1) % 50 == 0:
                logging.info("Дескрипторы: %d / %d", index + 1, len(paths))
        if not samples:
            raise ValueError("На обучающих изображениях не найдены признаки")
        samples = np.vstack(samples)
        if len(samples) > 50000:
            samples = samples[rng.choice(len(samples), 50000, replace=False)]
        if len(samples) < self.words:
            raise ValueError(f"Дескрипторов {len(samples)}, слов {self.words}. Уменьшите --words")
        logging.info("Обучение словаря: %d дескрипторов", len(samples))
        self.dictionary.fit(samples)
        histograms = np.array([self.histogram(values) for values in image_descriptors])
        self.classifier.fit(self.classifier_features(histograms), labels)

    def predict(self, image):
        histogram = self.image_histogram(image)
        label = self.classifier.predict(self.classifier_features(histogram.reshape(1, -1)))[0]
        return label, histogram

    def save_model(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Веса CNN не дублируем: сохраняются метод, словарь и классификатор.
        joblib.dump({"format_version": 2, "method": self.method, "words": self.words,
                     "normalization": self.normalization, "kernel": self.kernel, "svm_c": self.svm_c,
                     "nfeatures": self.nfeatures, "dictionary": self.dictionary,
                     "classifier": self.classifier}, path)

    @classmethod
    def load_model(cls, path):
        data = joblib.load(path)
        model = cls(data["method"], data["words"], nfeatures=data["nfeatures"],
                    normalization=data.get("normalization", "l1"),
                    kernel=data.get("kernel", "linear"), svm_c=data.get("svm_c", 1.0))
        model.dictionary = data["dictionary"]
        model.classifier = data["classifier"]
        return model
