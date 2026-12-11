"""Мешок визуальных слов: словарь, гистограммы и классификатор."""

import logging

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from features import FEATURE_NAMES


class BagOfWords:
    def __init__(self, feature, words, classifier): # Создаём объекты K-средних и классификатора, пока без обучения
        self.feature = feature # каким методом получены признаки
        self.vocabulary = MiniBatchKMeans(n_clusters=words, n_init=3, random_state=42) # Настраиваем K-средних (задаем ему параметры, но без данных)
        if classifier == "svm":
            self.classifier = SVC(C=10, class_weight="balanced")
        else:
            self.classifier = RandomForestClassifier(
                n_estimators=150, class_weight="balanced", random_state=42
            )

    def build_vocabulary(self, descriptors): # собираем признаки со всех фото и строим словарь
        random = np.random.default_rng(42)
        selected = []
        for rows in descriptors: # перебираем фото
            if len(rows):
                indices = random.choice(len(rows), size=min(40, len(rows)), replace=False) # Случайно выбираем номера до 40 строк с признаками, без повторов
                selected.append(rows[indices])
        total = sum(len(rows) for rows in selected)
        if total < self.vocabulary.n_clusters:
            raise ValueError(f"Для словаря доступно {total} признаков. Уменьшите --words или добавьте фото с деталями.")

        with threadpool_limits(limits=4):
            self.vocabulary.fit(np.vstack(selected)) # построение словаря (соединяем выбранные строки в одну таблицу и группируем похожие)

    def histogram(self, descriptors): # строим гистограмму (берем описание деталей одного фото и возвращаем долю деталей каждого типа)
        size = self.vocabulary.n_clusters
        if not len(descriptors):
            return np.zeros(size, dtype=np.float32)
        word_ids = self.vocabulary.predict(descriptors) # Для каждого признака находим номер ближайшего центра группы
        counts = np.bincount(word_ids, minlength=size) # считаем сколько раз встретился каждый номер
        return counts.astype(np.float32) / len(word_ids) # переводим в доли

    def fit(self, descriptors, labels): # Обучаем модель по таблицам признаков и списку правильных ответов
        if len(set(labels)) < 2:
            raise ValueError("Для обучения нужны фотографии хотя бы двух классов.")
        logging.info("Строим словарь из %d визуальных слов.", self.vocabulary.n_clusters)
        self.build_vocabulary(descriptors)
        logging.info("Строим гистограммы и обучаем классификатор.")
        with threadpool_limits(limits=4):
            histograms = [self.histogram(rows) for rows in descriptors]
            self.classifier.fit(np.sqrt(histograms), labels)

    def predict(self, histograms): # Предсказываем класс каждого фото по его гистограмме
        return self.classifier.predict(np.sqrt(histograms))

    def save_model(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(feature=self.feature, vocabulary=self.vocabulary,
                         classifier=self.classifier), path)

    @classmethod
    def load_model(cls, path):
        saved = joblib.load(path)
        if saved["feature"] not in FEATURE_NAMES or saved.get("spatial", False):
            raise ValueError("Эта модель от старого эксперимента. Выберите актуальный файл или запустите train.")
        model = cls(saved["feature"], saved["vocabulary"].n_clusters, "svm")
        model.vocabulary = saved["vocabulary"]
        model.classifier = saved["classifier"]
        return model