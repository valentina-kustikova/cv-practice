"""Мешок визуальных слов: словарь, гистограммы и классификатор."""

import logging

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import pairwise_distances_argmin
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from features import FEATURE_NAMES


class BagOfWords:
    def __init__(self, feature, words, classifier, layer=None):
        self.feature = feature # способ извелечения признаков
        self.layer = layer # слой нейросети (None = слой по умолчанию)
        self.words = words # кол-во визуальных слов в словаре
        self.vocabulary = None  # После обучения здесь будет таблица центров
        if classifier == "svm": # метод опорных векторов
            self.classifier = SVC(C=10, class_weight="balanced") # штраф за ошибку и веса для каждого ккласса (чем реже тем больше)
        else:
            self.classifier = RandomForestClassifier(
                n_estimators=150, class_weight="balanced", random_state=42
            ) # кол-во деревьев, веса для каждого клаасса, фиксирует генератор случ. чисел

    def build_vocabulary(self, descriptors): # построение словаря визуальных слов
        tables = [rows for rows in descriptors if len(rows)] # берем только непустые таблицы признаков
        total = sum(len(rows) for rows in tables) # считаем сколько всего признаков в таблицах
        if total < self.words: # если признаков меньше чем слов в словаре, то не получится построить словарь
            raise ValueError(f"Для словаря доступно {total} признаков. Уменьшите --words или добавьте фото с деталями.")

        all_descriptors = np.concatenate(tables, axis=0) # конкатенируем все таблицы признаков в одну таблицу
        logging.info("Дескрипторов для K-средних: %d; длина одного: %d.", *all_descriptors.shape)
        kmeans = KMeans(n_clusters=self.words, n_init=1, random_state=42) # кол-во слов в словаре, одна инициализация
        with threadpool_limits(limits=4):
            kmeans.fit(all_descriptors) # строим словарь визуальных слов (центры от каждой группы похожих дескрипторов)
        if len(np.unique(kmeans.labels_)) != self.words:
            raise ValueError("Не получилось заполнить все группы. Уменьшите --words или добавьте разные фото.")
        self.vocabulary = kmeans.cluster_centers_ # таблица центров кластеров 

    def histogram(self, descriptors): # строим гистограмму (берем описание деталей одного фото и возвращаем долю деталей каждого типа)
        if self.vocabulary is None:
            raise ValueError("Словарь ещё не построен. Сначала обучите или загрузите модель.")
        size = len(self.vocabulary)
        if not len(descriptors):
            return np.zeros(size, dtype=np.float32)
        word_ids = pairwise_distances_argmin(descriptors, self.vocabulary) # номер ближайшего слова словаря для дескрипторра
        counts = np.bincount(word_ids, minlength=size) # считаем сколько раз встретился каждый номер
        return counts.astype(np.float32) / len(word_ids) # переводим в доли

    def fit(self, descriptors, labels): # Обучаем модель, дескрипторы, имена классов
        if len(set(labels)) < 2:
            raise ValueError("Для обучения нужны фотографии хотя бы двух классов.")
        logging.info("Строим словарь из %d визуальных слов.", self.words)
        self.build_vocabulary(descriptors) # строим словарь
        logging.info("Строим гистограммы и обучаем классификатор.")
        with threadpool_limits(limits=4):
            histograms = [self.histogram(rows) for rows in descriptors]
            self.classifier.fit(np.sqrt(histograms), labels)

    def predict(self, histograms): # Предсказываем класс каждого фото по его гистограмме
        return self.classifier.predict(np.sqrt(histograms))

    def save_model(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(feature=self.feature, layer=self.layer, vocabulary=self.vocabulary,
                         classifier=self.classifier), path)

    @classmethod
    def load_model(cls, path):
        saved = joblib.load(path)
        vocabulary = saved["vocabulary"]
        if saved["feature"] not in FEATURE_NAMES or not isinstance(vocabulary, np.ndarray):
            raise ValueError("Файл модели от предыдущей версии. Обучите модель заново командой train.")
        model = cls(saved["feature"], len(vocabulary), "svm", saved.get("layer"))
        model.vocabulary = vocabulary
        model.classifier = saved["classifier"]
        return model
