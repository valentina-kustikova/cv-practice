import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans, Birch
from sklearn_extra.cluster import KMedoids
from sklearn.svm import LinearSVC
import pickle

class BagOfWords():
    def __init__(self, extractor, cluster_method='kmeans', n_clusters=100):
        self.kmeans = None
        self.classifier = None
        self.cluster_method = cluster_method
        self.n_clusters = n_clusters
        self.extractor = extractor
    def save_model(self, path):
        data = {
            'kmeans': self.kmeans,
            'classifier': self.classifier,
            'n_clusters': self.n_clusters
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
    def load_model(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.kmeans = data['kmeans']
        self.classifier = data['classifier']
        self.n_clusters = data['n_clusters']
    def build_histogram(self, img):
        descriptors = self.extractor.detect_and_compute(img)
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(self.n_clusters)
        else:
            descriptors = self.kmeans.predict(descriptors)
            histograms = np.bincount(descriptors, minlength=self.n_clusters)
            if histograms.sum() > 0:
                histograms = histograms / histograms.sum()
            return histograms
    def train(self, images, labels):
        if len(images) == 0:
            raise ValueError("Изображения не найдены")
        desc_list = []
        for img in images:
            desc_list.append(self.extractor.detect_and_compute(img))
        if self.cluster_method == 'birch':
            self.kmeans = Birch(n_clusters=self.n_clusters)
        elif self.cluster_method == 'kmedoids':
            self.kmeans = KMedoids(n_clusters=self.n_clusters, random_state=42, method='alternate')
        elif self.cluster_method == 'minibatch':
            self.kmeans = MiniBatchKMeans(n_clusters=self.n_clusters, random_state=42, batch_size=1024)
        else:
            self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        self.kmeans.fit(np.vstack(desc_list))
        histograms = []
        for img in images:
            histograms.append(self.build_histogram(img))
        X = np.vstack(histograms)
        self.classifier = LinearSVC(C=1.0, random_state=42, max_iter=5000)
        self.classifier.fit(X, labels)

    def predict(self, image):
        histograms = self.build_histogram(image).reshape(1, -1)
        return self.classifier.predict(histograms)[0]