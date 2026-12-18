import os
import pickle
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


class BagOfWords:
    def __init__(self, n_clusters=100, classifier_type='svm', random_state=42):
        self.n_clusters = n_clusters
        self.classifier_type = classifier_type.lower()
        self.random_state = random_state
        self.kmeans = None
        self.tfidf = TfidfTransformer(norm='l2', sublinear_tf=True)
        self.classifier = self._create_classifier()
        self.class_names = []
        self.extractor_name = None
        self.layer_name = None

    def _create_classifier(self):
        if self.classifier_type == 'svm':
            return SVC(kernel='rbf', C=10.0, probability=True, random_state=self.random_state)
        elif self.classifier_type == 'knn':
            return KNeighborsClassifier(n_neighbors=5, metric='cosine')
        elif self.classifier_type == 'rf':
            return RandomForestClassifier(n_estimators=200, random_state=self.random_state)
        else:
            raise ValueError(f"Unsupported classifier type: '{self.classifier_type}'. Choose from 'svm', 'knn', 'rf'.")

    @staticmethod
    def _l2_normalize(descriptors):
        norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
        return descriptors / np.maximum(norms, 1e-8)

    def build_vocabulary(self, descriptors_list):
        valid_descriptors = [
            self._l2_normalize(d) for d in descriptors_list if d is not None and len(d) > 0
        ]
        if not valid_descriptors:
            raise ValueError("Error: no valid descriptors extracted from training images.")

        all_descriptors = np.vstack(valid_descriptors)
        self.kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            batch_size=2048,
            n_init=10
        )
        self.kmeans.fit(all_descriptors)

    def compute_raw_histogram(self, descriptors):
        if self.kmeans is None:
            raise RuntimeError("Error: vocabulary has not been built yet.")

        if descriptors is None or len(descriptors) == 0:
            return np.zeros(self.n_clusters, dtype=np.float32)

        norm_desc = self._l2_normalize(descriptors)
        words = self.kmeans.predict(norm_desc)
        counts = np.bincount(words, minlength=self.n_clusters).astype(np.float32)
        return counts

    def compute_histogram(self, descriptors):
        raw = self.compute_raw_histogram(descriptors).reshape(1, -1)
        return self.tfidf.transform(raw).toarray()[0]

    def fit(self, descriptors_list, labels, class_names, extractor_name, layer_name=None):
        self.class_names = list(class_names)
        self.extractor_name = extractor_name
        self.layer_name = layer_name

        self.build_vocabulary(descriptors_list)
        raw_histograms = np.array([self.compute_raw_histogram(desc) for desc in descriptors_list])
        histograms = self.tfidf.fit_transform(raw_histograms).toarray()
        self.classifier.fit(histograms, labels)

    def predict(self, descriptors):
        histogram = self.compute_histogram(descriptors)
        pred_idx = int(self.classifier.predict([histogram])[0])
        pred_label = self.class_names[pred_idx] if self.class_names else str(pred_idx)
        return pred_idx, pred_label, histogram

    def save_model(self, model_path):
        os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load_model(model_path):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Error: model file '{model_path}' not found.")
        with open(model_path, 'rb') as f:
            return pickle.load(f)