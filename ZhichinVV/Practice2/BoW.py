import logging
import matplotlib.pyplot as plt
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

logger = logging.getLogger(__name__)

class BagOfWords():
    def __init__(self, k):
        self.k = k
        self.kmeans = None
        self.clf = None
        self.class_names = None
        self.extractor = None

    def build_vocabulary(self, des_list):
        valid = [d for d in des_list if d is not None and len(d) > 0]
        if not valid:
            raise ValueError('No descriptors found in the training images')
        des_stack = np.vstack(valid).astype(np.float32)
        logger.info('Clustering %d descriptors into %d visual words...', len(des_stack), self.k)
        self.kmeans = MiniBatchKMeans(n_clusters=self.k, batch_size=1024, random_state=42)
        self.kmeans.fit(des_stack)

    def histogram(self, des):
        if des is None or len(des) == 0:
            return np.zeros(self.k, dtype=np.float32)
        des = np.asarray(des, dtype=np.float32)
        if des.ndim == 1:
            des = des[np.newaxis, :]
        hist = np.bincount(self.kmeans.predict(des),
                            minlength=self.k).astype(np.float32)

        total = hist.sum()
        if total > 0:
            hist /= total

        return hist

    def fit(self, des_list, labels, class_names, extractor):
        self.class_names = class_names
        self.extractor = extractor
        self.build_vocabulary(des_list)

        logger.info('Building histograms for %d images...', len(des_list))
        X = np.array([self.histogram(d) for d in des_list])
        
        logger.info('Training LinearSVC on %s features...', X.shape)
        self.clf = LinearSVC(random_state=42, max_iter=5000, dual="auto")
        self.clf.fit(X, labels)
        logger.info('Training done.')
        
    def predict(self, des):
        if des is None:
            raise ValueError('Descriptors not found')
        hist = self.histogram(des)
        pred = self.clf.predict(hist[np.newaxis, :])[0]

        return hist, pred

    def visual_hist(self, hist, class_name, path):
        plt.figure(figsize=(10, 4))
        plt.bar(range(len(hist)), hist)
        plt.title(f'BoW histogram, predicted: {class_name}')
        plt.xlabel('Visual word index')
        plt.ylabel('Normalized frequency')
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

class NeuralFeatureClassifier():
    def __init__(self, C=0.001):
        self.C = C
        self.scaler = None
        self.clf = None
        self.class_names = None
        self.extractor = None

    def fit(self, feats, labels, class_names, extractor):
        self.class_names = class_names
        self.extractor = extractor

        X = np.asarray(feats, dtype=np.float32)
        self.scaler = StandardScaler().fit(X)

        logger.info('Training LinearSVC (C=%g) on %s features...', self.C, X.shape)
        self.clf = LinearSVC(C=self.C, random_state=42, max_iter=5000, dual='auto')
        self.clf.fit(self.scaler.transform(X), labels)
        logger.info('Training done.')

    def predict(self, feat):
        if feat is None:
            raise ValueError('Features not found')
        x = np.asarray(feat, dtype=np.float32).reshape(1, -1)
        pred = self.clf.predict(self.scaler.transform(x))[0]
        return x[0], pred

    def visual_hist(self, feat, class_name, path):
        #AlexNet has no BoW histogram, so plot the per-class SVM scores instead
        x = self.scaler.transform(np.asarray(feat, dtype=np.float32).reshape(1, -1))
        scores = self.clf.decision_function(x)[0]
        plt.bar(range(len(scores)), scores)
        plt.axhline(0, color='gray', linewidth=0.8)
        plt.title(f'AlexNet SVM scores, predicted: {class_name}')
        plt.xlabel('Class index')
        plt.ylabel('Decision score')
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()

def save_model(bow, path):
    joblib.dump(bow, path)

def load_model(path) -> "BagOfWords":
    return joblib.load(path)




