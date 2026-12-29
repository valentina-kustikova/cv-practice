import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

class BagOfWords:
    def __init__(self, feature_extractor, n_clusters: int = 50, classifier_type: str = "svm"):
        self.feature_extractor = feature_extractor
        self.n_clusters = n_clusters
        self.classifier_type = classifier_type.lower()
        self.kmeans: KMeans | None = None
        self.classifier = None

    def build_vocabulary(self, descriptors_list: list[np.ndarray]):
        valid_descriptors = [
            desc for desc in descriptors_list
            if desc is not None and len(desc)>0
        ]
        if not valid_descriptors:
            raise ValueError("нет валидных дескрипторов для построения словаря")
        all_descriptors = np.vstack(valid_descriptors)
        self.kmeans = KMeans(n_clusters = self.n_clusters, random_state=42, n_init=10)
        self.kmeans.fit(all_descriptors)

    def compute_histogram(self, descriptors: np.ndarray):
        if self.kmeans is None:
            raise RuntimeError("словарь визуальных слов еще не построен")
        hist = np.zeros(self.n_clusters, dtype=np.float32)
        if descriptors is None or len(descriptors) == 0:
            return hist
        clusters = self.kmeans.predict(descriptors)
        for i_cl in clusters:
            hist[i_cl]+=1.0
        total = hist.sum()
        if total > 0:
            hist/= total
        return hist
    
    def train_classifier(self, descriptors_list: list[np.ndarray], answers):
        if self.kmeans is None:
            raise RuntimeError("словарь визуальных слов еще не построен")
        histograms = [self.compute_histogram(desc) for desc in descriptors_list]
        X = np.vstack(histograms)
        y = np.asarray(answers)
        if self.classifier_type == "svm":
            self.classifier = SVC(kernel = "linear", probability = True, random_state=42)
        elif self.classifier_type == "logistic":
            self.classifier = LogisticRegression(max_iter=1000, random_state=42)
        else:
            raise ValueError(f"неизвестныйй тип классификатора: {self.classifier_type}")
        self.classifier.fit(X, y)
    
    def predict(self, descriptors: np.ndarray):
        if self.kmeans is None:
            raise RuntimeError("словарь визуальных слов еще не построен")
        if self.classifier is None:
            raise RuntimeError("классификатор еще не обучен")
        hist = self.compute_histogram(descriptors)
        X = hist.reshape(1, -1)
        return self.classifier.predict(X)[0]
    
    def save_model(self, filepath: str):
        state = {
            "n_clusters": self.n_clusters,
            "classifier_type": self.classifier_type,
            "kmeans": self.kmeans,
            "classifier": self.classifier,
        }
        with open(filepath, "wb") as f:
            pickle.dump(state, f)


    def load_model(self, filepath: str):
        with open(filepath, "rb") as f:
            state = pickle.load(f)
        self.n_clusters = state["n_clusters"]
        self.classifier_type = state["classifier_type"]
        self.kmeans = state["kmeans"]
        self.classifier = state["classifier"]

def plot_histogram(histogram: np.ndarray, title:str = "bow histogram", save_path: str | None = None):
    hist = np.asarray(histogram)
    indexes = np.asarray(len(hist))
    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar(indexes, hist, width=0.8)
    ax.set_title(title)
    ax.set_xlabel("visual word index")
    ax.set_ylabel("normalized frequency")
    ax.grid(axis="y", linestyle="--", alpha = 0.4)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)

def visualize_image_with_histogram(image: np.ndarray, histogram: np.ndarray, title: str, save_path: str):
    hist = np.asarray(histogram)
    indexes = np.asarray(len(hist))
    fig,(ax_img, ax_hist) = plt.subplots(1,2,figsize(11,4))
    ax_hist.bar(indexes, hist, width=0.8)
    ax_hist.set_title(title)
    ax_hist.set_xlabel("visual word index")
    ax_hist.set_ylabel("normalized frequency")
    ax_hist.grid(axis="y", linestyle="--", alpha = 0.4)
    if image is not None:
        if image.ndim == 3 and image.shape[2] == 3:
            ax_img.imshow(image[:,:,::-1])
        else:
            ax_img.imshow(image, cmap="gray")
    ax_img.set_title("image")
    ax_img.axis("off")
    fig.tight_layout()
    if title is not None:
        fig.suptitle(title)
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)
