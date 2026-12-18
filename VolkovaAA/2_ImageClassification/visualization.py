import os
import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_histogram(histogram, save_path=None, title='BoW Histogram'):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(np.arange(len(histogram)), histogram, width=0.8)
    ax.set_title(title)
    ax.set_xlabel('Visual Word Index')
    ax.set_ylabel('Normalized Frequency')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

    if save_path:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        fig.savefig(save_path, dpi=150)

    plt.close(fig)


def visualize_image_with_histogram(image, histogram, predicted_label, save_path=None):
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].imshow(rgb_image)
    axes[0].set_title(f'Predicted: {predicted_label}')
    axes[0].axis('off')

    axes[1].bar(np.arange(len(histogram)), histogram, width=0.8)
    axes[1].set_title('Normalized BoW Histogram')
    axes[1].set_xlabel('Visual Word Index')
    axes[1].set_ylabel('Frequency')
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()

    if save_path:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        fig.savefig(save_path, dpi=150)

    plt.close(fig)