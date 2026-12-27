"""BoW-гистограмма и фото с предсказанным классом."""

from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


def draw_histogram(ax, histogram):
    # Абсцисса — индекс слова (не класса), ордината — доля дескрипторов.
    ax.bar(np.arange(len(histogram)), histogram, width=1.0, color="#8c9da6")
    # Выделяем 5 наиболее частых ненулевых слов, чтобы видеть структуру фото.
    for color, i in zip(plt.get_cmap("tab10").colors, np.argsort(histogram)[::-1][:5]):
        if histogram[i] > 0:
            ax.bar(i, histogram[i], width=1.0, color=color, label=f"Слово {i}")
    if histogram.any():
        ax.legend(fontsize=8)
    ax.set(xlabel="Номер визуального слова", ylabel="Доля дескрипторов",
           xlim=(-0.5, len(histogram)-0.5))
    ax.set_title(f"BoW: {np.count_nonzero(histogram)} из {len(histogram)} слов")


def finish(fig, path, show):
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)  # Освобождаем память после сохранения/закрытия окна.


def plot_histogram(histogram, path=None, show=False):
    fig, ax = plt.subplots(figsize=(10, 4))
    draw_histogram(ax, histogram)
    finish(fig, path, show)


def visualize_image_with_histogram(image, histogram, label, path=None, show=True):
    fig, (photo, graph) = plt.subplots(1, 2, figsize=(14, 5))
    # Matplotlib ожидает RGB, поэтому меняем порядок каналов OpenCV.
    photo.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    photo.set_title(f"Класс: {label}", fontsize=10)
    photo.axis("off")
    draw_histogram(graph, histogram)
    finish(fig, path, show)
