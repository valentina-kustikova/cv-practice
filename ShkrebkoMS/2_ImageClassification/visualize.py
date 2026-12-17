"""Визуализация BoW-гистограмм."""
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np

def _draw_bars(ax, histogram):
    ax.bar(np.arange(len(histogram)), histogram, width=1.0)
    ax.set_xlim(-0.5, len(histogram) - 0.5)
    ax.set_xlabel("Номер визуального слова")
    ax.set_ylabel("Доля дескрипторов")


def _finish(fig, save_path: Optional[str], show: bool) -> None:
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_histogram(histogram: np.ndarray, title: str = "BoW-гистограмма",
                   save_path: Optional[str] = None, show: bool = True) -> None:
    """Рисует BoW-гистограмму с возможностью сохранения."""
    fig, ax = plt.subplots(figsize=(10, 4))
    _draw_bars(ax, histogram)
    ax.set_title(title)
    _finish(fig, save_path, show)


def visualize_image_with_histogram(image: np.ndarray, histogram: np.ndarray, label: str = "",
                                   save_path: Optional[str] = None, show: bool = True) -> None:
    """Слева изображение с предсказанным классом, справа его BoW-гистограмма."""
    fig, (ax_img, ax_hist) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1, 1.4]})
    ax_img.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax_img.set_title(f"Предсказанный класс: {label}" if label else "Изображение")
    ax_img.axis("off")
    _draw_bars(ax_hist, histogram)
    used = int(np.count_nonzero(histogram))
    ax_hist.set_title(f"BoW-гистограмма: встретилось {used} из {len(histogram)} слов")
    _finish(fig, save_path, show)
