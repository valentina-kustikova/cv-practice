import cv2
import matplotlib.pyplot as plt
import numpy as np

TOP_K_WORDS = 5
HIGHLIGHT_COLORS = plt.get_cmap('tab10').colors
BASE_BAR_COLOR = '#8d99ae'


def _get_top_words(histogram: np.ndarray, top_k: int = TOP_K_WORDS) -> list[int]:
    order = np.argsort(histogram)[::-1][:top_k]
    return [int(idx) for idx in order if histogram[idx] > 0]


def _render_histogram_bars(ax, histogram: np.ndarray) -> None:
    indices = np.arange(len(histogram))
    ax.bar(indices, histogram, width=1.0, color=BASE_BAR_COLOR)
    for color, word_idx in zip(HIGHLIGHT_COLORS, _get_top_words(histogram)):
        ax.bar(
            word_idx,
            histogram[word_idx],
            width=1.0,
            color=color,
            label=f'слово #{word_idx} ({histogram[word_idx]:.3f})',
        )
    if np.any(histogram > 0):
        ax.legend(loc='upper right', fontsize=8, framealpha=0.85)
    ax.set_xlim(-0.5, len(histogram) - 0.5)
    ax.set_xlabel('Индекс визуального слова')
    ax.set_ylabel('Нормированная частота')
    ax.grid(axis='y', linestyle='--', alpha=0.35)


def _finalize_figure(fig, save_path: str | None, show: bool) -> None:
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_histogram(
    histogram: np.ndarray,
    title: str = 'BoW-гистограмма',
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Отображает и/или сохраняет график BoW-гистограммы."""
    fig, ax = plt.subplots(figsize=(10, 4))
    _render_histogram_bars(ax, histogram)
    ax.set_title(title)
    _finalize_figure(fig, save_path, show)


def visualize_image_with_histogram(
    image: np.ndarray,
    histogram: np.ndarray,
    predicted_label: str,
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """Отображает и/или сохраняет изображение с предсказанным классом и его BoW-гистограмму."""
    fig, (ax_img, ax_hist) = plt.subplots(
        1, 2, figsize=(15, 5.5), gridspec_kw={'width_ratios': [1.0, 1.4]}
    )
    ax_img.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax_img.set_title(f'Предсказанный класс: {predicted_label}')
    ax_img.axis('off')

    _render_histogram_bars(ax_hist, histogram)
    active_words = int(np.count_nonzero(histogram))
    ax_hist.set_title(f'BoW-гистограмма (активно слов: {active_words} из {len(histogram)})')
    _finalize_figure(fig, save_path, show)
