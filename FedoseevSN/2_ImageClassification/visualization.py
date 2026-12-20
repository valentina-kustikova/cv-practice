from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_histogram(hist: np.ndarray, output: str | Path | None = None, show: bool = True):
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(np.arange(len(hist)), hist, width=1.0)
    ax.set_title("BoW-гистограмма")
    ax.set_xlabel("Номер визуального слова")
    ax.set_ylabel("Доля дескрипторов")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def visualize_image_with_histogram(image: np.ndarray, class_name: str, hist: np.ndarray,
                                   output: str | Path | None = None, show: bool = True):
    rgb = image[:, :, ::-1]
    fig, (ax_img, ax_hist) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.2, 1]})
    ax_img.imshow(rgb)
    ax_img.set_title(f"Предсказанный класс:\n{class_name}")
    ax_img.axis("off")
    ax_hist.bar(np.arange(len(hist)), hist, width=1.0)
    ax_hist.set_title("BoW-гистограмма")
    ax_hist.set_xlabel("Номер визуального слова")
    ax_hist.set_ylabel("Доля дескрипторов")
    top = np.argsort(hist)[-5:][::-1]
    if len(top):
        ax_hist.scatter(top, hist[top], color="crimson", zorder=3, label="5 наиболее частых")
        ax_hist.legend()
    ax_hist.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
