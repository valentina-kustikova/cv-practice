
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


def plot_histogram(
    histogram: np.ndarray,
    ax=None,
    output_path: str | Path | None = None,
    show: bool = True
):

    own_figure = ax is None

    if own_figure:
        fig, ax = plt.subplots(figsize=(12, 4))
    else:
        fig = ax.figure

    ax.bar(
        np.arange(len(histogram)),
        histogram,
        width=0.85,
        color="steelblue"
    )

    ax.set_title("Bag of Visual Words")

    ax.set_xlabel("Visual word index")
    ax.set_ylabel("Relative frequency")

    ax.set_xlim(
        -0.5,
        len(histogram) - 0.5
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    if own_figure:
        fig.tight_layout()

    if output_path is not None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

    if own_figure:

        if show:
            plt.show()

        plt.close(fig)

    return ax


def visualize_image_with_histogram(
    image: np.ndarray,
    histogram: np.ndarray,
    predicted_class: str,
    output_path: str | Path | None = None,
    show: bool = True
):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6),
        gridspec_kw={
            "width_ratios": [1, 1.5]
        }
    )

    axes[0].imshow(rgb)

    axes[0].set_title(
        "Predicted class:\n" + predicted_class
    )

    axes[0].axis("off")

    plot_histogram(
        histogram,
        ax=axes[1]
    )

    fig.tight_layout()

    if output_path is not None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

    if show:
        plt.show()

    plt.close(fig)
