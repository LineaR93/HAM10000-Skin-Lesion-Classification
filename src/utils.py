import json
import random
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np


# ==============================================================================
# PARTE 0: REUSABLE UTILITY FUNCTIONS
# ==============================================================================


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy and PyTorch when available."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dirs(paths: Iterable[Path]) -> None:
    """Create a list of folders if they do not already exist."""
    for path in paths:
        Path(path).mkdir(exist_ok=True, parents=True)


def print_section(title: str) -> None:
    """Print a readable terminal section title."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def save_json(data: dict, path: Path) -> None:
    """Save a dictionary as an indented JSON file."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def load_json(path: Path) -> dict:
    """Load a JSON file and return a dictionary."""
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def _finalize_plot(save_path: Path | None = None) -> None:
    """Save or show the current matplotlib figure."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(exist_ok=True, parents=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close()
    else:
        plt.show()


def show_images(
    images: Sequence[np.ndarray],
    titles: Sequence[str] | None = None,
    save_path: Path | None = None,
) -> None:
    """Show a row of images with optional titles."""
    n_images = len(images)
    titles = titles or [""] * n_images

    plt.figure(figsize=(4 * n_images, 4))
    for idx, image in enumerate(images):
        plt.subplot(1, n_images, idx + 1)
        cmap = "gray" if image.ndim == 2 else None
        plt.imshow(image, cmap=cmap)
        plt.title(titles[idx])
        plt.axis("off")

    plt.tight_layout()
    _finalize_plot(save_path)


def show_image_grid(
    images: Sequence[np.ndarray],
    titles: Sequence[str] | None,
    rows: int,
    cols: int,
    save_path: Path | None = None,
) -> None:
    """Show images in a fixed grid layout."""
    titles = titles or [""] * len(images)
    plt.figure(figsize=(4 * cols, 4 * rows))

    for idx, image in enumerate(images[: rows * cols]):
        plt.subplot(rows, cols, idx + 1)
        cmap = "gray" if image.ndim == 2 else None
        plt.imshow(image, cmap=cmap)
        plt.title(titles[idx])
        plt.axis("off")

    plt.tight_layout()
    _finalize_plot(save_path)


def show_histogram(
    img_gray: np.ndarray,
    title: str = "Grayscale histogram",
    save_path: Path | None = None,
) -> None:
    """Plot a grayscale pixel histogram."""
    plt.figure(figsize=(6, 4))
    plt.hist(img_gray.ravel(), bins=256, range=(0, 255), color="steelblue")
    plt.title(title)
    plt.xlabel("Pixel intensity")
    plt.ylabel("Frequency")
    plt.tight_layout()
    _finalize_plot(save_path)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str = "Confusion matrix",
    save_path: Path | None = None,
) -> None:
    """Plot and optionally save a confusion matrix."""
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    threshold = cm.max() / 2.0 if cm.size else 0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            color = "white" if cm[row, col] > threshold else "black"
            plt.text(col, row, str(cm[row, col]), ha="center", va="center", color=color)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    _finalize_plot(save_path)


def plot_confusion_error_heatmap(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str = "Off-diagonal confusion rate",
    save_path: Path | None = None,
) -> None:
    """Plot per-class misclassification rates with the diagonal removed."""
    cm = np.asarray(cm, dtype=np.float64)
    errors = cm.copy()
    np.fill_diagonal(errors, 0.0)

    row_totals = cm.sum(axis=1, keepdims=True)
    rates = np.divide(errors, row_totals, out=np.zeros_like(errors), where=row_totals > 0) * 100.0

    plt.figure(figsize=(6, 5))
    plt.imshow(rates, interpolation="nearest", cmap="Reds", vmin=0)
    plt.title(title)
    colorbar = plt.colorbar()
    colorbar.set_label("% of true class")

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    threshold = rates.max() / 2.0 if rates.size else 0
    for row in range(rates.shape[0]):
        for col in range(rates.shape[1]):
            if row == col or rates[row, col] == 0:
                label = ""
            else:
                label = f"{rates[row, col]:.1f}%"
            color = "white" if rates[row, col] > threshold else "black"
            plt.text(col, row, label, ha="center", va="center", color=color, fontsize=8)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    _finalize_plot(save_path)
