from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

from skimage import exposure
from skimage.feature import hog

from src.preprocessing import preprocess_for_hog


# ==============================================================================
# PARTE 3: CLASSICAL FEATURE EXTRACTION WITH HOG
# ==============================================================================

# HOG (Histogram of Oriented Gradients) describes local distributions of image
# gradients. In simple terms, it captures edge directions and local shape
# information. This is a classical computer vision representation, very different
# from deep learning features learned automatically by a CNN.


def extract_hog_features(
    gray_image: np.ndarray,
    visualize: bool = False,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
):
    """Extract HOG features from a preprocessed grayscale image."""
    if visualize:
        features, hog_image = hog(
            gray_image,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm="L2-Hys",
            visualize=True,
            feature_vector=True,
        )
        hog_image = exposure.rescale_intensity(hog_image, in_range=(0, 10))
        return features, hog_image

    features = hog(
        gray_image,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True,
    )
    return features


def extract_hog_from_path(path: Path) -> np.ndarray:
    """Load an image path, preprocess it and return the HOG feature vector."""
    gray = preprocess_for_hog(path)
    return extract_hog_features(gray, visualize=False)


def save_hog_visualization(image_path: Path, save_path: Path) -> None:
    """Save a side-by-side visualization of the input and its HOG image."""
    gray = preprocess_for_hog(image_path)
    _, hog_image = extract_hog_features(gray, visualize=True)

    save_path = Path(save_path)
    save_path.parent.mkdir(exist_ok=True, parents=True)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(gray, cmap="gray")
    plt.title("Preprocessed grayscale")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(hog_image, cmap="gray")
    plt.title("HOG visualization")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()

