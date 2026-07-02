from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

try:
    import cv2
except ImportError:
    cv2 = None

from src.config import IMG_SIZE


# ==============================================================================
# PARTE 2: IMAGE PREPROCESSING
# ==============================================================================


def _require_cv2() -> None:
    """Raise a helpful error when OpenCV is not installed."""
    if cv2 is None:
        raise ImportError("opencv-python is required. Run pip install -r requirements.txt")


def load_image_cv2(path: Path) -> np.ndarray:
    """Load an image from disk using OpenCV."""
    _require_cv2()

    path = Path(path)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image


def resize_image(image: np.ndarray, size: int | tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Resize an image to a square or explicit (width, height) size."""
    _require_cv2()

    if isinstance(size, int):
        size = (size, size)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR or RGB image to grayscale."""
    _require_cv2()

    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_clahe(gray_image: np.ndarray) -> np.ndarray:
    """Apply CLAHE to improve local contrast in a grayscale image."""
    _require_cv2()

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_image)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize an image to float32 values in the [0, 1] range."""
    image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def preprocess_for_hog(path: Path) -> np.ndarray:
    """Preprocess one image for the classical HOG feature extractor."""
    image = load_image_cv2(path)
    image = resize_image(image, IMG_SIZE)
    gray = to_grayscale(image)
    gray = apply_clahe(gray)
    return normalize_image(gray)


def preprocess_for_cnn(path: Path) -> np.ndarray:
    """Load, resize and normalize one image for CNN-style processing."""
    _require_cv2()

    image_bgr = load_image_cv2(path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = resize_image(image_rgb, IMG_SIZE)
    return normalize_image(image_rgb)

