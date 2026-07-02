from pathlib import Path


# ==============================================================================
# PARTE 0: GLOBAL PROJECT SETTINGS
# ==============================================================================

RANDOM_STATE = 42
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_EPOCHS = 100
NUM_WORKERS = 0
DEFAULT_IMBALANCE_STRATEGY = "balanced_sampler"

DISPLAY_CONFIDENCE_THRESHOLD = 0.60

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
METADATA_PATH = RAW_DATA_DIR / "HAM10000_metadata.csv"
IMAGE_DIRS = [
    RAW_DATA_DIR / "HAM10000_images_part_1",
    RAW_DATA_DIR / "HAM10000_images_part_2",
]
SAMPLES_DIR = PROJECT_ROOT / "samples"
SAMPLE_CATALOG_PATH = SAMPLES_DIR / "samples.csv"

MODELS_DIR = PROJECT_ROOT / "models"
HOG_SVM_MODEL_PATH = MODELS_DIR / "hog_svm_7class.joblib"
RESNET_MODEL_PATH = MODELS_DIR / "resnet18_ham10000_7class.pth"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

SPLITS_CSV_PATH = METRICS_DIR / "splits.csv"

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {class_name: idx for idx, class_name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}
CLASS_DISPLAY_NAMES = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_device() -> str:
    """Return the best available PyTorch device name without requiring torch."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


DEVICE = get_device()


def ensure_project_dirs() -> None:
    """Create all project folders used by the project."""
    for path in [
        DATA_DIR,
        RAW_DATA_DIR,
        SAMPLES_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        PREDICTIONS_DIR,
    ]:
        path.mkdir(exist_ok=True, parents=True)


def resolve_project_path(path_like: str | Path) -> Path:
    """Resolve a path saved in CSV files relative to the project root."""
    path = Path(path_like)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


ensure_project_dirs()
