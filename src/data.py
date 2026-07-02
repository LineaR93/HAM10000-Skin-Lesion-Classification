from pathlib import Path
import sys

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from sklearn.model_selection import train_test_split
except ImportError:
    train_test_split = None

from src.config import (
    CLASS_NAMES,
    IMAGE_DIRS,
    METADATA_PATH,
    PROJECT_ROOT,
    RANDOM_STATE,
    SPLITS_CSV_PATH,
)
from src.utils import print_section


# ==============================================================================
# PARTE 1: DATA ACQUISITION AND PREPROCESSING
# ==============================================================================


def _require_data_dependencies() -> None:
    """Raise a helpful error if the data-processing dependencies are missing."""
    missing = []
    if pd is None:
        missing.append("pandas")
    if train_test_split is None:
        missing.append("scikit-learn")

    if missing:
        packages = ", ".join(missing)
        raise ImportError(f"Missing dependencies: {packages}. Run pip install -r requirements.txt")


def map_diagnosis_label(dx: str) -> str:
    """Validate and normalize a HAM10000 diagnosis code."""
    diagnosis = str(dx).strip().lower()
    if diagnosis not in CLASS_NAMES:
        raise ValueError(f"Unknown HAM10000 diagnosis: {dx}")
    return diagnosis


def load_metadata(metadata_path: Path = METADATA_PATH):
    """Load the HAM10000 metadata CSV file."""
    _require_data_dependencies()

    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Metadata file not found. Expected HAM10000_metadata.csv at "
            f"{metadata_path}. See data/README.md for the required structure."
        )

    metadata = pd.read_csv(metadata_path)
    required_columns = {"image_id", "dx"}
    missing_columns = required_columns.difference(metadata.columns)
    if missing_columns:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing_columns)}")

    return metadata


def find_image_path(image_id: str, image_dirs: list[Path] | None = None) -> Path | None:
    """Search HAM10000 image folders for a specific image id."""
    image_dirs = image_dirs or IMAGE_DIRS
    possible_names = [f"{image_id}.jpg", f"{image_id}.jpeg", f"{image_id}.png"]

    for image_dir in image_dirs:
        for filename in possible_names:
            image_path = Path(image_dir) / filename
            if image_path.exists():
                return image_path

    return None


def to_project_relative_path(path: Path) -> str:
    """Convert a path to a portable project-relative string when possible."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def add_labels_and_paths(metadata):
    """Create 7-class labels and attach image paths to the metadata dataframe."""
    _require_data_dependencies()

    metadata = metadata.copy()
    metadata["label"] = metadata["dx"].apply(map_diagnosis_label)
    metadata["image_path"] = metadata["image_id"].apply(find_image_path)

    missing_count = metadata["image_path"].isna().sum()
    if missing_count > 0:
        print(f"Warning: {missing_count} images listed in metadata were not found.")

    metadata = metadata.dropna(subset=["image_path"]).copy()
    metadata["image_path"] = metadata["image_path"].apply(to_project_relative_path)
    return metadata


def create_stratified_splits(
    metadata,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
):
    """Create train/validation/test splits with preserved class distribution."""
    _require_data_dependencies()

    if not abs(train_size + val_size + test_size - 1.0) < 1e-6:
        raise ValueError("train_size + val_size + test_size must be 1.0")

    train_df, temp_df = train_test_split(
        metadata,
        test_size=(val_size + test_size),
        random_state=random_state,
        stratify=metadata["label"],
    )

    relative_test_size = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        random_state=random_state,
        stratify=temp_df["label"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    return pd.concat([train_df, val_df, test_df], ignore_index=True)


def _can_stratify(labels) -> bool:
    """Return True when every class has enough groups for stratified splitting."""
    counts = labels.value_counts()
    return len(counts) > 1 and counts.min() >= 2


def _group_level_labels(metadata, group_col: str):
    """Create one diagnosis label per lesion group for stratified group splitting."""
    return metadata.groupby(group_col)["label"].agg(lambda labels: labels.mode().iloc[0])


def create_group_aware_splits(
    metadata,
    group_col: str = "lesion_id",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
):
    """Create train/validation/test splits without sharing groups across splits."""
    _require_data_dependencies()

    if group_col not in metadata.columns:
        raise ValueError(f"Group-aware split requires column: {group_col}")
    if "label" not in metadata.columns:
        raise ValueError("Group-aware split requires column: label")
    if not abs(train_size + val_size + test_size - 1.0) < 1e-6:
        raise ValueError("train_size + val_size + test_size must be 1.0")

    group_labels = _group_level_labels(metadata, group_col)
    groups = group_labels.index.to_series()

    train_groups, temp_groups = train_test_split(
        groups,
        test_size=(val_size + test_size),
        random_state=random_state,
        stratify=group_labels if _can_stratify(group_labels) else None,
    )

    temp_group_labels = group_labels.loc[temp_groups]
    relative_test_size = test_size / (val_size + test_size)
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=relative_test_size,
        random_state=random_state,
        stratify=temp_group_labels if _can_stratify(temp_group_labels) else None,
    )

    train_group_set = set(train_groups)
    val_group_set = set(val_groups)
    test_group_set = set(test_groups)

    splits = metadata.copy()
    splits["split"] = splits[group_col].map(
        lambda group_id: (
            "train"
            if group_id in train_group_set
            else "val"
            if group_id in val_group_set
            else "test"
            if group_id in test_group_set
            else None
        )
    )

    if splits["split"].isna().any():
        raise RuntimeError("Some groups were not assigned to a split.")

    return splits.reset_index(drop=True)


def print_distribution(metadata) -> None:
    """Print diagnosis and split distributions."""
    print("\nHAM10000 diagnosis distribution:")
    print(metadata["dx"].value_counts())

    print("\n7-class label distribution:")
    print(metadata["label"].value_counts())

    print("\nSplit distribution:")
    print(pd.crosstab(metadata["split"], metadata["label"]))


def prepare_splits(save_path: Path = SPLITS_CSV_PATH):
    """Load metadata, validate labels, find images, split data and save splits.csv."""
    print_section("PARTE 1: DATA ACQUISITION AND PREPROCESSING")

    metadata = load_metadata()
    metadata = add_labels_and_paths(metadata)

    if metadata.empty:
        raise ValueError("No valid images found. Check data/raw/ folder structure.")

    if "lesion_id" in metadata.columns:
        splits = create_group_aware_splits(metadata)
    else:
        splits = create_stratified_splits(metadata)
    print_distribution(splits)

    save_path = Path(save_path)
    save_path.parent.mkdir(exist_ok=True, parents=True)
    splits.to_csv(save_path, index=False)
    print(f"\nSaved split file to: {save_path}")

    return splits


def main() -> None:
    """Command-line entry point."""
    prepare_splits()


if __name__ == "__main__":
    main()
