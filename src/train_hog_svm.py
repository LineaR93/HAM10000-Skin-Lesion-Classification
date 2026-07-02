from pathlib import Path
import sys

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    FIGURES_DIR,
    HOG_SVM_MODEL_PATH,
    METRICS_DIR,
    RANDOM_STATE,
    SPLITS_CSV_PATH,
    resolve_project_path,
)
from src.features import extract_hog_from_path
from src.utils import plot_confusion_matrix, print_section, save_json, set_seed


# ==============================================================================
# PARTE 4: CLASSICAL COMPUTER VISION BASELINE - HOG + SVM
# ==============================================================================


def load_splits(split_path: Path = SPLITS_CSV_PATH) -> pd.DataFrame:
    """Load the split CSV created by src/data.py."""
    split_path = Path(split_path)
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_path}. Run python src/data.py first."
        )
    return pd.read_csv(split_path)


def split_dataframe(splits: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Return one split from the full split dataframe."""
    subset = splits[splits["split"] == split_name].copy()
    if subset.empty:
        raise ValueError(f"No rows found for split='{split_name}'")
    return subset


def extract_features_for_dataframe(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract HOG features and numeric labels for each row in a dataframe."""
    features = []
    labels = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting HOG"):
        image_path = resolve_project_path(row["image_path"])
        features.append(extract_hog_from_path(image_path))
        labels.append(CLASS_TO_IDX[row["label"]])

    return np.vstack(features), np.array(labels, dtype=np.int64)


def build_hog_svm_pipeline() -> Pipeline:
    """Create the StandardScaler + averaged linear SVM pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svm",
                SGDClassifier(
                    loss="hinge",
                    alpha=1e-4,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    max_iter=2500,
                    tol=1e-3,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=5,
                    average=True,
                ),
            ),
        ]
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score=None) -> dict:
    """Compute multiclass metrics for HAM10000 diagnosis classification."""
    labels = list(range(len(CLASS_NAMES)))
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=CLASS_NAMES,
            zero_division=0,
            output_dict=True,
        ),
        "roc_auc_ovr_macro": None,
    }

    if y_score is not None and np.asarray(y_score).ndim == 2 and len(np.unique(y_true)) > 2:
        try:
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(y_true, y_score, multi_class="ovr", average="macro")
            )
        except ValueError:
            metrics["roc_auc_ovr_macro"] = None

    return metrics


def train_hog_svm() -> dict:
    """Train HOG + linear SVM and evaluate it on the validation set."""
    print_section("PARTE 4: TRAINING CLASSICAL MODEL - HOG + SVM")
    set_seed(RANDOM_STATE)

    splits = load_splits()
    train_df = split_dataframe(splits, "train")
    val_df = split_dataframe(splits, "val")
    print("\nExtracting HOG features for train split...")
    x_train, y_train = extract_features_for_dataframe(train_df)

    print("\nExtracting HOG features for validation split...")
    x_val, y_val = extract_features_for_dataframe(val_df)

    print("\nTraining averaged linear SVM with SGD...")
    model = build_hog_svm_pipeline()
    model.fit(x_train, y_train)

    print("\nEvaluating on validation split...")
    y_val_pred = model.predict(x_val)
    y_val_score = model.decision_function(x_val)
    metrics = compute_metrics(y_val, y_val_pred, y_val_score)
    metrics["feature_shapes"] = {
        "train": list(x_train.shape),
        "validation": list(x_val.shape),
    }

    HOG_SVM_MODEL_PATH.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(model, HOG_SVM_MODEL_PATH)
    print(f"Saved model to: {HOG_SVM_MODEL_PATH}")

    metrics_path = METRICS_DIR / "hog_svm_7class_metrics.json"
    save_json(metrics, metrics_path)
    print(f"Saved metrics to: {metrics_path}")

    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(
        cm,
        class_names=CLASS_NAMES,
        title="HOG + SVM Validation Confusion Matrix",
        save_path=FIGURES_DIR / "hog_svm_7class_confusion_matrix.png",
    )

    return metrics


def main() -> None:
    """Command-line entry point."""
    train_hog_svm()


if __name__ == "__main__":
    main()
