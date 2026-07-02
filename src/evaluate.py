from pathlib import Path
import sys

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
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
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEVICE,
    FIGURES_DIR,
    HOG_SVM_MODEL_PATH,
    METRICS_DIR,
    PREDICTIONS_DIR,
    RESNET_MODEL_PATH,
    SPLITS_CSV_PATH,
    resolve_project_path,
)
from src.features import extract_hog_from_path
from src.model_resnet import build_resnet18
from src.train_resnet import create_dataloader
from src.utils import plot_confusion_error_heatmap, plot_confusion_matrix, print_section, save_json


# ==============================================================================
# PARTE 6: FINAL EVALUATION AND MODEL COMPARISON
# ==============================================================================


def load_test_split() -> pd.DataFrame:
    """Load test rows from outputs/metrics/splits.csv."""
    return load_split("test")


def load_split(split_name: str) -> pd.DataFrame:
    """Load one split from outputs/metrics/splits.csv."""
    if not SPLITS_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Split file not found: {SPLITS_CSV_PATH}. Run python src/data.py first."
        )

    splits = pd.read_csv(SPLITS_CSV_PATH)
    subset = splits[splits["split"] == split_name].copy()
    if subset.empty:
        raise ValueError(f"No rows found for split='{split_name}' in splits.csv")
    return subset


def softmax(scores: np.ndarray) -> np.ndarray:
    """Convert a score matrix to a probability-like distribution."""
    scores = np.asarray(scores, dtype=np.float64)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def compute_multiclass_metrics(y_true, y_pred, y_score=None) -> dict:
    """Compute final multiclass metrics for one model."""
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


def save_error_examples(
    model_name: str,
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    max_examples: int = 12,
) -> None:
    """Save misclassified examples as CSV and as a compact image grid."""
    records = test_df.copy().reset_index(drop=True)
    records["true_label"] = [CLASS_NAMES[idx] for idx in y_true]
    records["predicted_label"] = [CLASS_NAMES[idx] for idx in y_pred]
    records["confidence"] = confidences
    records["error_type"] = np.where(
        y_true == y_pred,
        "correct",
        "misclassified_" + records["true_label"] + "_as_" + records["predicted_label"],
    )

    errors = records[records["error_type"] != "correct"].copy()
    csv_path = PREDICTIONS_DIR / f"{model_name}_7class_errors.csv"
    csv_path.parent.mkdir(exist_ok=True, parents=True)
    errors.to_csv(csv_path, index=False)

    if errors.empty:
        return

    examples = errors.head(max_examples)
    cols = 4
    rows = int(np.ceil(len(examples) / cols))
    plt.figure(figsize=(4 * cols, 4 * rows))

    for idx, (_, row) in enumerate(examples.iterrows()):
        image_path = resolve_project_path(row["image_path"])
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        plt.subplot(rows, cols, idx + 1)
        plt.imshow(image)
        plt.title(
            f"T: {row['true_label']}\nP: {row['predicted_label']} ({row['confidence']:.2f})",
            fontsize=9,
        )
        plt.axis("off")

    plt.tight_layout()
    figure_path = FIGURES_DIR / f"{model_name}_7class_error_examples.png"
    plt.savefig(figure_path, bbox_inches="tight", dpi=150)
    plt.close()


def evaluate_hog_svm(test_df: pd.DataFrame) -> dict | None:
    """Evaluate the saved HOG + SVM model on the test set."""
    if not HOG_SVM_MODEL_PATH.exists():
        print(f"Skipping HOG + SVM: model not found at {HOG_SVM_MODEL_PATH}")
        return None

    print_section("EVALUATING HOG + SVM ON TEST SET")
    model = joblib.load(HOG_SVM_MODEL_PATH)

    predictions = predict_hog_svm_dataframe(model, test_df, desc="HOG test features")
    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    probabilities = predictions["probabilities"]
    confidences = predictions["confidences"]

    metrics = compute_multiclass_metrics(y_true, y_pred, probabilities)
    save_json(metrics, METRICS_DIR / "hog_svm_7class_test_metrics.json")
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        class_names=CLASS_NAMES,
        title="HOG + SVM Test Confusion Matrix",
        save_path=FIGURES_DIR / "hog_svm_7class_test_confusion_matrix.png",
    )
    plot_confusion_error_heatmap(
        np.array(metrics["confusion_matrix"]),
        class_names=CLASS_NAMES,
        title="HOG + SVM Off-Diagonal Confusion Rate",
        save_path=FIGURES_DIR / "hog_svm_7class_confusion_error_heatmap.png",
    )
    save_error_examples("hog_svm", test_df, y_true, y_pred, confidences)
    return metrics


def load_trained_resnet():
    """Load the saved ResNet18 checkpoint for evaluation."""
    if not RESNET_MODEL_PATH.exists():
        print(f"Skipping ResNet18: model not found at {RESNET_MODEL_PATH}")
        return None

    model = build_resnet18(num_classes=len(CLASS_NAMES), pretrained=False)
    checkpoint = torch.load(RESNET_MODEL_PATH, map_location=DEVICE)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()
    return model


def predict_hog_svm_dataframe(model, dataframe: pd.DataFrame, desc: str = "HOG features") -> dict:
    """Run the HOG + SVM pipeline for a dataframe and return arrays."""
    features = []
    y_true = []
    for _, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc=desc):
        features.append(extract_hog_from_path(resolve_project_path(row["image_path"])))
        y_true.append(CLASS_TO_IDX[row["label"]])

    x_data = np.vstack(features)
    y_true = np.array(y_true, dtype=np.int64)
    scores = np.asarray(model.decision_function(x_data))
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    probabilities = softmax(scores)
    y_pred = model.predict(x_data)
    return {
        "y_true": y_true,
        "y_pred": np.asarray(y_pred, dtype=np.int64),
        "probabilities": probabilities,
        "confidences": probabilities.max(axis=1),
    }


def predict_resnet_dataframe(model, dataframe: pd.DataFrame, desc: str = "ResNet inference") -> dict:
    """Run ResNet18 for a dataframe and return arrays."""
    dataloader = create_dataloader(
        dataframe,
        split="test",
        batch_size=BATCH_SIZE,
        shuffle=False,
        return_path=True,
    )

    y_true = []
    y_pred = []
    y_score = []
    confidences = []

    with torch.no_grad():
        for images, labels, _paths in tqdm(dataloader, desc=desc):
            images = images.to(DEVICE)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            predictions = probabilities.argmax(axis=1)

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(predictions.tolist())
            y_score.extend(probabilities.tolist())
            confidences.extend(probabilities.max(axis=1).tolist())

    return {
        "y_true": np.array(y_true, dtype=np.int64),
        "y_pred": np.array(y_pred, dtype=np.int64),
        "probabilities": np.array(y_score, dtype=np.float32),
        "confidences": np.array(confidences, dtype=np.float32),
    }


def evaluate_resnet(test_df: pd.DataFrame) -> dict | None:
    """Evaluate the saved ResNet18 model on the test set."""
    model = load_trained_resnet()
    if model is None:
        return None

    print_section("EVALUATING RESNET18 ON TEST SET")
    predictions = predict_resnet_dataframe(model, test_df, desc="ResNet test inference")
    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    y_score = predictions["probabilities"]
    confidences = predictions["confidences"]

    metrics = compute_multiclass_metrics(y_true, y_pred, y_score)
    save_json(metrics, METRICS_DIR / "resnet18_7class_test_metrics.json")
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        class_names=CLASS_NAMES,
        title="ResNet18 Test Confusion Matrix",
        save_path=FIGURES_DIR / "resnet18_7class_test_confusion_matrix.png",
    )
    plot_confusion_error_heatmap(
        np.array(metrics["confusion_matrix"]),
        class_names=CLASS_NAMES,
        title="ResNet18 Off-Diagonal Confusion Rate",
        save_path=FIGURES_DIR / "resnet18_7class_confusion_error_heatmap.png",
    )
    save_error_examples("resnet18", test_df, y_true, y_pred, confidences)
    return metrics


def build_comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """Build a compact comparison table for the technical analysis."""
    rows = []
    for model_name, metrics in results.items():
        if metrics is None:
            continue
        rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "f1_weighted": metrics["f1_weighted"],
                "roc_auc_ovr_macro": metrics.get("roc_auc_ovr_macro"),
            }
        )
    return pd.DataFrame(rows)


def evaluate_models() -> pd.DataFrame:
    """Evaluate all available models and save a comparison CSV."""
    print_section("PARTE 6: FINAL EVALUATION AND MODEL COMPARISON")
    test_df = load_test_split()

    results = {
        "HOG + linear SVM": evaluate_hog_svm(test_df),
        "ResNet18": evaluate_resnet(test_df),
    }

    comparison = build_comparison_table(results)
    comparison_path = METRICS_DIR / "model_comparison_7class.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"\nSaved model comparison to: {comparison_path}")
    return comparison


def main() -> None:
    """Command-line entry point."""
    evaluate_models()


if __name__ == "__main__":
    main()
