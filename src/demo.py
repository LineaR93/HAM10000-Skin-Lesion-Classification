from pathlib import Path

import pandas as pd

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    METRICS_DIR,
    SAMPLE_CATALOG_PATH,
    SPLITS_CSV_PATH,
    resolve_project_path,
)


# ==============================================================================
# SAMPLE CATALOG FOR THE STREAMLIT DEMO
# ==============================================================================

MODEL_OPTIONS = ["ResNet18", "HOG + linear SVM"]


def load_model_comparison(path: Path = METRICS_DIR / "model_comparison_7class.csv") -> pd.DataFrame:
    """Load model comparison metrics and keep display order stable."""
    if not Path(path).exists():
        return pd.DataFrame(
            columns=[
                "model",
                "accuracy",
                "balanced_accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "f1_weighted",
                "roc_auc_ovr_macro",
            ]
        )
    return pd.read_csv(path)


def build_prediction_comparison_table(
    results: dict[str, dict],
    expected_label: str | None = None,
) -> pd.DataFrame:
    """Build a compact table comparing model predictions for one image."""
    rows = []
    for model_name in MODEL_OPTIONS:
        if model_name not in results:
            continue
        result = results[model_name]
        matches_expected = "unknown"
        if expected_label:
            matches_expected = "yes" if result["predicted_class"] == expected_label else "no"

        rows.append(
            {
                "model": model_name,
                "output": result["display_label"],
                "predicted_class": result["predicted_class"],
                "confidence": result["confidence"],
                "matches_expected": matches_expected,
            }
        )
    return pd.DataFrame(rows)


def _format_sample_record(row: dict) -> dict:
    """Normalize a sample row from CSV or the saved split file."""
    label = row.get("label", row.get("dx"))
    image_path = resolve_project_path(row["image_path"])
    return {
        **row,
        "title": row.get("display_name") or CLASS_DISPLAY_NAMES.get(label, str(label)),
        "label": label,
        "image_path": str(image_path),
        "available": image_path.exists(),
    }


def _load_packaged_samples(path: Path = SAMPLE_CATALOG_PATH) -> list[dict]:
    """Load the small sample set committed with the repository."""
    if not Path(path).exists():
        return []
    return [_format_sample_record(row) for row in pd.read_csv(path).to_dict("records")]


def load_sample_catalog(splits_path: Path = SPLITS_CSV_PATH) -> list[dict]:
    """Load demo samples, falling back to the full local dataset when needed."""
    packaged_samples = _load_packaged_samples()
    if packaged_samples:
        return packaged_samples

    if not Path(splits_path).exists():
        return []

    splits = pd.read_csv(splits_path).sort_values("image_id")
    records = []
    for label in CLASS_NAMES:
        match = splits[splits["label"] == label]
        if match.empty:
            continue
        records.append(_format_sample_record(match.iloc[0].to_dict()))
    return records
