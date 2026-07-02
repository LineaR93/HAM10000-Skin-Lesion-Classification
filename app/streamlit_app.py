from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
import pandas as pd
import streamlit as st

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    HOG_SVM_MODEL_PATH,
    METRICS_DIR,
    RESNET_MODEL_PATH,
)
from src.demo import MODEL_OPTIONS, load_model_comparison, load_sample_catalog
from src.inference import (
    MEDICAL_DISCLAIMER,
    load_hog_svm_model,
    load_resnet_model,
    generate_gradcam_overlay,
    predict_pil_image,
    predict_pil_image_hog,
)


st.set_page_config(page_title="HAM10000 Skin Lesion Classification", layout="wide")

PREDICTION_MODES = MODEL_OPTIONS
INPUT_MODES = ["Sample", "Upload"]
IMAGE_WIDTH = 260

st.markdown(
    """
    <style>
    [data-testid="stHeader"], [data-testid="stToolbar"], footer {display: none;}
    .block-container {padding: .65rem 1rem .4rem; max-width: 1180px;}
    div[data-testid="stVerticalBlock"] {gap: .45rem;}
    div[data-testid="stHorizontalBlock"] {gap: .7rem;}
    h1 {font-size: 1.45rem !important; margin-bottom: .05rem !important;}
    h2, h3, p {margin-top: 0 !important;}
    .small-note {font-size: .78rem; color: #667085; line-height: 1.25;}
    .section-label {font-weight: 750; font-size: .92rem; margin-bottom: .2rem;}
    .result-card {border: 1px solid #d0d5dd; border-radius: 6px; padding: .55rem .65rem; background: #f8fafc;}
    .result-title {font-weight: 750; font-size: .95rem;}
    .result-line {font-size: .84rem; color: #344054; margin-top: .12rem;}
    .truth-ok {color: #067647; font-weight: 700;}
    .truth-bad {color: #b42318; font-weight: 700;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_resnet_model():
    """Load the ResNet18 checkpoint once per Streamlit session."""
    return load_resnet_model(RESNET_MODEL_PATH)


@st.cache_resource
def get_hog_model():
    """Load the HOG + SVM model once per Streamlit session."""
    return load_hog_svm_model(HOG_SVM_MODEL_PATH)


def file_cache_key(paths: list[Path]) -> tuple[tuple[str, int], ...]:
    """Invalidate cached reads when saved artifacts change."""
    return tuple((str(path), path.stat().st_mtime_ns if path.exists() else 0) for path in paths)


@st.cache_data
def get_model_comparison(cache_key: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    """Load the model comparison table saved by evaluation."""
    _ = cache_key
    return load_model_comparison()


@st.cache_data
def get_test_metrics(cache_key: tuple[tuple[str, int], ...]) -> dict[str, dict]:
    """Load final test metrics for the demo."""
    _ = cache_key
    metric_files = {
        "ResNet18": METRICS_DIR / "resnet18_7class_test_metrics.json",
        "HOG + linear SVM": METRICS_DIR / "hog_svm_7class_test_metrics.json",
    }
    metrics = {}
    for model_name, path in metric_files.items():
        if path.exists():
            metrics[model_name] = json.loads(path.read_text(encoding="utf-8"))
    return metrics


@st.cache_data
def get_sample_catalog() -> list[dict]:
    """Load curated dataset samples with metadata and image paths."""
    return load_sample_catalog()


def format_percent(value) -> str:
    """Format a metric stored as a float in [0, 1]."""
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.1%}"


def format_table_value(value) -> str:
    """Convert mixed metadata values to stable strings for Streamlit tables."""
    if value is None or pd.isna(value):
        return "-"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def class_legend_dataframe() -> pd.DataFrame:
    """Return the HAM10000 class abbreviations and full names."""
    return pd.DataFrame(
        [
            {
                "abbr.": class_name,
                "diagnosis": CLASS_DISPLAY_NAMES[class_name],
            }
            for class_name in CLASS_NAMES
        ]
    )


def comparison_value(comparison: pd.DataFrame, model_name: str, key: str):
    """Read one metric from the comparison dataframe."""
    if comparison.empty:
        return None
    rows = comparison[comparison["model"] == model_name]
    if rows.empty:
        return None
    value = rows.iloc[0].get(key)
    return None if value is None or pd.isna(value) else value


def render_metrics(comparison: pd.DataFrame, metrics: dict[str, dict]) -> None:
    """Show only the global numbers needed during the demo."""
    resnet_report = metrics.get("ResNet18", {}).get("classification_report", {})
    mel_recall = resnet_report.get("mel", {}).get("recall")
    cols = st.columns(4)
    cols[0].metric("ResNet macro F1", format_percent(comparison_value(comparison, "ResNet18", "f1_macro")))
    cols[1].metric("ResNet AUC", format_percent(comparison_value(comparison, "ResNet18", "roc_auc_ovr_macro")))
    cols[2].metric("HOG macro F1", format_percent(comparison_value(comparison, "HOG + linear SVM", "f1_macro")))
    cols[3].metric("Mel recall", format_percent(mel_recall))


def default_prediction_mode_index() -> int:
    """Choose the most useful default based on available model artifacts."""
    if RESNET_MODEL_PATH.exists():
        return PREDICTION_MODES.index("ResNet18")
    if HOG_SVM_MODEL_PATH.exists():
        return PREDICTION_MODES.index("HOG + linear SVM")
    return 0


def required_model_paths(prediction_mode: str) -> list[Path]:
    """Return model artifacts needed by the selected mode."""
    if prediction_mode == "ResNet18":
        return [RESNET_MODEL_PATH]
    return [HOG_SVM_MODEL_PATH]


def missing_model_paths(prediction_mode: str) -> list[Path]:
    """Return missing model artifacts."""
    return [path for path in required_model_paths(prediction_mode) if not path.exists()]


def run_one_model(model_name: str, image: Image.Image) -> dict:
    """Run one prediction backend."""
    if model_name == "ResNet18":
        return predict_pil_image(image=image, model=get_resnet_model())
    if model_name == "HOG + linear SVM":
        return predict_pil_image_hog(image=image, model=get_hog_model())
    raise ValueError(f"Unknown model: {model_name}")


def run_prediction_mode(prediction_mode: str, image: Image.Image) -> dict[str, dict]:
    """Run the selected prediction backend."""
    return {prediction_mode: run_one_model(prediction_mode, image)}


def top3_dataframe(result: dict) -> pd.DataFrame:
    """Build a top-3 probability table for display."""
    rows = sorted(result["probabilities"].items(), key=lambda item: item[1], reverse=True)[:3]
    return pd.DataFrame(
        {
            "class": [label for label, _ in rows],
            "score": [format_percent(score) for _, score in rows],
        }
    )


def render_prediction(container, model_name: str, result: dict, expected_label: str | None) -> None:
    """Render one compact prediction result."""
    status = ""
    if expected_label:
        if result["predicted_class"] == expected_label:
            status = "<span class='truth-ok'>matches truth</span>"
        else:
            status = "<span class='truth-bad'>differs from truth</span>"

    container.markdown(
        "<div class='result-card'>"
        f"<div class='result-title'>{model_name}: {result['display_label']}</div>"
        f"<div class='result-line'>confidence {result['confidence']:.1%}</div>"
        f"<div class='result-line'>{status}</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    container.dataframe(top3_dataframe(result), width="stretch", hide_index=True)
    if result.get("warning"):
        container.warning(result["warning"])


def render_case_table(container, case_record: dict | None, expected_label: str | None) -> None:
    """Show dataset metadata."""
    if not case_record:
        return

    rows = [
        ("truth", expected_label or "-"),
        ("age", format_table_value(case_record.get("age"))),
        ("sex", format_table_value(case_record.get("sex"))),
        ("site", format_table_value(case_record.get("localization"))),
    ]
    container.dataframe(pd.DataFrame(rows, columns=["field", "value"]), width="stretch", hide_index=True)


def render_gradcam(container, prediction_mode: str, image: Image.Image | None) -> None:
    """Render a Grad-CAM overlay for the ResNet18 path."""
    if prediction_mode != "ResNet18" or image is None or not RESNET_MODEL_PATH.exists():
        return

    container.markdown("<div class='section-label'>Grad-CAM</div>", unsafe_allow_html=True)
    try:
        overlay = generate_gradcam_overlay(image=image, model=get_resnet_model())
        container.image(overlay, caption="Grad-CAM overlay", width=IMAGE_WIDTH)
    except Exception as exc:
        container.warning(f"Grad-CAM unavailable: {exc}")


comparison = get_model_comparison(file_cache_key([METRICS_DIR / "model_comparison_7class.csv"]))
test_metrics = get_test_metrics(
    file_cache_key(
        [
            METRICS_DIR / "resnet18_7class_test_metrics.json",
            METRICS_DIR / "hog_svm_7class_test_metrics.json",
        ]
    )
)
samples = get_sample_catalog()

st.title("HAM10000 Skin Lesion Classification")
st.caption(MEDICAL_DISCLAIMER)
render_metrics(comparison, test_metrics)

control_col, image_col, prediction_col = st.columns([0.24, 0.34, 0.42])

prediction_mode = control_col.radio(
    "Model",
    PREDICTION_MODES,
    index=default_prediction_mode_index(),
)
input_mode = control_col.radio("Input", INPUT_MODES)
control_col.markdown("<div class='section-label'>Class legend</div>", unsafe_allow_html=True)
control_col.dataframe(class_legend_dataframe(), width="stretch", hide_index=True)

selected_image = None
selected_caption = ""
expected_label = None
case_record = None

if input_mode == "Sample":
    sample = control_col.selectbox(
        "Sample",
        samples,
        format_func=lambda case: f"{case['title']} ({case['image_id']})",
    )
    case_record = sample
    expected_label = sample.get("label")
    if sample.get("available") and sample.get("image_path"):
        selected_image = Image.open(sample["image_path"]).convert("RGB")
        selected_caption = sample["image_id"]
    else:
        control_col.error("Sample image not available.")
else:
    uploaded_file = control_col.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        selected_image = Image.open(uploaded_file).convert("RGB")
        selected_caption = "uploaded image"

image_col.markdown("<div class='section-label'>Image</div>", unsafe_allow_html=True)
if selected_image is None:
    image_col.info("Choose a sample or upload an image.")
else:
    image_col.image(selected_image, caption=selected_caption, width=IMAGE_WIDTH)
    render_case_table(image_col, case_record, expected_label)
    render_gradcam(image_col, prediction_mode, selected_image)

prediction_col.markdown("<div class='section-label'>Prediction</div>", unsafe_allow_html=True)
if selected_image is None:
    prediction_col.info("Prediction will appear here.")
else:
    missing_paths = missing_model_paths(prediction_mode)
    if missing_paths:
        prediction_col.error("Missing model file(s): " + ", ".join(str(path) for path in missing_paths))
    else:
        try:
            predictions = run_prediction_mode(prediction_mode, selected_image)
            for model_name, result in predictions.items():
                render_prediction(prediction_col, model_name, result, expected_label)
        except Exception as exc:
            prediction_col.error(f"Inference failed: {exc}")

prediction_col.markdown("<div class='section-label'>Test-set evidence</div>", unsafe_allow_html=True)
selected_metrics = test_metrics.get(prediction_mode, {})
prediction_col.dataframe(
    pd.DataFrame(
        [
            {
                "model": prediction_mode,
                "macro F1": format_percent(selected_metrics.get("f1_macro")),
                "balanced acc.": format_percent(selected_metrics.get("balanced_accuracy")),
                "AUC": format_percent(selected_metrics.get("roc_auc_ovr_macro")),
            }
        ]
    ),
    width="stretch",
    hide_index=True,
)
