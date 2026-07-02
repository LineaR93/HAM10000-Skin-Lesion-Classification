from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    DISPLAY_CONFIDENCE_THRESHOLD,
    HOG_SVM_MODEL_PATH,
    IDX_TO_CLASS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    RESNET_MODEL_PATH,
    get_device,
)


# ==============================================================================
# PARTE 8: SINGLE IMAGE INFERENCE
# ==============================================================================

MEDICAL_DISCLAIMER = "Research prototype only. Not for medical diagnosis."


def confidence_status(
    predicted_label: str,
    confidence: float,
    threshold: float = DISPLAY_CONFIDENCE_THRESHOLD,
) -> tuple[str, str]:
    """Return the displayed label and warning message based on confidence."""
    if confidence < threshold:
        return (
            "uncertain",
            f"Prediction has low confidence ({confidence:.2f}). Please treat it as uncertain.",
        )
    return predicted_label, ""


def _import_torch_and_transforms():
    """Import PyTorch dependencies only when inference is actually requested."""
    import torch
    from torchvision import transforms

    return torch, transforms


def get_inference_transform():
    """Build the torchvision transform used for one-image inference."""
    _, transforms = _import_torch_and_transforms()
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def scores_to_probabilities(scores):
    """Convert raw model scores to a probability-like distribution."""
    import numpy as np

    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def build_inference_trace(
    predicted_class: str,
    display_label: str,
    confidence: float,
    probabilities: dict[str, float],
    threshold: float = DISPLAY_CONFIDENCE_THRESHOLD,
    image_size: int = IMG_SIZE,
) -> list[dict[str, str]]:
    """Return a readable, high-level explanation of the inference pipeline."""
    probability_text = ", ".join(
        f"{class_name}: {probability:.2%}"
        for class_name, probability in probabilities.items()
    )

    return [
        {
            "title": "Input image",
            "detail": (
                "The selected upload or sample image is loaded as an RGB image. "
                "The app does not save user images by default."
            ),
        },
        {
            "title": "Preprocessing",
            "detail": (
                f"The image is resized to {image_size} x {image_size}, converted "
                "to a tensor, and normalized with ImageNet mean and standard deviation."
            ),
        },
        {
            "title": "Model forward pass",
            "detail": (
                "The model computes one logit for each HAM10000 diagnosis class. "
                "Logits are raw scores and are not percentages yet."
            ),
        },
        {
            "title": "Class probabilities",
            "detail": (
                "Softmax converts logits into class probabilities that sum to 100%. "
                f"Current probabilities: {probability_text}."
            ),
        },
        {
            "title": "Decision rule",
            "detail": (
                f"The predicted diagnosis is the class with the highest probability: "
                f"{predicted_class} ({confidence:.2%}). If confidence is below "
                f"{threshold:.2f}, the displayed output becomes uncertain. "
                f"Displayed output: {display_label}."
            ),
        },
        {
            "title": "Grad-CAM",
            "detail": (
                "Grad-CAM backpropagates the selected class score to a convolutional "
                "layer and highlights image regions that influenced the CNN output. "
                "It is an interpretability aid, not a medical explanation."
            ),
        },
    ]


def load_resnet_model(model_path: Path = RESNET_MODEL_PATH, device: str | None = None):
    """Load a trained ResNet18 checkpoint from disk."""
    torch, _ = _import_torch_and_transforms()
    from src.model_resnet import build_resnet18

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            "Model file not found. Run python src/train_resnet.py first or place the "
            f"trained model in {model_path}."
        )

    device = device or get_device()
    model = build_resnet18(num_classes=len(CLASS_NAMES), pretrained=False)
    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model


def load_hog_svm_model(model_path: Path = HOG_SVM_MODEL_PATH):
    """Load the classical HOG + linear SVM model from disk."""
    import joblib

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            "HOG + SVM model file not found. Run python src/train_hog_svm.py first "
            f"or place the trained model in {model_path}."
        )
    return joblib.load(model_path)


def _extract_hog_from_pil(image: Any):
    """Preprocess a PIL image and extract the HOG feature vector."""
    import cv2
    import numpy as np

    from src.features import extract_hog_features
    from src.preprocessing import apply_clahe, normalize_image, resize_image

    image_rgb = np.array(image.convert("RGB"))
    resized = resize_image(image_rgb, IMG_SIZE)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    gray = apply_clahe(gray)
    normalized = normalize_image(gray)
    return extract_hog_features(normalized, visualize=False)


def _get_default_gradcam_layer(model):
    """Choose a sensible target layer for Grad-CAM."""
    if hasattr(model, "layer4"):
        return model.layer4[-1]

    import torch.nn as nn

    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Conv2d):
            return module

    raise ValueError("Could not find a convolutional layer for Grad-CAM.")


def generate_gradcam_overlay(
    image: Any,
    model,
    target_layer=None,
    target_class_idx: int | None = None,
    device: str | None = None,
    alpha: float = 0.40,
):
    """Create a Grad-CAM heatmap overlay for one PIL image."""
    import cv2
    import numpy as np
    from PIL import Image
    import torch.nn.functional as F

    torch, _ = _import_torch_and_transforms()

    device = device or get_device()
    target_layer = target_layer or _get_default_gradcam_layer(model)
    transform = get_inference_transform()

    model.to(device)
    model.eval()

    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    activations = {}
    gradients = {}

    def save_activation(_module, _inputs, output):
        activations["value"] = output.detach()

    def save_gradient(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0].detach()

    forward_handle = target_layer.register_forward_hook(save_activation)
    backward_handle = target_layer.register_full_backward_hook(save_gradient)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        if target_class_idx is None:
            target_class_idx = int(logits.argmax(dim=1).item())
        score = logits[:, target_class_idx].sum()
        score.backward()
    finally:
        forward_handle.remove()
        backward_handle.remove()

    if "value" not in activations or "value" not in gradients:
        raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")

    activation = activations["value"]
    gradient = gradients["value"]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activation).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(
        cam,
        size=(IMG_SIZE, IMG_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    cam_array = cam.squeeze().cpu().numpy()
    cam_array = cam_array - cam_array.min()
    max_value = cam_array.max()
    if max_value > 0:
        cam_array = cam_array / max_value

    original_size = image.size
    cam_array = cv2.resize(cam_array, original_size)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_array), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32)

    base_image = np.array(image).astype(np.float32)
    overlay = (1.0 - alpha) * base_image + alpha * heatmap
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay, mode="RGB")


def _prediction_result(probabilities, threshold: float) -> dict:
    """Create the common prediction dictionary from class probabilities."""
    predicted_idx = int(max(range(len(CLASS_NAMES)), key=lambda idx: probabilities[idx]))
    predicted_class = IDX_TO_CLASS[predicted_idx]
    confidence = float(probabilities[predicted_idx])
    display_label, warning = confidence_status(predicted_class, confidence, threshold)
    probability_dict = {
        class_name: float(probabilities[idx])
        for idx, class_name in IDX_TO_CLASS.items()
    }
    inference_trace = build_inference_trace(
        predicted_class=predicted_class,
        display_label=display_label,
        confidence=confidence,
        probabilities=probability_dict,
        threshold=threshold,
    )

    return {
        "predicted_class": predicted_class,
        "display_label": display_label,
        "display_name": CLASS_DISPLAY_NAMES.get(predicted_class, predicted_class),
        "confidence": confidence,
        "probabilities": probability_dict,
        "inference_trace": inference_trace,
        "warning": warning,
        "disclaimer": MEDICAL_DISCLAIMER,
    }


def predict_pil_image(
    image: Any,
    model=None,
    model_path: Path = RESNET_MODEL_PATH,
    device: str | None = None,
    threshold: float = DISPLAY_CONFIDENCE_THRESHOLD,
) -> dict:
    """Predict the diagnosis class of one PIL image without saving it to disk."""
    torch, _ = _import_torch_and_transforms()

    device = device or get_device()
    model = model or load_resnet_model(model_path=model_path, device=device)
    transform = get_inference_transform()

    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probabilities_tensor = torch.softmax(logits, dim=1).squeeze(0).cpu()

    return _prediction_result(probabilities_tensor.tolist(), threshold)


def predict_pil_image_hog(
    image: Any,
    model=None,
    model_path: Path = HOG_SVM_MODEL_PATH,
    threshold: float = DISPLAY_CONFIDENCE_THRESHOLD,
) -> dict:
    """Predict one PIL image with the classical HOG + SVM pipeline."""
    import numpy as np

    model = model or load_hog_svm_model(model_path=model_path)
    features = _extract_hog_from_pil(image).reshape(1, -1)
    scores = np.asarray(model.decision_function(features))
    probabilities_array = scores_to_probabilities(scores)[0]
    result = _prediction_result(probabilities_array.tolist(), threshold)
    result["model_note"] = (
        "HOG + SVM uses uncalibrated one-vs-rest margins converted with softmax "
        "for display. Treat these scores as rough confidence indicators."
    )
    return result


def predict_image(
    image_path: Path,
    model=None,
    model_path: Path = RESNET_MODEL_PATH,
    device: str | None = None,
    threshold: float = DISPLAY_CONFIDENCE_THRESHOLD,
) -> dict:
    """Load one image path and return a prediction dictionary."""
    from PIL import Image

    with Image.open(image_path) as image:
        return predict_pil_image(
            image=image,
            model=model,
            model_path=model_path,
            device=device,
            threshold=threshold,
        )


def main() -> None:
    """Small CLI helper for manual testing."""
    if len(sys.argv) < 2:
        print("Usage: python src/inference.py path/to/image.jpg")
        return

    result = predict_image(Path(sys.argv[1]))
    print(result)


if __name__ == "__main__":
    main()
