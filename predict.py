from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image

from src.inference import predict_pil_image


def top_k_probabilities(probabilities: dict[str, float], k: int = 3) -> dict[str, float]:
    return dict(
        sorted(
            probabilities.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:k]
    )


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/image.jpg")
        raise SystemExit(2)

    image_path = Path(sys.argv[1])
    with Image.open(image_path) as image:
        result = predict_pil_image(image)

    output = {
        "model": "resnet18",
        "image_path": str(image_path),
        "predicted_class": result["predicted_class"],
        "display_name": result["display_name"],
        "confidence": result["confidence"],
        "top_probabilities": top_k_probabilities(result["probabilities"]),
        "warning": result["warning"],
        "disclaimer": result["disclaimer"],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
