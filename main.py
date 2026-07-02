import sys
import time

from src.data import prepare_splits
from src.evaluate import evaluate_models
from src.train_hog_svm import train_hog_svm
from src.train_resnet import train_resnet
from src.utils import print_section


def run_step(title: str, callback):
    """Run one pipeline step with a readable timer."""
    print_section(title)
    started_at = time.perf_counter()
    result = callback()
    elapsed = time.perf_counter() - started_at
    print(f"\nFinished {title} in {elapsed / 60:.1f} min.")
    return result


def main() -> None:
    """Run the complete project workflow from one entry point."""
    if len(sys.argv) > 1:
        print("Usage: python main.py")
        raise SystemExit(2)

    print_section("HAM10000 SKIN LESION CLASSIFICATION PIPELINE")

    run_step("1. Prepare train/validation/test split", prepare_splits)
    run_step("2. Train HOG + SVM baseline", train_hog_svm)
    run_step("3. Train ResNet18", train_resnet)
    run_step("4. Evaluate final models on test split", evaluate_models)

    print_section("PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
