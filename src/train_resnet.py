from pathlib import Path
import sys

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEVICE,
    FIGURES_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    METRICS_DIR,
    NUM_EPOCHS,
    NUM_WORKERS,
    RANDOM_STATE,
    RESNET_MODEL_PATH,
    SPLITS_CSV_PATH,
    DEFAULT_IMBALANCE_STRATEGY,
    resolve_project_path,
)
from src.model_resnet import build_resnet18
from src.utils import print_section, set_seed


# ==============================================================================
# PARTE 5: DEEP LEARNING TRAINING - RESNET18 TRANSFER LEARNING
# ==============================================================================


class SkinLesionDataset(Dataset):
    """PyTorch Dataset that reads images listed in the split CSV file."""

    def __init__(self, dataframe: pd.DataFrame, transform=None, return_path: bool = False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.return_path = return_path

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int):
        row = self.dataframe.iloc[index]
        image_path = resolve_project_path(row["image_path"])
        label = CLASS_TO_IDX[row["label"]]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)

        if self.return_path:
            return image, label, str(image_path)
        return image, label


class FocalLoss(nn.Module):
    """Cross-entropy variant that down-weights already easy examples."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        if weight is not None:
            self.register_buffer("weight", weight.detach().clone().float())
        else:
            self.weight = None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
        )
        probabilities = torch.softmax(logits, dim=1)
        target_probabilities = probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_factor = (1.0 - target_probabilities).pow(self.gamma)
        loss = focal_factor * ce_loss

        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        if self.weight is not None:
            sample_weights = self.weight[targets]
            return loss.sum() / sample_weights.sum().clamp_min(1e-12)
        return loss.mean()


def load_splits(split_path: Path = SPLITS_CSV_PATH) -> pd.DataFrame:
    """Load the split CSV produced by src/data.py."""
    split_path = Path(split_path)
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_path}. Run python src/data.py first."
        )
    return pd.read_csv(split_path)


def get_transforms(split: str, augmentation_strength: str = "basic"):
    """Return torchvision transforms for train or validation/test splits."""
    if split == "train":
        if augmentation_strength == "strong":
            return transforms.Compose(
                [
                    transforms.RandomResizedCrop(
                        IMG_SIZE,
                        scale=(0.70, 1.0),
                        ratio=(0.90, 1.10),
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomRotation(degrees=25),
                    transforms.ColorJitter(
                        brightness=0.18,
                        contrast=0.18,
                        saturation=0.12,
                        hue=0.02,
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                    transforms.RandomErasing(
                        p=0.15,
                        scale=(0.02, 0.08),
                        ratio=(0.3, 3.3),
                        value="random",
                    ),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def create_dataloader(
    dataframe: pd.DataFrame,
    split: str,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    return_path: bool = False,
    sampler: WeightedRandomSampler | None = None,
    augmentation_strength: str = "basic",
    num_workers: int = NUM_WORKERS,
) -> DataLoader:
    """Create a DataLoader for one split."""
    dataset = SkinLesionDataset(
        dataframe=dataframe,
        transform=get_transforms(split, augmentation_strength=augmentation_strength),
        return_path=return_path,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False if sampler is not None else shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=DEVICE == "cuda",
        persistent_workers=num_workers > 0,
    )


def compute_class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """Compute inverse-frequency class weights for CrossEntropyLoss."""
    counts = train_df["label"].map(CLASS_TO_IDX).value_counts().to_dict()
    total = len(train_df)
    weights = []

    for class_index in range(len(CLASS_NAMES)):
        class_count = counts.get(class_index, 0)
        if class_count == 0:
            weights.append(0.0)
        else:
            weights.append(total / (len(CLASS_NAMES) * class_count))

    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_sampler(train_df: pd.DataFrame) -> WeightedRandomSampler:
    """Create a replacement sampler that gives rare classes higher probability."""
    labels = train_df["label"].map(CLASS_TO_IDX).to_numpy()
    counts = pd.Series(labels).value_counts().to_dict()
    sample_weights = [1.0 / counts[label] for label in labels]
    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator,
    )


def build_training_criterion(
    train_df: pd.DataFrame,
    strategy: str = "weighted_loss",
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
) -> nn.Module:
    """Build the loss function for the selected imbalance strategy."""
    class_weights = compute_class_weights(train_df).to(DEVICE)
    if strategy == "focal_loss":
        return FocalLoss(weight=class_weights, gamma=focal_gamma)
    if strategy == "balanced_sampler":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)


def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device: str,
    scheduler=None,
    gradient_clip_norm: float | None = None,
    use_amp: bool = False,
    scaler=None,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    running_loss = 0.0
    total_samples = 0
    amp_enabled = use_amp and device == "cuda"

    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()
            if gradient_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / total_samples


def build_scheduler(
    scheduler_name: str,
    optimizer,
    num_epochs: int,
    steps_per_epoch: int,
    learning_rate: float,
):
    """Build the requested learning-rate scheduler and its stepping mode."""
    if scheduler_name == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=learning_rate,
            epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.12,
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=100.0,
        )
        return scheduler, "batch"

    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=learning_rate / 100.0,
        )
        return scheduler, "epoch"

    if scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3,
        )
        return scheduler, "plateau"

    if scheduler_name == "none":
        return None, "none"

    raise ValueError("scheduler_name must be one of: onecycle, cosine, plateau, none")


def evaluate_one_epoch(model, dataloader, criterion, device: str) -> dict[str, float]:
    """Evaluate the model and return validation metrics."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total_samples = 0
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)
            predictions = torch.argmax(logits, dim=1)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            correct += (predictions == labels).sum().item()
            total_samples += batch_size
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())

    return {
        "val_loss": running_loss / total_samples,
        "val_accuracy": correct / total_samples,
        "val_balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "val_precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "val_recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "val_f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "val_f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def plot_training_curves(history: pd.DataFrame, save_path: Path) -> None:
    """Save loss and validation metric curves."""
    save_path = Path(save_path)
    save_path.parent.mkdir(exist_ok=True, parents=True)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["epoch"], history["train_loss"], marker="o", label="train")
    plt.plot(history["epoch"], history["val_loss"], marker="o", label="val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["epoch"], history["val_accuracy"], marker="o", color="seagreen")
    if "val_f1_macro" in history:
        plt.plot(history["epoch"], history["val_f1_macro"], marker="o", color="darkorange", label="macro F1")
        plt.legend(["accuracy", "macro F1"])
    plt.title("Validation metrics")
    plt.xlabel("Epoch")
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()


def train_resnet(
    num_epochs: int = NUM_EPOCHS,
    patience: int = 18,
    freeze_backbone: bool = False,
    imbalance_strategy: str = DEFAULT_IMBALANCE_STRATEGY,
    focal_gamma: float = 2.0,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    scheduler_name: str = "onecycle",
    augmentation_strength: str = "strong",
    label_smoothing: float = 0.05,
    gradient_clip_norm: float | None = 1.0,
    use_amp: bool = True,
    num_workers: int = NUM_WORKERS,
) -> pd.DataFrame:
    """Fine-tune ResNet18 and save the best validation checkpoint."""
    print_section("PARTE 5: TRAINING DEEP LEARNING MODEL - RESNET18")
    set_seed(RANDOM_STATE)

    splits = load_splits()
    train_df = splits[splits["split"] == "train"].copy()
    val_df = splits[splits["split"] == "val"].copy()

    if imbalance_strategy not in {"weighted_loss", "balanced_sampler", "focal_loss"}:
        raise ValueError(
            "imbalance_strategy must be one of: weighted_loss, balanced_sampler, focal_loss"
        )
    if augmentation_strength not in {"basic", "strong"}:
        raise ValueError("augmentation_strength must be one of: basic, strong")

    sampler = build_weighted_sampler(train_df) if imbalance_strategy == "balanced_sampler" else None
    train_loader = create_dataloader(
        train_df,
        "train",
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        augmentation_strength=augmentation_strength,
        num_workers=num_workers,
    )
    val_loader = create_dataloader(
        val_df,
        "val",
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = build_resnet18(
        num_classes=len(CLASS_NAMES),
        pretrained=True,
        freeze_backbone=freeze_backbone,
    )
    model.to(DEVICE)

    criterion = build_training_criterion(
        train_df=train_df,
        strategy=imbalance_strategy,
        focal_gamma=focal_gamma,
        label_smoothing=label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler, scheduler_step_mode = build_scheduler(
        scheduler_name=scheduler_name,
        optimizer=optimizer,
        num_epochs=num_epochs,
        steps_per_epoch=len(train_loader),
        learning_rate=learning_rate,
    )
    amp_enabled = use_amp and DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    print(
        "Training config | "
        f"device={DEVICE} | epochs={num_epochs} | patience={patience} | "
        f"batch_size={batch_size} | lr={learning_rate} | weight_decay={weight_decay} | "
        f"scheduler={scheduler_name} | augmentation={augmentation_strength} | "
        f"imbalance={imbalance_strategy} | label_smoothing={label_smoothing} | "
        f"amp={amp_enabled}"
    )

    history_rows = []
    best_val_f1_macro = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE,
            scheduler=scheduler if scheduler_step_mode == "batch" else None,
            gradient_clip_norm=gradient_clip_norm,
            use_amp=amp_enabled,
            scaler=scaler,
        )
        val_metrics = evaluate_one_epoch(model, val_loader, criterion, DEVICE)
        if scheduler_step_mode == "plateau":
            scheduler.step(val_metrics["val_f1_macro"])
        elif scheduler_step_mode == "epoch":
            scheduler.step()

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                **val_metrics,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "is_best": val_metrics["val_f1_macro"] > best_val_f1_macro,
            }
        )

        print(
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"val_accuracy={val_metrics['val_accuracy']:.4f} | "
            f"val_balanced_accuracy={val_metrics['val_balanced_accuracy']:.4f} | "
            f"val_f1_macro={val_metrics['val_f1_macro']:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        if val_metrics["val_f1_macro"] > best_val_f1_macro:
            best_val_f1_macro = val_metrics["val_f1_macro"]
            epochs_without_improvement = 0
            RESNET_MODEL_PATH.parent.mkdir(exist_ok=True, parents=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": CLASS_TO_IDX,
                    "img_size": IMG_SIZE,
                    "best_val_f1_macro": best_val_f1_macro,
                    "best_val_accuracy": val_metrics["val_accuracy"],
                    "best_val_balanced_accuracy": val_metrics["val_balanced_accuracy"],
                    "selection_metric": "val_f1_macro",
                    "imbalance_strategy": imbalance_strategy,
                    "focal_gamma": focal_gamma if imbalance_strategy == "focal_loss" else None,
                    "epoch": epoch,
                    "hyperparameters": {
                        "num_epochs": num_epochs,
                        "patience": patience,
                        "batch_size": batch_size,
                        "learning_rate": learning_rate,
                        "weight_decay": weight_decay,
                        "scheduler": scheduler_name,
                        "augmentation_strength": augmentation_strength,
                        "label_smoothing": label_smoothing,
                        "gradient_clip_norm": gradient_clip_norm,
                        "use_amp": amp_enabled,
                        "freeze_backbone": freeze_backbone,
                    },
                },
                RESNET_MODEL_PATH,
            )
            print(f"Saved new best model to: {RESNET_MODEL_PATH}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping: validation macro F1 did not improve.")
            break

    history = pd.DataFrame(history_rows)
    history_path = METRICS_DIR / "resnet18_history.csv"
    history.to_csv(history_path, index=False)
    plot_training_curves(history, FIGURES_DIR / "resnet18_training_curves.png")
    print(f"Saved training history to: {history_path}")

    return history


def main() -> None:
    """Train ResNet18 with the project defaults."""
    if len(sys.argv) > 1:
        print("Usage: python src/train_resnet.py")
        raise SystemExit(2)

    train_resnet()


if __name__ == "__main__":
    main()
