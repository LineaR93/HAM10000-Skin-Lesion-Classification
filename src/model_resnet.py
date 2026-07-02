from pathlib import Path
import sys

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

import torch.nn as nn
from torchvision import models


# ==============================================================================
# PARTE 4: DEEP LEARNING MODEL DEFINITION
# ==============================================================================


def build_resnet18(
    num_classes: int = 7,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    unfreeze_last_blocks: int = 2,
):
    """Create a ResNet18 model adapted for HAM10000 diagnosis classification."""
    # ResNet18 has already learned generic visual features from ImageNet. We
    # fine-tune the final layers on skin lesion images.
    try:
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    except AttributeError:
        model = models.resnet18(pretrained=pretrained)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

        # Unfreeze a small number of final blocks so the model can adapt to the
        # new dataset while keeping most ImageNet features stable.
        children = list(model.children())
        for block in children[-unfreeze_last_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
