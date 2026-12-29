"""LCRP models: the paper's AlexNet (Fig. 4) and the transfer baselines ResNet50 and VGG16 (Tables 2 and 3),
plus the Step 2d standard baselines (torchvision CNNs and timm vision transformers), all with ImageNet weights."""

from __future__ import annotations

from pathlib import Path

import torch.nn as nn
from torchvision import models as tvm

INPUT_SIZE = {
    "alexnet": 227, "resnet50": 224, "vgg16": 224,
    # Step 2d baselines (D-020)
    "resnet18": 224, "densenet121": 224, "efficientnet_b0": 224, "mobilenet_v3_large": 224,
    "mobilenet_v3_small": 224, "squeezenet1_1": 224, "vit_tiny": 224, "deit_small": 224,
}

# timm model names (weights download to $HF_HOME, set to models/hf by lcrp.train / lcrp.cv)
TIMM_NAMES = {
    "vit_tiny": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
    "deit_small": "deit_small_patch16_224.fb_in1k",
}


class PaperAlexNet(nn.Module):
    """AlexNet as drawn in Fig. 4 of the paper (227x227x3 input, 96-384-384-256 kernels, 4096-4096 FC).

    conv3/conv4 use 3x3 kernels: the figure labels them 5x5 pad 1, but its own size formula
    (13 + 2*1 - 3)/1 + 1 = 13 uses kernel 3, as in the original AlexNet. Dropout 0.5 before each
    FC layer follows the original AlexNet; the paper does not mention it.
    """

    def __init__(self, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, 11, stride=4), nn.ReLU(inplace=True),            # 227 -> 55
            nn.MaxPool2d(3, stride=2),                                        # 55 -> 27 (overlapping)
            nn.Conv2d(96, 256, 5, padding=2), nn.ReLU(inplace=True),          # 27
            nn.MaxPool2d(3, stride=2),                                        # 27 -> 13
            nn.Conv2d(256, 384, 3, padding=1), nn.ReLU(inplace=True),         # 13
            nn.Conv2d(384, 384, 3, padding=1), nn.ReLU(inplace=True),         # 13
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(inplace=True),         # 13
            nn.MaxPool2d(3, stride=2),                                        # 13 -> 6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(4096, 4096), nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def is_wavelet(name: str) -> bool:
    return name.startswith("wav:")


def input_size(name: str) -> int:
    """Crop size fed to the model. Wavelet models (wav:<frontend>:<backbone>, package wavescreen) take the same 224
    crop as the baselines and apply the wavelet transform inside the model."""
    if is_wavelet(name):
        return 224
    return INPUT_SIZE[name]


def check_model_name(name: str) -> str:
    """argparse type: a key of INPUT_SIZE or a valid wavelet model name."""
    if name in INPUT_SIZE:
        return name
    if is_wavelet(name):
        from wavescreen.models import parse
        parse(name)
        return name
    raise ValueError(f"unknown model {name}")


def safe_name(name: str) -> str:
    """Model name usable in a Windows folder name (':' is not allowed)."""
    return name.replace(":", "_")


def build_model(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    """Pretrained weights download to $TORCH_HOME (set to models/torch by lcrp.train)."""
    if is_wavelet(name):
        from wavescreen.models import build_wavelet_model
        return build_wavelet_model(name, num_classes, pretrained)
    if name == "alexnet":
        if pretrained:
            raise ValueError("The paper's AlexNet (96 conv1 kernels) has no ImageNet weights; train from scratch.")
        return PaperAlexNet(num_classes)
    if name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "vgg16":
        m = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
        return m
    if name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "densenet121":
        m = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        return m
    if name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if name in ("mobilenet_v3_large", "mobilenet_v3_small"):
        fn = getattr(tvm, name)
        w = getattr(tvm, "MobileNet_V3_Large_Weights" if name.endswith("large") else "MobileNet_V3_Small_Weights")
        m = fn(weights=w.IMAGENET1K_V1 if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        return m
    if name == "squeezenet1_1":
        m = tvm.squeezenet1_1(weights=tvm.SqueezeNet1_1_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Conv2d(m.classifier[1].in_channels, num_classes, kernel_size=1)
        return m
    if name in TIMM_NAMES:
        import os
        import timm
        # Weights are read from models/hf/manual/<timm name>.safetensors if present (downloaded with curl because the
        # Hugging Face client fails behind the local antivirus HTTPS proxy); otherwise timm downloads them.
        local = Path(os.environ.get("HF_HOME", "models/hf")) / "manual" / f"{TIMM_NAMES[name]}.safetensors"
        overlay = {"file": str(local)} if pretrained and local.exists() else None
        return timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=num_classes,
                                 pretrained_cfg_overlay=overlay)
    raise ValueError(f"Unknown model: {name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
