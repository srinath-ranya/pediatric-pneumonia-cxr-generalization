"""Wavelet-input models: fixed front-end (wavescreen.wavelets) -> per-band standardisation -> backbone.

Model names (usable wherever lcrp takes a model name):  wav:<frontend spec>:<backbone>
  e.g. wav:haar-p2:cnn   wav:db4-ll2:lin   wav:ghm-ghm_full:r18s1   wav:sym4-p3:r18s2   wav:haar-p2:vitp8

Backbones (C = front-end channels, S = front-end size, 56 for level-2 reps):
  lin     logistic regression on all coefficients (BN -> flatten -> linear)                         fully connected
  mlp     flatten -> 256 -> ReLU -> dropout 0.5 -> 4                                                fully connected
  cnn     small CNN from scratch: 4 stages of [conv3x3-BN-ReLU] x2 (32-64-128-256), max-pool between,
          global average pool, dropout 0.2, linear                                                  ~1.2 M params
  cnns    the same with half the widths (16-32-64-128)                                              ~0.3 M params
  r18s1   ImageNet ResNet-18 without its stem (7x7 conv + max-pool): a new 3x3 conv C->64 + BN + ReLU,
          then pretrained layer1-layer4. The wavelet does the stem's 4x downsampling.
  r18s2   the same entering at layer2 (layer1 skipped): new 3x3 conv C->64, then layer2-layer4
  mnv3s   ImageNet MobileNetV3-Small with its first conv (stride 2) replaced by a stride-1 3x3 conv C->16
  vitp4 / vitp8   ImageNet ViT-Tiny (timm) at img_size S, patch 4 or 8, in_chans C; timm resamples the pretrained
          patch embedding and position embeddings. A 4x4 patch of a level-2 packet covers the same 16x16 pixels as
          ViT-Tiny's own patch (same token count); patch 8 gives 4x fewer tokens.
Pretrained backbones use ImageNet weights for everything except the new input layer (and the head).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models as tvm

from wavescreen.wavelets import build_frontend

BACKBONES = ("lin", "mlp", "cnn", "cnns", "r18s1", "r18s2", "mnv3s", "vitp4", "vitp8")
VIT_TIMM = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SmallCNN(nn.Module):
    def __init__(self, cin, num_classes, widths=(32, 64, 128, 256), dropout=0.2):
        super().__init__()
        layers, c = [], cin
        for i, w in enumerate(widths):
            layers += [conv_bn(c, w), conv_bn(w, w)]
            if i < len(widths) - 1:
                layers.append(nn.MaxPool2d(2))
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


class ResNet18Entry(nn.Module):
    def __init__(self, cin, num_classes, entry: int, pretrained: bool):
        super().__init__()
        r = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.adapter = conv_bn(cin, 64)
        stages = [r.layer1, r.layer2, r.layer3, r.layer4][entry - 1:]
        self.body = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(self.pool(self.body(self.adapter(x))), 1))


def mobilenet_small(cin, num_classes, pretrained):
    m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    m.features[0][0] = nn.Conv2d(cin, 16, 3, 1, 1, bias=False)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    return m


def vit_tiny(cin, size, patch, num_classes, pretrained):
    import timm
    local = Path(os.environ.get("HF_HOME", "models/hf")) / "manual" / f"{VIT_TIMM}.safetensors"
    overlay = {"file": str(local)} if pretrained and local.exists() else None
    return timm.create_model(VIT_TIMM, pretrained=pretrained, num_classes=num_classes, img_size=size,
                             patch_size=patch, in_chans=cin, pretrained_cfg_overlay=overlay)


class WaveletNet(nn.Module):
    def __init__(self, frontend: nn.Module, backbone: nn.Module):
        super().__init__()
        self.frontend = frontend
        self.norm = nn.BatchNorm2d(frontend.out_ch, affine=False)  # per-band standardisation (running statistics)
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(self.norm(self.frontend(x)))


def parse(name: str):
    parts = name.split(":")
    if len(parts) != 3 or parts[0] != "wav" or parts[2] not in BACKBONES:
        raise ValueError(f"Wavelet model names are wav:<frontend>:<backbone>, backbone in {BACKBONES}; got {name}")
    return parts[1], parts[2]


def build_wavelet_model(name: str, num_classes: int, pretrained: bool, size: int = 224) -> nn.Module:
    spec, bb = parse(name)
    fe = build_frontend(spec, size)
    C, S = fe.out_ch, fe.out_size
    if bb == "lin":
        body = nn.Sequential(nn.Flatten(), nn.Linear(C * S * S, num_classes))
    elif bb == "mlp":
        body = nn.Sequential(nn.Flatten(), nn.Linear(C * S * S, 256), nn.ReLU(inplace=True), nn.Dropout(0.5),
                             nn.Linear(256, num_classes))
    elif bb == "cnn":
        body = SmallCNN(C, num_classes)
    elif bb == "cnns":
        body = SmallCNN(C, num_classes, widths=(16, 32, 64, 128))
    elif bb in ("r18s1", "r18s2"):
        body = ResNet18Entry(C, num_classes, int(bb[-1]), pretrained)
    elif bb == "mnv3s":
        body = mobilenet_small(C, num_classes, pretrained)
    else:
        body = vit_tiny(C, S, int(bb[4:]), num_classes, pretrained)
    return WaveletNet(fe, body)
