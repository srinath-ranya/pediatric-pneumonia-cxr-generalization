"""U-Net with a ResNet-34 encoder: 2 sigmoid outputs (patient's right lung, patient's left lung).

Same layer names as the training code, so the released state dict loads directly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Dec(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                               nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:] if s is not None else [2 * v for v in x.shape[-2:]], mode="nearest")
        return self.c(torch.cat([x, s], 1) if s is not None else x)


class UNet(nn.Module):
    def __init__(self, nout=2):
        super().__init__()
        import torchvision
        e = torchvision.models.resnet34(weights=None)
        self.l0 = nn.Sequential(e.conv1, e.bn1, e.relu)
        self.l1 = nn.Sequential(e.maxpool, e.layer1)
        self.l2, self.l3, self.l4 = e.layer2, e.layer3, e.layer4
        self.d4, self.d3, self.d2 = Dec(512, 256, 256), Dec(256, 128, 128), Dec(128, 64, 64)
        self.d1, self.d0 = Dec(64, 64, 32), Dec(32, 0, 16)
        self.head = nn.Conv2d(16, nout, 1)
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x (n,1,H,W) in [0,1]
        x = (x.expand(-1, 3, -1, -1) - self.m) / self.s
        f0 = self.l0(x); f1 = self.l1(f0); f2 = self.l2(f1); f3 = self.l3(f2); f4 = self.l4(f3)
        y = self.d4(f4, f3); y = self.d3(y, f2); y = self.d2(y, f1); y = self.d1(y, f0); y = self.d0(y, None)
        return self.head(y)
