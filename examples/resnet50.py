"""Frozen TorchVision ResNet-50 V2 weights, layer2 features, 7 x 7 spatial grid."""

import hashlib

import torch
from torch import nn
from torchvision.models import resnet50


class MyEncoder(nn.Module):
    name = "ResNet-50 (layer2)"

    def __init__(self, checkpoint=None):
        super().__init__()
        digest = "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"
        if checkpoint is None or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
            raise ValueError("Pass --checkpoint resnet50-11ad3fa6.pth. See docs/ENCODERS.md")
        net = resnet50(weights=None)
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.trunk = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, nn.AvgPool2d(4)
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))

    def encode(self, images):
        x = torch.as_tensor(images, device=self.mean.device).float() / 255
        x = ((x - self.mean) / self.std).permute(0, 3, 1, 2)
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, allow_tf32=False):
            return self.trunk(x)
