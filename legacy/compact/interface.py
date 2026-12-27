"""Inference only. Input is a frozen MobileNet V3 Small features[:12] NHWC vector.
This module does not import any training project or modify the original encoder.
"""

from pathlib import Path

import numpy as np
import torch


class InputMap(torch.nn.Module):
    def __init__(self, world: str, corrected: bool = True):
        super().__init__()
        if world not in ("X", "P"):
            raise ValueError("Choose X or P and use its matching reference system.")
        filename = Path(__file__).with_name(f"{world}.npz")
        with np.load(filename, allow_pickle=False) as f:
            self.register_buffer("mu", torch.from_numpy(f["mu"]))
            self.register_buffer(
                "weight", torch.from_numpy(f["updated" if corrected else "original"])
            )

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.shape[-1] != 4704:
            raise ValueError("Expected 4704 features per image, flattened in NHWC order.")
        code = (raw.float() - self.mu) @ self.weight
        return code - code.mean(dim=-1, keepdim=True)


def features(backbone, rgb: torch.Tensor) -> torch.Tensor:
    """Apply to the existing torchvision MobileNet V3 Small in eval mode."""
    if backbone.training or rgb.dtype != torch.uint8 or rgb.shape[-3:] != (224, 224, 3):
        raise ValueError("Use eval mode and a batch of 224 x 224 uint8 RGB images.")
    x = rgb.reshape(-1, 224, 224, 3).permute(0, 3, 1, 2).float() / 255.0
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    z = backbone.features[:12]((x - mean) / std)
    return z.permute(0, 2, 3, 1).reshape(*rgb.shape[:-3], 4704)
