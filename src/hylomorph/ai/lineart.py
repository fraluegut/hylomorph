"""Line drawings from photos: Informative Drawings (Chan, Durand, Isola,
"Learning to generate line drawings that convey geometry and semantics",
CVPR 2022; code MIT, github.com/carolineec/informative-drawings).

A small image-to-image network trained to draw the lines a person would:
contours, folds and the edges of things that mean something (a sign, a
joint, a handle), not every edge of the texture or of the light. The
weights are the authors' "contour" style as republished for ControlNet's
line-art annotator (lllyasviel/Annotators: sk_model.pth fine, sk_model2.pth
coarse; 17 MB each), downloaded from Hugging Face on first use into the
usual cache.
"""

from __future__ import annotations

import functools

import numpy as np

REPO = "lllyasviel/Annotators"
WEIGHTS = {"fine": "sk_model.pth", "coarse": "sk_model2.pth"}


def _generator(residual_blocks: int = 3):
    from torch import nn

    def block(features: int) -> nn.Module:
        class Residual(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv_block = nn.Sequential(
                    nn.ReflectionPad2d(1),
                    nn.Conv2d(features, features, 3),
                    nn.InstanceNorm2d(features),
                    nn.ReLU(inplace=True),
                    nn.ReflectionPad2d(1),
                    nn.Conv2d(features, features, 3),
                    nn.InstanceNorm2d(features),
                )

            def forward(self, x):
                return x + self.conv_block(x)

        return Residual()

    class Generator(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model0 = nn.Sequential(
                nn.ReflectionPad2d(3),
                nn.Conv2d(3, 64, 7),
                nn.InstanceNorm2d(64),
                nn.ReLU(inplace=True),
            )
            self.model1 = nn.Sequential(
                nn.Conv2d(64, 128, 3, stride=2, padding=1),
                nn.InstanceNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, stride=2, padding=1),
                nn.InstanceNorm2d(256),
                nn.ReLU(inplace=True),
            )
            self.model2 = nn.Sequential(*[block(256) for _ in range(residual_blocks)])
            self.model3 = nn.Sequential(
                nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(128),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(64),
                nn.ReLU(inplace=True),
            )
            self.model4 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(64, 1, 7), nn.Sigmoid())

        def forward(self, x):
            return self.model4(self.model3(self.model2(self.model1(self.model0(x)))))

    return Generator()


@functools.cache
def model(style: str = "fine"):
    import torch
    from huggingface_hub import hf_hub_download

    from hylomorph.ai import device

    net = _generator()
    path = hf_hub_download(REPO, WEIGHTS[style])
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device()).eval()


def line_drawing(rgb: np.ndarray, style: str = "fine", long_side: int = 1536) -> np.ndarray:
    """(H, W, 3) uint8 photo -> (H, W) float32 ink 0–1 (1 = a line), the
    network run with the image's longer side at `long_side` pixels (the
    scale decides which details count as lines)."""
    import cv2
    import torch

    h, w = rgb.shape[:2]
    scale = long_side / max(h, w)
    sw, sh = max(8, round(w * scale / 8) * 8), max(8, round(h * scale / 8) * 8)
    small = cv2.resize(
        rgb[..., :3], (sw, sh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    )
    net = model(style)
    x = torch.from_numpy(small.astype(np.float32).transpose(2, 0, 1)[None] / 255.0).to(
        next(net.parameters()).device
    )
    with torch.no_grad():
        paper = net(x)[0, 0].float().cpu().numpy()
    ink = 1.0 - np.clip(paper, 0.0, 1.0)
    return cv2.resize(ink, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
