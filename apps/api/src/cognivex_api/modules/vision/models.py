"""CNN vs a tiny Vision Transformer for 32x32 inspection images.

CNN: convolution's inductive biases (locality, translation equivariance, pooling) make it data-
efficient. ViT: split the image into 4x4 patches, linearly embed each as a token, add learned
position embeddings and a [CLS] token, then run transformer encoder blocks. It has fewer built-in
assumptions, so it typically needs more data (or pre-training) to match a CNN on small datasets.
"""

import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # Global MAX pooling: "is there a defect anywhere?" is an existence question. Average
            # pooling dilutes a 5-pixel defect ~200x and trained unstably (stuck at chance, or
            # collapsing); max pooling converged reliably (measured: 0.96 vs 0.51 at 15 epochs).
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(32, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(self.features(x))
        return out


class TinyViT(nn.Module):
    def __init__(
        self,
        n_classes: int = 2,
        patch: int = 4,
        d: int = 48,
        depth: int = 2,
        heads: int = 4,
        size: int = 32,
    ) -> None:
        super().__init__()
        n_patches = (size // patch) ** 2
        self.embed = nn.Conv2d(1, d, patch, stride=patch)  # patchify + linear projection in one op
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n_patches + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x).flatten(2).transpose(1, 2)  # (B, N, d)
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], 1) + self.pos
        out: torch.Tensor = self.head(self.norm(self.encoder(tokens)[:, 0]))
        return out


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
