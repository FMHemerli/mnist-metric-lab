"""PyTorch modules mirroring the Keras architectures exactly.

The layer sizes and spatial reductions match the TF backend so the frameworks
train comparable models. Input is NCHW ``(N, 1, 28, 28)``. The flattened feature
size after two valid 3x3 convolutions and two 2x2 poolings is 64 * 5 * 5 = 1600
(28 -> 26 -> 13 -> 11 -> 5).
"""

from __future__ import annotations

import torch
from torch import nn

_FLATTEN_FEATURES = 64 * 5 * 5


class CnnClassifier(nn.Module):
    """Exercise 6 -- the supervised CNN. Outputs raw logits (10 classes)."""

    def __init__(
        self,
        conv1_filters: int = 32,
        conv2_filters: int = 64,
        dense_units: int = 128,
        dropout: float = 0.3,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, conv1_filters, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(conv1_filters, conv2_filters, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(_FLATTEN_FEATURES, dense_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class EmbeddingNetwork(nn.Module):
    """Exercise 7 -- maps an image to an L2-normalized embedding vector."""

    def __init__(
        self,
        conv1_filters: int = 32,
        conv2_filters: int = 64,
        dense_units: int = 128,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, conv1_filters, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(conv1_filters, conv2_filters, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(_FLATTEN_FEATURES, dense_units),
            nn.ReLU(),
            nn.Linear(dense_units, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = self.backbone(x)
        return nn.functional.normalize(embeddings, p=2, dim=1)  # unit sphere
