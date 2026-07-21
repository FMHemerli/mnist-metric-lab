"""PyTorch implementation of both exercises.

Import this subpackage only when PyTorch is installed. On AMD RDNA4 hardware this
is the reliable GPU path: the PyTorch ROCm build drives the card through the
``torch.cuda`` API. See the project README for setup details.
"""

from .classifier import train_classifier
from .embedding import train_embedding

__all__ = ["train_classifier", "train_embedding"]
