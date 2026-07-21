"""TensorFlow/Keras implementation of both exercises.

Import this subpackage only when TensorFlow is installed. On AMD RDNA4 hardware
GPU support here is unreliable; see the project README for the details.
"""

from .classifier import train_classifier
from .embedding import train_embedding

__all__ = ["train_classifier", "train_embedding"]
