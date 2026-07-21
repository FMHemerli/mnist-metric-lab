"""mnist-metric-lab: MNIST classification (ex. 6) and triplet-loss metric
learning (ex. 7) implemented twice -- TensorFlow/Keras and PyTorch -- over shared
numpy data, so the two frameworks can be benchmarked head to head.
"""

from __future__ import annotations

from importlib import import_module

from .config import SEED, ClassifierConfig, EmbeddingConfig
from .data import (
    MnistData,
    TripletIndices,
    generate_triplet_indices,
    load_mnist,
)

__all__ = [
    "SEED",
    "ClassifierConfig",
    "EmbeddingConfig",
    "MnistData",
    "TripletIndices",
    "generate_triplet_indices",
    "load_mnist",
    "get_backend",
]

_BACKENDS = {
    "tf": "mnist_metric_lab.tf_backend",
    "tensorflow": "mnist_metric_lab.tf_backend",
    "torch": "mnist_metric_lab.torch_backend",
    "pytorch": "mnist_metric_lab.torch_backend",
}


def get_backend(name: str):
    """Return the backend module for ``name`` (``tf``/``torch``).

    Imported lazily so that using one framework never requires the other to be
    installed.
    """
    key = name.lower()
    if key not in _BACKENDS:
        raise ValueError(
            f"Unknown backend {name!r}. Choose one of: {sorted(set(_BACKENDS))}"
        )
    return import_module(_BACKENDS[key])
