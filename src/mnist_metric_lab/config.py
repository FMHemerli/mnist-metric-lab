"""Shared hyperparameters for both exercises and both backends.

Keeping these in one place is what makes the TensorFlow vs PyTorch comparison
meaningful: identical architecture sizes, identical optimizer settings, identical
training budget. The defaults reproduce the notebook exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

SEED = 42


@dataclass(frozen=True)
class ClassifierConfig:
    """Exercise 6 -- the supervised CNN digit classifier."""

    conv1_filters: int = 32
    conv2_filters: int = 64
    dense_units: int = 128
    dropout: float = 0.3
    num_classes: int = 10
    epochs: int = 3
    batch_size: int = 128
    validation_split: float = 0.1
    learning_rate: float = 1e-3  # Keras Adam default; PyTorch matches it explicitly


@dataclass(frozen=True)
class EmbeddingConfig:
    """Exercise 7 -- the triplet-loss metric-learning network."""

    conv1_filters: int = 32
    conv2_filters: int = 64
    dense_units: int = 128
    embedding_dim: int = 64
    margin: float = 0.5
    num_triplets: int = 30_000
    epochs: int = 3
    batch_size: int = 128
    learning_rate: float = 1e-3
    knn_neighbors: int = 5
    knn_fit_size: int = 10_000  # embeddings used to fit the kNN evaluator
