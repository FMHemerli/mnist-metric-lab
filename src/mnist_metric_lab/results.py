"""Result containers shared by both backends.

Each backend trains a model and returns one of these, filled with numpy outputs
plus timing/device metadata. Everything downstream (evaluation, benchmark
reporting) is framework-agnostic because it only ever touches these objects.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .devices import DeviceInfo


@dataclass
class ClassifierResult:
    """Outcome of training the exercise-6 CNN classifier."""

    device: DeviceInfo
    train_seconds: float
    epochs: int
    num_train_images: int
    test_probabilities: np.ndarray  # (N_test, num_classes)
    y_test: np.ndarray  # (N_test,)
    history: dict[str, list[float]] = field(default_factory=dict)

    @property
    def predictions(self) -> np.ndarray:
        return self.test_probabilities.argmax(axis=1)

    @property
    def test_accuracy(self) -> float:
        return float((self.predictions == self.y_test).mean())

    @property
    def images_per_second(self) -> float:
        total = self.num_train_images * self.epochs
        return total / self.train_seconds if self.train_seconds > 0 else float("nan")

    def summary(self) -> dict:
        payload = {
            "exercise": "classifier",
            "train_seconds": round(self.train_seconds, 3),
            "images_per_second": round(self.images_per_second, 1),
            "test_accuracy": round(self.test_accuracy, 4),
            "epochs": self.epochs,
        }
        payload.update(self.device.as_dict())
        return payload


@dataclass
class EmbeddingResult:
    """Outcome of training the exercise-7 triplet embedding network."""

    device: DeviceInfo
    train_seconds: float
    epochs: int
    num_triplets: int
    embeddings_test: np.ndarray  # (N_test, embedding_dim)
    embeddings_fit: np.ndarray  # (fit_size, embedding_dim), for the kNN evaluator
    y_fit: np.ndarray
    y_test: np.ndarray
    losses: list[float] = field(default_factory=list)

    @property
    def triplets_per_second(self) -> float:
        total = self.num_triplets * self.epochs
        return total / self.train_seconds if self.train_seconds > 0 else float("nan")

    def summary(self) -> dict:
        payload = {
            "exercise": "embedding",
            "train_seconds": round(self.train_seconds, 3),
            "triplets_per_second": round(self.triplets_per_second, 1),
            "epochs": self.epochs,
            "final_loss": round(self.losses[-1], 5) if self.losses else None,
        }
        payload.update(self.device.as_dict())
        return payload

    def as_serializable(self) -> dict:
        data = self.summary()
        return {k: v for k, v in data.items()}


def to_json_dict(obj) -> dict:
    """Best-effort conversion of a dataclass summary to a JSON-safe dict."""
    if hasattr(obj, "summary"):
        return obj.summary()
    return asdict(obj)
