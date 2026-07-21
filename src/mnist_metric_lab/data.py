"""Framework-agnostic MNIST loading and triplet generation.

Both the TensorFlow and the PyTorch backends consume the *same* numpy arrays
produced here. That is deliberate: a benchmark is only fair if every framework
sees identical data, and the triplet exercise is only reproducible if both
frameworks train on identical (anchor, positive, negative) index triples.

The loader downloads the raw IDX files once and caches them locally, so it does
not depend on ``keras.datasets`` or ``torchvision`` being installed. Images are
returned as ``float32`` in ``[0, 1]`` with shape ``(N, 28, 28)`` -- each backend
reshapes to its own channel convention (NHWC for TF, NCHW for PyTorch).
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np

# Yann LeCun's original host now rate-limits/refuses automated downloads, so we
# use two well-known public mirrors that serve the identical files.
_MIRRORS = (
    "https://storage.googleapis.com/cvdf-mirror/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

_DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "mnist"


@dataclass(frozen=True)
class MnistData:
    """Immutable container for the four MNIST splits (all numpy)."""

    x_train: np.ndarray  # (60000, 28, 28) float32 in [0, 1]
    y_train: np.ndarray  # (60000,) int64
    x_test: np.ndarray  # (10000, 28, 28) float32 in [0, 1]
    y_test: np.ndarray  # (10000,) int64

    @property
    def num_classes(self) -> int:
        return int(self.y_train.max()) + 1


def _download(filename: str, cache_dir: Path) -> Path:
    destination = cache_dir / filename
    if destination.exists():
        return destination
    cache_dir.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for mirror in _MIRRORS:
        try:
            with urlopen(mirror + filename, timeout=60) as response:
                payload = response.read()
            destination.write_bytes(payload)
            return destination
        except Exception as error:  # noqa: BLE001 - re-raised below if all mirrors fail
            last_error = error
    raise RuntimeError(
        f"Could not download {filename} from any mirror. Last error: {last_error}"
    )


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count, rows, cols = struct.unpack(">IIII", handle.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected magic number {magic} in {path}")
        buffer = handle.read(count * rows * cols)
    images = np.frombuffer(buffer, dtype=np.uint8).reshape(count, rows, cols)
    return images.astype(np.float32) / 255.0


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected magic number {magic} in {path}")
        buffer = handle.read(count)
    return np.frombuffer(buffer, dtype=np.uint8).astype(np.int64)


def load_mnist(cache_dir: Path | str | None = None) -> MnistData:
    """Load MNIST as numpy arrays, downloading and caching on first use."""
    cache = Path(cache_dir) if cache_dir is not None else _DEFAULT_CACHE
    paths = {key: _download(name, cache) for key, name in _FILES.items()}
    return MnistData(
        x_train=_read_idx_images(paths["train_images"]),
        y_train=_read_idx_labels(paths["train_labels"]),
        x_test=_read_idx_images(paths["test_images"]),
        y_test=_read_idx_labels(paths["test_labels"]),
    )


@dataclass(frozen=True)
class TripletIndices:
    """Index triples into an image array; backend-independent by construction."""

    anchor: np.ndarray
    positive: np.ndarray
    negative: np.ndarray

    def materialize(
        self, images: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return images[self.anchor], images[self.positive], images[self.negative]


def generate_triplet_indices(
    labels: np.ndarray, quantity: int, seed: int = 42
) -> TripletIndices:
    """Sample ``quantity`` (anchor, positive, negative) index triples.

    Mirrors the notebook logic: anchor and positive share a digit, negative is a
    different digit. Returning indices (not images) keeps the sampled triples
    identical across frameworks -- both backends gather from the same arrays.
    """
    rng = np.random.default_rng(seed)
    indices_by_digit = [np.where(labels == d)[0] for d in range(int(labels.max()) + 1)]
    num_digits = len(indices_by_digit)

    anchors = np.empty(quantity, dtype=np.int64)
    positives = np.empty(quantity, dtype=np.int64)
    negatives = np.empty(quantity, dtype=np.int64)

    for i in range(quantity):
        digit = int(rng.integers(0, num_digits))
        other = (digit + int(rng.integers(1, num_digits))) % num_digits
        anchor, positive = rng.choice(indices_by_digit[digit], size=2, replace=False)
        negative = rng.choice(indices_by_digit[other])
        anchors[i], positives[i], negatives[i] = anchor, positive, negative

    return TripletIndices(anchor=anchors, positive=positives, negative=negatives)
