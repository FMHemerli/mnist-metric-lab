"""Framework-free tests: triplet sampling correctness and reproducibility.

These run without TensorFlow or PyTorch installed -- they exercise only the
shared numpy core, which is exactly the part that guarantees a fair benchmark.
"""

from __future__ import annotations

import numpy as np

from mnist_metric_lab.data import generate_triplet_indices


def _fake_labels(per_class: int = 20, num_classes: int = 10) -> np.ndarray:
    return np.repeat(np.arange(num_classes), per_class)


def test_triplet_anchor_positive_share_label():
    labels = _fake_labels()
    triplets = generate_triplet_indices(labels, quantity=500, seed=0)
    assert np.all(labels[triplets.anchor] == labels[triplets.positive])


def test_triplet_negative_is_different_label():
    labels = _fake_labels()
    triplets = generate_triplet_indices(labels, quantity=500, seed=0)
    assert np.all(labels[triplets.anchor] != labels[triplets.negative])


def test_triplet_anchor_positive_are_distinct_indices():
    labels = _fake_labels()
    triplets = generate_triplet_indices(labels, quantity=500, seed=0)
    assert np.all(triplets.anchor != triplets.positive)


def test_triplet_generation_is_reproducible():
    labels = _fake_labels()
    a = generate_triplet_indices(labels, quantity=200, seed=123)
    b = generate_triplet_indices(labels, quantity=200, seed=123)
    assert np.array_equal(a.anchor, b.anchor)
    assert np.array_equal(a.positive, b.positive)
    assert np.array_equal(a.negative, b.negative)


def test_triplet_seed_changes_output():
    labels = _fake_labels()
    a = generate_triplet_indices(labels, quantity=200, seed=1)
    b = generate_triplet_indices(labels, quantity=200, seed=2)
    assert not np.array_equal(a.anchor, b.anchor)


def test_materialize_shapes():
    labels = _fake_labels()
    images = np.zeros((len(labels), 28, 28), dtype=np.float32)
    triplets = generate_triplet_indices(labels, quantity=64, seed=0)
    anchors, positives, negatives = triplets.materialize(images)
    assert anchors.shape == positives.shape == negatives.shape == (64, 28, 28)
