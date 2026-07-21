"""Exercise 7 -- MNIST triplet-loss embedding network in PyTorch.

Same squared-euclidean margin loss as the TF backend:

    L = mean( max( d(a, p) - d(a, n) + margin, 0 ) )
"""

from __future__ import annotations

import time

import numpy as np

from ..config import SEED, EmbeddingConfig
from ..data import MnistData, TripletIndices, generate_triplet_indices
from ..devices import describe_torch, resolve_torch_device
from ..results import EmbeddingResult


def _to_nchw(images: np.ndarray):
    import torch

    return torch.from_numpy(images).unsqueeze(1)


def _embed_all(model, images: np.ndarray, device, batch_size: int = 512) -> np.ndarray:
    import torch

    model.eval()
    outputs = []
    with torch.no_grad():
        tensor = _to_nchw(images)
        for start in range(0, tensor.size(0), batch_size):
            batch = tensor[start : start + batch_size].to(device)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def train_embedding(
    data: MnistData,
    config: EmbeddingConfig | None = None,
    triplets: TripletIndices | None = None,
) -> EmbeddingResult:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from .models import EmbeddingNetwork

    config = config or EmbeddingConfig()
    torch.manual_seed(SEED)
    device = resolve_torch_device()

    if triplets is None:
        triplets = generate_triplet_indices(
            data.y_train, config.num_triplets, seed=SEED
        )

    anchors, positives, negatives = triplets.materialize(data.x_train)
    loader = DataLoader(
        TensorDataset(_to_nchw(anchors), _to_nchw(positives), _to_nchw(negatives)),
        batch_size=config.batch_size,
        shuffle=True,
    )

    model = EmbeddingNetwork(
        conv1_filters=config.conv1_filters,
        conv2_filters=config.conv2_filters,
        dense_units=config.dense_units,
        embedding_dim=config.embedding_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    losses: list[float] = []
    start = time.perf_counter()
    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        seen = 0
        for anchor, positive, negative in loader:
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)
            optimizer.zero_grad()
            emb_a, emb_p, emb_n = model(anchor), model(positive), model(negative)
            dist_ap = torch.sum((emb_a - emb_p) ** 2, dim=-1)
            dist_an = torch.sum((emb_a - emb_n) ** 2, dim=-1)
            loss = torch.clamp(dist_ap - dist_an + config.margin, min=0.0).mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * anchor.size(0)
            seen += anchor.size(0)
        epoch_loss /= seen
        losses.append(epoch_loss)
        print(f"epoch {epoch + 1}/{config.epochs} - loss {epoch_loss:.5f}")
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    fit_size = min(config.knn_fit_size, data.x_train.shape[0])
    embeddings_fit = _embed_all(model, data.x_train[:fit_size], device)
    embeddings_test = _embed_all(model, data.x_test, device)

    return EmbeddingResult(
        device=describe_torch(),
        train_seconds=elapsed,
        epochs=config.epochs,
        num_triplets=config.num_triplets,
        embeddings_test=embeddings_test,
        embeddings_fit=embeddings_fit,
        y_fit=data.y_train[:fit_size],
        y_test=data.y_test,
        losses=losses,
    )
