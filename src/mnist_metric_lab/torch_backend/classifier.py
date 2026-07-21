"""Exercise 6 -- MNIST CNN classifier in PyTorch."""

from __future__ import annotations

import time

import numpy as np

from ..config import SEED, ClassifierConfig
from ..data import MnistData
from ..devices import describe_torch, resolve_torch_device
from ..results import ClassifierResult


def _to_nchw(images: np.ndarray):
    import torch

    # (N, 28, 28) -> (N, 1, 28, 28)
    return torch.from_numpy(images).unsqueeze(1)


def train_classifier(
    data: MnistData, config: ClassifierConfig | None = None
) -> ClassifierResult:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from .models import CnnClassifier

    config = config or ClassifierConfig()
    torch.manual_seed(SEED)
    device = resolve_torch_device()

    # Hold out a validation split (last fraction) to mirror Keras' validation_split.
    n_total = data.x_train.shape[0]
    n_val = int(n_total * config.validation_split)
    n_train = n_total - n_val

    x_train = _to_nchw(data.x_train[:n_train])
    y_train = torch.from_numpy(data.y_train[:n_train])
    x_val = _to_nchw(data.x_train[n_train:])
    y_val = torch.from_numpy(data.y_train[n_train:])

    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=config.batch_size,
        shuffle=True,
    )

    model = CnnClassifier(
        conv1_filters=config.conv1_filters,
        conv2_filters=config.conv2_filters,
        dense_units=config.dense_units,
        dropout=config.dropout,
        num_classes=config.num_classes,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    history: dict[str, list[float]] = {"loss": [], "val_accuracy": []}

    start = time.perf_counter()
    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= n_train

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val.to(device))
            val_acc = (val_logits.argmax(1).cpu() == y_val).float().mean().item()
        history["loss"].append(epoch_loss)
        history["val_accuracy"].append(val_acc)
        print(
            f"epoch {epoch + 1}/{config.epochs} - loss {epoch_loss:.4f} "
            f"- val_accuracy {val_acc:.4f}"
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        x_test = _to_nchw(data.x_test).to(device)
        logits = model(x_test)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()

    return ClassifierResult(
        device=describe_torch(),
        train_seconds=elapsed,
        epochs=config.epochs,
        num_train_images=n_train,
        test_probabilities=probabilities,
        y_test=data.y_test,
        history=history,
    )
