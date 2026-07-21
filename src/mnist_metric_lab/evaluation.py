"""Framework-agnostic evaluation and plotting.

Everything here takes numpy arrays (predictions or embeddings) so it works
identically whether the model was trained with TensorFlow or PyTorch. This is
where the exercises' analysis steps live: confusion matrix and error gallery for
the classifier (ex. 6), and kNN accuracy, t-SNE projection and similarity search
for the embeddings (ex. 7).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def knn_accuracy(
    embeddings_fit: np.ndarray,
    y_fit: np.ndarray,
    embeddings_test: np.ndarray,
    y_test: np.ndarray,
    n_neighbors: int = 5,
) -> float:
    """kNN accuracy over embeddings -- ex. 7's proof that similar digits cluster."""
    from sklearn.neighbors import KNeighborsClassifier

    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(embeddings_fit, y_fit)
    return float(knn.score(embeddings_test, y_test))


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, output_path: Path | str
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
    ax.set_title("Confusion matrix -- which digits get confused?")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def plot_error_gallery(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path | str,
    max_errors: int = 16,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrong = np.where(y_pred != y_true)[0][:max_errors]
    cols = 8
    rows = int(np.ceil(len(wrong) / cols)) or 1
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.8))
    for ax, i in zip(np.atleast_1d(axes).ravel(), wrong):
        ax.imshow(images[i].squeeze(), cmap="gray")
        ax.set_title(f"is {y_true[i]}, said {y_pred[i]}", fontsize=9)
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[len(wrong):]:
        ax.axis("off")
    fig.suptitle("Model errors -- would you get them all right?")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def plot_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: Path | str,
    sample: int = 3000,
    seed: int = 42,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample = min(sample, len(embeddings))
    projection = TSNE(n_components=2, random_state=seed).fit_transform(
        embeddings[:sample]
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    scatter = ax.scatter(
        projection[:, 0], projection[:, 1], c=labels[:sample], cmap="tab10", s=6
    )
    fig.colorbar(scatter, label="digit")
    ax.set_title("Each point is an image. The islands are the digits.")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def similarity_search(
    embeddings: np.ndarray, query_index: int, k: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``k`` nearest neighbours of ``query_index`` and their distances."""
    distances = np.linalg.norm(embeddings - embeddings[query_index], axis=1)
    order = distances.argsort()
    neighbours = order[order != query_index][:k]
    return neighbours, distances[neighbours]


def plot_similarity(
    images: np.ndarray,
    embeddings: np.ndarray,
    query_index: int,
    output_path: Path | str,
    k: int = 6,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    neighbours, distances = similarity_search(embeddings, query_index, k)
    fig, axes = plt.subplots(1, k + 1, figsize=(1.6 * (k + 1), 2.2))
    axes[0].imshow(images[query_index].squeeze(), cmap="gray")
    axes[0].set_title("query", color="#F96167")
    axes[0].axis("off")
    for ax, i, dist in zip(axes[1:], neighbours, distances):
        ax.imshow(images[i].squeeze(), cmap="gray")
        ax.set_title(f"d={dist:.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Nearest neighbours in embedding space")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path
