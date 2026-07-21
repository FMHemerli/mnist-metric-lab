"""Train the exercise-7 triplet embedding network and evaluate it.

Evaluation mirrors the notebook: kNN accuracy over embeddings, a t-SNE map, and a
similarity search from a query image.

Usage:
    python scripts/train_embedding.py --backend torch
    python scripts/train_embedding.py --backend tf --triplets 100000 --epochs 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mnist_metric_lab import EmbeddingConfig, get_backend, load_mnist
from mnist_metric_lab.evaluation import knn_accuracy, plot_similarity, plot_tsne

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["tf", "torch"], required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--triplets", type=int, default=None)
    parser.add_argument("--query", type=int, default=7, help="test index to search")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    base = EmbeddingConfig()
    config = EmbeddingConfig(
        epochs=args.epochs if args.epochs is not None else base.epochs,
        num_triplets=args.triplets if args.triplets is not None else base.num_triplets,
    )

    data = load_mnist()
    backend = get_backend(args.backend)
    result = backend.train_embedding(data, config)

    accuracy = knn_accuracy(
        result.embeddings_fit,
        result.y_fit,
        result.embeddings_test,
        result.y_test,
        n_neighbors=config.knn_neighbors,
    )

    print("\n=== Embedding result ===")
    for key, value in result.summary().items():
        print(f"{key:>18}: {value}")
    print(f"{'knn_accuracy':>18}: {accuracy:.4f}")

    if not args.no_plots:
        prefix = f"embedding_{args.backend}"
        tsne_path = plot_tsne(
            result.embeddings_test, result.y_test, OUTPUTS / f"{prefix}_tsne.png"
        )
        sim_path = plot_similarity(
            data.x_test,
            result.embeddings_test,
            args.query,
            OUTPUTS / f"{prefix}_similarity.png",
        )
        print(f"\nSaved: {tsne_path}")
        print(f"Saved: {sim_path}")


if __name__ == "__main__":
    main()
