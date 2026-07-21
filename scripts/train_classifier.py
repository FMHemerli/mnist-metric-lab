"""Train and evaluate the exercise-6 CNN classifier with a chosen backend.

Usage:
    python scripts/train_classifier.py --backend torch
    python scripts/train_classifier.py --backend tf --epochs 10 --no-plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mnist_metric_lab import ClassifierConfig, get_backend, load_mnist
from mnist_metric_lab.evaluation import plot_confusion_matrix, plot_error_gallery

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["tf", "torch"], required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    config = ClassifierConfig()
    if args.epochs is not None:
        config = ClassifierConfig(epochs=args.epochs)

    data = load_mnist()
    backend = get_backend(args.backend)
    result = backend.train_classifier(data, config)

    print("\n=== Classifier result ===")
    for key, value in result.summary().items():
        print(f"{key:>18}: {value}")

    if not args.no_plots:
        prefix = f"classifier_{args.backend}"
        cm_path = plot_confusion_matrix(
            result.y_test, result.predictions, OUTPUTS / f"{prefix}_confusion.png"
        )
        err_path = plot_error_gallery(
            data.x_test,
            result.y_test,
            result.predictions,
            OUTPUTS / f"{prefix}_errors.png",
        )
        print(f"\nSaved: {cm_path}")
        print(f"Saved: {err_path}")


if __name__ == "__main__":
    main()
