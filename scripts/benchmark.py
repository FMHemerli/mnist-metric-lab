"""Head-to-head benchmark: TensorFlow vs PyTorch, on whatever device each finds.

Runs both exercises on both backends over identical data, then writes a JSON
report and prints a comparison table. This is the tool for answering "how much
slower is the RX 9060 XT (ROCm) than the old RTX 4060 Ti (CUDA)?" -- run it on
each machine and compare the ``train_seconds`` / throughput columns.

Backends that are not installed (or that crash on the current hardware, e.g.
TensorFlow with no working ROCm build) are skipped and recorded as errors rather
than aborting the whole run.

Usage:
    python scripts/benchmark.py                      # both backends, both exercises
    python scripts/benchmark.py --backends torch     # only PyTorch
    python scripts/benchmark.py --exercises classifier
"""

from __future__ import annotations

import argparse
import json
import platform
import traceback
from datetime import datetime, timezone
from pathlib import Path

from mnist_metric_lab import (
    ClassifierConfig,
    EmbeddingConfig,
    get_backend,
    load_mnist,
)
from mnist_metric_lab.evaluation import knn_accuracy

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def _run_classifier(backend, data, config) -> dict:
    result = backend.train_classifier(data, config)
    return result.summary()


def _run_embedding(backend, data, config) -> dict:
    result = backend.train_embedding(data, config)
    summary = result.summary()
    summary["knn_accuracy"] = round(
        knn_accuracy(
            result.embeddings_fit,
            result.y_fit,
            result.embeddings_test,
            result.y_test,
            n_neighbors=config.knn_neighbors,
        ),
        4,
    )
    return summary


def _print_table(records: list[dict]) -> None:
    if not records:
        print("No successful runs.")
        return
    columns = [
        "exercise",
        "framework",
        "accelerator",
        "train_seconds",
        "test_accuracy",
        "knn_accuracy",
    ]
    widths = {c: max(len(c), *(len(str(r.get(c, "-"))) for r in records)) for c in columns}
    header = "  ".join(c.ljust(widths[c]) for c in columns)
    print("\n" + header)
    print("-" * len(header))
    for record in records:
        print("  ".join(str(record.get(c, "-")).ljust(widths[c]) for c in columns))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends", nargs="+", choices=["tf", "torch"], default=["tf", "torch"]
    )
    parser.add_argument(
        "--exercises",
        nargs="+",
        choices=["classifier", "embedding"],
        default=["classifier", "embedding"],
    )
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    data = load_mnist()
    classifier_config = ClassifierConfig(
        **({"epochs": args.epochs} if args.epochs is not None else {})
    )
    embedding_config = EmbeddingConfig(
        **({"epochs": args.epochs} if args.epochs is not None else {})
    )

    runners = {
        "classifier": (_run_classifier, classifier_config),
        "embedding": (_run_embedding, embedding_config),
    }

    records: list[dict] = []
    errors: list[dict] = []

    for backend_name in args.backends:
        try:
            backend = get_backend(backend_name)
        except Exception as error:  # noqa: BLE001 - report and continue
            errors.append({"backend": backend_name, "error": str(error)})
            print(f"[skip] backend {backend_name!r}: {error}")
            continue

        for exercise in args.exercises:
            runner, config = runners[exercise]
            print(f"\n>>> Running {exercise} on {backend_name} ...")
            try:
                record = runner(backend, data, config)
                records.append(record)
            except Exception as error:  # noqa: BLE001 - one failure never aborts the rest
                errors.append(
                    {
                        "backend": backend_name,
                        "exercise": exercise,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    }
                )
                print(f"[error] {exercise} on {backend_name}: {error}")

    _print_table(records)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "results": records,
        "errors": errors,
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUTS / "benchmark.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
