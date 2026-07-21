"""Exercise 6 -- MNIST CNN classifier in TensorFlow/Keras."""

from __future__ import annotations

import time

import numpy as np

from ..config import SEED, ClassifierConfig
from ..data import MnistData
from ..devices import describe_tensorflow
from ..results import ClassifierResult


def build_model(config: ClassifierConfig):
    import tensorflow as tf
    from tensorflow.keras import layers

    tf.random.set_seed(SEED)
    return tf.keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Conv2D(config.conv1_filters, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(config.conv2_filters, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(config.dense_units, activation="relu"),
            layers.Dropout(config.dropout),
            layers.Dense(config.num_classes, activation="softmax"),
        ],
        name="cnn_classifier",
    )


def train_classifier(
    data: MnistData, config: ClassifierConfig | None = None
) -> ClassifierResult:
    import tensorflow as tf

    config = config or ClassifierConfig()
    x_train = data.x_train[..., None]  # NHWC: (N, 28, 28, 1)
    x_test = data.x_test[..., None]

    model = build_model(config)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(config.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    start = time.perf_counter()
    history = model.fit(
        x_train,
        data.y_train,
        validation_split=config.validation_split,
        epochs=config.epochs,
        batch_size=config.batch_size,
        verbose=2,
    )
    elapsed = time.perf_counter() - start

    probabilities = model.predict(x_test, verbose=0)

    return ClassifierResult(
        device=describe_tensorflow(),
        train_seconds=elapsed,
        epochs=config.epochs,
        num_train_images=int(x_train.shape[0] * (1 - config.validation_split)),
        test_probabilities=np.asarray(probabilities),
        y_test=data.y_test,
        history={k: [float(v) for v in vs] for k, vs in history.history.items()},
    )
