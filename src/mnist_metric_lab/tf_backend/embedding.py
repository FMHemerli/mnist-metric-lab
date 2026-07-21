"""Exercise 7 -- MNIST triplet-loss embedding network in TensorFlow/Keras.

The triplet loss is implemented by hand (the classic ``TripletSemiHardLoss`` from
TF Addons is discontinued), following the pattern in the official Keras docs. The
maths is the standard squared-euclidean margin loss:

    L = mean( max( d(a, p) - d(a, n) + margin, 0 ) )
"""

from __future__ import annotations

import time

import numpy as np

from ..config import SEED, EmbeddingConfig
from ..data import MnistData, TripletIndices, generate_triplet_indices
from ..devices import describe_tensorflow
from ..results import EmbeddingResult


def build_embedding_network(config: EmbeddingConfig):
    import tensorflow as tf
    from tensorflow.keras import layers

    tf.random.set_seed(SEED)
    inputs = layers.Input(shape=(28, 28, 1))
    x = layers.Conv2D(config.conv1_filters, 3, activation="relu")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(config.conv2_filters, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(config.dense_units, activation="relu")(x)
    x = layers.Dense(config.embedding_dim)(x)
    outputs = layers.UnitNormalization()(x)  # embeddings on the unit sphere
    return tf.keras.Model(inputs, outputs, name="embedding_network")


def _make_triplet_model(network, margin: float):
    import tensorflow as tf

    class TripletModel(tf.keras.Model):
        def __init__(self, embedding_network, triplet_margin):
            super().__init__()
            self.network = embedding_network
            self.margin = triplet_margin
            self.loss_tracker = tf.keras.metrics.Mean(name="loss")

        def call(self, inputs, training=False):
            anchor, positive, negative = inputs
            return (
                self.network(anchor, training=training),
                self.network(positive, training=training),
                self.network(negative, training=training),
            )

        def train_step(self, data):
            with tf.GradientTape() as tape:
                emb_a, emb_p, emb_n = self(data, training=True)
                dist_ap = tf.reduce_sum(tf.square(emb_a - emb_p), axis=-1)
                dist_an = tf.reduce_sum(tf.square(emb_a - emb_n), axis=-1)
                loss = tf.reduce_mean(
                    tf.maximum(dist_ap - dist_an + self.margin, 0.0)
                )
            gradients = tape.gradient(loss, self.network.trainable_weights)
            self.optimizer.apply_gradients(
                zip(gradients, self.network.trainable_weights)
            )
            self.loss_tracker.update_state(loss)
            return {"loss": self.loss_tracker.result()}

        @property
        def metrics(self):
            return [self.loss_tracker]

    return TripletModel(network, margin)


def train_embedding(
    data: MnistData,
    config: EmbeddingConfig | None = None,
    triplets: TripletIndices | None = None,
) -> EmbeddingResult:
    import tensorflow as tf

    config = config or EmbeddingConfig()
    if triplets is None:
        triplets = generate_triplet_indices(
            data.y_train, config.num_triplets, seed=SEED
        )

    x_train = data.x_train[..., None]
    anchors, positives, negatives = triplets.materialize(x_train)

    dataset = (
        tf.data.Dataset.from_tensor_slices((anchors, positives, negatives))
        .shuffle(2048, seed=SEED)
        .batch(config.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    network = build_embedding_network(config)
    model = _make_triplet_model(network, config.margin)
    model.compile(optimizer=tf.keras.optimizers.Adam(config.learning_rate))

    start = time.perf_counter()
    history = model.fit(dataset, epochs=config.epochs, verbose=2)
    elapsed = time.perf_counter() - start

    fit_size = min(config.knn_fit_size, x_train.shape[0])
    embeddings_fit = np.asarray(network.predict(x_train[:fit_size], verbose=0))
    embeddings_test = np.asarray(network.predict(data.x_test[..., None], verbose=0))

    return EmbeddingResult(
        device=describe_tensorflow(),
        train_seconds=elapsed,
        epochs=config.epochs,
        num_triplets=config.num_triplets,
        embeddings_test=embeddings_test,
        embeddings_fit=embeddings_fit,
        y_fit=data.y_train[:fit_size],
        y_test=data.y_test,
        losses=[float(v) for v in history.history.get("loss", [])],
    )
