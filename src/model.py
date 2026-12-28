"""
CNN architecture definition for Handwritten Character Recognition (EMNIST Balanced).

Architecture overview:
    Input (28 x 28 x 1)
      -> Block 1: Conv2D(32, 3x3, ReLU) -> MaxPool2D(2x2)             [14 x 14 x 32]
      -> Block 2: Conv2D(64, 3x3, ReLU) -> MaxPool2D(2x2) -> Drop(0.25) [7 x 7 x 64]
      -> Block 3: Conv2D(128, 3x3, ReLU) -> MaxPool2D(2x2) -> Drop(0.25)[3 x 3 x 128]
      -> Head:    Flatten (1,152) -> Dense(256, ReLU) -> Drop(0.45)
                  -> Dense(num_classes, softmax)                      [47 classes]

Why each layer is used:
    - Conv2D: Learns spatial filters (edges, corners, curves, loops) directly from pixels.
    - ReLU: Non-linear activation that enables learning complex character shapes efficiently.
    - MaxPooling2D: Downsamples feature maps by 2x, reducing computation and adding slight
      translation invariance.
    - Dropout: Randomly disables a fraction of neurons during training to reduce overfitting.
    - Flatten: Converts 3D feature maps into a 1D vector for the classifier head.
    - Dense (256): Combines extracted stroke features to distinguish visually similar classes.
    - Dense (num_classes, softmax): Outputs a probability distribution across all 47 classes.

Total parameters: ~400K (compact, fast on CPU and GPU, and ~4.9 MB saved `.keras` file).
"""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model(
    input_shape: Tuple[int, int, int] = (28, 28, 1),
    num_classes: int = 47,
    learning_rate: float = 1.5e-3,
    name: str = "emnist_balanced_cnn",
) -> keras.Model:
    """
    Build and compile a compact, high-accuracy CNN for handwritten character recognition.

    Args:
        input_shape: Shape of each input image `(height, width, channels)`.
        num_classes: Number of target character classes (47 for EMNIST Balanced).
        learning_rate: Initial learning rate for the Adam optimizer.
        name: Human-readable Keras model name.

    Returns:
        Compiled `keras.Model` ready for training.
    """
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape, name="input_image"),
            # --- Block 1: low-level strokes & edges ---
            layers.Conv2D(
                32, (3, 3), padding="same", activation="relu", name="conv1"
            ),
            layers.MaxPooling2D(pool_size=(2, 2), name="pool1"),
            # --- Block 2: curves, corners & arcs ---
            layers.Conv2D(
                64, (3, 3), padding="same", activation="relu", name="conv2"
            ),
            layers.MaxPooling2D(pool_size=(2, 2), name="pool2"),
            layers.Dropout(0.25, name="dropout1"),
            # --- Block 3: high-level loops & character structures ---
            layers.Conv2D(
                128, (3, 3), padding="same", activation="relu", name="conv3"
            ),
            layers.MaxPooling2D(pool_size=(2, 2), name="pool3"),
            layers.Dropout(0.25, name="dropout2"),
            # --- Fully Connected Classification Head ---
            layers.Flatten(name="flatten"),
            layers.Dense(256, activation="relu", name="dense1"),
            layers.Dropout(0.45, name="dropout_dense1"),
            # Output probabilities across all character classes
            layers.Dense(num_classes, activation="softmax", name="output_softmax"),
        ],
        name=name,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_training_callbacks(
    model_path: str,
    early_stop_patience: int = 4,
    lr_patience: int = 2,
    min_lr: float = 1e-5,
) -> list[keras.callbacks.Callback]:
    """
    Create standard training callbacks for saving the best model and stopping early.

    - ModelCheckpoint: Saves only the model achieving the highest validation accuracy.
    - EarlyStopping: Stops training if validation loss stops improving and restores
      the best weights automatically.
    - ReduceLROnPlateau: Halves the learning rate when validation loss plateaus,
      allowing finer convergence.
    """
    return [
        keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stop_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=lr_patience,
            min_lr=min_lr,
            verbose=1,
        ),
    ]


if __name__ == "__main__":
    cnn = build_cnn_model()
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Devices available: {[d.device_type for d in tf.config.list_physical_devices()]}")
    cnn.summary()
