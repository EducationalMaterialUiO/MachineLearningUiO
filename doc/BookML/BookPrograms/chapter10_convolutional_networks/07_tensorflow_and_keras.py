"""Chapter 10: listing 7, from the section on tensorflow and keras.

Extracted from doc/BookML/chapter10.tex.
"""

import os
from pathlib import Path
import numpy as np

def mnist_arrays():
    here = Path(__file__).parent if "__file__" in globals() else Path.cwd()
    sub = Path("BookPrograms/chapter10_convolutional_networks")
    roots = [here, here / sub, here.parent / "BookML" / sub,
             here / "doc/BookML" / sub]
    path = os.getenv("MNIST_NPZ") or next(
        (r / "mnist.npz" for r in roots if (r / "mnist.npz").exists()), None)
    if path is None:
        raise FileNotFoundError("Set MNIST_NPZ to the local mnist.npz")
    with np.load(path) as data:
        def split(name):
            x = data["x_" + name].astype("float32") / 255
            y = data["y_" + name].astype("int64")
            return (x - 0.1307) / 0.3081, y
        return split("train"), split("test")

epochs = int(os.getenv("CH10_EPOCHS", "5"))

import tensorflow as tf
from tensorflow.keras import layers, models

tf.keras.utils.set_random_seed(1)
(train_images, train_labels), (test_images, test_labels) = mnist_arrays()
train_images = train_images[..., None]
test_images = test_images[..., None]

model = models.Sequential([
    tf.keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(1024, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10),                                # logits
])

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
model.summary()          # prints Eq. (10.18) layer by layer

model.fit(train_images, train_labels, epochs=epochs, batch_size=64,
          verbose=2)
_, acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"test accuracy {100*acc:.2f}%")
