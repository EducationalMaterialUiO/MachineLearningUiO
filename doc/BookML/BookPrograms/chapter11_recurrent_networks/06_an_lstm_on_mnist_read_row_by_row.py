"""Chapter 11: listing 6, from the section on an lstm on mnist read row by row.

Extracted from doc/BookML/chapter11.tex.
"""

import os
from pathlib import Path
import numpy as np

def row_data():
    here = Path(__file__).parent if "__file__" in globals() else Path.cwd()
    sub = Path("BookPrograms/chapter11_recurrent_networks")
    roots = [here, here / sub, here.parent / "BookML" / sub,
             here / "doc/BookML" / sub]
    path = os.getenv("MNIST_NPZ") or next(
        (r / "mnist.npz" for r in roots if (r / "mnist.npz").exists()), None)
    if path is None:
        raise FileNotFoundError("Set MNIST_NPZ to the local mnist.npz")
    with np.load(path) as data:
        def split(name):
            x = data["x_" + name].astype("float32") / 255
            return x, data["y_" + name].astype("int64")
        return split("train"), split("test")

epochs = int(os.getenv("CH11_EPOCHS", "3"))

import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense

tf.keras.utils.set_random_seed(1)
(x_train, y_train), (x_test, y_test) = row_data()
model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28)),
    LSTM(128, unit_forget_bias=True),          # 80,384 parameters
    Dense(10),                                # logits
])
model.compile(loss=tf.keras.losses.SparseCategoricalCrossentropy(
                  from_logits=True), optimizer="adam", metrics=["accuracy"])
assert model.count_params() == 81674
model.fit(x_train, y_train, batch_size=64, epochs=epochs, verbose=2)
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"test accuracy {test_acc:.4f}")
