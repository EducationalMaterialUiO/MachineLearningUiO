"""Chapter 12: listing 4, from the section on pytorch and tensorflow.

Extracted from doc/BookML/chapter12.tex.
"""

from pathlib import Path
import os
import numpy as np

here = Path(globals().get("__file__", ".")).resolve()
roots = [here, *here.parents, Path.cwd(), *Path.cwd().parents]
folder = "chapter12_autoencoders"
paths = [r / sub for r in roots for sub in
         (".", "BookPrograms/" + folder, "BookML/BookPrograms/" + folder)]
programs = next(r for r in paths if (r / "ae.py").is_file())
archive = os.getenv("MNIST_NPZ", programs / "mnist.npz")
from tensorflow import keras
keras.utils.set_random_seed(4)
with np.load(archive) as data:
    X_train_full, X_test = data["x_train"], data["x_test"]
X_train_full = X_train_full.astype(np.float32) / 255
X_test = X_test.astype(np.float32) / 255
X_train, X_valid = X_train_full[:-5000], X_train_full[-5000:]

stacked_encoder = keras.models.Sequential([
    keras.layers.Flatten(input_shape=[28, 28]),
    keras.layers.Dense(100, activation="selu"),
    keras.layers.Dense(30, activation="selu"),          # the bottleneck, p = 30
])
stacked_decoder = keras.models.Sequential([             # the exact mirror
    keras.layers.Dense(100, activation="selu", input_shape=[30]),
    keras.layers.Dense(28 * 28, activation="sigmoid"),  # data live in [0,1]
    keras.layers.Reshape([28, 28]),
])
stacked_ae = keras.models.Sequential([stacked_encoder, stacked_decoder])
stacked_ae.compile(loss="binary_crossentropy",
                   optimizer=keras.optimizers.Adam(1e-3))
stacked_ae.fit(X_train, X_train, epochs=10,
               validation_data=(X_valid, X_valid), verbose=2)
