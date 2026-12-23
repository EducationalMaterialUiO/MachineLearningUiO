"""Estimate the mean and PCA basis on training images only."""
import numpy as np


def benchmark(train, test, widths):
    mu = train.mean(axis=0, dtype=np.float64)
    centered = train - mu
    _, vectors = np.linalg.eigh(centered.T @ centered)
    held = test - mu
    errors = []
    for p in widths:
        basis = vectors[:, -p:]
        errors.append(float(np.mean((held - (held @ basis) @ basis.T)**2)))
    return centered.astype('float32'), held.astype('float32'), errors
