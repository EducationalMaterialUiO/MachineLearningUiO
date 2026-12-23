"""Experiments of Chapter 23 (language): the functions which
run_chapter23.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch23_figures.py.
"""
import math
import numpy as np
import torch
from tinylm import (KEYS, PAIRS, LENGTH, VOCAB, sample_batch, entropy_floor, train, lookup_accuracy,
                    loss_by_position)
from compound import run_system
from reliability import task_success, majority
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"


def example_sequence(seed=3):
    """One sequence and the labels of its tokens (k7, v21, ...)."""
    tokens, seen = sample_batch(1, np.random.default_rng(seed))
    labels = [f"k{t}" if t < KEYS else f"v{t - KEYS}" for t in tokens[0].tolist()]
    return tokens, seen[0], labels


def attention_summary(model, n=2000, seed=9):
    """At a repeated key, the mean total attention in layer 2 to the values
    following all earlier occurrences of that key."""
    tokens, seen = sample_batch(n, np.random.default_rng(seed))
    with torch.no_grad():
        model(tokens)
    weights = model.blocks[1].weights.numpy()
    total, count = 0.0, 0
    t = tokens.numpy()
    for i in range(n):
        for p in np.flatnonzero(seen[i]):
            earlier = np.flatnonzero(t[i, 0:2 * p:2] == t[i, 2 * p])
            total += weights[i, 2 * p, 2 * earlier + 1].sum()
            count += 1
    return total / count


def experiment_context(model, lengths=(12, 14, 16, 20, 24, 28, 32), recalls=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """Lookup accuracy and confidence against the length of the sequence,
    and the accuracy of the system against the recall of the retriever,
    with one call and with up to three."""
    by_length = np.array([lookup_accuracy(model, pairs) for pairs in lengths])
    once = np.array([run_system(model, recall=r)[:2] for r in recalls])
    retry = np.array([run_system(model, recall=r, retries=3)[:2] for r in recalls])
    return np.array(lengths), by_length, np.array(recalls), once, retry
