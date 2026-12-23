"""Chapter 13: listing 2, from the section on implementation and verification.

Extracted from doc/BookML/chapter13.tex.
"""

import sys
from pathlib import Path
import autograd.numpy as np

here = Path(globals().get("__file__", ".")).resolve()
roots = [here, *here.parents, Path.cwd(), *Path.cwd().parents]
folder = "BookPrograms/chapter13_transformers"
paths = [r / sub for r in roots for sub in (".", folder, "BookML/"+folder)]
programs = next(r for r in paths if (r/"attention.py").is_file())
sys.path.insert(0, str(programs))
from attention import multihead, layernorm, gelu, init_block, causal_mask


def block(P, X, mask=None):
    """Pre-norm transformer block, Eq. (13.14)."""
    Y, A = multihead(P, layernorm(X, P["g1"], P["be1"]), mask)
    X = X + Y
    Z = layernorm(X, P["g2"], P["be2"])
    X = X + gelu(Z @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"]
    return X, A


P = init_block(8, 2, 16)
X = np.random.default_rng(1).normal(size=(6, 8))
Y, _ = block(P, X, causal_mask(6))
X[-1, 0] += 10
Z, _ = block(P, X, causal_mask(6))
assert np.allclose(Y[:-1], Z[:-1])
