"""Chapter 8: listing 3, from the section on why one layer is not enough the xor prob.

Extracted from doc/BookML/chapter8.tex.
"""

import numpy as np
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
s = X.sum(axis=1)
h1, h2 = np.maximum(s, 0), np.maximum(s - 1, 0)
print("XOR", h1 - 2*h2)
print("OR ", h1 - h2)
print("AND", h2)
