"""Chapter 10: listing 8, from the section on sampled data the discrete fourier transf.

Extracted from doc/BookML/chapter10.tex.
"""

import numpy as np
x = np.array([1., 2., 3.])
h = np.array([1., 1.])
N = len(x) + len(h) - 1                          # Eq. (10.54)
y = np.fft.ifft(np.fft.fft(x, N) * np.fft.fft(h, N))
y = np.real_if_close(y)                          # [1., 3., 5., 3.]
np.testing.assert_allclose(y, np.convolve(x, h), atol=1.e-12)
