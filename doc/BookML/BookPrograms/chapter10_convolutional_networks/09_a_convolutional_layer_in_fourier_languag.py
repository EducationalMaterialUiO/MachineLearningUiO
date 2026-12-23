"""Chapter 10: listing 9, from the section on a convolutional layer in fourier languag.

Extracted from doc/BookML/chapter10.tex.
"""

import numpy as np
x = np.array([1., 2., 3., 4.])
w = np.array([1., 2., 0.])                       # weights at offsets -1, 0, +1
z_spatial = w[0] * np.roll(x, 1) + w[1] * x + w[2] * np.roll(x, -1)

h = np.zeros_like(x)
h[1], h[0], h[-1] = w                            # the reversed kernel, Eq. (10.60)
z_fft = np.fft.ifft(np.fft.fft(h) * np.fft.fft(x)).real
# both: [6., 5., 8., 11.]
np.testing.assert_allclose(z_fft, z_spatial, atol=1.e-12)
