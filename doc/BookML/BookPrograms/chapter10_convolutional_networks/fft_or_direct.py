"""Direct sum or FFT?  The cost of one convolution, measured.

One channel, one F x F filter, periodic boundary, double precision,
one thread.  Three routes to the same numbers:

  direct (SciPy)    scipy.signal.correlate2d, a compiled double loop
  direct (PyTorch)  torch.nn.functional.conv2d, the optimised direct
                    code of a deep-learning library (skipped if PyTorch
                    is not installed)
  FFT (NumPy)       the convolution theorem, Eq. (10.dftconvthm) in two
                    dimensions: irfft2(rfft2(X) conj(rfft2(W)))

on a 28 x 28 feature map and on a 256 x 256 image.  The direct routes
cost F^2 multiplications per pixel, the FFT route does not depend on F,
and where they cross depends on the size of the image and on the code.

Run:  python3 fft_or_direct.py > fft_or_direct.txt     (a few seconds)
"""
import time

import numpy as np
from scipy.signal import correlate2d

try:
    import torch
    import torch.nn.functional as Fn
    torch.set_num_threads(1)
except ImportError:                                   # pragma: no cover
    torch = None

def direct_scipy(X, W):
    return correlate2d(X, W, mode="same", boundary="wrap")


def direct_torch(Xp, W):
    """Xp: the image as a (1, 1, n + F - 1, n + F - 1) tensor, already
    padded periodically; W: (1, 1, F, F)."""
    with torch.no_grad():
        return Fn.conv2d(Xp, W)


def by_fft(X, W):
    """Cross-correlation is multiplication by the conjugate spectrum; the
    roll puts the centre of the filter at the origin."""
    F = W.shape[0]
    Wp = np.zeros_like(X)
    Wp[:F, :F] = W
    Wp = np.roll(Wp, (-(F // 2), -(F // 2)), axis=(0, 1))
    return np.fft.irfft2(np.fft.rfft2(X) * np.conj(np.fft.rfft2(Wp)),
                         s=X.shape)


def best(f, *args, repeats=9):
    """The result, and the shortest of `repeats` timings in ms."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = f(*args)
        times.append(time.perf_counter() - t0)
    return out, 1e3 * min(times)


def main():
    rng = np.random.default_rng(10)
    p = print
    p("direct sum or FFT: one channel, periodic, milliseconds")
    worst = 0.0
    for n, sizes in ((28, (3, 5, 7, 11, 15, 21)),
                     (256, (3, 5, 7, 11, 15, 31))):
        X = rng.normal(size=(n, n))
        p(f"  {n} x {n}")
        p("     F   direct (SciPy)   direct (PyTorch)   FFT (NumPy)")
        first = {"SciPy": None, "PyTorch": None}
        for F in sizes:
            W = rng.normal(size=(F, F))
            Y1, t1 = best(direct_scipy, X, W)
            Y3, t3 = best(by_fft, X, W)
            worst = max(worst, np.abs(Y1 - Y3).max())
            if torch is not None:
                Xp = Fn.pad(torch.tensor(X)[None, None], (F // 2,) * 4,
                            mode="circular")
                Y2, t2 = best(direct_torch, Xp, torch.tensor(W)[None, None])
                worst = max(worst, np.abs(Y2[0, 0].numpy() - Y3).max())
                col = f"{t2:10.3f}"
                if first["PyTorch"] is None and t3 < t2:
                    first["PyTorch"] = F
            else:
                col = f"{'-':>10s}"
            if first["SciPy"] is None and t3 < t1:
                first["SciPy"] = F
            p(f"    {F:2d}     {t1:10.3f}       {col}      {t3:10.3f}")
        said = ", ".join(f"F = {v} ({k})" for k, v in first.items()
                         if v is not None)
        p(f"    the FFT is faster from {said}")
    p(f"  largest difference between the routes: {worst:.1e}")


if __name__ == "__main__":
    main()
