# `universal.py` — the quantitative side of the universal approximation theorem

This program supplies the numbers quoted in Section 8.4 of Chapter 8.  It
checks four statements that the classical theorems of Cybenko and Hornik do
not make, all of which are proved in the chapter:

1. **Theorem 8.2, the constructive width.**  A single hidden layer of
   `N` rectified units interpolating an `L`-Lipschitz `F` at `N+1` equispaced
   knots has supremum error at most `L(b-a)/2N`.  The program *writes the
   weights down* — nothing is trained — and measures the error, for a smooth
   target where the bound is loose and for the worst-case triangular wave
   where the continuum bound is attained and the sampled ratio approaches one.

2. **Representability is not learnability.**  The same architecture at the
   same widths, fitted by Adam from a random start, with PyTorch's default
   initialisation and with the kinks spread uniformly over the interval as the
   construction places them.  The two objectives differ. At width 64 the best trained maximum error exceeds the interpolation error by a factor of 5.3.

3. **Theorem 8.6, the depth separation.**  The sawtooth
   `s_k = T ∘ ... ∘ T` with `T(x) = 2 ReLU(x) − 4 ReLU(x−1/2)` is computed
   exactly by a network of depth `k` with two units per layer, while any
   single hidden layer needs at least `2^k − 1` units to come within `1/2`.
   The program counts the linear pieces of both and finds the wall.

4. **Barron bound.** The three random cosine sums have different Fourier coefficients. The common bound uses the largest of the three upper estimates for the Fourier moment. The stored errors are minima over two seeds and illustrate approximation quality.

## Running the experiments

Run python3 universal.py in this directory with NumPy and PyTorch. It writes universal.txt and the NumPy arrays. The full CPU sweep is lengthy. Seeds are fixed, but fitted results can vary with platform and library version. The chapter quotes selected results.

Run python3 ../../BookFigures/ch08_universal_figures.py to rebuild the construction and depth figures.
