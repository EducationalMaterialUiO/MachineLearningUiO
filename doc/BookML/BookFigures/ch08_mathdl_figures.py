"""Figures for Section "Why does it work?  The mathematics of deep learning"
of Chapter 8: the double descent and the lazy-training/spectral-bias figure.

Everything is computed by the functions of
``BookPrograms/chapter08_neural_networks/math_deep_learning.py`` with the
same seeds, so the curves are the numbers printed in the chapter.

    cd BookFigures && python3 ch08_mathdl_figures.py      (about one minute)
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "BookPrograms",
                                "chapter08_neural_networks"))
from common import plt, np, save
import math_deep_learning as M

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"

# ---------------------------------------------------------------- Figure 1
dd, early = M.double_descent()
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.7))
ax = axs[0]
ax.loglog(dd[:, 0], dd[:, 2], "o-", color=RED, ms=4, label="test error")
ax.loglog(dd[:, 0], np.maximum(dd[:, 1], 1e-6), "s--", color=BLUE, ms=4,
          label="training error")
ax.axvline(M.N_TRAIN, color=GREY, lw=1, ls=":")
ax.plot([M.N_TRAIN], [early[1]], "*", color=GREEN, ms=12,
        label="$N=n$, gradient descent\nstopped after 1000 steps")
ax.axhline(M.SIGMA ** 2, color=YEL, lw=1)
ax.text(5.2, M.SIGMA ** 2 * 1.15, r"noise level $\sigma^2$", fontsize=8,
        color="#997700")
ax.text(M.N_TRAIN * 1.08, 2e-6, "$N=n$", fontsize=8, color=GREY)
ax.set_ylim(1e-6, 6)
ax.set_xlabel("number of hidden units $N$")
ax.set_ylabel("mean squared error")
ax.set_title("(a) error of the minimum-norm fit", fontsize=10)
ax.legend(fontsize=8, loc="lower left")
ax = axs[1]
ax.loglog(dd[:, 0], dd[:, 3], "o-", color=BLUE, ms=4)
ax.plot([M.N_TRAIN], [early[2]], "*", color=GREEN, ms=12)
ax.axvline(M.N_TRAIN, color=GREY, lw=1, ls=":")
ax.set_xlabel("number of hidden units $N$")
ax.set_ylabel(r"$\|\hat{\theta}\|_2$")
ax.set_title("(b) norm of the output weights", fontsize=10)
save(fig, 8, "double_descent")

# ---------------------------------------------------------------- Figure 2
rows = M.lazy_training()
widths = np.array([r[0] for r in rows])
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))

ax = axs[0]
ax.loglog(widths, [r[1] for r in rows], "o-", color=BLUE,
          label=r"$\|\Theta_T-\Theta_0\|_F/\|\Theta_0\|_F$")
ax.loglog(widths, [r[3] for r in rows], "s-", color=RED,
          label=r"$\max_x|f(x)-f^{\rm lin}(x)|$")
ax.loglog(widths, [r[2] for r in rows], "^-", color=GREEN,
          label="relative change of the parameters")
ax.loglog(widths, 1.3 * widths[0] / widths, ":", color=GREY, label="$N^{-1}$")
ax.loglog(widths, 1.3 * np.sqrt(widths[0] / widths), "--", color=GREY,
          label="$N^{-1/2}$")
ax.set_xlabel("width $N$")
ax.set_title("(a) the kernel freezes as the width grows", fontsize=10)
ax.legend(fontsize=7.5)

ax = axs[1]
n, iters, seed = 10, 2000, 11
x = np.linspace(-1, 1, n)
y = np.sin(np.pi * x)
xs = np.linspace(-1, 1, 201)
ax.plot(x, y, "ko", ms=4, label="data")
for N, c in ((10, YEL), (10000, BLUE)):
    rng = np.random.default_rng(seed)
    p0 = M.init_net(N, rng)
    gamma = 1.0 / np.linalg.eigvalsh(M.ntk(p0, x, x)).max()
    p = M.train_gd(p0, x, y, gamma, iters)
    _, f_lin = M.linearised(p0, x, y, xs, gamma, iters)
    ax.plot(xs, M.net(p, xs), "-", color=c, lw=1.6, label=f"trained, $N={N}$")
    ax.plot(xs, f_lin, "--", color=RED if N > 10 else GREY, lw=1.2,
            label=f"kernel prediction, $N={N}$")
ax.set_xlabel("$x$")
ax.set_title("(b) trained network and frozen-kernel prediction", fontsize=10)
ax.legend(fontsize=7.5)

ax = axs[2]
lam, ray, steps, hist = M.spectral_bias()
for j, (k, c) in enumerate(zip((1, 2, 3), (BLUE, GREEN, RED))):
    ax.loglog(np.maximum(steps, 0.7), hist[:, j], "-", color=c, lw=1.6,
              label=f"$k={k}$,  $\\lambda_k/\\lambda_{{\\max}}="
                    f"{ray[j] / lam[0]:.3f}$")
ax.set_xlabel("gradient-descent step")
ax.set_ylabel("fraction of the frequency left in the residual")
ax.set_title("(c) low frequencies are learned first", fontsize=10)
ax.legend(fontsize=8, loc="lower left")
save(fig, 8, "ntk_lazy")
