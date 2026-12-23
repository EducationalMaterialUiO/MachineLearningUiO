"""The experiments of Section "Why does it work?  The mathematics of deep
learning" of Chapter 8.

Four measurements, all with NumPy only so that they reproduce to every digit:

  1. double descent for a one-hidden-layer ReLU network whose hidden layer is
     frozen at its random initial values (random features) and whose output
     weights are the minimum-norm least-squares solution;
  2. the implicit bias of gradient descent: started from zero on an
     underdetermined least-squares problem it converges to the minimum-norm
     solution, started elsewhere it converges to the interpolant closest to
     the starting point;
  3. lazy training: the neural tangent kernel of a wide tanh network barely
     moves during training, and the trained network is predicted by the
     kernel fixed at initialisation;
  4. the spectral bias: the eigenvalues of the tangent kernel fall with the
     frequency of the eigenvector, so low frequencies are learned first.

Run:  python3 math_deep_learning.py > math_deep_learning.txt
"""
import numpy as np


# ----------------------------------------------------------------------
# 1. Random features and the double descent
# ----------------------------------------------------------------------
D, N_TRAIN, SIGMA = 5, 100, 0.1          # input dimension, data, noise


def target(u):
    return np.tanh(u)


def relu_features(X, W, b):
    """Hidden layer of a one-hidden-layer ReLU network, weights frozen."""
    return np.maximum(0.0, X @ W.T + b) / np.sqrt(len(b))


def draw_data(n, beta, sigma, rng):
    X = rng.standard_normal((n, len(beta)))
    return X, target(X @ beta) + sigma * rng.standard_normal(n)


def draw_hidden(N, d, rng):
    return rng.standard_normal((N, d)) / np.sqrt(d), rng.standard_normal(N)


def double_descent(widths=None, trials=50, seed=2027, gd_steps=1000):
    """Median training and test error of the minimum-norm fit against the
    number N of hidden units; at N = n also gradient descent stopped early."""
    if widths is None:
        widths = [5, 10, 20, 40, 60, 80, 90, 100, 110, 120, 150, 200, 400,
                  1000, 4000]
    rng = np.random.default_rng(seed)
    beta = rng.standard_normal(D)
    beta /= np.linalg.norm(beta)
    out, early = [], []
    for N in widths:
        tr, te, nrm = [], [], []
        for _ in range(trials):
            X, y = draw_data(N_TRAIN, beta, SIGMA, rng)
            Xt, yt = draw_data(1000, beta, 0.0, rng)
            W, b = draw_hidden(N, D, rng)
            Phi, Phit = relu_features(X, W, b), relu_features(Xt, W, b)
            theta = np.linalg.pinv(Phi) @ y
            tr.append(np.mean((Phi @ theta - y) ** 2))
            te.append(np.mean((Phit @ theta - yt) ** 2))
            nrm.append(np.linalg.norm(theta))
            if N == N_TRAIN:
                gamma = 1.0 / np.linalg.eigvalsh(Phi @ Phi.T).max()
                th = np.zeros(N)
                for _ in range(gd_steps):
                    th -= gamma * Phi.T @ (Phi @ th - y)
                early.append((np.mean((Phi @ th - y) ** 2),
                              np.mean((Phit @ th - yt) ** 2),
                              np.linalg.norm(th)))
        out.append((N, np.median(tr), np.median(te), np.median(nrm)))
    return np.array(out), np.median(np.array(early), axis=0)


# ----------------------------------------------------------------------
# 2. Implicit bias of gradient descent
# ----------------------------------------------------------------------
def implicit_bias(n=40, N=400, iters=500, seed=7):
    """n equations, N > n unknowns: where does gradient descent end up?"""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, N)) / np.sqrt(N)
    y = rng.standard_normal(n)
    pinv = np.linalg.pinv(A)
    theta_min = pinv @ y
    gamma = 1.0 / np.linalg.eigvalsh(A @ A.T).max()
    rows = []
    for label, theta0 in (("zero", np.zeros(N)),
                          ("random", rng.standard_normal(N))):
        theta = theta0.copy()
        for _ in range(iters):
            theta -= gamma * A.T @ (A @ theta - y)
        predicted = theta0 + pinv @ (y - A @ theta0)
        rows.append((label, np.linalg.norm(A @ theta - y),
                     np.linalg.norm(theta), np.linalg.norm(theta_min),
                     np.linalg.norm(theta - theta_min),
                     np.linalg.norm(theta - predicted)))
    return rows


# ----------------------------------------------------------------------
# 3. The neural tangent kernel and lazy training
# ----------------------------------------------------------------------
def init_net(N, rng):
    """f(x) = a . tanh(w x + b) / sqrt(N), all parameters standard normal."""
    return [rng.standard_normal(N), rng.standard_normal(N),
            rng.standard_normal(N)]


def net(p, x):
    a, w, b = p
    return np.tanh(np.outer(x, w) + b) @ a / np.sqrt(len(a))


def jacobian(p, x):
    """Rows: data points.  Columns: all 3N parameters (a, w, b)."""
    a, w, b = p
    t = np.tanh(np.outer(x, w) + b)
    s = (1 - t ** 2) * a
    return np.hstack([t, s * x[:, None], s]) / np.sqrt(len(a))


def ntk(p, x1, x2):
    return jacobian(p, x1) @ jacobian(p, x2).T


def train_gd(p, x, y, gamma, iters):
    """Full-batch gradient descent on C = (1/2) sum (f - y)^2."""
    N = len(p[0])
    p = [q.copy() for q in p]
    for _ in range(iters):
        g = jacobian(p, x).T @ (net(p, x) - y)
        p[0] -= gamma * g[:N]
        p[1] -= gamma * g[N:2 * N]
        p[2] -= gamma * g[2 * N:]
    return p


def linearised(p0, x, y, xs, gamma, iters):
    """What the network frozen-kernel model predicts after `iters` steps."""
    K = ntk(p0, x, x)
    lam, V = np.linalg.eigh(K)
    r0 = net(p0, x) - y
    decay = (1 - gamma * lam) ** iters
    r_t = V @ (decay * (V.T @ r0))
    coef = V @ (((1 - decay) / lam) * (V.T @ r0))
    return net(p0, x) - (r0 - r_t), net(p0, xs) - ntk(p0, xs, x) @ coef


def lazy_training(widths=(10, 100, 1000, 10000), n=10, iters=2000, seed=11):
    x = np.linspace(-1, 1, n)
    y = np.sin(np.pi * x)
    xs = np.linspace(-1, 1, 201)
    rows = []
    for N in widths:
        rng = np.random.default_rng(seed)
        p0 = init_net(N, rng)
        K0 = ntk(p0, x, x)
        gamma = 1.0 / np.linalg.eigvalsh(K0).max()
        p = train_gd(p0, x, y, gamma, iters)
        K1 = ntk(p, x, x)
        _, f_lin = linearised(p0, x, y, xs, gamma, iters)
        move = np.sqrt(sum(np.sum((q - q0) ** 2) for q, q0 in zip(p, p0))
                       / sum(np.sum(q0 ** 2) for q0 in p0))
        rows.append((N, np.linalg.norm(K1 - K0) / np.linalg.norm(K0), move,
                     np.max(np.abs(net(p, xs) - f_lin)),
                     0.5 * np.sum((net(p, x) - y) ** 2)))
    return rows


# ----------------------------------------------------------------------
# 4. The spectral bias
# ----------------------------------------------------------------------
def spectral_bias(N=4000, n=64, iters=10000, seed=3, freqs=(1, 2, 3),
                  scale=4.0, record=None):
    """Train f(x) = net(p, x) - net(p0, x) on a sum of three sines and follow
    each frequency of the residual.  The hidden weights and biases are drawn
    with standard deviation `scale` so that the network can bend on [0, 1]."""
    rng = np.random.default_rng(seed)
    x = (np.arange(n) + 0.5) / n                 # midpoints of [0, 1]
    y = sum(np.sin(2 * np.pi * k * x) for k in freqs)
    p = init_net(N, rng)
    p[1] *= scale
    p[2] *= scale
    f0 = net(p, x)
    K0 = ntk(p, x, x)
    lam = np.linalg.eigvalsh(K0)[::-1]
    gamma = 1.0 / lam[0]
    modes = np.array([np.sin(2 * np.pi * k * x) for k in freqs])
    modes /= np.linalg.norm(modes, axis=1, keepdims=True)
    rayleigh = np.array([m @ K0 @ m for m in modes])
    if record is None:
        record = sorted(set(np.unique(np.round(
            np.logspace(0, np.log10(iters), 60)).astype(int))) | {0})
    hist, steps = [], []
    for it in range(iters + 1):
        r = net(p, x) - f0 - y
        if it in record:
            hist.append(np.abs(modes @ r) / np.abs(modes @ y))
            steps.append(it)
        g = jacobian(p, x).T @ r
        p[0] -= gamma * g[:N]
        p[1] -= gamma * g[N:2 * N]
        p[2] -= gamma * g[2 * N:]
    return lam, rayleigh, np.array(steps), np.array(hist)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    print("1. Double descent: d = 5, n = 100 points, noise 0.1, "
          "median of 50 draws")
    print("     N   train MSE    test MSE   |theta|")
    dd, early = double_descent()
    for N, tr, te, nrm in dd:
        print(f"{int(N):6d}   {tr:9.2e}   {te:9.2e}   {nrm:9.2e}")
    print("   N = n = 100, gradient descent from zero, 1000 steps:")
    print(f"         {early[0]:9.2e}   {early[1]:9.2e}   {early[2]:9.2e}")

    print("\n2. Implicit bias: n = 40 equations, N = 400 unknowns,")
    print("   500 steps of gradient descent; t_min = pinv(A) y,")
    print("   t_pred = theta_0 + pinv(A) (y - A theta_0)")
    print("  start   |residual|  |theta|  |t_min|  |theta-t_min|  "
          "|theta-t_pred|")
    for row in implicit_bias():
        print(f"  {row[0]:6s}  {row[1]:10.2e}  {row[2]:7.3f}  {row[3]:7.3f}"
              f"  {row[4]:13.2e}  {row[5]:14.2e}")

    print("\n3. Lazy training: tanh network, n = 10 points, 2000 steps")
    print("      N  kernel change  param. change  max|f-f_lin|  final cost")
    for N, dk, mv, df, c in lazy_training():
        print(f"  {N:5d}  {dk:13.3e}  {mv:13.3e}  {df:12.3e}  {c:10.2e}")

    print("\n4. Spectral bias: N = 4000, n = 64, "
          "target sum of sin(2 pi k x), k = 1, 2, 3")
    show = (0, 10, 100, 1000, 10000)
    lam, ray, steps, hist = spectral_bias(record=show)
    print("  six largest kernel eigenvalues / largest:")
    print("  ", " ".join(f"{v:.1e}" for v in lam[:6] / lam[0]))
    print("  Rayleigh quotient of the three sines / largest eigenvalue:")
    print("  ", " ".join(f"{v:.1e}" for v in ray / lam[0]))
    print("  remaining fraction of each frequency in the residual")
    print("    step      k=1        k=2        k=3")
    for it, h in zip(steps, hist):
        print(f"  {it:6d}   {h[0]:8.2e}   {h[1]:8.2e}   {h[2]:8.2e}")
