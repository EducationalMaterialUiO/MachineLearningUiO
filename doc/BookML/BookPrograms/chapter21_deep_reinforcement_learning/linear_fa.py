"""Linear function approximation for a value function.

The value function of the uniform random policy of the oscillator is written
as a linear combination of fixed features of the state s = (x, v, t),

    v_hat(s; w) = w^T phi(s),

and the features decide what can be represented and how experience at one
state changes the estimate at the others.  Three feature maps:

    quadratic   (1, x^2, x v, v^2) times (tau, tau^2, tau^3, tau^4),
                tau = 1 - t/H the fraction of the horizon which is left
    rbf         Gaussian bumps on a 6 x 6 x 5 grid in (x, v, tau)
    table       one feature per cell of an 11 x 11 x 8 grid: the table of
                week 4 as a special case

For a fixed data set three reference solutions follow from linear systems
without choosing a step size. The online demo uses normalized steps.

    best fit         least squares against the exact v_pi (week 2)
    Monte Carlo      least squares against the sampled returns G_t
    TD fixed point   A w = b with A = sum phi (phi - phi')^T, b = sum phi R
                     (least-squares TD, LSTD)

Run:  python linear_fa.py     (standalone demonstration)
"""
import numpy as np

from oscillator import HORIZON, DT, TEST_BANK_SEED, initial_bank, rollout, random_policy
from oscillator import returns_from_rewards
from dp_oscillator import linear_model


# ------------------------------------------------------- the exact answer
def exact_coefficients(horizon=HORIZON):
    """P[t] and c[t] of v_pi = -(s^T P_t s + c_t) for the random policy,
    from the Bellman expectation equation solved backwards (week 2)."""
    A, B, W = linear_model()
    P, c = [np.zeros((2, 2))], [0.0]
    for _ in range(horizon):
        M = DT * W + P[-1]
        c.append(c[-1] + (8.0 / 3.0) * (B @ M @ B + 0.02 * DT))
        P.append(A.T @ M @ A)
    return np.array(P[::-1]), np.array(c[::-1])        # index t = 0, ..., H


P_EXACT, C_EXACT = exact_coefficients()


def exact_value(x, v, t):
    """v_pi(x, v, t) for arrays x, v and integer times t."""
    P = P_EXACT[t]
    return -(P[..., 0, 0] * x**2 + 2 * P[..., 0, 1] * x * v + P[..., 1, 1] * v**2
             + C_EXACT[t])


# ----------------------------------------------------------- feature maps
# Every map takes arrays x, v, t of the same shape [n] and returns [n, d].

def quadratic_features(x, v, t):
    tau = 1 - np.asarray(t) / HORIZON
    space = np.stack((np.ones_like(x), x**2, x * v, v**2), axis=1)
    time = np.stack((tau, tau**2, tau**3, tau**4), axis=1)
    return (space[:, :, None] * time[:, None, :]).reshape(len(x), -1)


RBF_CENTERS = np.stack(np.meshgrid(np.linspace(-2.5, 2.5, 6), np.linspace(-2.5, 2.5, 6),
                                   np.linspace(0.0, 1.0, 5), indexing="ij"), -1).reshape(-1, 3)
RBF_WIDTHS = np.array([1.0, 1.0, 0.25])                 # the spacing of the centers


def rbf_features(x, v, t):
    s = np.stack((x, v, 1 - np.asarray(t) / HORIZON), axis=1)
    d2 = (((s[:, None, :] - RBF_CENTERS[None]) / RBF_WIDTHS)**2).sum(axis=-1)
    return np.exp(-0.5 * d2)


def table_features(x, v, t, n=11, n_time=8, L=2.5):
    i = np.clip(((np.asarray(x) + L) / (2 * L) * n).astype(int), 0, n - 1)
    j = np.clip(((np.asarray(v) + L) / (2 * L) * n).astype(int), 0, n - 1)
    k = np.clip(np.asarray(t) * n_time // HORIZON, 0, n_time - 1)
    phi = np.zeros((len(i), n * n * n_time))
    phi[np.arange(len(i)), (i * n + j) * n_time + k] = 1.0
    return phi


FEATURES = {"quadratic": quadratic_features, "rbf": rbf_features, "table": table_features}


# ------------------------------------------------------------------- data
def random_episodes(n, seed):
    """n episodes of the random policy, as flat arrays over all transitions."""
    rng = np.random.default_rng(seed)
    ep = rollout(random_policy, rng.uniform(-1.5, 1.5, n), rng.uniform(-1.0, 1.0, n),
                 seed=int(rng.integers(1 << 31)))
    t = np.repeat(np.arange(HORIZON)[:, None], n, axis=1)
    return dict(x=ep["x"][:-1].ravel(), v=ep["v"][:-1].ravel(), t=t.ravel(),
                r=ep["r"].ravel(), x_next=ep["x"][1:].ravel(), v_next=ep["v"][1:].ravel(),
                g=returns_from_rewards(ep["r"]).ravel())


def test_states():
    """The states visited by the random policy from the 256 test starts."""
    bank = initial_bank(256, TEST_BANK_SEED)
    ep = rollout(random_policy, bank[:, 0], bank[:, 1])
    t = np.repeat(np.arange(HORIZON)[:, None], 256, axis=1)
    return ep["x"][:-1].ravel(), ep["v"][:-1].ravel(), t.ravel()


def next_features(features, d):
    """phi(S') for every transition, with phi = 0 after the last step."""
    phi_next = features(d["x_next"], d["v_next"], np.minimum(d["t"] + 1, HORIZON - 1))
    phi_next[d["t"] == HORIZON - 1] = 0.0
    return phi_next


# ------------------------------------------- the limits, without step size
def solve(A, b, ridge=1e-8):
    """Solve A w = b with a very small ridge term, for features which are
    never active in the data."""
    return np.linalg.solve(A + ridge * np.eye(len(A)), b)


def normal_equations(features, d, gamma=1.0, chunk=20_000):
    """The sums over all transitions which the three solutions need, built
    up in chunks so that the feature matrix is never held in memory:
    phi^T phi, phi^T v_pi, phi^T G, phi^T (phi - gamma phi'), phi^T R.
    gamma affects only the TD system. Use gamma=1 for comparison with the
    undiscounted exact values and returns used here."""
    sums = None
    for start in range(0, len(d["x"]), chunk):
        c = {key: a[start:start + chunk] for key, a in d.items()}
        phi = features(c["x"], c["v"], c["t"])
        parts = (phi.T @ phi, phi.T @ exact_value(c["x"], c["v"], c["t"]), phi.T @ c["g"],
                 phi.T @ (phi - gamma * next_features(features, c)), phi.T @ c["r"])
        sums = parts if sums is None else tuple(a + b for a, b in zip(sums, parts))
    return sums


def rms(features, w, states, exact):
    return float(np.sqrt(np.mean((features(*states) @ w - exact)**2)))


def limits(name, n_episodes, seed=0):
    """RMS errors on the test states of three solutions for one feature map
    and one data set of n_episodes episodes:

    best   least squares against the exact values v_pi(S_t)
    mc     least squares against the returns G_t
    td     the TD fixed point, where the expected semi-gradient TD(0) update
           vanishes on the data: sum phi (R + w^T phi' - w^T phi) = 0."""
    features = FEATURES[name]
    gram, b_exact, b_returns, A_td, b_td = normal_equations(
        features, random_episodes(n_episodes, seed))
    states = test_states()
    exact = exact_value(*states)
    return dict(d=len(gram),
                best=rms(features, solve(gram, b_exact), states, exact),
                mc=rms(features, solve(gram, b_returns), states, exact),
                td=rms(features, solve(A_td, b_td), states, exact))


def signed_errors(name="table", n_episodes=4000, seed=0, period=10):
    """Mean error (estimate minus exact value) on the test states of the
    Monte Carlo solution and of the TD fixed point, for all states and for
    the first, lower middle and last step of a time bin. For period=10
    these are the first, fifth and tenth steps."""
    if not 1 <= period <= HORIZON:
        raise ValueError("period must be between 1 and HORIZON")
    features = FEATURES[name]
    gram, _, b_returns, A_td, b_td = normal_equations(
        features, random_episodes(n_episodes, seed))
    states = test_states()
    phi, exact, position = features(*states), exact_value(*states), states[2] % period
    out = {}
    for key, w in (("mc", solve(gram, b_returns)), ("td", solve(A_td, b_td))):
        error = phi @ w - exact
        out[key] = [float(error.mean())] + [float(error[position == k].mean())
                                            for k in (0, (period - 1) // 2, period - 1)]
    return out


# ------------------------------------------------ learning with step sizes
def sgd_prediction(name="rbf", target="td", alpha=0.1, decay=None, n_episodes=2000,
                   seed=0, record=50):
    """Stochastic semi-gradient learning, one update per transition, episode
    after episode.  The step size is alpha, or alpha / (1 + k / decay) in
    episode k if `decay` is given.  Returns the RMS error on the test states
    after every `record` episodes.
    Dividing by phi.T @ phi makes the change in the current prediction
    step_size * (y - phi.T @ w). This reweights the samples relative to
    the unnormalized equations used by limits()."""
    if target not in ("mc", "td"):
        raise ValueError("target must be 'mc' or 'td'")
    features = FEATURES[name]
    states = test_states()
    exact = exact_value(*states)
    d = random_episodes(n_episodes, seed)
    phi = features(d["x"], d["v"], d["t"]).reshape(HORIZON, n_episodes, -1)
    phi_next = next_features(features, d).reshape(HORIZON, n_episodes, -1)
    reward, returns = d["r"].reshape(HORIZON, -1), d["g"].reshape(HORIZON, -1)
    w = np.zeros(phi.shape[-1])
    errors = [rms(features, w, states, exact)]
    for episode in range(n_episodes):
        step_size = alpha if decay is None else alpha / (1 + episode / decay)
        for t in range(HORIZON):
            f = phi[t, episode]
            if target == "mc":
                y = returns[t, episode]
            else:
                y = reward[t, episode] + phi_next[t, episode] @ w
            w += step_size * (y - f @ w) * f / (f @ f)    # normalized step
        if (episode + 1) % record == 0:
            errors.append(rms(features, w, states, exact))
    return np.array(errors)


def update_footprint(name, x0=1.0, v0=0.0, n=121, L=2.5):
    """How much one update at the state (x0, v0, t=0) changes v_hat at the
    other states (x, v, t=0): phi(s)^T phi(s0), scaled to one at s0."""
    features = FEATURES[name]
    xs = np.linspace(-L, L, n)
    X, V = np.meshgrid(xs, xs)
    phi0 = features(np.array([x0]), np.array([v0]), np.array([0]))[0]
    change = features(X.ravel(), V.ravel(), np.zeros(X.size, int)) @ phi0
    return X, V, (change / (phi0 @ phi0)).reshape(X.shape)


if __name__ == "__main__":
    states = test_states()
    exact = exact_value(*states)
    print(f"v_pi on the test states: mean {exact.mean():.3f}, std {exact.std():.3f}")
    print("RMS error on the test states of the three limits (no step size):")
    print(f"  {'features':10s} {'d':>4s} {'episodes':>9s} {'best fit':>9s}"
          f" {'Monte Carlo':>12s} {'TD fixed point':>15s}")
    for name in FEATURES:
        for n in (100, 1000, 4000):
            e = limits(name, n)
            print(f"  {name:10s} {e['d']:4d} {n:9d} {e['best']:9.3f} {e['mc']:12.3f}"
                  f" {e['td']:15.3f}")
    print("Table, 4000 episodes: mean error (estimate - exact) on all test states,")
    print("and at the first, fifth and last time step of a time bin")
    for key, row in signed_errors().items():
        print(f"  {dict(mc='Monte Carlo', td='TD fixed point')[key]:15s}"
              + "".join(f" {x:7.3f}" for x in row))
    print("One update per transition (radial basis functions, 2000 episodes),")
    print("RMS error after 500, 1000 and 2000 episodes:")
    for target, alpha, decay in (("mc", 0.03, None), ("mc", 0.1, 50),
                                 ("td", 0.1, None), ("td", 0.5, 50)):
        e = sgd_prediction("rbf", target, alpha, decay)
        step = f"alpha = {alpha}" + ("" if decay is None else f" / (1 + k/{decay})")
        print(f"  {target:3s} {step:24s} {e[10]:.3f}  {e[20]:.3f}  {e[40]:.3f}")
