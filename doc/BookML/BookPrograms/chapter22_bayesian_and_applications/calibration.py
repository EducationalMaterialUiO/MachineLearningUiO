"""Calibrating a pi pulse as a bandit problem (week 7).

The qubit starts in |0>, is driven for a duration tau and then measured.  With Rabi frequency Omega and a detuning Delta which is drawn
anew for every shot, uniformly in [-0.6, 0.6], the probability of finding
the qubit in |1> is

    p(tau; Omega) = E_Delta[ Omega^2 / W^2  sin^2(W tau / 2) ],
    W^2 = Omega^2 + Delta^2.

The Rabi frequency of the device is not known exactly: it lies somewhere
between 1.6 and 2.4.  We may choose among 17 pulse lengths, tau = 0.8, 0.9,
..., 2.4, and every shot returns one bit.  Which pulse length inverts the
qubit best?  The pseudo-regret sums excess failure
probabilities relative to the best available pulse length.

Four strategies:

    sweep        the laboratory routine: n0 shots on every pulse length,
                 then the current leader in total successes, breaking ties randomly
    thompson     Thompson sampling with one Beta posterior per pulse
                 length; knows nothing about the physics
    model        Thompson sampling with a posterior over Omega on a grid;
                 sample Omega, use the pulse length which is best for it
    model-greedy the pulse length with the largest posterior mean of p

Run:  python calibration.py     (prints the numbers quoted on the slides)
"""
import numpy as np

TAUS = np.round(np.arange(0.8, 2.41, 0.1), 1)           # the 17 arms
OMEGA_GRID = np.linspace(1.6, 2.4, 161)                 # support of the prior
DETUNING_NOISE = 0.6


def excitation(tau, omega, n_detuning=201):
    """p(tau; Omega) for arrays tau [k] and omega [j]: shape [j, k]."""
    # Equal-weight quadrature on a grid including both endpoints.
    delta = np.linspace(-DETUNING_NOISE, DETUNING_NOISE, n_detuning)
    w = np.sqrt(np.asarray(omega)[:, None, None]**2 + delta[None, None, :]**2)
    p = (np.asarray(omega)[:, None, None] / w)**2 \
        * np.sin(0.5 * w * np.asarray(tau)[None, :, None])**2
    return p.mean(axis=2)


P_MODEL = excitation(TAUS, OMEGA_GRID)                  # [grid point, arm]


def run_calibration(method, shots=1000, runs=1000, seed=0, n0=20):
    """`runs` devices, each with its own Rabi frequency drawn from the
    continuous uniform distribution on [1.6, 2.4]. The inference grid has
    161 points. Return pseudo-regret [runs, shots] and spread [shots + 1].
    For model-based strategies spread[t] is the mean posterior standard
    deviation after t shots, including the prior at t=0. Other strategies
    return zeros because they do not estimate Omega."""
    if method not in ("sweep", "thompson", "model", "model-greedy"):
        raise ValueError("unknown calibration method")
    if shots < 1 or runs < 1 or (method == "sweep" and n0 < 1):
        raise ValueError("shots, runs and sweep size must be positive")
    rng = np.random.default_rng(seed)
    omega_true = rng.uniform(OMEGA_GRID[0], OMEGA_GRID[-1], runs)
    p_true = excitation(TAUS, omega_true)               # [run, arm]
    rows, arms = np.arange(runs), len(TAUS)
    successes, counts = np.zeros((runs, arms)), np.zeros((runs, arms))
    log_post = np.zeros((runs, len(OMEGA_GRID)))         # uniform prior
    regret, spread = np.zeros((runs, shots)), np.zeros(shots + 1)
    if method.startswith("model"):
        spread[0] = OMEGA_GRID.std()
        post = np.full_like(log_post, 1.0 / len(OMEGA_GRID))
    for t in range(shots):
        if method == "sweep":
            if t < n0 * arms:
                arm = np.full(runs, t % arms)
            else:
                arm = (successes + 1e-9 * rng.random((runs, arms))).argmax(axis=1)
        elif method == "thompson":
            arm = rng.beta(1 + successes, 1 + counts - successes).argmax(axis=1)
        else:
            if method == "model":                        # sample one Omega
                u = rng.random((runs, 1))
                j = (np.cumsum(post, axis=1) < u).sum(axis=1).clip(0, len(OMEGA_GRID) - 1)
                arm = P_MODEL[j].argmax(axis=1)
            else:                                        # "model-greedy"
                arm = (post @ P_MODEL).argmax(axis=1)
        bit = rng.random(runs) < p_true[rows, arm]
        successes[rows, arm] += bit
        counts[rows, arm] += 1
        if method.startswith("model"):                   # Bayes' rule on the grid
            p = P_MODEL[:, arm].T                        # [run, grid point]
            log_post += np.where(bit[:, None], np.log(p), np.log1p(-p))
            post = np.exp(log_post - log_post.max(axis=1, keepdims=True))
            post /= post.sum(axis=1, keepdims=True)
            mean = post @ OMEGA_GRID
            variance = post @ OMEGA_GRID**2 - mean**2
            spread[t + 1] = np.sqrt(np.maximum(variance, 0.0)).mean()
        regret[:, t] = p_true.max(axis=1) - p_true[rows, arm]
    return np.cumsum(regret, axis=1), spread


if __name__ == "__main__":
    best = P_MODEL.max(axis=1)
    print(f"Best excitation probability: {best.min():.4f} to {best.max():.4f} over the prior;")
    k = P_MODEL[80].argmax()
    print(f"  for Omega = {OMEGA_GRID[80]:.1f} the best pulse length is {TAUS[k]}"
          f" (pi / Omega = {np.pi / OMEGA_GRID[80]:.3f}), p = {P_MODEL[80, k]:.4f};")
    print(f"  with the pulse length for Omega = 2.0 on a device with Omega = 1.6:"
          f" p = {P_MODEL[0, k]:.3f}")
    print("Excess failure probability summed over shots (pseudo-regret), mean of")
    print("1000 devices, after 100, 340, 1000 shots; largest single device")
    for name, method, kw in (("sweep, 20 shots each", "sweep", {}),
                             ("sweep, 5 shots each", "sweep", dict(n0=5)),
                             ("Thompson, 17 arms", "thompson", {}),
                             ("Thompson, model", "model", {}),
                             ("greedy, model", "model-greedy", {})):
        regret, spread = run_calibration(method, **kw)
        m = regret.mean(axis=0)
        extra = f"   std of Omega after 100 shots {spread[100]:.3f}" if spread.any() else ""
        print(f"  {name:22s} {m[99]:6.1f} {m[339]:6.1f} {m[999]:6.1f}"
              f"   {regret[:, -1].max():6.1f}{extra}")
