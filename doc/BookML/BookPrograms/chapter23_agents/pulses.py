"""Gate design from measured rewards (week 9).

One qubit, driven on resonance up to an unknown detuning.  A pulse is three
segments; segment k rotates by the angle theta_k about an axis in the x-y
plane with the phase phi_k.  On the device the rotation axis is tilted by a
detuning delta (in units of the Rabi frequency) and the pulse is stronger by
a factor 1 + eps:

    U_k = exp[-i theta_k/2 ((1 + eps)(cos phi_k X + sin phi_k Y) + delta Z)]

The target is the X gate.  The agent proposes pulses from a Gaussian policy
N(mu, sigma^2) over the six parameters, receives the fidelity (exact in a
simulator, estimated from single-shot measurements on the device), and
moves mu with the score-function gradient of week 3: a policy gradient for
a problem with one step per episode.

References which use the model: the plain pi pulse, the composite pulse
CORPSE (Cummins, Llewellyn and Jones 2003), and a multistart numerical search.

Run:  python pulses.py     (prints the numbers quoted on the slides)
"""
import numpy as np

SEGMENTS = 3
DELTA_MAX = 0.3                                          # detuning drawn from U[-0.3, 0.3]
DELTA_GRID = np.linspace(-DELTA_MAX, DELTA_MAX, 61)
PLAIN = np.array([np.pi / 3, np.pi / 3, np.pi / 3, 0.0, 0.0, 0.0])       # thetas, then phis
CORPSE = np.array([np.radians(420), np.radians(300), np.radians(60), 0.0, np.pi, 0.0])
THETA_MAX = 2.5 * np.pi
X_GATE = np.array([[0, 1], [1, 0]], complex)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


def unitary(pulses, delta, eps=0.0):
    """The gates of a batch of pulses [n, 6] at the detunings delta [m]:
    an array [n, m, 2, 2]."""
    pulses = np.atleast_2d(pulses)
    delta = np.atleast_1d(np.asarray(delta, float))
    U = np.broadcast_to(np.eye(2, dtype=complex), (len(pulses), len(delta), 2, 2)).copy()
    for k in range(SEGMENTS):
        theta, phi = pulses[:, k, None], pulses[:, SEGMENTS + k, None]
        axis = np.stack([(1 + eps) * np.cos(phi) + 0 * delta, (1 + eps) * np.sin(phi) + 0 * delta,
                         delta + 0 * phi], axis=-1)                       # [n, m, 3]
        norm = np.linalg.norm(axis, axis=-1)
        half = 0.5 * theta * norm
        step = np.cos(half)[..., None, None] * np.eye(2) - 1j * np.sin(half)[..., None, None] \
            * np.einsum("nmk,kij->nmij", axis / np.where(norm == 0, 1., norm)[..., None], PAULI)
        U = step @ U
    return U


def gate_fidelity(pulses, delta, eps=0.0):
    """|tr(X^dagger U)|^2 / 4 for every pulse and detuning: [n, m]."""
    return np.abs(np.einsum("ij,nmji->nm", X_GATE.conj().T, unitary(pulses, delta, eps)))**2 / 4


def infidelity(pulse, eps=0.0):
    """1 - F averaged over the detuning distribution (trapezoid on a grid)."""
    f = gate_fidelity(pulse, DELTA_GRID, eps)[0]
    return float(1 - (f[:-1] + f[1:]).mean() / 2)


def reward(pulses, rng, where="simulator", shots=0, eps=0.0):
    """One reward per pulse.  'simulator': exact fidelity at delta = 0.
    'randomized': exact fidelity at a random detuning, the same for the
    whole batch (the detuning drifts slowly).  'device': as 'randomized',
    but each of 6 * shots trials independently chooses one of the six
    input states (+-x, +-y, +-z) uniformly. The count is binomial."""
    if where not in ("simulator", "randomized", "device"):
        raise ValueError("unknown reward source")
    if where == "device" and (not isinstance(shots, (int, np.integer)) or shots < 1):
        raise ValueError("device rewards require a positive integer shot multiplier")
    n = len(pulses)
    if where == "simulator":
        return gate_fidelity(pulses, 0.0, eps)[:, 0]
    delta = rng.uniform(-DELTA_MAX, DELTA_MAX)            # one detuning for the whole batch
    f = gate_fidelity(pulses, delta, eps)[:, 0]
    if where == "randomized":
        return f
    state_fidelity = (2 * f + 1) / 3              # mean over the six states: (d F + 1)/(d + 1)
    return (3 * rng.binomial(6 * shots, np.clip(state_fidelity, 0., 1.)) / (6 * shots) - 1) / 2


def train_pulse(where="randomized", updates=600, batch=16, alpha=0.2, sigma=(0.3, 0.03), shots=10,
                eps=0.0, start=PLAIN, seed=0):
    """A standardized score-function update for the mean of a Gaussian policy
    N(mu, sigma^2).  With the rewards of a batch standardized to z_i and
    x_i = mu + sigma * noise_i, the update is
        mu <- mu + alpha * sigma * sqrt(batch) * mean_i z_i noise_i,
    and sigma falls geometrically.  Returns mu and its history."""
    rng = np.random.default_rng(seed)
    mu, history = np.array(start, float), []
    for u in range(updates):
        s = sigma[0] * (sigma[1] / sigma[0])**(u / max(updates - 1, 1))
        noise = rng.standard_normal((batch, 2 * SEGMENTS))
        x = mu + s * noise
        x[:, :SEGMENTS] = np.clip(x[:, :SEGMENTS], 0.0, THETA_MAX)
        r = reward(x, rng, where, shots, eps)
        z = (r - r.mean()) / (r.std() + 1e-12)
        mu = mu + alpha * s * (z[:, None] * noise).mean(axis=0) * np.sqrt(batch)
        mu[:SEGMENTS] = np.clip(mu[:SEGMENTS], 0.0, THETA_MAX)
        history.append(mu.copy())
    return mu, np.array(history)


def direct_optimum(restarts=20, seed=0):
    """Best three-segment candidate found for the known detuning distribution,
    by Nelder-Mead from several starts (needs SciPy)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    best = None
    for start in [PLAIN, CORPSE] + [np.r_[rng.uniform(0, THETA_MAX, 3), rng.uniform(-np.pi, np.pi, 3)]
                                    for _ in range(restarts)]:
        res = minimize(lambda p: infidelity(np.r_[np.clip(p[:3], 0, THETA_MAX), p[3:]]), start,
                       method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    return np.r_[np.clip(best.x[:3], 0, THETA_MAX), best.x[3:]], float(best.fun)


def random_start(seed):
    """A random pulse: angles in [0, 2.5 pi], phases in [-pi, pi]."""
    rng = np.random.default_rng(1000 + seed)
    return np.r_[rng.uniform(0, THETA_MAX, SEGMENTS), rng.uniform(-np.pi, np.pi, SEGMENTS)]


def describe(pulse):
    return "angles " + " ".join(f"{np.degrees(t):6.1f}" for t in pulse[:3]) + \
        "   phases " + " ".join(f"{np.degrees((p + np.pi) % (2 * np.pi) - np.pi):7.1f}" for p in pulse[3:])


if __name__ == "__main__":
    print(f"Infidelity 1 - F of the X gate, averaged over detunings U[-{DELTA_MAX}, {DELTA_MAX}]")
    for name, pulse in (("plain pi pulse", PLAIN), ("CORPSE", CORPSE)):
        print(f"  {name:22s} {infidelity(pulse):.5f}   at delta = 0.3: "
              f"{1 - gate_fidelity(pulse, 0.3)[0, 0]:.5f}   total angle "
              f"{np.degrees(pulse[:3].sum()):.0f} degrees")
    try:
        best, value = direct_optimum()
        print(f"  direct search          {value:.5f}   {describe(best)}")
    except ImportError:
        print("  direct search          (needs SciPy)")
    print("Policy gradient from the plain pulse, 600 updates of 16 pulses, 5 seeds (mean):")
    for label, where in (("simulator, delta = 0", "simulator"), ("randomized detuning", "randomized"),
                         ("device, 60 trials", "device")):
        v = [infidelity(train_pulse(where, seed=s)[0]) for s in range(5)]
        print(f"  {label:22s} {np.mean(v):.5f}  ({min(v):.5f} to {max(v):.5f})")
    print("Policy gradient from 12 random pulses (infidelity at the start "
          f"{np.mean([infidelity(random_start(s)) for s in range(12)]):.2f} on average):")
    for label, where in (("randomized detuning", "randomized"), ("device, 60 trials", "device")):
        runs = [train_pulse(where, start=random_start(s), seed=s)[0] for s in range(12)]
        v = np.array([infidelity(m) for m in runs])
        print(f"  {label:22s} sorted: " + " ".join(f"{x:.4f}" for x in np.sort(v)))
        print(f"      {np.sum(v < 0.005)} of 12 below 0.005; best: {describe(runs[int(v.argmin())])},"
              f" total angle {np.degrees(runs[int(v.argmin())][:3].sum()):.0f} degrees")
        if where == "randomized":
            learned = runs[int(v.argmin())]
    print(f"  one run on the device: {600 * 16 * 6 * 10} shots.  Standard deviation of one fidelity")
    p = (2 * 0.97 + 1) / 3
    print(f"  estimate from 60 shots at F = 0.97: {1.5 * np.sqrt(p * (1 - p) / 60):.3f}")
    print("A gap between simulator and device: pulses 5% too strong on the device (eps = 0.05)")
    for name, pulse in (("plain pi pulse", PLAIN), ("CORPSE", CORPSE), ("learned in the simulator", learned)):
        print(f"  {name:26s} simulator {infidelity(pulse):.5f}   device {infidelity(pulse, 0.05):.5f}")
    for updates in (10, 50, 200):
        tuned = [infidelity(train_pulse("device", updates, eps=0.05, start=learned, sigma=(0.05, 0.01),
                                        seed=s)[0], 0.05) for s in range(5)]
        print(f"  fine-tuned on the device, {updates:3d} updates ({updates * 16 * 60:6d} shots): "
              f"{np.mean(tuned):.5f}  ({min(tuned):.5f} to {max(tuned):.5f})")
