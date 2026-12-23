"""When bootstrapping diverges: the deadly triad in two small examples.

1. Two states with one weight.  The estimated values are w and 2w.  There is
   one transition, from the first state to the second, with reward zero.
   The semi-gradient TD(0) update for this transition alone is

       w <- w + alpha (gamma 2w - w) = w [1 + alpha (2 gamma - 1)],

   which grows in magnitude for gamma > 1/2, alpha > 0 and nonzero w.
   Also updating the second state multiplies each iterate by a further
   factor 1 - 4 alpha, stabilizing this example at alpha = 0.1.

2. Baird's counterexample (1995): seven states, eight weights, all rewards
   zero.  The target policy always jumps to the seventh state; the behavior
   policy does so with probability 1/7.  Semi-gradient off-policy TD(0),
   even with exact expected updates, diverges.  Under the stationary target distribution
   only state seven is visited. Its estimate converges to zero at the step
   size used here. This gives no guarantee for the six unvisited states.

Run:  python divergence.py     (standalone demonstration)
"""
import numpy as np


# ---------------------------------------------------- 1. two states, one w
def two_state(gamma=0.9, alpha=0.1, steps=50, on_policy=False, w0=1.0):
    """The iterates w_k.  on_policy=True adds the update of the second
    state, which is followed by the end of the episode (target zero)."""
    w = [w0]
    for _ in range(steps):
        new = w[-1] + alpha * (gamma * 2 * w[-1] - w[-1]) * 1.0     # feature 1
        if on_policy:
            new = new + alpha * (0.0 - 2 * new) * 2.0               # feature 2
        w.append(new)
    return np.array(w)


# ------------------------------------------------ 2. Baird's counterexample
def baird_features():
    """v_hat(s) = 2 w_s + w_8 for the six upper states, w_7 + 2 w_8 for the
    seventh.  The true values are zero and are represented by w = 0."""
    phi = np.zeros((7, 8))
    for s in range(6):
        phi[s, s], phi[s, 7] = 2.0, 1.0
    phi[6, 6], phi[6, 7] = 1.0, 2.0
    return phi


def baird(gamma=0.99, alpha=0.01, steps=1000, distribution="behavior"):
    """Expected semi-gradient TD(0) updates (dynamic-programming style) for
    the target policy, which always goes to the seventh state.

    distribution="behavior": all seven states are updated equally often, as
        under the behavior policy.
    distribution="target":   only the seventh state is updated, as under the
        target policy itself.
    Returns the weights after every step, shape [steps + 1, 8]."""
    if distribution not in ("behavior", "target"):
        raise ValueError("distribution must be 'behavior' or 'target'")
    phi = baird_features()
    weight = np.full(7, 1 / 7) if distribution == "behavior" else np.eye(7)[6]
    w = np.array([1.0, 1, 1, 1, 1, 1, 10, 1])
    history = [w.copy()]
    for _ in range(steps):
        values = phi @ w
        delta = 0.0 + gamma * values[6] - values          # the next state is state 7
        w = w + alpha * (weight * delta) @ phi
        history.append(w.copy())
    return np.array(history)


def baird_sampled(gamma=0.99, alpha=0.01, steps=1000, seed=0, tabular=False):
    """The same with sampled transitions of the behavior policy and
    importance sampling ratios (7 for the jump to the seventh state, 0
    otherwise).  tabular=True uses one weight per state instead."""
    rng = np.random.default_rng(seed)
    phi = np.eye(7) if tabular else baird_features()
    w = np.ones(7) if tabular else np.array([1.0, 1, 1, 1, 1, 1, 10, 1])
    state, history = int(rng.integers(7)), [w.copy()]
    for _ in range(steps):
        next_state = 6 if rng.random() < 1 / 7 else int(rng.integers(6))
        rho = 7.0 if next_state == 6 else 0.0
        delta = gamma * phi[next_state] @ w - phi[state] @ w
        w = w + alpha * rho * delta * phi[state]
        state = next_state
        history.append(w.copy())
    return np.array(history)


if __name__ == "__main__":
    print("Two states, one weight, alpha = 0.1, w_0 = 1:")
    for gamma in (0.4, 0.5, 0.9):
        w = two_state(gamma)
        print(f"  gamma = {gamma}: factor per update {1 + 0.1 * (2 * gamma - 1):.2f},"
              f"  w after 10, 50 cycles: {w[10]:.3f}, {w[50]:.3f}")
    w = two_state(0.9, on_policy=True)
    print(f"  gamma = 0.9, second state updated too: w after 10, 50: {w[10]:.4f}, {w[50]:.1e}")
    print("Baird's counterexample, gamma = 0.99, alpha = 0.01: largest |w| after")
    print("  0, 100, 500, 1000 steps")
    for name, h in (("expected updates, behavior distribution", baird()),
                    ("expected updates, target distribution", baird(distribution="target")),
                    ("sampled, importance sampling", baird_sampled()),
                    ("sampled, one weight per state", baird_sampled(tabular=True))):
        print(f"  {name:40s}" + "".join(f" {np.abs(h[k]).max():9.2f}" for k in (0, 100, 500, 1000)))
    h = baird()
    print(f"  estimated value of the seventh state after 1000 steps: {baird_features()[6] @ h[-1]:.1f}"
          " (true value 0)")
