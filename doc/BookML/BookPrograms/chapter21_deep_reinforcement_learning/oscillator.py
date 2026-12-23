"""The controlled damped oscillator used as running example in FYS4425/9425.

The task is the one of the introductory lecture (IntroSlides/main.tex and
IntroSlides/code/ppo_oscillator.py): a unit mass on a spring with damping
b = 0.15 is pushed by a force f in {-2, 0, +2} which is chosen anew every
dt = 0.1, for H = 80 decisions.  The reward of a step is the negative cost

    R_{t+1} = -dt * (x_{t+1}^2 + 0.1 v_{t+1}^2 + 0.02 f_t^2),

and the return is undiscounted (gamma = 1).  Only NumPy is needed here; the
neural-network controller (PPO) of week 3 uses the same environment.

Run:  python oscillator.py     (prints the numbers quoted in the chapter)
"""
import numpy as np

HORIZON = 80                            # number of decisions H
DT = 0.1                                # length of a decision interval
DAMPING = 0.15                          # damping coefficient b (m = k = 1)
FORCES = np.array([-2.0, 0.0, 2.0])     # action index 0, 1, 2 -> force
TEST_BANK_SEED = 20261210               # the 256 test starts of the PPO runs


def step(x, v, f):
    """One semi-implicit Euler step: returns (x_next, v_next, reward).

    Works for scalars and for arrays (many oscillators advanced at once).
    """
    v_next = v + DT * (-x - DAMPING * v + f)
    x_next = x + DT * v_next
    reward = -DT * (x_next**2 + 0.1 * v_next**2 + 0.02 * f**2)
    return x_next, v_next, reward


class Oscillator:
    """A minimal reset/step interface. Step returns (state, reward, terminated).

    The state is S_t = (x_t, v_t, tau_t) with tau_t = 1 - t/H the fraction of
    the horizon which remains.  An action is an index 0, 1 or 2.
    """

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, x0=None, v0=None):
        self.x = self.rng.uniform(-1.5, 1.5) if x0 is None else float(x0)
        self.v = self.rng.uniform(-1.0, 1.0) if v0 is None else float(v0)
        self.t = 0
        return self.state()

    def state(self):
        return np.array([self.x, self.v, 1.0 - self.t / HORIZON])

    def step(self, action):
        if self.t >= HORIZON:
            raise RuntimeError("The episode has ended; call reset().")
        self.x, self.v, reward = step(self.x, self.v, FORCES[action])
        self.t += 1
        terminated = self.t == HORIZON
        return self.state(), reward, terminated


# ---------------------------------------------------------------- policies
# A policy is a function (x, v, t, rng) -> array of action indices.

def random_policy(x, v, t, rng):
    """Each of the three forces with probability 1/3."""
    return rng.integers(0, 3, np.size(x))


def zero_policy(x, v, t, rng):
    """Never push: the spring and the damping do all the work."""
    return np.ones(np.size(x), dtype=int)


def feedback_policy(x, v, t, rng):
    """The allowed force which is closest to f = -2x - 2v."""
    desired = -2.0 * np.atleast_1d(x) - 2.0 * np.atleast_1d(v)
    return np.abs(desired[:, None] - FORCES).argmin(axis=1)


POLICIES = {"Uniform random": random_policy,
            "No force": zero_policy,
            "Quantized feedback": feedback_policy}


# ---------------------------------------------------------------- episodes
def initial_bank(n, seed, x_scale=1.5, v_scale=1.0):
    """n starting points (x0, v0), uniform in [-1.5,1.5] x [-1,1]."""
    rng = np.random.default_rng(seed)
    return np.column_stack((rng.uniform(-x_scale, x_scale, n),
                            rng.uniform(-v_scale, v_scale, n))).astype(np.float32)


def rollout(policy, x0, v0, seed=9001, horizon=HORIZON):
    """Run complete episodes from the starts (x0, v0) (scalars or arrays).

    Returns a dictionary with x and v of shape [H+1, n], and the forces f and
    the rewards r of shape [H, n].
    """
    rng = np.random.default_rng(seed)
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    v = np.atleast_1d(np.asarray(v0, dtype=float)).copy()
    xs, vs, fs, rs = [x.copy()], [v.copy()], [], []
    for t in range(horizon):
        f = FORCES[policy(x, v, t, rng)]
        x, v, r = step(x, v, f)
        xs.append(x.copy()); vs.append(v.copy()); fs.append(f); rs.append(r)
    return dict(x=np.array(xs), v=np.array(vs), f=np.array(fs), r=np.array(rs))


def returns_from_rewards(rewards, gamma=1.0):
    """G_t = R_{t+1} + gamma G_{t+1} with G_H = 0, computed backwards.

    rewards has shape [H] or [H, n]; the result has the same shape and
    element t is the return G_t which follows decision t.
    """
    returns = np.zeros_like(rewards, dtype=float)
    running = np.zeros_like(rewards[0], dtype=float)
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def evaluate(policy, bank, seed=9001):
    """Mean return, its standard error, and the mean final radius on a bank."""
    ep = rollout(policy, bank[:, 0], bank[:, 1], seed)
    g0 = ep["r"].sum(axis=0)
    radius = np.sqrt(ep["x"][-1]**2 + ep["v"][-1]**2)
    return dict(mean_return=g0.mean(), stderr=g0.std(ddof=1) / np.sqrt(len(g0)),
                final_radius=radius.mean(), returns=g0)


def value_of_policy(policy, x0, v0):
    """v_pi(x0, v0, t=0) for a deterministic policy: one rollout per start."""
    ep = rollout(policy, np.ravel(x0), np.ravel(v0))
    return ep["r"].sum(axis=0).reshape(np.shape(x0))


if __name__ == "__main__":
    print("One step from (x, v) = (1, 0):")
    for f in FORCES:
        x1, v1, r = step(1.0, 0.0, f)
        print(f"  f = {f:+.0f}:  v' = {v1:+.2f}  x' = {x1:.2f}  R = {r:.5f}")
    bank = initial_bank(256, TEST_BANK_SEED)
    print("Mean return on the 256 test starts (standard error), final radius:")
    for name, policy in POLICIES.items():
        e = evaluate(policy, bank)
        print(f"  {name:20s} {e['mean_return']:8.3f} ({e['stderr']:.3f})"
              f"   {e['final_radius']:.3f}")
