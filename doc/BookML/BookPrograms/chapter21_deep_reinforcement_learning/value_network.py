"""A value function as a neural network: Monte Carlo and TD targets.

The policy is fixed, the uniform random policy of week 1, and we want its
value function v_pi(x, v, t) for the damped oscillator.  The table of week 2
is replaced by a network v_hat(s; w) with input s = (x/1.5, v/1.5, 1 - t/H).
For this policy the exact answer is known in closed form (week 2),

    v_pi(x, v, t) = -(s^T P_t s + c_t),      s = (x, v),

so that the error of the network can be measured.  Three ways to train it
from the same episodes:

    mc         fit the returns G_t                        (gradient Monte Carlo)
    td         fit R_{t+1} + v_hat(S_{t+1}; w)            (semi-gradient TD(0))
    td-target  the same, with a copy w^- of the weights in the target which
               is refreshed every `refresh` batches       (target network)

Run:  python value_network.py     (one run for each target choice)
"""
import numpy as np
import torch
from torch import nn

from oscillator import HORIZON, DT, FORCES, TEST_BANK_SEED, step, initial_bank, rollout
from oscillator import random_policy, returns_from_rewards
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


# ------------------------------------------------------------ the network
class ValueNet(nn.Module):
    """v_hat(s; w): two hidden layers of 32 tanh units, one output."""

    def __init__(self, hidden=32):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh(),
                                  nn.Linear(hidden, 1))

    def forward(self, obs):
        return self.body(obs).squeeze(-1)


def features(x, v, t):
    """Network input for arrays x, v, t: scaled position and velocity and the
    fraction of the horizon which is left."""
    return torch.as_tensor(np.stack((x / 1.5, v / 1.5, 1 - t / HORIZON), axis=-1),
                           dtype=torch.float32)


# ------------------------------------------------------------------- data
def random_episodes(n, rng):
    """n episodes of the random policy.  Returns arrays of shape [H, n]:
    states (x, v, t), rewards, next states, and the returns G_t."""
    x0 = rng.uniform(-1.5, 1.5, n)
    v0 = rng.uniform(-1.0, 1.0, n)
    ep = rollout(random_policy, x0, v0, seed=int(rng.integers(1 << 31)))
    t = np.repeat(np.arange(HORIZON)[:, None], n, axis=1)
    return dict(x=ep["x"][:-1], v=ep["v"][:-1], t=t, r=ep["r"],
                x_next=ep["x"][1:], v_next=ep["v"][1:],
                g=returns_from_rewards(ep["r"]))


def test_states():
    """The states visited by the random policy from the 256 test starts."""
    bank = initial_bank(256, TEST_BANK_SEED)
    ep = rollout(random_policy, bank[:, 0], bank[:, 1])
    t = np.repeat(np.arange(HORIZON)[:, None], 256, axis=1)
    return ep["x"][:-1].ravel(), ep["v"][:-1].ravel(), t.ravel()


def rms_error(model, states, exact):
    with torch.no_grad():
        return float(np.sqrt(np.mean((model(states).numpy() - exact)**2)))


# --------------------------------------------------------------- training
def train_value(target="td", seed=0, batches=100, n_episodes=32, epochs=4,
                minibatch=256, alpha=1e-3, refresh=5):
    """Train v_hat on `batches` batches of n_episodes episodes each.
    Returns the model and the RMS error on the test states after each batch."""
    if target not in ("mc", "td", "td-target"):
        raise ValueError("target must be mc, td or td-target")
    if min(batches, n_episodes, epochs, minibatch) <= 0:
        raise ValueError("batch, episode, epoch and minibatch counts must be positive")
    if target == "td-target" and refresh <= 0:
        raise ValueError("refresh must be positive for a target network")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 500)
    model, frozen = ValueNet(), ValueNet()
    frozen.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=alpha)
    xt, vt, tt = test_states()
    states, exact = features(xt, vt, tt), exact_value(xt, vt, tt)
    errors = [rms_error(model, states, exact)]
    for batch in range(batches):
        d = {k: a.ravel() for k, a in random_episodes(n_episodes, rng).items()}
        obs = features(d["x"], d["v"], d["t"])
        obs_next = features(d["x_next"], d["v_next"], d["t"] + 1)
        reward = torch.as_tensor(d["r"], dtype=torch.float32)
        returns = torch.as_tensor(d["g"], dtype=torch.float32)
        last = torch.as_tensor(d["t"] == HORIZON - 1)       # v(S_H) = 0
        if target == "td-target" and batch % refresh == 0:
            frozen.load_state_dict(model.state_dict())       # w^- <- w
        for _ in range(epochs):
            for idx in torch.randperm(len(obs)).split(minibatch):
                if target == "mc":
                    y = returns[idx]
                else:
                    net = frozen if target == "td-target" else model
                    with torch.no_grad():                    # the target is data:
                        future = net(obs_next[idx])          # no gradient through it
                    y = reward[idx] + torch.where(last[idx], 0.0, future)
                loss = 0.5 * ((y - model(obs[idx]))**2).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        errors.append(rms_error(model, states, exact))
    return model, np.array(errors)


if __name__ == "__main__":
    torch.set_num_threads(1)
    xt, vt, tt = test_states()
    exact = exact_value(xt, vt, tt)
    print("Exact value of the random policy on the 256 x 80 test states:")
    print(f"  mean {exact.mean():.3f}, standard deviation {exact.std():.3f},"
          f"  v_pi(1, 0, t=0) = {exact_value(1.0, 0.0, 0):.3f}")
    g = random_episodes(4096, np.random.default_rng(1))
    spread = (g["g"] - exact_value(g["x"], g["v"], g["t"])).std(axis=1)
    print(f"  standard deviation of G_t around v_pi: {spread[0]:.3f} at t = 0,"
          f" {spread[40]:.3f} at t = 40, {spread[79]:.3f} at t = 79")
    print("RMS error of the network after 10, 25, 50 and 100 batches of 2560")
    print("transitions, mean of 3 seeds (smallest and largest at 100):")
    for name, target in (("Monte Carlo targets", "mc"), ("TD targets", "td"),
                         ("TD, target network", "td-target")):
        e = np.array([train_value(target, seed)[1] for seed in (0, 1, 2)])
        m = e.mean(axis=0)
        print(f"  {name:20s} {m[10]:.3f}  {m[25]:.3f}  {m[50]:.3f}  {m[100]:.3f}"
              f"   ({e[:, 100].min():.3f}, {e[:, 100].max():.3f})")
