"""An ensemble of Q-networks and its empirical spread (week 8).

K networks use different initial weights and minibatches drawn from shared
replay. Their disagreement is a candidate signal of epistemic uncertainty.
Shared model and training errors can be invisible to this diagnostic.

Here: K = 5 copies of the Q-network of week 5 (dqn.py) for the oscillator,
evaluated together as one module whose weights carry a leading dimension K.
Two ways to explore with it, in place of epsilon-greedy:

    sample   every oscillator follows one member, drawn at random, for a
             whole episode (the idea of Thompson sampling and of PSRL:
             bootstrapped DQN, Osband et al. 2016)
    ucb      the action with the largest mean + beta * standard deviation
             over the members (optimism)

We compare the mean of the members' maxima with a grid approximation of
the optimal value. The greedy rollout instead maximizes the mean Q-value.

Run:  python ensemble_dqn.py     (member sampling with seed 7 for 120 batches)
"""
import math

import numpy as np
import torch
from torch import nn

from oscillator import HORIZON, TEST_BANK_SEED, step, initial_bank
from dp_oscillator import Grid, optimal_values
from dqn import Config, ReplayBuffer, observe, FORCES32, VALIDATION_BANK_SEED


class EnsembleQ(nn.Module):
    """K separately parameterized Q-networks (3 inputs, two hidden tanh layers, 3
    outputs).  forward returns the action values of all members: [K, B, 3]."""

    def __init__(self, members=5, hidden=32):
        super().__init__()
        if members < 2:
            raise ValueError("sample standard deviations need at least two members")
        self.members = members
        sizes = ((3, hidden), (hidden, hidden), (hidden, 3))
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for fan_in, fan_out in sizes:                    # as nn.Linear, per member
            bound = 1 / math.sqrt(fan_in)
            self.weights.append(nn.Parameter(
                torch.empty(members, fan_in, fan_out).uniform_(-bound, bound)))
            self.biases.append(nn.Parameter(
                torch.empty(members, 1, fan_out).uniform_(-bound, bound)))

    def forward(self, obs):
        h = obs.expand(self.members, -1, -1) if obs.dim() == 2 else obs
        for layer, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if layer < 2:
                h = torch.tanh(h)
        return h


def ensemble_update(model, frozen, optimizer, batch):
    """One gradient step.  Every tensor of the batch has a leading dimension
    K: each member sees its own minibatch and its own target network."""
    obs, action, reward, obs_next, done = batch
    with torch.no_grad():
        y = reward + torch.where(done, 0.0, frozen(obs_next).max(dim=2).values)
    q = model(obs).gather(2, action[..., None]).squeeze(2)
    loss = 0.5 * ((y - q)**2).mean(dim=1).sum()          # sum over the members
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def values(model, x, v, t):
    """Mean and standard deviation over the members of max_a q(s, a), and
    the greedy action of the mean, for arrays x, v at time t."""
    q = model(observe(np.asarray(x, np.float32), np.asarray(v, np.float32), t))
    best = q.max(dim=2).values
    return best.mean(0).numpy(), best.std(0).numpy(), q.mean(0).argmax(1).numpy()


@torch.no_grad()
def evaluate_ensemble(model, bank):
    """Mean return of the greedy policy of the ensemble mean."""
    x, v = bank[:, 0].astype(np.float32), bank[:, 1].astype(np.float32)
    total = np.zeros(len(bank))
    for t in range(HORIZON):
        action = model(observe(x, v, t)).mean(0).argmax(dim=1).numpy()
        x, v, reward = step(x, v, FORCES32[action])
        total += reward
    return float(total.mean())


def train(seed=7, explore="sample", members=5, beta=1.0, config=None, verbose=True):
    """Train an ensemble.  Returns the model and one row per batch of 32
    episodes."""
    config = config or Config()
    if explore not in ("sample", "ucb"):
        raise ValueError("explore must be sample or ucb")
    if not 0 <= beta < np.inf:
        raise ValueError("beta must be finite and nonnegative")
    if min(config.n_episodes, config.batches, config.minibatch, config.refresh) <= 0:
        raise ValueError("episode, batch, minibatch and refresh counts must be positive")
    if config.minibatch > min(config.capacity, config.n_episodes * HORIZON * config.batches):
        raise ValueError("not enough transitions for the first update")
    if config.double:
        raise ValueError("this ensemble uses ordinary DQN targets only")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model, frozen = EnsembleQ(members, config.hidden), EnsembleQ(members, config.hidden)
    frozen.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=config.alpha)
    buffer = ReplayBuffer(config.capacity)
    validation = initial_bank(128, VALIDATION_BANK_SEED)
    n, steps, history = config.n_episodes, 0, []
    for batch in range(1, config.batches + 1):
        x = rng.uniform(-1.5, 1.5, n).astype(np.float32)
        v = rng.uniform(-1.0, 1.0, n).astype(np.float32)
        member = torch.as_tensor(rng.integers(0, members, n))     # one hypothesis each
        obs = observe(x, v, 0)
        for t in range(HORIZON):
            with torch.no_grad():
                q = model(obs)                                    # [K, n, 3]
                if explore == "sample":
                    action = q[member, torch.arange(n)].argmax(dim=1).numpy()
                else:                                             # "ucb"
                    action = (q.mean(0) + beta * q.std(0)).argmax(dim=1).numpy()
            x, v, reward = step(x, v, FORCES32[action])
            obs_next = observe(x, v, t + 1)
            buffer.add(obs, torch.as_tensor(action), torch.as_tensor(reward), obs_next,
                       torch.full((n,), t == HORIZON - 1))
            obs = obs_next
            if buffer.size >= config.minibatch:
                flat = buffer.sample(members * config.minibatch, generator)
                ensemble_update(model, frozen, optimizer,
                                [a.reshape(members, config.minibatch, *a.shape[1:]) for a in flat])
                steps += 1
                if steps % config.refresh == 0:
                    frozen.load_state_dict(model.state_dict())
        row = dict(batch=batch, transitions=batch * HORIZON * n)
        if batch % 5 == 0 or batch == config.batches:
            row["validation_return"] = evaluate_ensemble(model, validation)
            mean, std, _ = values(model, validation[:, 0], validation[:, 1], 0)
            row["validation_belief"], row["validation_spread"] = float(mean.mean()), float(std.mean())
        history.append(row)
        if verbose and (batch % 40 == 0 or batch == config.batches):
            print(f"  seed {seed} batch {batch:4d}  validation {row['validation_return']:.3f}"
                  f"  belief {row['validation_belief']:.3f} +- {row['validation_spread']:.3f}",
                  flush=True)
    return model, history


def calibration(model, x, v, grid=None, exact=None):
    """Compare the ensemble with the interpolated DP reference at t = 0 in the
    states (x, v): the error of the mean, the spread of the members, and how
    often the error is smaller than two spreads."""
    grid = grid or Grid()
    exact = optimal_values(grid) if exact is None else exact
    truth = grid.interpolate(exact[0], np.asarray(x, float), np.asarray(v, float))
    mean, std, _ = values(model, x, v, 0)
    error = mean - truth
    # A zero spread or a single observation makes correlation undefined.
    corr = (float(np.corrcoef(np.abs(error), std)[0, 1])
            if np.ptp(np.abs(error)) > 0 and np.ptp(std) > 0 else np.nan)
    return dict(rms_error=float(np.sqrt(np.mean(error**2))), bias=float(error.mean()),
                spread=float(std.mean()), coverage=float(np.mean(np.abs(error) < 2 * std)),
                correlation=corr,
                error=error, std=std)


def outside_states(n=256, seed=5):
    """States outside the box of the training starts, |x| between 1.8 and 2.4."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.8, 2.4, n) * rng.choice([-1, 1], n)
    return x, rng.uniform(-1.0, 1.0, n)


if __name__ == "__main__":
    import time
    start = time.perf_counter()
    model, history = train(seed=7)
    print(f"Training time: {time.perf_counter() - start:.0f} s;",
          sum(p.numel() for p in model.parameters()), "parameters")
    bank = initial_bank(256, TEST_BANK_SEED)
    print(f"  greedy policy of the ensemble mean, 256 test starts: {evaluate_ensemble(model, bank):.3f}")
    grid = Grid()
    exact = optimal_values(grid)
    for name, (x, v) in (("test starts", (bank[:, 0], bank[:, 1])),
                         ("outside the training box", outside_states())):
        c = calibration(model, x, v, grid, exact)
        print(f"  {name:25s} RMS error {c['rms_error']:.3f}, bias {c['bias']:+.3f},"
              f" spread {c['spread']:.3f}, |error| < 2 spreads in {100 * c['coverage']:.0f}%")
