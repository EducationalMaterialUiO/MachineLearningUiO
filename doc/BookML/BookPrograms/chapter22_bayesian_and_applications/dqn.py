"""Deep Q-learning for the damped oscillator (week 5).

The Q-table of week 4 is replaced by a network with input
s = (x/1.5, v/1.5, 1 - t/H) and three outputs, q_hat(s, a; w) for the forces
a = -2, 0, +2.  The update is Q-learning written as a regression problem,

    y = R + max_a' q_hat(S', a'; w^-)          (y = R when the episode ends)
    loss = mean over a minibatch of  1/2 (y - q_hat(S, A; w))^2 ,

with the two devices of Mnih et al. (2015):

    replay buffer    the minibatch is drawn at random from the last
                     `capacity` transitions, not from the newest ones;
    target network   the weights w^- in the target are a copy of w which is
                     refreshed only every `refresh` gradient steps.

Experience is collected with an epsilon-greedy policy by 32 oscillators side
by side; a "batch" is 32 episodes = 2560 transitions, as for PPO in week 3.

Run:  python dqn.py     (one run with seed 7)
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from oscillator import HORIZON, FORCES, TEST_BANK_SEED, step, initial_bank

VALIDATION_BANK_SEED = 12001              # 128 starts, used during training
FORCES32 = FORCES.astype(np.float32)


@dataclass
class Config:
    n_episodes: int = 32          # oscillators side by side
    batches: int = 120            # 120 x 32 episodes = 307 200 transitions
    hidden: int = 32
    alpha: float = 1e-3           # step size of Adam
    minibatch: int = 256
    capacity: int = 100_000       # transitions kept in the replay buffer
    refresh: int = 80             # gradient steps between copies w^- <- w
    epsilon: tuple = (0.5, 0.02)  # exploration: linear from first to second
    double: bool = False          # Double DQN: choose a' with w, evaluate with w^-


class QNetwork(nn.Module):
    """One state in, the values of all three actions out."""

    def __init__(self, hidden=32):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh(),
                                  nn.Linear(hidden, 3))

    def forward(self, obs):
        return self.body(obs)


def observe(x, v, t):
    """Network input for arrays x, v and one time step t."""
    clock = np.full(len(x), 1 - t / HORIZON, np.float32)
    return torch.as_tensor(np.stack((x / 1.5, v / 1.5, clock), axis=1),
                           dtype=torch.float32)


class ReplayBuffer:
    """The last `capacity` transitions (S, A, R, S', end of episode)."""

    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity, self.size, self.next = capacity, 0, 0
        self.obs = torch.zeros(capacity, 3)
        self.obs_next = torch.zeros(capacity, 3)
        self.action = torch.zeros(capacity, dtype=torch.long)
        self.reward = torch.zeros(capacity)
        self.done = torch.zeros(capacity, dtype=torch.bool)

    def add(self, obs, action, reward, obs_next, done):
        # Avoid repeated write indices when a single insertion fills the ring.
        if len(obs) > self.capacity:
            skip = len(obs) - self.capacity
            self.next = (self.next + skip) % self.capacity
            obs, obs_next = obs[skip:], obs_next[skip:]
            action, reward, done = action[skip:], reward[skip:], done[skip:]
        idx = (self.next + torch.arange(len(obs))) % self.capacity
        self.obs[idx], self.obs_next[idx] = obs, obs_next
        self.action[idx], self.reward[idx], self.done[idx] = action, reward, done
        self.next = int((self.next + len(obs)) % self.capacity)
        self.size = min(self.size + len(obs), self.capacity)

    def sample(self, n, generator):
        """Draw n transitions uniformly with replacement."""
        if self.size == 0 or n <= 0:
            raise ValueError("sample needs a nonempty buffer and a positive count")
        idx = torch.randint(self.size, (n,), generator=generator)
        return (self.obs[idx], self.action[idx], self.reward[idx],
                self.obs_next[idx], self.done[idx])


def dqn_update(model, frozen, optimizer, batch, double=False):
    """One gradient step on a minibatch of transitions.  Returns the loss and
    the mean of max_a q_hat(S, a; w)."""
    obs, action, reward, obs_next, done = batch
    with torch.no_grad():                          # the target is treated as data
        if double:
            best = model(obs_next).argmax(dim=1, keepdim=True)
            future = frozen(obs_next).gather(1, best).squeeze(1)
        else:
            future = frozen(obs_next).max(dim=1).values
        y = reward + torch.where(done, 0.0, future)
    q_all = model(obs)
    q = q_all.gather(1, action[:, None]).squeeze(1)     # q_hat(S, A; w)
    loss = 0.5 * ((y - q)**2).mean()
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    return loss.item(), q_all.max(dim=1).values.mean().item()


def q_policy(model):
    """The greedy policy of the network in the form (x, v, t, rng) -> action
    indices used by rollout() and evaluate() of oscillator.py."""
    @torch.no_grad()
    def policy(x, v, t, rng):
        x, v = np.atleast_1d(x), np.atleast_1d(v)
        return model(observe(x.astype(np.float32), v.astype(np.float32), t)).argmax(1).numpy()
    return policy


@torch.no_grad()
def evaluate_q(model, bank):
    """Mean return of the greedy policy on the starts in `bank`, its standard
    error, and the mean of max_a q_hat(S_0, a): what the network believes."""
    x, v = bank[:, 0].astype(np.float32), bank[:, 1].astype(np.float32)
    belief = model(observe(x, v, 0)).max(dim=1).values.mean().item()
    total = np.zeros(len(bank))
    for t in range(HORIZON):
        action = model(observe(x, v, t)).argmax(dim=1).numpy()
        x, v, reward = step(x, v, FORCES32[action])
        total += reward
    return dict(mean_return=float(total.mean()), belief=belief,
                stderr=float(total.std(ddof=1) / np.sqrt(len(total)))
                if len(total) > 1 else float("nan"))


def train(seed=7, config=None, verbose=True):
    """Train one Q-network.  Returns the model and the history: one row per
    batch of 32 episodes, with the validation return every fifth batch."""
    config = config or Config()
    if min(config.n_episodes, config.batches, config.minibatch, config.refresh) <= 0:
        raise ValueError("episode, batch, minibatch and refresh counts must be positive")
    if config.minibatch > min(config.capacity, config.n_episodes * HORIZON * config.batches):
        raise ValueError("not enough transitions for the first update")
    if len(config.epsilon) != 2 or not all(0 <= e <= 1 for e in config.epsilon):
        raise ValueError("epsilon must specify two probabilities")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model, frozen = QNetwork(config.hidden), QNetwork(config.hidden)
    frozen.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=config.alpha)
    buffer = ReplayBuffer(config.capacity)
    validation = initial_bank(128, VALIDATION_BANK_SEED)
    n, steps = config.n_episodes, 0
    history = [dict(batch=0, transitions=0,
                    validation_return=evaluate_q(model, validation)["mean_return"])]
    for batch in range(1, config.batches + 1):
        eps = config.epsilon[0] + (config.epsilon[1] - config.epsilon[0]) \
            * (batch - 1) / max(config.batches - 1, 1)
        x = rng.uniform(-1.5, 1.5, n).astype(np.float32)
        v = rng.uniform(-1.0, 1.0, n).astype(np.float32)
        obs, losses, values = observe(x, v, 0), [], []
        for t in range(HORIZON):
            with torch.no_grad():
                greedy = model(obs).argmax(dim=1).numpy()
            action = np.where(rng.random(n) < eps, rng.integers(0, 3, n), greedy)
            x, v, reward = step(x, v, FORCES32[action])
            obs_next = observe(x, v, t + 1)
            done = torch.full((n,), t == HORIZON - 1)
            buffer.add(obs, torch.as_tensor(action), torch.as_tensor(reward),
                       obs_next, done)
            obs = obs_next
            if buffer.size >= config.minibatch:
                loss, value = dqn_update(model, frozen, optimizer,
                                         buffer.sample(config.minibatch, generator),
                                         config.double)
                losses.append(loss); values.append(value)
                steps += 1
                if steps % config.refresh == 0:
                    frozen.load_state_dict(model.state_dict())     # w^- <- w
        row = dict(batch=batch, transitions=batch * HORIZON * n, epsilon=eps,
                   loss=float(np.mean(losses)) if losses else None,
                   q_max=float(np.mean(values)) if values else None)
        if batch % 5 == 0 or batch == config.batches:
            e = evaluate_q(model, validation)
            row["validation_return"] = e["mean_return"]     # what the policy gets
            row["validation_belief"] = e["belief"]          # what the network says
        history.append(row)
        if verbose and (batch % 20 == 0 or batch == config.batches):
            print(f"  seed {seed} batch {batch:4d}  epsilon {eps:.2f}"
                  f"  validation {row['validation_return']:.3f}", flush=True)
    return model, history


if __name__ == "__main__":
    import time
    start = time.perf_counter()
    model, history = train(seed=7)
    print(f"Training time: {time.perf_counter() - start:.0f} s;",
          sum(p.numel() for p in model.parameters()), "parameters")
    e = evaluate_q(model, initial_bank(256, TEST_BANK_SEED))
    print(f"  greedy policy on the 256 test starts: mean return"
          f" {e['mean_return']:.3f} ({e['stderr']:.3f})")
    print(f"  what the network believes, mean of max_a q(S_0, a): {e['belief']:.3f}")
