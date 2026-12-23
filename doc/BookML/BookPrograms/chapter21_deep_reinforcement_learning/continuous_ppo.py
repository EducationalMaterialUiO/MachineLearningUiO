"""A Gaussian policy for a continuous force: PPO for the oscillator.

So far the controller chose one of three forces, -2, 0 or +2.  Now any force
in [-2, 2] is allowed.  A table of action values, or a network with one
output per action, has no place for this; a policy network has.  The actor
returns the mean of a normal distribution,

    pi_theta(a | s) = N(a; mu_theta(s), sigma^2),   mu_theta(s) = 2 tanh(m_theta(s)),

with a standard deviation sigma which is one more parameter.  An action a is
sampled, and the force which is applied is a clipped to [-2, 2].  The
Gaussian update uses the PPO network body and critic from week 3,
the same clipped objective, with log pi of the normal distribution in place
of the three-way choice, and omits the entropy bonus.

References with a continuous force (dp_oscillator.py): the linear-quadratic
regulator f = -K_t s without any bound on the force, which nothing can beat,
and the same rule with the force clipped to [-2, 2].

Run:  python continuous_ppo.py     (standalone demonstration)
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from oscillator import HORIZON, TEST_BANK_SEED, step, initial_bank
from dp_oscillator import Grid, lqr
from ppo import Config, observe, gae, VALIDATION_BANK_SEED

F_MAX = 2.0                                    # the force is limited to [-2, 2]


class GaussianActorCritic(nn.Module):
    """Shared features; the mean of the raw Gaussian (actor), one value (critic),
    and the logarithm of the standard deviation as a free parameter."""

    def __init__(self, hidden=32, sigma=1.0):
        super().__init__()
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        self.features = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(),
                                      nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, 1)
        self.critic = nn.Linear(hidden, 1)
        self.log_sigma = nn.Parameter(torch.tensor(float(np.log(sigma))))
        for layer in self.features:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)    # start: mean near zero
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def forward(self, obs):
        h = self.features(obs)
        mean = F_MAX * torch.tanh(self.actor(h).squeeze(-1))
        return Normal(mean, self.log_sigma.exp()), self.critic(h).squeeze(-1)


@torch.no_grad()
def collect_gaussian(model, rng, config):
    """config.n_episodes complete episodes with the present policy."""
    n = config.n_episodes
    x = rng.uniform(-1.5, 1.5, n).astype(np.float32)
    v = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    states, actions, logps, means, values, rewards = [], [], [], [], [], []
    for t in range(HORIZON):
        obs = observe(x, v, t)
        dist, value = model(obs)
        action = dist.sample()                               # explore: sample a force
        force = action.clamp(-F_MAX, F_MAX).numpy()          # what the oscillator feels
        x, v, reward = step(x, v, force)
        x, v = x.astype(np.float32), v.astype(np.float32)
        states.append(obs)
        actions.append(action)
        logps.append(dist.log_prob(action))
        means.append(dist.mean)
        values.append(value)
        rewards.append(torch.as_tensor(reward.astype(np.float32)))
    rewards, values = torch.stack(rewards), torch.stack(values)
    advantage = gae(rewards, values, config.lam)
    target = advantage + values
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    return dict(obs=torch.stack(states).flatten(0, 1), act=torch.stack(actions).flatten(),
                old_logp=torch.stack(logps).flatten(), old_mean=torch.stack(means).flatten(),
                old_sigma=model.log_sigma.exp().item(),
                target=target.flatten(), adv=advantage.flatten(),
                episode_return=rewards.sum(0).mean().item())


def ppo_update_gaussian(model, optimizer, batch, config):
    """The update of week 3 with a normal distribution in place of the
    categorical one."""
    n = len(batch["act"])
    for epoch in range(config.epochs):
        for idx in torch.randperm(n).split(config.minibatch):
            dist, value = model(batch["obs"][idx])
            ratio = (dist.log_prob(batch["act"][idx]) - batch["old_logp"][idx]).exp()
            advantage = batch["adv"][idx]
            clipped = ratio.clamp(1 - config.clip_eps, 1 + config.clip_eps)
            actor_objective = torch.minimum(ratio * advantage, clipped * advantage).mean()
            value_loss = (value - batch["target"][idx]).square().mean()
            loss = -actor_objective + config.value_coef * value_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
        with torch.no_grad():                    # how far has the policy moved?
            dist, _ = model(batch["obs"])
            old = Normal(batch["old_mean"], batch["old_sigma"])
            kl = torch.distributions.kl_divergence(old, dist).mean().item()
        if kl > config.target_kl:
            break
    return dict(kl=kl, epochs_used=epoch + 1, sigma=model.log_sigma.exp().item())


@torch.no_grad()
def evaluate_gaussian(model, bank, greedy=True, seed=9001, trace=False):
    """Mean return on the starts in `bank`; greedy: apply the Gaussian mean.
    With sampling, clipping generally changes the mean applied force."""
    x, v = bank[:, 0].astype(np.float32), bank[:, 1].astype(np.float32)
    total = np.zeros(len(bank))
    xs, vs, fs = [x.copy()], [v.copy()], []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for t in range(HORIZON):
            dist, _ = model(observe(x, v, t))
            action = dist.mean if greedy else dist.sample()
            force = action.clamp(-F_MAX, F_MAX).numpy()
            x, v, reward = step(x, v, force)
            x, v = x.astype(np.float32), v.astype(np.float32)
            total += reward
            xs.append(x.copy()); vs.append(v.copy()); fs.append(force)
    result = dict(mean_return=float(total.mean()),
                  stderr=float(total.std(ddof=1) / np.sqrt(len(total))) if len(total) > 1 else 0.0)
    if trace:
        result.update(x=np.array(xs), v=np.array(vs), f=np.array(fs))
    return result


def train_gaussian(seed=7, config=None, verbose=True):
    """Train one network.  Returns the model and one row per batch."""
    config = config or Config()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model = GaussianActorCritic(config.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    validation = initial_bank(128, VALIDATION_BANK_SEED)
    history = [dict(update=0, transitions=0, sigma=model.log_sigma.exp().item(),
                    validation_return=evaluate_gaussian(model, validation)["mean_return"])]
    for update in range(1, config.updates + 1):
        batch = collect_gaussian(model, rng, config)
        row = ppo_update_gaussian(model, optimizer, batch, config)
        row.update(update=update, transitions=update * HORIZON * config.n_episodes,
                   training_return=batch["episode_return"])
        if update % 5 == 0 or update == config.updates:
            row["validation_return"] = evaluate_gaussian(model, validation)["mean_return"]
        history.append(row)
        if verbose and (update % 100 == 0 or update == config.updates):
            print(f"  seed {seed} update {update:4d}  sigma {row['sigma']:.3f}"
                  f"  validation {row['validation_return']:.3f}", flush=True)
    return model, history


# ---------------------------------------------------------- the references
def lqr_return(bank, clip=None):
    """Mean return of the force f = -K_t s on the starts in `bank`, with the
    force clipped to [-clip, clip] if clip is given."""
    gains, _ = lqr()
    x, v = bank[:, 0].astype(float), bank[:, 1].astype(float)
    total = np.zeros(len(bank))
    for t in range(HORIZON):
        force = -(gains[t, 0] * x + gains[t, 1] * v)
        if clip is not None:
            force = np.clip(force, -clip, clip)
        x, v, reward = step(x, v, force)
        total += reward
    return float(total.mean())


def optimum_with_forces(n_forces, bank, grid=None):
    """Dynamic programming (week 2) for a controller which may choose among
    n_forces equally spaced forces in [-2, 2]: the backward recursion on a
    grid, and then the greedy policy simulated from the starts in `bank`.
    The result estimates the return of this grid DP policy. Even a fine
    force mesh leaves state interpolation error."""
    grid = grid or Grid()
    forces = np.linspace(-F_MAX, F_MAX, n_forces)

    def action_values(V_next, x, v):
        q = []
        for f in forces:
            x1, v1, r = step(x, v, f)
            q.append(r + grid.interpolate(V_next, x1, v1))
        return np.stack(q, axis=-1)

    V = np.zeros((HORIZON + 1, grid.n, grid.n))
    for t in range(HORIZON - 1, -1, -1):
        V[t] = action_values(V[t + 1], grid.X, grid.V).max(axis=-1)
    x, v = bank[:, 0].astype(float), bank[:, 1].astype(float)
    total = np.zeros(len(bank))
    for t in range(HORIZON):
        force = forces[action_values(V[t + 1], x, v).argmax(axis=-1)]
        x, v, reward = step(x, v, force)
        total += reward
    return float(total.mean())


if __name__ == "__main__":
    import time
    bank = initial_bank(256, TEST_BANK_SEED)
    print("References with a continuous force, mean return on the 256 test starts:")
    print(f"  linear-quadratic regulator, any force:        {lqr_return(bank):.3f}")
    print(f"  the same rule, force clipped to [-2, 2]:      {lqr_return(bank, F_MAX):.3f}")
    print("  dynamic programming with n equally spaced forces in [-2, 2]:")
    for n in (3, 5, 9, 17, 33):
        print(f"    n = {n:2d}: {optimum_with_forces(n, bank):.3f}")
    start = time.perf_counter()
    model, history = train_gaussian(seed=7, config=Config(updates=600))
    print(f"Training time: {time.perf_counter() - start:.0f} s")
    for name, greedy in (("mean force", True), ("sampled force", False)):
        e = evaluate_gaussian(model, bank, greedy)
        print(f"  PPO, 600 batches, {name:14s} {e['mean_return']:.3f} ({e['stderr']:.3f})")
