"""A neural network as policy for the controlled oscillator.

Three ways to train the same small actor-critic network from sampled
episodes, without using the model of the oscillator:

  "reinforce"  the plain policy gradient, weights G_t, one step per batch
  "baseline"   the policy gradient with the critic as baseline, one step per batch
  "ppo"        proximal policy optimization (PPO-Clip): the batch is reused
               for several epochs of minibatches with a clipped objective

The environment is the function `step` of oscillator.py; only PyTorch and
NumPy are needed.  The step size of the optimizer is called alpha, as in
the chapter, since gamma is the discount factor.

Run:  python ppo.py     (trains PPO with seed 7 and prints the test result)
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, kl_divergence

from oscillator import HORIZON, FORCES, TEST_BANK_SEED, step, initial_bank

VALIDATION_BANK_SEED = 12001              # 128 starts, used during training
FORCES32 = FORCES.astype(np.float32)


@dataclass
class Config:
    n_episodes: int = 32          # episodes per batch: 2560 transitions
    hidden: int = 32
    updates: int = 120            # number of batches
    epochs: int = 4               # passes over a batch (PPO)
    minibatch: int = 256
    alpha: float = 3e-4           # step size of Adam
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.02
    lam: float = 1.0              # 1: complete returns; < 1: GAE(lambda)


class ActorCritic(nn.Module):
    """Shared features, three logits (actor), one value (critic)."""

    def __init__(self, hidden=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(3, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, 3)
        self.critic = nn.Linear(hidden, 1)
        for layer in self.features:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        # small actor weights: nearly uniform probabilities
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def forward(self, obs):
        h = self.features(obs)
        logits, value = self.actor(h), self.critic(h).squeeze(-1)
        return Categorical(logits=logits), value


def observe(x, v, t):
    """Network input: scaled position and velocity, and the fraction of the
    horizon which is left."""
    clock = np.full(len(x), 1 - t / HORIZON, np.float32)
    return torch.as_tensor(np.stack((x / 1.5, v / 1.5, clock), axis=1), dtype=torch.float32)


def returns_from_rewards(rewards, gamma=1.0):
    """G_t = R_{t+1} + gamma G_{t+1}, backwards, for rewards of shape [H, N]."""
    returns = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def gae(rewards, values, lam, gamma=1.0):
    """Generalized advantage estimate sum_l (gamma lam)^l delta_{t+l}
    with delta_t = R_{t+1} + gamma V(S_{t+1}) - V(S_t) and V(S_H) = 0.
    lam = 1 gives G_t - V(S_t), lam = 0 the one-step TD error."""
    last = torch.zeros_like(values[:1])              # V(S_H) = 0
    next_values = torch.cat((values[1:], last))
    delta = rewards + gamma * next_values - values
    advantage = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        running = delta[t] + gamma * lam * running
        advantage[t] = running
    return advantage


@torch.no_grad()
def collect(model, rng, config):
    """Run config.n_episodes complete episodes with the present policy
    and store what the update needs.  Nothing here is differentiated."""
    n = config.n_episodes
    x = rng.uniform(-1.5, 1.5, n).astype(np.float32)
    v = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    obs, act, logp, logits, values, rewards = [], [], [], [], [], []
    for t in range(HORIZON):
        state = observe(x, v, t)
        dist, value = model(state)
        action = dist.sample()               # explore: sample a force
        x, v, reward = step(x, v, FORCES32[action.numpy()])
        obs.append(state)
        act.append(action)
        logp.append(dist.log_prob(action))
        logits.append(dist.logits)
        values.append(value)
        rewards.append(torch.as_tensor(reward.astype(np.float32)))
    rewards, values = torch.stack(rewards), torch.stack(values)
    returns = returns_from_rewards(rewards)
    advantage = gae(rewards, values, config.lam)   # lam = 1: G - V
    target = advantage + values          # what the critic is fitted to
    mean, std = advantage.mean(), advantage.std(unbiased=False)
    advantage = (advantage - mean) / (std + 1e-8)
    return dict(obs=torch.stack(obs).flatten(0, 1),
                act=torch.stack(act).flatten(),
                old_logp=torch.stack(logp).flatten(),
                old_logits=torch.stack(logits).flatten(0, 1),
                returns=returns.flatten(), target=target.flatten(),
                adv=advantage.flatten(),
                episode_return=rewards.sum(0).mean().item())


def reinforce_update(model, optimizer, batch, config, baseline):
    """One gradient step on the whole batch.

    baseline=False:  loss = -mean[ G_t log pi(A_t | S_t) ]
    baseline=True:   loss = -mean[ A_t log pi(A_t | S_t) ]
                            + c_V mean[ (V(S_t) - G_t)^2 ]
                     with A_t the standardized G_t - V_old(S_t).
    """
    dist, value = model(batch["obs"])
    logp = dist.log_prob(batch["act"])
    if baseline:
        value_loss = (value - batch["target"]).square().mean()
        loss = (-(batch["adv"] * logp).mean()
                + config.value_coef * value_loss)
    else:
        loss = -(batch["returns"] * logp).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    optimizer.step()
    return dict(epochs_used=1)


def ppo_update(model, optimizer, batch, config):
    """Several epochs of minibatch steps on one batch.  The stored
    actions, old log probabilities, targets and advantages are
    constants."""
    n = len(batch["act"])
    low, high = 1 - config.clip_eps, 1 + config.clip_eps
    for epoch in range(config.epochs):
        for idx in torch.randperm(n).split(config.minibatch):
            dist, value = model(batch["obs"][idx])
            logp = dist.log_prob(batch["act"][idx])
            ratio = (logp - batch["old_logp"][idx]).exp()
            advantage = batch["adv"][idx]
            clipped = ratio.clamp(low, high)
            gain = torch.minimum(ratio * advantage,
                                 clipped * advantage)
            target = batch["target"][idx]
            value_loss = (value - target).square().mean()
            entropy = dist.entropy().mean()
            loss = (-gain.mean() + config.value_coef * value_loss
                    - config.entropy_coef * entropy)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),
                                     config.max_grad_norm)
            optimizer.step()
        with torch.no_grad():          # how far has the policy moved?
            dist, value = model(batch["obs"])
            old = Categorical(logits=batch["old_logits"])
            kl = kl_divergence(old, dist).mean().item()
        if kl > config.target_kl:      # stop the remaining epochs
            break
    with torch.no_grad():
        logp = dist.log_prob(batch["act"])
        ratio = (logp - batch["old_logp"]).exp()
        outside = (ratio - 1).abs() > config.clip_eps
        value_mse = (value - batch["target"]).square().mean().item()
    return dict(kl=kl, clip_fraction=outside.float().mean().item(),
                epochs_used=epoch + 1, value_mse=value_mse,
                entropy=dist.entropy().mean().item())


def network_policy(model, greedy=False):
    """The trained network in the form (x, v, t, rng) -> action indices used
    by rollout() and evaluate() of oscillator.py.  Sampling uses the NumPy generator
    supplied by rollout. evaluate_network uses a separate PyTorch generator state."""
    @torch.no_grad()
    def policy(x, v, t, rng):
        dist, _ = model(observe(np.asarray(x, np.float32), np.asarray(v, np.float32), t))
        if greedy:
            return dist.probs.argmax(-1).numpy()
        probs = dist.probs.numpy().astype(float)
        cdf = probs.cumsum(axis=-1)
        u = rng.random(len(probs)) * cdf[:, -1]
        return (u[:, None] >= cdf[:, :-1]).sum(axis=1)
    return policy


@torch.no_grad()
def evaluate_network(model, bank, greedy=False, seed=9001, trace=False):
    """Mean return and mean final radius on the starts in `bank`.  The random
    numbers used here are separate from those of the training."""
    x, v = bank[:, 0].astype(np.float32), bank[:, 1].astype(np.float32)
    total = np.zeros(len(bank))
    xs, vs, fs = [x.copy()], [v.copy()], []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for t in range(HORIZON):
            dist, _ = model(observe(x, v, t))
            action = (dist.probs.argmax(-1) if greedy else dist.sample()).numpy()
            x, v, reward = step(x, v, FORCES32[action])
            total += reward
            xs.append(x.copy()); vs.append(v.copy()); fs.append(FORCES32[action])
    result = dict(mean_return=float(total.mean()), returns=total,
                  stderr=float(total.std(ddof=1) / np.sqrt(len(total))) if len(total) > 1 else 0.0,
                  final_radius=float(np.sqrt(x**2 + v**2).mean()))
    if trace:
        result.update(x=np.array(xs), v=np.array(vs), f=np.array(fs))
    return result


def train(method="ppo", seed=7, config=None, verbose=True):
    """Train one network.  Returns the model and the history: one row per
    batch, with the validation return every fifth batch."""
    if method not in ("reinforce", "baseline", "ppo"):
        raise ValueError("Unknown training method")
    config = config or Config()
    if min(config.n_episodes, config.hidden, config.updates, config.epochs, config.minibatch) < 1:
        raise ValueError("Network width and training counts must be positive")
    if not 0 <= config.lam <= 1:
        raise ValueError("GAE lambda must lie in [0, 1]")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)          # starting points of training
    model = ActorCritic(config.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.alpha)
    validation = initial_bank(128, VALIDATION_BANK_SEED)
    history = [dict(update=0, transitions=0,
                    validation_return=evaluate_network(model, validation)["mean_return"])]
    for update in range(1, config.updates + 1):
        batch = collect(model, rng, config)
        if method == "ppo":
            row = ppo_update(model, optimizer, batch, config)
        else:
            row = reinforce_update(model, optimizer, batch, config,
                                   baseline=(method == "baseline"))
        row.update(update=update, transitions=update * HORIZON * config.n_episodes,
                   training_return=batch["episode_return"])
        if update % 5 == 0 or update == config.updates:
            row["validation_return"] = evaluate_network(model, validation)["mean_return"]
        history.append(row)
        if verbose and (update % 20 == 0 or update == config.updates):
            print(f"  {method} seed {seed} update {update:4d}"
                  f"  validation {row['validation_return']:.3f}", flush=True)
    return model, history


if __name__ == "__main__":
    import time
    start = time.perf_counter()
    model, history = train("ppo", seed=7)
    print(f"Training time: {time.perf_counter() - start:.0f} s;",
          sum(p.numel() for p in model.parameters()), "parameters")
    bank = initial_bank(256, TEST_BANK_SEED)
    for name, greedy in (("PPO sampled", False), ("PPO greedy", True)):
        e = evaluate_network(model, bank, greedy)
        print(f"  {name:12s} mean return {e['mean_return']:.3f} ({e['stderr']:.3f})"
              f"  final radius {e['final_radius']:.3f}")
