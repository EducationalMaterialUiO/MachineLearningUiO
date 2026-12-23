"""A neural network as policy for the controlled oscillator.

Three ways to train the same small actor-critic network from sampled
episodes, without using the model of the oscillator:

  "reinforce"  the plain policy gradient, weights G_t, one step per batch
  "baseline"   the policy gradient with the critic as baseline, one step per batch
  "ppo"        proximal policy optimization (PPO-Clip): the batch is reused
               for several epochs of minibatches with a clipped objective

The task, the network and the PPO settings are those of the introductory
lecture (IntroSlides/code/ppo_oscillator.py).  The environment is the
function `step` of oscillator.py; only PyTorch and NumPy are needed.

Run:  python ppo.py     (trains PPO with seed 7 and prints the test table)
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from oscillator import HORIZON, FORCES, TEST_BANK_SEED, step, initial_bank

VALIDATION_BANK_SEED = 12001              # 128 starts, used during training
FORCES32 = FORCES.astype(np.float32)


@dataclass
class Config:
    n_episodes: int = 32          # episodes per batch: 32 x 80 = 2560 transitions
    hidden: int = 32
    updates: int = 120            # number of batches
    epochs: int = 4               # passes over a batch (PPO)
    minibatch: int = 256
    lr: float = 3e-4
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.02
    lam: float = 1.0              # 1: Monte Carlo returns; < 1: GAE (week 4)


class ActorCritic(nn.Module):
    """Shared features; three policy logits (actor) and one value (critic)."""

    def __init__(self, hidden=32):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(),
                                      nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, 3)
        self.critic = nn.Linear(hidden, 1)
        for layer in self.features:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)    # start: all forces
        nn.init.zeros_(self.actor.bias)                      # equally likely
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def forward(self, obs):
        h = self.features(obs)
        return Categorical(logits=self.actor(h)), self.critic(h).squeeze(-1)


def observe(x, v, t):
    """Network input: scaled position and velocity, and the fraction of the
    horizon which is left."""
    clock = np.full(len(x), 1 - t / HORIZON, np.float32)
    return torch.as_tensor(np.stack((x / 1.5, v / 1.5, clock), axis=1))


def returns_from_rewards(rewards, gamma=1.0):
    """G_t = R_{t+1} + gamma G_{t+1}, backwards, for rewards of shape [H, N]."""
    returns = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def gae(rewards, values, lam, gamma=1.0):
    """Generalized advantage estimate: sum_l (gamma lam)^l delta_{t+l} with the
    TD errors delta_t = R_{t+1} + gamma V(S_{t+1}) - V(S_t) and V(S_H) = 0.
    lam = 1 gives G_t - V(S_t), lam = 0 the one-step TD error."""
    next_values = torch.cat((values[1:], torch.zeros_like(values[:1])))
    delta = rewards + gamma * next_values - values
    advantage = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        running = delta[t] + gamma * lam * running
        advantage[t] = running
    return advantage


@torch.no_grad()
def collect(model, rng, config):
    """Run config.n_episodes complete episodes with the present policy and
    store everything the update needs.  Nothing here is differentiated."""
    n = config.n_episodes
    x = rng.uniform(-1.5, 1.5, n).astype(np.float32)
    v = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    states, actions, logps, logits, values, rewards = [], [], [], [], [], []
    for t in range(HORIZON):
        obs = observe(x, v, t)
        dist, value = model(obs)
        action = dist.sample()                       # explore: sample a force
        x, v, reward = step(x, v, FORCES32[action.numpy()])
        states.append(obs)
        actions.append(action)
        logps.append(dist.log_prob(action))
        logits.append(dist.logits)
        values.append(value)
        rewards.append(torch.as_tensor(reward.astype(np.float32)))
    rewards, values = torch.stack(rewards), torch.stack(values)
    returns = returns_from_rewards(rewards)
    advantage = gae(rewards, values, config.lam)     # lam = 1: returns - values
    target = advantage + values                      # what the critic is fitted to
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    return dict(obs=torch.stack(states).flatten(0, 1),
                act=torch.stack(actions).flatten(),
                old_logp=torch.stack(logps).flatten(),
                old_logits=torch.stack(logits).flatten(0, 1),
                returns=returns.flatten(), target=target.flatten(),
                adv=advantage.flatten(),
                episode_return=rewards.sum(0).mean().item())


def reinforce_update(model, optimizer, batch, config, baseline):
    """One gradient step on the whole batch.

    baseline=False:  loss = -mean[ G_t log pi(A_t | S_t) ]
    baseline=True:   loss = -mean[ A_t log pi(A_t | S_t) ] + c_V mean[(V - G_t)^2]
                     with A_t the standardized G_t - V_old(S_t).
    """
    dist, value = model(batch["obs"])
    logp = dist.log_prob(batch["act"])
    if baseline:
        loss = (-(batch["adv"] * logp).mean()
                + config.value_coef * (value - batch["target"]).square().mean())
    else:
        loss = -(batch["returns"] * logp).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    optimizer.step()
    return dict(epochs_used=1)


def ppo_update(model, optimizer, batch, config):
    """Several epochs of minibatch steps on one batch.  The stored actions,
    old log probabilities, targets and advantages stay fixed throughout."""
    n = len(batch["act"])
    for epoch in range(config.epochs):
        for idx in torch.randperm(n).split(config.minibatch):
            dist, value = model(batch["obs"][idx])
            ratio = (dist.log_prob(batch["act"][idx]) - batch["old_logp"][idx]).exp()
            advantage = batch["adv"][idx]
            clipped = ratio.clamp(1 - config.clip_eps, 1 + config.clip_eps)
            actor_objective = torch.minimum(ratio * advantage, clipped * advantage).mean()
            value_loss = (value - batch["target"][idx]).square().mean()
            entropy = dist.entropy().mean()
            loss = (-actor_objective + config.value_coef * value_loss
                    - config.entropy_coef * entropy)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
        with torch.no_grad():                    # how far has the policy moved?
            dist, value = model(batch["obs"])
            old = Categorical(logits=batch["old_logits"])
            kl = torch.distributions.kl_divergence(old, dist).mean().item()
        if kl > config.target_kl:                # stop the remaining epochs
            break
    with torch.no_grad():
        ratio = (dist.log_prob(batch["act"]) - batch["old_logp"]).exp()
        clip_fraction = ((ratio - 1).abs() > config.clip_eps).float().mean().item()
    return dict(kl=kl, clip_fraction=clip_fraction, epochs_used=epoch + 1,
                entropy=dist.entropy().mean().item(),
                value_mse=(value - batch["target"]).square().mean().item())


def network_policy(model, greedy=False):
    """The trained network in the form (x, v, t, rng) -> action indices used
    by rollout() and evaluate() of oscillator.py.  Sampling uses torch's
    random numbers; wrap the call in fixed_torch_seed() to make it repeatable."""
    @torch.no_grad()
    def policy(x, v, t, rng):
        dist, _ = model(observe(np.asarray(x, np.float32), np.asarray(v, np.float32), t))
        return (dist.probs.argmax(-1) if greedy else dist.sample()).numpy()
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
    config = config or Config()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)          # starting points of training
    model = ActorCritic(config.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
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
