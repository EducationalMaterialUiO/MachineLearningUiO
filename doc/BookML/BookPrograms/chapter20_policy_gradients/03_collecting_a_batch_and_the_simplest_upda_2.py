"""Chapter 20: listing 3, from the section on collecting a batch and the simplest upda.

Extracted from doc/BookML/chapter20.tex.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, kl_divergence

folder = "BookPrograms/chapter20_policy_gradients"
root = Path.cwd()
programs = next(base / folder
                for parent in (root, *root.parents)
                for base in (parent, parent / "BookML")
                if (base / folder / "ppo.py").is_file())
sys.path.insert(0, str(programs))
from oscillator import HORIZON, step, initial_bank
from ppo import FORCES32, observe, returns_from_rewards, gae
from ppo import evaluate_network, VALIDATION_BANK_SEED

torch.set_num_threads(1)
torch.manual_seed(7)

from ppo import ActorCritic, Config
model = ActorCritic()
config = Config()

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

batch = collect(model, np.random.default_rng(1007), config)
assert batch["obs"].shape == (config.n_episodes * HORIZON, 3)
assert not batch["adv"].requires_grad
torch.testing.assert_close(batch["target"], batch["returns"],
                           rtol=1e-5, atol=1e-5)
print("Initial mean return", batch["episode_return"])
