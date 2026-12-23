"""Chapter 20: listing 5, from the section on proximal policy optimization.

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
from ppo import collect
model = ActorCritic()
config = Config()
batch = collect(model, np.random.default_rng(1007), config)
from copy import deepcopy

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

ppo_model = deepcopy(model)
optimizer = torch.optim.Adam(ppo_model.parameters(), lr=config.alpha)
diagnostics = ppo_update(ppo_model, optimizer, batch, config)
print(diagnostics)
