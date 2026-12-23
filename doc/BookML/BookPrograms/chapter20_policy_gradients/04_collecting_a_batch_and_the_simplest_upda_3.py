"""Chapter 20: listing 4, from the section on collecting a batch and the simplest upda.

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

from copy import deepcopy
for baseline in (False, True):
    trial = deepcopy(model)
    optimizer = torch.optim.Adam(trial.parameters(), lr=3e-3)
    reinforce_update(trial, optimizer, batch, config, baseline)
    print("Baseline", baseline, "actor weight change",
          (trial.actor.weight - model.actor.weight).norm().item())
