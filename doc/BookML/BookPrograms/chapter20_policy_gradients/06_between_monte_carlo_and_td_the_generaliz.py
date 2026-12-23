"""Chapter 20: listing 6, from the section on between monte carlo and td the generaliz.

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

r = torch.tensor([[0.], [1.]])
v = torch.tensor([[0.2], [0.6]])
for lam, expected in [(0., 0.34), (0.5, 0.52), (1., 0.70)]:
    adv = gae(r, v, lam, gamma=0.9)
    assert np.isclose(adv[0, 0].item(), expected)
    print(lam, adv[:, 0].tolist())
