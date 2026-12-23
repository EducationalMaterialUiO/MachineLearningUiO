"""Chapter 20: listing 7, from the section on a short training experiment.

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
from ppo import ppo_update

torch.manual_seed(7)
rng = np.random.default_rng(1007)
cfg = Config(updates=10, lam=1.0)
agent = ActorCritic(cfg.hidden)
opt = torch.optim.Adam(agent.parameters(), lr=cfg.alpha)
validation = initial_bank(128, VALIDATION_BANK_SEED)
print("Initial", evaluate_network(agent, validation)["mean_return"])
for k in range(cfg.updates):
    data = collect(agent, rng, cfg)
    info = ppo_update(agent, opt, data, cfg)
    score = evaluate_network(agent, validation)["mean_return"]
    assert np.isfinite(score)
    print(k + 1, round(info["kl"], 5), round(score, 3))
