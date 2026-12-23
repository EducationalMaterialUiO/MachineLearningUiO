"""Chapter 20: listing 2, from the section on collecting a batch and the simplest upda.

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

config = Config()
print("Transitions per batch", config.n_episodes * HORIZON)
