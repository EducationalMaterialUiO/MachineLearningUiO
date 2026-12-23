"""Chapter 20: listing 1, from the section on a neural network as policy.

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

model = ActorCritic()
assert sum(p.numel() for p in model.parameters()) == 1316
dist, value = model(torch.tensor([[1.0 / 1.5, 0., 1.]]))
print(dist.probs.detach(), value.item())
