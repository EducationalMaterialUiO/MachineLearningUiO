"""Chapter 21: listing 4, from the section on continuous actions.

Extracted from doc/BookML/chapter21.tex.
"""

from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

folder = "BookPrograms/chapter21_deep_reinforcement_learning"
root = Path.cwd()
if "__file__" in globals():
    root = Path(__file__).resolve().parent
programs = next(base / folder for parent in (root, *root.parents)
                for base in (parent, parent / "BookML")
                if (base / folder / "dqn.py").is_file())
sys.path.insert(0, str(programs))
torch.set_num_threads(1)
torch.manual_seed(7)


from continuous_ppo import F_MAX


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


actor = GaussianActorCritic()
dist, _ = actor(torch.zeros(1, 3))
u = torch.tensor([-3., -1., 0., 1., 3.])
f = u.clamp(-F_MAX, F_MAX)
assert f.tolist() == [-2., -1., 0., 1., 2.]
tail = 1 - dist.cdf(torch.tensor(F_MAX))
assert np.isclose(tail.item(), 0.02275, atol=1.e-5)
print("Probability of applying +2", tail.item())
