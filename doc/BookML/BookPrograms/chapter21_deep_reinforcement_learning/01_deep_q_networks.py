"""Chapter 21: listing 1, from the section on deep q networks.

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


class ReplayBuffer:
    """The last `capacity` transitions (S, A, R, S', end of episode)."""

    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity, self.size, self.next = capacity, 0, 0
        self.obs = torch.zeros(capacity, 3)
        self.obs_next = torch.zeros(capacity, 3)
        self.action = torch.zeros(capacity, dtype=torch.long)
        self.reward = torch.zeros(capacity)
        self.done = torch.zeros(capacity, dtype=torch.bool)

    def add(self, obs, action, reward, obs_next, done):
        # Avoid repeated write indices when a single insertion fills the ring.
        if len(obs) > self.capacity:
            skip = len(obs) - self.capacity
            self.next = (self.next + skip) % self.capacity
            obs, obs_next = obs[skip:], obs_next[skip:]
            action, reward, done = action[skip:], reward[skip:], done[skip:]
        idx = (self.next + torch.arange(len(obs))) % self.capacity
        self.obs[idx], self.obs_next[idx] = obs, obs_next
        self.action[idx], self.reward[idx], self.done[idx] = action, reward, done
        self.next = int((self.next + len(obs)) % self.capacity)
        self.size = min(self.size + len(obs), self.capacity)

    def sample(self, n, generator):
        """Draw n transitions uniformly with replacement."""
        if self.size == 0 or n <= 0:
            raise ValueError("sample needs a nonempty buffer and a positive count")
        idx = torch.randint(self.size, (n,), generator=generator)
        return (self.obs[idx], self.action[idx], self.reward[idx],
                self.obs_next[idx], self.done[idx])


buffer = ReplayBuffer(3)
obs = torch.zeros(5, 3)
buffer.add(obs, torch.zeros(5, dtype=torch.long), torch.arange(5.),
           obs, torch.tensor([False] * 4 + [True]))
draw = buffer.sample(12, torch.Generator().manual_seed(7))
assert sorted(buffer.reward.tolist()) == [2, 3, 4]
assert torch.equal(draw[4], draw[2] == 4)
print("Sampled rewards", draw[2].tolist())
