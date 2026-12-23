"""Chapter 21: listing 2, from the section on deep q networks.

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


def dqn_update(model, frozen, optimizer, batch, double=False):
    """One gradient step on a minibatch of transitions.  Returns the loss and
    the mean of max_a q_hat(S, a; w)."""
    obs, action, reward, obs_next, done = batch
    with torch.no_grad():                          # the target is treated as data
        if double:
            best = model(obs_next).argmax(dim=1, keepdim=True)
            future = frozen(obs_next).gather(1, best).squeeze(1)
        else:
            future = frozen(obs_next).max(dim=1).values
        y = reward + torch.where(done, 0.0, future)
    q_all = model(obs)
    q = q_all.gather(1, action[:, None]).squeeze(1)     # q_hat(S, A; w)
    loss = 0.5 * ((y - q)**2).mean()
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    return loss.item(), q_all.max(dim=1).values.mean().item()


model, frozen = nn.Linear(3, 3), nn.Linear(3, 3)
with torch.no_grad():
    model.bias.copy_(torch.tensor([0., 1., -1.]))
    frozen.bias.copy_(torch.tensor([-1., -2., -3.]))
states = torch.zeros(2, 3)
batch = (states, torch.tensor([0, 0]), -torch.ones(2),
         states, torch.tensor([False, True]))
optimizer = torch.optim.SGD(model.parameters(), lr=0.)
for double, expected in [(False, 1.25), (True, 2.5)]:
    loss, _ = dqn_update(model, frozen, optimizer, batch, double)
    assert loss == expected and frozen.bias.grad is None
    print("Double DQN" if double else "DQN", loss)

from dqn import Config, train
net, history = train(7, Config(batches=5), verbose=False)
assert np.isfinite(history[-1]["validation_return"])
print("Short run, validation return", history[-1]["validation_return"])
