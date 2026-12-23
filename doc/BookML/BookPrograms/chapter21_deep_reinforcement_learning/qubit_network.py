"""State preparation for a qubit with a policy network.

In week 4 a table learned to take a qubit from |0> to |1> with 12 noisy
pulses.  Here the target is any pure state: a point r* on the Bloch sphere,
drawn anew for every episode and shown to the controller.  The observation
is (r, r*, 1 - t/N): the Bloch vector of the qubit, the one of the target,
and the fraction of the pulses which is left.  With seven continuous inputs
there is no table; the policy is a network with five outputs, one for each
pulse, trained with the PPO of week 3.

The physics is that of week 4 (qubit.py).  During pulse t the Hamiltonian is

    H_t = (Delta_t / 2) sigma_z + (u_x / 2) sigma_x + (u_y / 2) sigma_y,

with (u_x, u_y) one of (0,0), (+-Omega,0), (0,+-Omega) and a detuning Delta_t
drawn anew for every pulse, uniformly in [-0.6, 0.6].  The Bloch vector is
rotated by the angle |(u_x, u_y, Delta)| dt about the axis (u_x, u_y, Delta).
The figure of merit is the fidelity with the target after the last pulse,

    F = |<psi*|psi>|^2 = (1 + r . r*) / 2.

Two rewards with the same return, as in week 4:

    shaped     R_{t+1} = F_{t+1} - F_t - cost of pulse t
    terminal   R_N = F_N - F_0 - cost of all pulses, all other rewards zero

Run:  python qubit_network.py     (standalone demonstration)
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ppo import Config, gae, ppo_update

N_STEPS, PULSE_DT, OMEGA = 12, 0.25, 2.0
DETUNING_NOISE, CONTROL_COST = 0.6, 0.005
PULSES = OMEGA * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], float)
PULSE_COST = CONTROL_COST * (PULSES**2).sum(axis=1) * PULSE_DT


# ------------------------------------------------------------ the physics
def rotate(r, ux, uy, detuning, dt=PULSE_DT):
    """Bloch vectors r [n, 3] after a pulse: a rotation by |W| dt about
    W = (ux, uy, detuning) (Rodrigues' formula)."""
    W = np.stack((ux, uy, detuning), axis=1)
    norm = np.linalg.norm(W, axis=1, keepdims=True)
    axis = W / np.maximum(norm, 1e-12)
    angle = norm * dt
    return (r * np.cos(angle) + np.cross(axis, r) * np.sin(angle)
            + axis * (axis * r).sum(axis=1, keepdims=True) * (1 - np.cos(angle)))


def fidelity(r, target):
    return 0.5 * (1 + (r * target).sum(axis=1))


def random_targets(n, rng):
    """n points drawn uniformly on the Bloch sphere."""
    z = rng.uniform(-1, 1, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - z**2)
    return np.stack((s * np.cos(phi), s * np.sin(phi), z), axis=1)


def pulse(r, action, rng):
    """Apply the chosen pulses with fresh detunings."""
    detuning = rng.uniform(-DETUNING_NOISE, DETUNING_NOISE, len(r))
    return rotate(r, PULSES[action, 0], PULSES[action, 1], detuning)


# ---------------------------------------------------------------- policies
# A policy is a function (r, target, t, rng) -> array of pulse indices.

def no_pulse_policy(r, target, t, rng):
    return np.zeros(len(r), dtype=int)


def random_pulse_policy(r, target, t, rng):
    return rng.integers(0, 5, len(r))


def myopic_policy(r, target, t, rng):
    """One step ahead with the model: the pulse which gives the largest
    fidelity minus cost after this pulse, if the detuning were zero."""
    gain = [fidelity(rotate(r, np.full(len(r), ux), np.full(len(r), uy), np.zeros(len(r))),
                     target) - cost for (ux, uy), cost in zip(PULSES, PULSE_COST)]
    return np.argmax(gain, axis=0)


def evaluate_pulses(policy, targets=None, n=4096, seed=1234):
    """Final fidelities and mean undiscounted return with fresh noise.
    The seed sets the targets (if omitted) and detunings. To reproduce
    a sampled network policy also set the PyTorch seed."""
    rng = np.random.default_rng(seed)
    target = random_targets(n, rng) if targets is None else targets
    r = np.tile([0.0, 0.0, 1.0], (len(target), 1))             # the state |0>
    cost = np.zeros(len(target))
    for t in range(N_STEPS):
        action = policy(r, target, t, rng)
        r = pulse(r, action, rng)
        cost += PULSE_COST[action]
    f = fidelity(r, target)
    initial = 0.5 * (1 + target[:, 2])  # start at the north pole
    stderr = f.std(ddof=1) / np.sqrt(len(f)) if len(f) > 1 else np.nan
    return dict(fidelity=f.mean(), stderr=stderr, mean_return=(f - initial - cost).mean(),
                infidelity=1 - f.mean(), pulses=cost.mean() / PULSE_COST[1],
                all=f, targets=target)


# ------------------------------------------------------------ the network
class PulsePolicy(nn.Module):
    """Seven inputs; five logits (actor) and one value (critic)."""

    def __init__(self, hidden=64):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(7, hidden), nn.Tanh(),
                                      nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, 5)
        self.critic = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)    # start: all pulses
        nn.init.zeros_(self.actor.bias)                      # equally likely

    def forward(self, obs):
        h = self.features(obs)
        return Categorical(logits=self.actor(h)), self.critic(h).squeeze(-1)


def observe_qubit(r, target, t):
    clock = np.full((len(r), 1), 1 - t / N_STEPS)
    return torch.as_tensor(np.concatenate((r, target, clock), axis=1), dtype=torch.float32)


def pulse_network_policy(model, greedy=True):
    @torch.no_grad()
    def policy(r, target, t, rng):
        dist, _ = model(observe_qubit(r, target, t))
        return (dist.probs.argmax(-1) if greedy else dist.sample()).numpy()
    return policy


@torch.no_grad()
def collect_qubit(model, rng, config, reward_mode="shaped"):
    """config.n_episodes episodes with random targets and the present policy,
    in the form which ppo_update of week 3 expects."""
    if reward_mode not in ("shaped", "terminal"):
        raise ValueError("reward_mode must be 'shaped' or 'terminal'")
    n = config.n_episodes
    target = random_targets(n, rng)
    r = np.tile([0.0, 0.0, 1.0], (n, 1))
    start = fidelity(r, target)
    states, actions, logps, logits, values, rewards = [], [], [], [], [], []
    cost = np.zeros(n)
    for t in range(N_STEPS):
        obs = observe_qubit(r, target, t)
        dist, value = model(obs)
        action = dist.sample()
        before = fidelity(r, target)
        r = pulse(r, action.numpy(), rng)
        cost += PULSE_COST[action.numpy()]
        if reward_mode == "shaped":
            reward = fidelity(r, target) - before - PULSE_COST[action.numpy()]
        elif t == N_STEPS - 1:
            reward = fidelity(r, target) - start - cost
        else:
            reward = np.zeros(n)
        states.append(obs); actions.append(action); logps.append(dist.log_prob(action))
        logits.append(dist.logits); values.append(value)
        rewards.append(torch.as_tensor(reward, dtype=torch.float32))
    rewards, values = torch.stack(rewards), torch.stack(values)
    advantage = gae(rewards, values, config.lam)         # lam = 1: returns - values
    value_target = advantage + values
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    return dict(obs=torch.stack(states).flatten(0, 1), act=torch.stack(actions).flatten(),
                old_logp=torch.stack(logps).flatten(),
                old_logits=torch.stack(logits).flatten(0, 1),
                target=value_target.flatten(), adv=advantage.flatten(),
                fidelity=float(fidelity(r, target).mean()))


def train_qubit(seed=0, reward_mode="shaped", config=None, verbose=True):
    """Train a pulse policy with PPO.  Returns the model and, for every
    batch, the mean fidelity of the (sampled) training episodes."""
    config = config or Config(n_episodes=256, updates=300, hidden=64, lr=1e-3)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model = PulsePolicy(config.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    history = []
    for update in range(1, config.updates + 1):
        batch = collect_qubit(model, rng, config, reward_mode)
        row = ppo_update(model, optimizer, batch, config)
        row.update(update=update, episodes=update * config.n_episodes,
                   fidelity=batch["fidelity"])
        history.append(row)
        if verbose and (update % 100 == 0 or update == config.updates):
            print(f"  {reward_mode} seed {seed} batch {update:4d}"
                  f"  training fidelity {row['fidelity']:.4f}", flush=True)
    return model, history


if __name__ == "__main__":
    import time
    from qubit import apply_pulse, bloch_vector
    psi, r = np.array([0.6, 0.8j]), None
    r = bloch_vector(psi)[None]
    psi = apply_pulse(psi, 2.0, 0.0, 0.3, PULSE_DT)
    r = rotate(r, np.array([2.0]), np.array([0.0]), np.array([0.3]))
    print("Bloch rotation against the state vector of week 4, largest difference:",
          f"{np.abs(r[0] - bloch_vector(psi)).max():.1e}")
    print("Mean fidelity over 4096 random targets (standard error), pulses used:")
    for name, policy in (("no pulse", no_pulse_policy), ("random pulses", random_pulse_policy),
                         ("one step ahead", myopic_policy)):
        e = evaluate_pulses(policy)
        print(f"  {name:22s} {e['fidelity']:.4f} ({e['stderr']:.4f})   {e['pulses']:.1f}")
    start = time.perf_counter()
    model, history = train_qubit(seed=0)
    print(f"Training time: {time.perf_counter() - start:.0f} s;",
          sum(p.numel() for p in model.parameters()), "parameters")
    for name, greedy in (("PPO, greedy", True), ("PPO, sampled", False)):
        e = evaluate_pulses(pulse_network_policy(model, greedy))
        print(f"  {name:22s} {e['fidelity']:.4f} ({e['stderr']:.4f})   {e['pulses']:.1f}")
    down = np.tile([0.0, 0.0, -1.0], (4096, 1))
    print("The task of week 4, target |1>:")
    for name, policy in (("one step ahead", myopic_policy),
                         ("PPO, greedy", pulse_network_policy(model))):
        e = evaluate_pulses(policy, targets=down)
        print(f"  {name:22s} {e['fidelity']:.4f} ({e['stderr']:.4f})   {e['pulses']:.1f}")
