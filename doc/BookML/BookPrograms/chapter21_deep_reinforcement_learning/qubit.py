"""Robust qubit inversion with discrete pulses: Monte Carlo against TD.

A qubit starts in |0> and should end in |1> after 12 pulses.  During pulse t
the Hamiltonian is

    H_t = (Delta_t / 2) sigma_z + (u_x / 2) sigma_x + (u_y / 2) sigma_y,

with a detuning Delta_t drawn anew for every pulse, uniformly in
[-0.6, 0.6]: the same pulse sequence gives different outcomes.  The agent
chooses one of five pulses, (u_x, u_y) in {(0,0), (+-Omega,0), (0,+-Omega)},
and observes the time step and the Bloch vector in coarse bins.

Two reward formulations with the same return (the fidelity gains telescope):

    terminal:  R_N = F_N - cost of all pulses, all other rewards zero
    shaped:    R_{t+1} = F_{t+1} - F_t - cost of pulse t

Monte Carlo control learns from the terminal reward, SARSA and Q-learning
from the shaped one.  The example is from the week 3 notebook of the first
version of the course.

Run:  python qubit.py     (prints the numbers quoted in the chapter)
"""
import numpy as np
from tabular import train_table, evaluate_rule

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def apply_pulse(psi, ux, uy, detuning, dt):
    """exp(-i H dt) psi with H = (ux sx + uy sy + detuning sz) / 2, from the
    closed form of the exponential of a Pauli vector."""
    norm = np.sqrt(ux**2 + uy**2 + detuning**2)
    if norm < 1e-12:
        return psi.copy()
    direction = (ux * SX + uy * SY + detuning * SZ) / norm
    angle = 0.5 * norm * dt
    return (np.cos(angle) * np.eye(2) - 1j * np.sin(angle) * direction) @ psi


def bloch_vector(psi):
    a, b = psi
    return np.array([2 * np.real(np.conj(a) * b), 2 * np.imag(np.conj(a) * b),
                     abs(a)**2 - abs(b)**2])


class QubitPulseEnv:
    """Actions: 0 no pulse, 1 +x, 2 -x, 3 +y, 4 -y."""

    def __init__(self, n_steps=12, dt=0.25, omega=2.0, detuning_noise=0.6, bins=9,
                 control_cost=0.005, reward_mode="shaped", seed=0):
        self.n_steps, self.dt, self.detuning_noise = n_steps, dt, detuning_noise
        self.control_cost, self.reward_mode = control_cost, reward_mode
        self.rng = np.random.default_rng(seed)
        self.actions = omega * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], float)
        self.n_actions = len(self.actions)
        self.edges = np.linspace(-1.0, 1.0, bins + 1)[1:-1]

    def fidelity(self):
        return float(abs(self.psi[1])**2)                  # |<1|psi>|^2

    score = fidelity                                       # the figure of merit

    def state(self):
        """(time step, x-bin, y-bin, z-bin): the time makes it Markov."""
        return (self.t, *np.digitize(bloch_vector(self.psi), self.edges))

    def reset(self):
        self.psi = np.array([1.0, 0.0], dtype=complex)
        self.t, self.total_cost = 0, 0.0
        return self.state()

    def step(self, action):
        before = self.fidelity()
        ux, uy = self.actions[action]
        detuning = self.rng.uniform(-self.detuning_noise, self.detuning_noise)
        self.psi = apply_pulse(self.psi, ux, uy, detuning, self.dt)
        self.t += 1
        cost = self.control_cost * (ux**2 + uy**2) * self.dt
        self.total_cost += cost
        done = self.t >= self.n_steps
        if self.reward_mode == "shaped":
            reward = self.fidelity() - before - cost
        else:
            reward = self.fidelity() - self.total_cost if done else 0.0
        return self.state(), reward, done


if __name__ == "__main__":
    seeds = range(5)
    print("Final fidelity of the greedy policy (500 episodes), 5 training seeds")
    for name, method, mode in (("Monte Carlo, terminal reward", "mc", "terminal"),
                               ("SARSA, shaped reward", "sarsa", "shaped"),
                               ("Q-learning, shaped reward", "q-learning", "shaped"),
                               ("Monte Carlo, shaped reward", "mc", "shaped"),
                               ("Q-learning, terminal reward", "q-learning", "terminal")):
        scores, returns, visited = [], [], []
        for seed in seeds:
            env = QubitPulseEnv(reward_mode=mode, seed=seed)
            Q, _ = train_table(env, method, seed=seed + 1)
            f, _, g = evaluate_rule(env, lambda s: int(np.argmax(Q[s])))
            scores.append(f); returns.append(g); visited.append(len(Q))
        print(f"  {name:30s} fidelity {np.mean(scores):.4f} +/- {np.std(scores, ddof=1):.4f}"
              f"   return {np.mean(returns):.4f}   states visited {np.mean(visited):.0f}")
    env = QubitPulseEnv()
    print("Open-loop sequences (no feedback):")
    for k in (5, 6, 7):
        f, sd, g = evaluate_rule(env, lambda s, k=k: 1 if s[0] < k else 0)
        print(f"  {k} pulses +x, then wait:  fidelity {f:.4f} (std {sd:.4f})  return {g:.4f}")
    f, sd, g = evaluate_rule(env, lambda s: 1 if s[3] >= 1 else 0)
    print(f"  feedback: +x until the z-bin is the lowest: fidelity {f:.4f} (std {sd:.4f})  return {g:.4f}")
