"""Circuit design as a sequential decision problem.

Three qubits on a line, all in |0> at the start.  An action appends one gate
from a hardware-like vocabulary of ten:

    H on qubit q, S on qubit q                    (q = 0, 1, 2)
    CNOT between neighbors, in both directions    (0-1, 1-0, 1-2, 2-1)

The task: reach a target state with as few gates as possible.  The state of
the decision problem is the quantum state itself (available in a simulator,
not in an experiment), stored up to a global phase.

With this vocabulary only 1080 states can be reached (the stabilizer states
of three qubits).  The shortest circuit to every one of them can therefore
be found exactly by breadth-first search, and tabular Q-learning
can be measured against it.

Run:  python circuits.py     (prints the numbers quoted in the chapter)
"""
from collections import deque

import numpy as np

N_QUBITS = 3
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]])
I2 = np.eye(2)


def single(gate, q):
    """A one-qubit gate on qubit q as an 8 x 8 matrix (qubit 0 is leftmost)."""
    out = np.array([[1.0]])
    for k in range(N_QUBITS):
        out = np.kron(out, gate if k == q else I2)
    return out


def cnot(control, target):
    U = np.zeros((8, 8))
    for basis in range(8):
        bits = [(basis >> (N_QUBITS - 1 - k)) & 1 for k in range(N_QUBITS)]
        if bits[control]:
            bits[target] ^= 1
        U[int("".join(map(str, bits)), 2), basis] = 1.0
    return U


GATES = ([(f"H{q}", single(H, q)) for q in range(3)] + [(f"S{q}", single(S, q)) for q in range(3)]
         + [(f"CX{c}{t}", cnot(c, t)) for c, t in ((0, 1), (1, 0), (1, 2), (2, 1))])
NAMES = [name for name, _ in GATES]
UNITARIES = np.array([U.astype(complex) for _, U in GATES])
START = np.eye(8, dtype=complex)[0]                                   # |000>
GHZ = (np.eye(8, dtype=complex)[0] + np.eye(8, dtype=complex)[7]) / np.sqrt(2)


def key(psi):
    """A hashable label of a state which ignores its global phase."""
    psi = np.asarray(psi, dtype=complex)
    nz = np.flatnonzero(np.abs(psi) > 1e-9)
    if psi.shape != (8,) or not nz.size:
        raise ValueError("expected an eight-component nonzero state")
    first = psi[nz[0]]
    return (np.round(psi * (abs(first) / first), 6) + 0.0).tobytes()    # + 0.0: no -0.0


def breadth_first():
    """Shortest circuits from |000> to every reachable state.  Returns
    {key: (number of gates, previous key, last gate)} and the states."""
    table, states = {key(START): (0, None, None)}, {key(START): START}
    queue = deque([START])
    while queue:
        psi = queue.popleft()
        depth = table[key(psi)][0]
        for a, U in enumerate(UNITARIES):
            new = U @ psi
            k = key(new)
            if k not in table:
                table[k], states[k] = (depth + 1, key(psi), a), new
                queue.append(new)
    return table, states


def circuit_to(table, target_key):
    """The gate names of one shortest circuit to a state."""
    gates = []
    while table[target_key][1] is not None:
        gates.append(NAMES[table[target_key][2]])
        target_key = table[target_key][1]
    return gates[::-1]


def q_learning(target, episodes=4000, max_gates=12, alpha=0.5, gamma=1.0, gate_cost=0.02,
               epsilon=(1.0, 0.05), seed=0):
    """Tabular Q-learning.  Reward: -gate_cost per gate, +1 when the target
    is reached (the episode ends); epsilon falls linearly.  Returns the
    table Q, the length of the greedy circuit after every episode (0 if it
    does not reach the target) and the number of distinct states seen."""
    rng = np.random.default_rng(seed)
    goal = key(target)
    # The gate budget truncates rollouts. Only reaching the goal ends
    # the shortest-path problem, so a cutoff retains the bootstrap term.
    Q, lengths = {}, np.zeros(episodes, int)
    if goal == key(START):
        return Q, lengths, 1
    for episode in range(episodes):
        eps = epsilon[0] + (epsilon[1] - epsilon[0]) * episode / max(episodes - 1, 1)
        psi, k = START, key(START)
        for _ in range(max_gates):
            q = Q.setdefault(k, np.zeros(len(GATES)))
            a = int(rng.integers(len(GATES))) if rng.random() < eps else \
                int(rng.choice(np.flatnonzero(q == q.max())))
            psi = UNITARIES[a] @ psi
            k_next = key(psi)
            done = k_next == goal
            future = 0.0 if done else gamma * Q.setdefault(k_next, np.zeros(len(GATES))).max()
            q[a] += alpha * (-gate_cost + float(done) + future - q[a])
            k = k_next
            if done:
                break
        lengths[episode] = len(greedy_circuit(Q, target, max_gates))
    return Q, lengths, len(Q)


def greedy_circuit(Q, target, max_gates=12):
    """The circuit of the greedy policy; empty if it does not reach the target."""
    psi, gates, goal = START, [], key(target)
    if goal == key(START):
        return []
    for _ in range(max_gates):
        q = Q.get(key(psi))
        if q is None:
            return []
        a = int(q.argmax())
        psi = UNITARIES[a] @ psi
        gates.append(NAMES[a])
        if key(psi) == goal:
            return gates
    return []


def random_search(target, circuits=4000, max_gates=12, seed=0):
    """Random circuits: the share which passes through the target, and the
    shortest length found (0 if none)."""
    rng = np.random.default_rng(seed)
    goal, hits, best = key(target), 0, 0
    if goal == key(START):
        return 1.0, 0
    for _ in range(circuits):
        psi = START
        for n in range(1, max_gates + 1):
            psi = UNITARIES[rng.integers(len(GATES))] @ psi
            if key(psi) == goal:
                hits += 1
                best = n if best == 0 else min(best, n)
                break
    return hits / circuits, best


if __name__ == "__main__":
    table, states = breadth_first()
    depths = np.array([d for d, _, _ in table.values()])
    print(f"Reachable states: {len(table)}; number of states at distance 0, 1, 2, ...:")
    print("  ", np.bincount(depths).tolist())
    print(f"GHZ state: {table[key(GHZ)][0]} gates, {circuit_to(table, key(GHZ))}")
    hard_key = max(table, key=lambda k: table[k][0])
    hard = states[hard_key]
    print(f"A state at the largest distance: {table[hard_key][0]} gates, {circuit_to(table, hard_key)}")
    print("Q-learning, 4000 episodes of at most 12 gates, 5 seeds: length of the greedy")
    print("circuit at the end (0: target not reached), first episode with an optimal")
    print("greedy circuit, distinct states seen; random circuits: share which hit, best")
    for name, target in (("GHZ", GHZ), ("hardest", hard)):
        best = table[key(target)][0]
        runs = [q_learning(target, seed=s) for s in range(5)]
        final = [int(r[1][-1]) for r in runs]
        first = [int(np.argmax(r[1] == best)) + 1 if (r[1] == best).any() else 0 for r in runs]
        share, shortest = random_search(target)
        print(f"  {name:8s} optimum {best}: greedy {final}, first optimal {first},"
              f" states {[r[2] for r in runs]}; random {100 * share:.1f}%, best {shortest}")
