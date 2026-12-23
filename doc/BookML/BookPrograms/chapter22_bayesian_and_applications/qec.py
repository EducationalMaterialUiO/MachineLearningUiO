"""Quantum error correction as a partially observed decision problem.

The three-qubit repetition code protects one bit against bit flips.  The
hidden state is the error pattern e = (e1, e2, e3).  In every round

  1. every qubit flips with probability p;
  2. the syndrome s = (e1 xor e2, e2 xor e3) is measured, and each of the
     two bits is reported wrongly with probability q;
  3. the decoder may flip one qubit (or none).

After the last round the code is read out without errors: the logical bit
is lost if two or three qubits are flipped.  The decoder never sees e, only
the record of syndromes.  Five decoders:

    none      never correct
    lookup    act on the latest syndrome as if it were right
    repeat    act only if the same syndrome was reported twice in a row
    filter    keep the probabilities of all 8 error patterns (Bayes' rule)
              and flip a qubit which is more likely flipped than not
    learned   a Q-table on the last k syndromes (and the actions between
              them), trained in simulation, where the hidden error is known

Run:  python qec.py     (prints the numbers quoted in the chapter)
"""
import numpy as np

PATTERNS = np.array([[(e >> 2) & 1, (e >> 1) & 1, e & 1] for e in range(8)])   # e1 e2 e3
SYNDROME = 2 * (PATTERNS[:, 0] ^ PATTERNS[:, 1]) + (PATTERNS[:, 1] ^ PATTERNS[:, 2])
WEIGHT = PATTERNS.sum(axis=1)
FLIP = np.array([0, 4, 2, 1])               # action 0: nothing; 1, 2, 3: flip that qubit
LOOKUP = np.array([0, 3, 1, 2])             # syndrome 00, 01, 10, 11 -> action


def transition_matrix(p):
    """T[e, e'] = probability that the pattern e becomes e' in one round."""
    flips = WEIGHT[np.arange(8)[:, None] ^ np.arange(8)[None, :]]
    return p**flips * (1 - p)**(3 - flips)


def likelihood(q):
    """L[s, e] = probability of reporting the syndrome s if the pattern is e."""
    wrong = np.array([[bin(s ^ t).count("1") for t in SYNDROME] for s in range(4)])
    return q**wrong * (1 - q)**(2 - wrong)


def run_decoder(decoder, p=0.02, q=0.05, rounds=30, runs=100_000, seed=1234, table=None, k=2,
                threshold=0.5):
    """Logical failure rate after `rounds` rounds, with its standard error,
    and the mean number of corrections per round. Use a different random
    stream from training. A failure is a majority error at the last round."""
    if decoder not in ("none", "lookup", "repeat", "filter", "learned"):
        raise ValueError("unknown decoder")
    if decoder == "learned" and (k < 1 or np.shape(table) != (16**k // 4, 4)):
        raise ValueError("supply a trained table with the matching memory length k")
    if min(rounds, runs) < 1 or not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("use positive counts and probabilities in [0,1]")
    rng = np.random.default_rng(seed)
    rows = np.arange(runs)
    error = np.zeros(runs, int)
    belief = np.zeros((runs, 8)); belief[:, 0] = 1.0
    T, L = transition_matrix(p), likelihood(q)
    previous = np.zeros(runs, int)                       # last reported syndrome
    window = np.zeros(runs, int)                         # the last k (syndrome, action)
    corrections = 0
    for t in range(rounds):
        error ^= (rng.random((runs, 3)) < p) @ np.array([4, 2, 1])
        syndrome = SYNDROME[error] ^ ((rng.random((runs, 2)) < q) @ np.array([2, 1]))
        if decoder == "none":
            action = np.zeros(runs, int)
        elif decoder == "lookup":
            action = LOOKUP[syndrome]
        elif decoder == "repeat":
            action = np.where((syndrome == previous) & (t > 0), LOOKUP[syndrome], 0)
        elif decoder == "filter":
            belief = (belief @ T) * L[syndrome]
            belief /= belief.sum(axis=1, keepdims=True)
            flipped = belief @ PATTERNS                  # P(qubit i is flipped), i = 1, 2, 3
            action = np.where(flipped.max(axis=1) > threshold, flipped.argmax(axis=1) + 1, 0)
            belief = belief[rows[:, None], np.arange(8)[None, :] ^ FLIP[action][:, None]]
        else:                                            # "learned"
            observation = (window * 4 + syndrome) % (16**k // 4)
            action = table[observation].argmax(axis=1)
            window = observation * 4 + action
        error ^= FLIP[action]
        previous = np.where(action > 0, 0, syndrome)     # after a correction: expect 00
        corrections += (action > 0).mean()
    failed = WEIGHT[error] >= 2
    return float(failed.mean()), float(failed.std() / np.sqrt(runs)), corrections / rounds


def train_decoder(k=2, p=0.02, q=0.05, steps=400_000, alpha=0.05, gamma=0.9, epsilon=0.1,
                  seed=0, shaping=0.1):
    """Tabular Q-learning on the last k syndromes and k - 1 actions.  The
    reward uses the hidden error, which only a simulator knows: -1 when two
    or more qubits are flipped after the correction (the logical bit is
    lost, the episode ends and the code is reset), and -shaping when one
    qubit is left flipped.  shaping = 0 is the sparse reward."""
    rng = np.random.default_rng(seed)
    if k < 1 or steps < 1 or not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("use positive memory and steps and probabilities in [0,1]")
    n_obs = 16**k // 4
    Q = np.zeros((n_obs, 4))
    error, window = 0, 0
    flips = (rng.random((steps, 3)) < p) @ np.array([4, 2, 1])
    noise = (rng.random((steps, 2)) < q) @ np.array([2, 1])
    explore, random_action = rng.random(steps) < epsilon, rng.integers(0, 4, steps)
    # A training cutoff is not a terminal event. Generate one extra
    # observation for the final TD target without changing earlier draws.
    flips = np.append(flips, (rng.random(3) < p) @ np.array([4, 2, 1]))
    noise = np.append(noise, (rng.random(2) < q) @ np.array([2, 1]))
    for t in range(steps):
        error ^= int(flips[t])
        observation = (window * 4 + (int(SYNDROME[error]) ^ int(noise[t]))) % n_obs
        action = int(random_action[t]) if explore[t] else int(Q[observation].argmax())
        error ^= int(FLIP[action])
        if WEIGHT[error] >= 2:                           # lost: reward -1, start again
            Q[observation, action] += alpha * (-1.0 - Q[observation, action])
            error, window = 0, 0
            continue
        window = observation * 4 + action
        next_syndrome = int(SYNDROME[error ^ int(flips[t + 1])]) ^ int(noise[t + 1])
        coming = (window * 4 + next_syndrome) % n_obs
        target = -shaping * WEIGHT[error] + gamma * Q[coming].max()
        Q[observation, action] += alpha * (target - Q[observation, action])
    return Q


NOISE_LEVELS = (0.0, 0.02, 0.05, 0.1, 0.2)


def table_row(decoder, k=2, shaping=0.1, seed=0, runs=100_000):
    """Failure rates (percent) of one decoder at the five syndrome-error levels."""
    row = []
    for q in NOISE_LEVELS:
        table = train_decoder(k, q=q, shaping=shaping, seed=seed) if decoder == "learned" else None
        row.append(100 * run_decoder(decoder, q=q, table=table, k=k, runs=runs)[0])
    return row


if __name__ == "__main__":
    print("Logical failure rate after 30 rounds (p = 0.02), in percent; 100 000 runs,")
    print("Monte Carlo standard error at most 0.16 percentage points (fixed decoder)")
    print("  syndrome error q      " + "".join(f"{q:>7}" for q in NOISE_LEVELS))
    for decoder in ("none", "lookup", "repeat", "filter"):
        print(f"  {decoder:22s}" + "".join(f"{f:7.2f}" for f in table_row(decoder)))
    for k in (1, 2, 3):
        print(f"  learned, k = {k:<9d}" + "".join(f"{f:7.2f}" for f in table_row("learned", k)))
    print(f"  {'learned, k = 2, sparse':22s}" + "".join(f"{f:7.2f}" for f in table_row("learned", 2, 0.0)))
    print(f"  one unprotected bit, 30 rounds: {100 * 0.5 * (1 - (1 - 2 * 0.02)**30):.2f}%")
    print("Corrections per round at q = 0.05: " + ", ".join(
        f"{d} {run_decoder(d)[2]:.3f}" for d in ("lookup", "repeat", "filter")))
    Q = train_decoder(2)
    acts = Q.argmax(axis=1).reshape(4, 4, 4)             # previous syndrome, previous action, syndrome
    print("Learned decoder, k = 2, q = 0.05: action for (previous syndrome, syndrome) if the")
    print("previous action was 'nothing' (0: nothing; 1, 2, 3: flip that qubit; lookup: 0 3 1 2)")
    for s0 in range(4):
        print(f"  previous {s0:02b}: " + "  ".join(f"{s1:02b} -> {acts[s0, 0, s1]}" for s1 in range(4)))
