"""Tabular Q-learning for the controlled oscillator.

The state (x, v) is continuous, so a table needs bins: the plane
[-L, L] x [-L, L] is divided into n x n cells and Q has one row of three
action values per cell.  The agent learns from sampled transitions only,

    Q(S_t, A_t) <- Q(S_t, A_t) + alpha [R_{t+1} + max_a Q(S_{t+1}, a) - Q(S_t, A_t)],

with an epsilon-greedy behavior policy and gamma = 1.  The time index is
left out of the table to keep it small.

Many episodes are run side by side, so that the loop over time is the only
Python loop.

Run:  python td_oscillator.py
"""
import numpy as np
from oscillator import HORIZON, FORCES, TEST_BANK_SEED, step, initial_bank, evaluate


def cell(x, v, n, L=2.5):
    """Indices (i, j) of the cells which contain the points (x, v)."""
    i = np.clip(((np.asarray(x) + L) / (2 * L) * n).astype(int), 0, n - 1)
    j = np.clip(((np.asarray(v) + L) / (2 * L) * n).astype(int), 0, n - 1)
    return i, j


def q_learning(n, episodes, alpha=0.2, epsilon=(0.3, 0.02), batch=32, seed=0,
               method="q-learning", checkpoints=()):
    """Tabular TD control with batch episodes side by side.

    epsilon decreases linearly from epsilon[0] to epsilon[1].  Returns Q and
    a list of (episodes so far, copy of Q) at the requested checkpoints.
    """
    if n < 1 or batch < 1 or episodes < 1:
        raise ValueError("Grid size, batch and episode count must be positive")
    if method not in ("sarsa", "q-learning"):
        raise ValueError("Unknown control method")
    rng = np.random.default_rng(seed)
    Q = np.zeros((n, n, 3))
    saved, completed = [], 0
    # End a batch at each checkpoint and keep the final partial batch.
    stops = sorted(set(checkpoints) | {episodes})
    if any(m < 1 or m > episodes for m in stops):
        raise ValueError("Checkpoints must be between 1 and episodes")
    sizes = []
    for stop in stops:
        while completed < stop:
            size = min(batch, stop - completed)
            sizes.append(size)
            completed += size
    completed = 0
    rounds = len(sizes)
    for k, batch in enumerate(sizes):
        eps = epsilon[0] + (epsilon[1] - epsilon[0]) * k / max(rounds - 1, 1)
        x = rng.uniform(-1.5, 1.5, batch)
        v = rng.uniform(-1.0, 1.0, batch)
        i, j = cell(x, v, n)
        a = np.where(rng.random(batch) < eps, rng.integers(0, 3, batch), Q[i, j].argmax(-1))
        for t in range(HORIZON):
            x, v, r = step(x, v, FORCES[a])
            i2, j2 = cell(x, v, n)
            a2 = np.where(rng.random(batch) < eps, rng.integers(0, 3, batch),
                          Q[i2, j2].argmax(-1))
            if t == HORIZON - 1:
                future = 0.0                                   # the episode ends
            elif method == "sarsa":
                future = Q[i2, j2, a2]
            else:
                future = Q[i2, j2].max(-1)
            delta = r + future - Q[i, j, a]                    # the TD errors
            entry = (i * n + j) * 3 + a                        # episodes which share
            total = np.bincount(entry, delta, Q.size)          # an entry of the table:
            count = np.bincount(entry, minlength=Q.size)       # average their errors
            Q += alpha * (total / np.maximum(count, 1)).reshape(Q.shape)
            i, j, a = i2, j2, a2
        completed += batch
        if completed in checkpoints:
            saved.append((completed, Q.copy()))
    return Q, saved


def table_policy(Q):
    """The greedy policy of a table, in the form used by oscillator.py."""
    n = Q.shape[0]
    def policy(x, v, t, rng):
        i, j = cell(np.atleast_1d(x), np.atleast_1d(v), n)
        return Q[i, j].argmax(-1)
    return policy


if __name__ == "__main__":
    import time
    bank = initial_bank(256, TEST_BANK_SEED)
    marks = (1024, 4096, 16384, 65536)
    print("Greedy policy of the table on the 256 test starts (mean over 3 seeds)")
    print("  cells per direction   " + "   ".join(f"{m:6d}" for m in marks) + "  episodes")
    for n in (11, 21, 41, 81):
        start = time.time()
        scores = np.zeros((3, len(marks)))
        for seed in range(3):
            _, saved = q_learning(n, marks[-1], seed=seed, checkpoints=marks)
            scores[seed] = [evaluate(table_policy(Q), bank)["mean_return"] for _, Q in saved]
        print(f"  {n:4d} ({3 * n * n:6d} values)  "
              + "   ".join(f"{s:6.3f}" for s in scores.mean(axis=0))
              + f"     [{time.time() - start:.0f} s]")
