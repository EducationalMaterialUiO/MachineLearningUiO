"""Adaptive sampling: where should the next simulation start? (week 10)

A particle in a potential with three wells, in units of kT, on a grid of 90
bins.  The dynamics is a Metropolis walk between neighboring bins: a small
model of a molecular simulation with rare transitions.  The wells are
separated by barriers of 10 kT, and steep walls close the ends.

The budget is 400 short trajectories of 200 steps.  After each trajectory
the agent decides where the next one starts:

    continue   where the last one ended: one long simulation
    random     a random bin among those visited
    counts     the bin visited least: a reward for novelty
    relevant   the bin visited least among those whose estimated free
               energy is below a cutoff: novelty where it matters

The free energy is estimated from the observed transitions between
neighboring bins (a Markov state model), using detailed balance.
Adaptive starts preserve this Markov kernel. The transition estimates
still require coverage, and the histogram can reflect the restart rule.

Run:  python sampling.py     (prints the numbers quoted on the slides)
"""
import numpy as np

BINS, BARRIER, TILT = 90, 10.0, 1.5
X_WELL = -0.25 + (np.arange(BINS) + 0.5) / 60.0               # bin centers, from -0.25 to 1.25
TRAJECTORIES, LENGTH, CUTOFF = 400, 200, 14.0


def potential(x):
    """Three wells near x = 1/6, 1/2, 5/6, lower to the right; walls outside [0, 1]."""
    inside = 0.5 * BARRIER * (1 + np.cos(6 * np.pi * x)) - TILT * x
    outside = np.maximum(-x, x - 1.0)
    return np.where(outside > 0, BARRIER - TILT * np.clip(x, 0, 1) + 400 * outside**2, inside)


U = potential(X_WELL) - potential(X_WELL).min()
START_BIN = int(np.argmin(np.where(X_WELL < 1 / 3, U, np.inf)))   # the bottom of the left well
WELLS = [int(np.argmin(np.where((X_WELL > lo) & (X_WELL < hi), U, np.inf))) for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1))]
RELEVANT = U < 6.0                                       # the bins which carry the probability


def trajectory(start, counts, rng, length=LENGTH):
    """A Metropolis walk; counts[i, j] += 1 for every step from bin i to j."""
    i = start
    moves, accept = rng.integers(0, 2, length) * 2 - 1, rng.random(length)
    for k in range(length):
        j = i + moves[k]
        if not (0 <= j < BINS and accept[k] < np.exp(U[i] - U[j])):
            j = i
        counts[i, j] += 1
        i = j
    return i


def free_energy(counts, start=START_BIN):
    """Free energy from the transition counts: for neighbors,
    pi_{i+1} / pi_i = T(i -> i+1) / T(i+1 -> i).  Bins which are not
    connected to `start` by transitions seen in both directions get nan."""
    visits = counts.sum(axis=1)
    F = np.full(BINS, np.nan)
    F[start] = 0.0
    for step in (1, -1):
        i = start
        while 0 <= i + step < BINS and counts[i, i + step] > 0 and counts[i + step, i] > 0:
            F[i + step] = F[i] - np.log(counts[i, i + step] / visits[i]) + np.log(counts[i + step, i] / visits[i + step])
            i += step
    return F - np.nanmin(F)


def choose_start(method, counts, last, rng):
    if method not in ("continue", "random", "counts", "relevant"):
        raise ValueError("unknown restart rule")
    visits = counts.sum(axis=1)
    seen = np.flatnonzero(visits > 0)
    if method == "continue":
        return last
    if method == "random":
        return int(rng.choice(seen))
    if method == "relevant":
        F = free_energy(counts)
        seen = np.flatnonzero(F <= CUTOFF)                # nan compares as False
    return int(seen[np.argmin(visits[seen])])


def run_sampling(method, seed=0, trajectories=TRAJECTORIES):
    """Returns the transition counts, the starting bins, and after every
    trajectory the number of wells whose bottom has been visited."""
    if trajectories < 1 or method not in ("continue", "random", "counts", "relevant"):
        raise ValueError("use a positive budget and a supported restart rule")
    rng = np.random.default_rng(seed)
    counts = np.zeros((BINS, BINS))
    last, starts, found = START_BIN, [], []
    for _ in range(trajectories):
        start = choose_start(method, counts, last, rng) if starts else START_BIN
        starts.append(start)
        last = trajectory(start, counts, rng)
        found.append(sum(counts[w].sum() > 0 for w in WELLS))
    return counts, np.array(starts), np.array(found)


def errors(counts):
    """Root-mean-square error (kT) over the relevant bins of the free energy
    from the transitions, and from a histogram of the visits; nan if a
    relevant bin lacks a path to the start with crossings both ways."""
    exact = U - U[RELEVANT].min()
    F = free_energy(counts)
    visits = counts.sum(axis=1)
    with np.errstate(divide="ignore"):
        H = -np.log(visits / visits.sum())
    rms = lambda estimate: float(np.sqrt(np.mean((estimate[RELEVANT] - np.min(estimate[RELEVANT])
                                                  - exact[RELEVANT])**2)))
    return (rms(F), rms(H)) if np.all(np.isfinite(F[RELEVANT])) else (np.nan, np.nan)


def passage_time(origin, target):
    """The exact mean number of steps from one bin to another."""
    if not (0 <= origin < BINS and 0 <= target < BINS):
        raise ValueError("origin and target must be valid bins")
    if origin == target:
        return 0.0
    T = np.zeros((BINS, BINS))
    for i in range(BINS):
        for j in (i - 1, i + 1):
            if 0 <= j < BINS:
                T[i, j] = 0.5 * min(1.0, np.exp(U[i] - U[j]))
        T[i, i] = 1 - T[i].sum()
    keep = np.arange(BINS) != target
    tau = np.linalg.solve(np.eye(BINS - 1) - T[np.ix_(keep, keep)], np.ones(BINS - 1))
    return float(tau[np.flatnonzero(keep) == origin][0])


def summarize(method, seeds=range(50), trajectories=TRAJECTORIES):
    """Over the seeds: mean number of wells found; share of runs with all
    relevant bins connected; median errors of those runs; share of the
    trajectories started above the cutoff; first trajectory with 3 wells."""
    wells, complete, err, wasted, first = [], [], [], [], []
    for seed in seeds:
        counts, starts, found = run_sampling(method, seed, trajectories)
        e = errors(counts)
        wells.append(found[-1])
        complete.append(np.isfinite(e[0]))
        err.append(e)
        wasted.append(np.mean(U[starts] > CUTOFF))
        first.append(np.argmax(found == 3) + 1 if found[-1] == 3 else np.nan)
    done = np.array(complete)
    err = np.array(err)[done]
    first = np.array(first)[np.isfinite(first)]
    median = lambda values: float(np.median(values)) if len(values) else np.nan
    return (np.mean(wells), done.mean(), median(err[:, 0]), median(err[:, 1]), np.mean(wasted), median(first))


if __name__ == "__main__":
    print(f"Wells at x = {X_WELL[WELLS].round(3).tolist()}, free energy {U[WELLS].round(2).tolist()} kT;"
          f" barriers of {BARRIER} kT")
    print(f"Mean number of steps from the left well to the middle one: {passage_time(WELLS[0], WELLS[1]):.3g},"
          f" to the right one: {passage_time(WELLS[0], WELLS[2]):.3g}; budget {TRAJECTORIES * LENGTH}")
    print("50 runs: wells found (of 3); runs with every relevant bin connected; median error of")
    print("the free energy (kT) from transitions and from a histogram; trajectories started above")
    print(f"{CUTOFF} kT; trajectory at which the third well was found (median)")
    for method in ("continue", "random", "counts", "relevant"):
        w, c, e_msm, e_hist, wasted, first = summarize(method)
        print(f"  {method:9s} {w:.2f}   {100 * c:3.0f}%   {e_msm:5.2f}  {e_hist:5.2f}   {100 * wasted:3.0f}%   {first:.0f}")
    print("The rule 'counts' with a growing budget: error from transitions, from a histogram")
    for trajectories in (100, 200, 400, 800):
        _, c, e_msm, e_hist, _, _ = summarize("counts", range(20), trajectories)
        print(f"  {trajectories:4d} trajectories ({100 * c:3.0f}% complete): {e_msm:.2f}  {e_hist:.2f}")
