"""A supervisor and its workers: when do several agents pay?  (week 14)

A batch of 12 vials is to be brought to the target.  Every worker is the
bounded agent of harness.py. Each vial has a bench. One supervisor
hands out the vials and releases them.  Time is counted in ticks: in one
tick every busy worker takes one policy step, and the supervisor does one
thing (it briefs a worker, or it verifies a returned vial with its own
calibrated sensor).  Reading the status of its workers costs the supervisor
5% of a tick per busy worker.

Messages are typed: the supervisor sends a `Delegation` (which vial, which
target, which budget) and gets back a `Package` (status, last reading, what
was used).  What is compared:

    ledger      the supervisor assigns every vial to one worker (a ledger
                with ownership), or the workers help themselves: an idle
                worker takes any vial which has not been reported, looks at
                it, and leaves it alone if somebody has already started
    chained     the vials are independent, or vial k may only be started
                when vial k-1 has been released or returned
    verify      the supervisor measures every returned vial before it is
                released, or it trusts the package (the workers have not
                calibrated their sensors)

Run:  python team.py     (prints the numbers quoted on the slides)
"""
from dataclasses import dataclass

import numpy as np

from harness import NOISE, TOLERANCE, Agent, Harness, fallible, make_lab, operator

SAMPLES = 12
STATUS_COST = 0.05          # of a tick of the supervisor, per busy worker
SETUP = 10.0                # actions it costs to set up one worker (its bench, its instructions)


@dataclass
class Delegation:
    """From the supervisor to a worker: a bounded piece of work."""
    sample: int
    target: float
    budget: int


@dataclass
class Package:
    """From a worker to the supervisor: evidence, not prose."""
    sample: int
    status: str
    level: float            # the last reading of the worker
    calls: int
    decisions: int


class Worker:
    """A bounded agent which takes one delegation at a time."""

    def __init__(self, rng, harness):
        self.rng, self.harness = rng, harness
        self.agent, self.task, self.seen = None, None, set()

    def start(self, task, lab):
        self.task, self.agent = task, Agent(lab, fallible(operator, 0.05, self.rng), self.harness, task.budget)
        self.seen.add(task.sample)

    def step(self):
        """One policy step (possibly several tool calls). Returns a package when the work has stopped."""
        if self.agent.step():
            return None
        package = Package(self.task.sample, self.agent.status, self.agent.level, self.agent.calls,
                          self.agent.decisions)
        self.agent = None
        return package


def run_batch(workers, ledger=True, chained=False, verify=True, calibrated=True, surprise=0.1, seed=0):
    """One batch.  Returns [ticks, actions, released and right, released
    and wrong, handed to a person, overshoots]."""
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("need a positive number of workers")
    rng = np.random.default_rng(seed)
    labs = [make_lab(1000 * seed + k, surprise) for k in range(SAMPLES)]
    state = ["open"] * SAMPLES                   # open, claimed, reported, released, returned
    team = [Worker(rng, Harness(calibration=calibrated)) for _ in range(workers)]
    inbox, credit, ticks, actions = [], 0.0, 0, 0
    while any(s not in ("released", "returned") for s in state) and ticks < 2000:
        ticks += 1
        ready = [k for k in range(SAMPLES) if state[k] == "open"
                 and (not chained or k == 0 or state[k - 1] in ("released", "returned"))]
        # ---- the supervisor: one thing per tick, less the time it spends reading status messages
        credit += 1 - STATUS_COST * sum(w.agent is not None for w in team)
        idle = [w for w in team if w.agent is None]
        if not inbox and not (ledger and idle and ready):
            credit = min(credit, 1.0)                                # nothing to do: time is not saved up
        elif credit >= 1 and inbox:                                  # verify and release
            package = inbox.pop(0)
            if verify:
                measured = labs[package.sample].x + rng.normal(0, NOISE)
                good = abs(measured - 1.0) <= TOLERANCE
            else:
                good = True
            state[package.sample] = "released" if package.status == "success" and good else "returned"
            credit, actions = credit - 1, actions + 1
        elif credit >= 1 and ledger and idle and ready:              # brief a worker
            state[ready[0]] = "claimed"
            idle[0].start(Delegation(ready[0], 1.0, 40), labs[ready[0]])
            credit, actions = credit - 1, actions + 1
        # ---- without a ledger the workers help themselves
        if not ledger:
            for worker in idle:
                choice = [k for k in ready if k not in worker.seen]
                if choice:
                    k = int(rng.choice(choice))
                    worker.start(Delegation(k, 1.0, 40), labs[k])
        # ---- the workers: one policy step each
        for worker in team:
            if worker.agent is None:
                continue
            if not ledger and state[worker.task.sample] != "open":
                # A package is already in the inbox. Cancel stale work so
                # a concurrent worker cannot change an inspected vial.
                worker.agent = None
                continue
            package = worker.step()
            actions += 1
            if package is None:
                if not ledger and worker.agent.calls == 1 and worker.agent.level > 0.2:
                    worker.agent = None                              # somebody has started this one
            elif state[package.sample] == "open" or ledger:
                state[package.sample] = "reported"
                inbox.append(package)
    if any(s not in ("released", "returned") for s in state):
        raise RuntimeError("batch unfinished after 2000 ticks")
    x = np.array([lab.x for lab in labs])
    right = np.abs(x - 1.0) <= TOLERANCE
    released = np.array([s == "released" for s in state])
    return np.array([ticks, actions, (released & right).sum(), (released & ~right).sum(), (~released).sum(),
                     (x > 1 + TOLERANCE).sum()], float)


def run_team(workers, batches=200, **options):
    """The mean of `run_batch` over many batches."""
    if batches <= 0:
        raise ValueError("need at least one batch")
    return np.mean([run_batch(workers, seed=seed, **options) for seed in range(batches)], axis=0)


def amdahl(workers, serial):
    """Amdahl's law: the largest speedup when a share `serial` of the work
    cannot be divided."""
    return 1.0 / (serial + (1 - serial) / workers)


def best_size(results, value_of_time):
    """The number of workers with the lowest cost, when a tick costs as much
    as `value_of_time` actions: cost = actions + set-up + value x ticks."""
    return min(results, key=lambda n: results[n][1] + SETUP * n + value_of_time * results[n][0])


def bound(workers, total, supervisor=2 * SAMPLES):
    """Ideal overlap bound for fixed work and fixed supervisor duties."""
    return total / max(supervisor, (total - supervisor) / workers)


SIZES = (1, 2, 3, 4, 6, 8, 12, 16)

if __name__ == "__main__":
    base = run_team(1)
    serial = 2 * SAMPLES / base[1]
    print(f"A batch of {SAMPLES} vials: {base[1]:.1f} actions, of which {2 * SAMPLES} by the supervisor "
          f"(serial share {serial:.3f}; ideal supervisor limit {1 / serial:.1f})")
    print("Independent vials, a ledger: workers, ticks, speedup (against one agent which does everything, "
          "one action per tick), bound, Amdahl, actions, right, to a person")
    for n in SIZES:
        r = run_team(n)
        print(f"  {n:2d}  {r[0]:6.1f}  {base[1] / r[0]:5.2f}  {bound(n, base[1]):5.2f}  {amdahl(n, serial):5.2f}  "
              f"{r[1]:6.1f}  {r[2]:5.2f}  {r[4]:4.2f}")
    print("A chain (vial k after vial k-1): workers, ticks, speedup")
    for n in (1, 4, 12):
        r = run_team(n, chained=True)
        print(f"  {n:2d}  {r[0]:6.1f}  {base[1] / r[0]:5.2f}")
    print("No ledger (the workers help themselves): workers, ticks, speedup, actions, vials with an overshoot")
    for n in SIZES:
        r = run_team(n, ledger=False)
        print(f"  {n:2d}  {r[0]:6.1f}  {base[1] / r[0]:5.2f}  {r[1]:6.1f}  {r[5]:5.2f}")
    print("Workers with uncalibrated sensors, 4 workers: released and right, released and wrong, to a person")
    for verify in (True, False):
        r = run_team(4, calibrated=False, verify=verify)
        print(f"  the supervisor {'verifies' if verify else 'trusts the package'}: {r[2]:5.2f}  {r[3]:5.2f}  {r[4]:5.2f}")
    print(f"The best number of workers (a ledger, independent vials; setting up a worker costs {SETUP:.0f} actions) "
          f"when a tick is worth")
    results = {n: run_team(n) for n in SIZES}
    print("  " + ", ".join(f"{v} actions: {best_size(results, v)}" for v in (0.0, 0.1, 0.5, 2.0, 10.0, 50.0)))
