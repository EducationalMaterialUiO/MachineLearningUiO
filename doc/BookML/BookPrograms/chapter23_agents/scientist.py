"""One task, three agents: a scientific agent for the oscillator (week 15).

The oscillator is the running example of the course (oscillator.py), now
with any force between -2 and 2.  The instruction is given in words:

    Bring the oscillator to rest within five time units while using as
    little effort as possible.  Investigate how sensitive the solution is
    to the damping, which is only known to lie between 0.05 and 0.25.

Three agents work on it.

    Agent 1  reinforcement learning (weeks 3 and 6): a policy gradient on
             the reward of the course, on the simulator, without a model
    Agent 2  model-based (weeks 2 and 11): the linear-quadratic regulator
             for the same reward, from the equations of motion
    Agent 3  a scientific agent (weeks 11 to 14): it turns the instruction
             into criteria which can be measured, calls designers as tools
             (among them agents 1 and 2), runs fixed checks on every candidate
             using the same starts, diagnoses what
             failed, and chooses a remedy

The designers are numerical methods.  The policy of agent 3 (`next_step`,
with `diagnose` and the table REMEDY) is a few lines of Python which stand
in for a language model: in a real agent the diagnosis and the choice of
the remedy are where the model is asked.  Everything else (the criteria,
the tools, the verifier, the record) is ordinary software, as in week 14.

Run:  python scientist.py     (prints the numbers quoted on the slides)
"""
from dataclasses import dataclass, field

import numpy as np

from oscillator import DAMPING, DT, HORIZON, TEST_BANK_SEED, initial_bank

DEADLINE = 5.0                          # "at rest within five time units"
TOLERANCE = 0.05                        # "at rest": sqrt(x^2 + v^2) below this
LIMIT = 2.0                             # the largest force
RANGE = (0.05, 0.25)                    # what is known about the damping
SENSOR_NOISE = 0.01                     # of the measured x and v, in the last check
BANK = initial_bank(256, TEST_BANK_SEED).astype(float)       # the 256 test starts of the course


@dataclass
class Candidate:
    """A controller: gains[t] for f = -gains[t] . (x, v), or a fixed plan
    of forces for every start, and how it was obtained."""
    name: str
    gains: np.ndarray = None            # [H, 2]
    plan: np.ndarray = None             # [H, number of starts]
    uses: str = "model"                 # "model" or "simulator"
    tuned_on: tuple = (DAMPING,)        # the dampings it was designed for
    episodes: int = 0                   # simulated episodes its design has cost
    verdicts: dict = field(default_factory=dict)


# ---------------------------------------------------------------- the simulator
def simulate(candidate, damping=DAMPING, noise=0.0, seed=0, starts=BANK):
    """Run the controller from all starts.  Returns the radius after every
    decision [H, n] and the effort (the sum of dt f^2) of every start."""
    rng = np.random.default_rng(seed)
    x, v = starts[:, 0].copy(), starts[:, 1].copy()
    radius, effort = [], np.zeros(len(x))
    for t in range(HORIZON):
        if candidate.plan is not None:
            f = candidate.plan[t]
        else:
            seen_x = x + noise * rng.standard_normal(len(x))
            seen_v = v + noise * rng.standard_normal(len(x))
            f = -(candidate.gains[t, 0] * seen_x + candidate.gains[t, 1] * seen_v)
        f = np.clip(f, -LIMIT, LIMIT)
        v = v + DT * (-x - damping * v + f)
        x = x + DT * v
        effort += DT * f**2
        radius.append(np.hypot(x, v))
    return np.array(radius), effort


def settling_time(radius):
    """The time after which every start stays within the tolerance."""
    late = np.flatnonzero(radius.max(axis=1) > TOLERANCE)
    if len(late) and late[-1] == len(radius) - 1:
        return np.inf  # right censored, no settling observed
    return DT * (late[-1] + 2) if len(late) else DT


# ---------------------------------------------------------------- the verifier
CHECKS = {"nominal": dict(dampings=(DAMPING,), noise=0.0, seeds=(0,)),
          "damping": dict(dampings=(0.05, 0.10, 0.15, 0.20, 0.25), noise=0.0, seeds=(0,)),
          "noise": dict(dampings=(0.05, 0.10, 0.15, 0.20, 0.25), noise=SENSOR_NOISE, seeds=(1, 2, 3))}


def verify(candidate, check):
    """Is the oscillator at rest by the deadline, in every case of the
    check?  Returns (passed, the worst settling time, the largest mean effort across cases)."""
    case = CHECKS[check]
    worst, effort = 0.0, 0.0
    for damping in case["dampings"]:
        for seed in case["seeds"]:
            radius, used = simulate(candidate, damping, case["noise"], seed)
            worst, effort = max(worst, settling_time(radius)), max(effort, used.mean())
    return bool(worst <= DEADLINE + 1e-9), float(worst), float(effort)


# ---------------------------------------------------------------- the designers (tools)
def linear_model(damping=DAMPING):
    """s' = A s + B f for s = (x, v): the step of oscillator.py."""
    return (np.array([[1 - DT**2, DT * (1 - damping * DT)], [-DT, 1 - damping * DT]]),
            np.array([DT**2, DT]))


def stationary(gain):
    return np.tile(np.asarray(gain, float), (HORIZON, 1))


def design_lqr(weight=0.02):
    """Agent 2: the regulator for the cost dt (x^2 + 0.1 v^2 + weight f^2);
    weight = 0.02 is the reward of the course."""
    A, B = linear_model()
    P = np.zeros((2, 2))
    for _ in range(400):
        M = DT * np.diag([1.0, 0.1]) + P
        K = (B @ M @ A) / (weight * DT + B @ M @ B)
        P = A.T @ M @ A - np.outer(K, B @ M @ A)
    return Candidate("regulator for the reward of the course", stationary(K))


def learn_policy(weight=0.02, iterations=400, batch=256, rate=0.05, sigma=0.3, seed=0):
    """Agent 1: a policy gradient (REINFORCE with a baseline, week 3) for a
    Gaussian policy with the mean -k1 x - k2 v, on the simulator."""
    rng = np.random.default_rng(seed)
    k, m, s, mean = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)
    for it in range(1, iterations + 1):
        x, v = rng.uniform(-1.5, 1.5, batch), rng.uniform(-1.0, 1.0, batch)
        rewards, score = np.zeros((HORIZON, batch)), np.zeros((HORIZON, batch, 2))
        for t in range(HORIZON):
            push = sigma * rng.standard_normal(batch)
            score[t, :, 0], score[t, :, 1] = -push * x / sigma**2, -push * v / sigma**2
            f = np.clip(-k[0] * x - k[1] * v + push, -LIMIT, LIMIT)
            v = v + DT * (-x - DAMPING * v + f)
            x = x + DT * v
            rewards[t] = -DT * (x**2 + 0.1 * v**2 + weight * f**2)
        to_go = np.cumsum(rewards[::-1], axis=0)[::-1]
        advantage = to_go - to_go.mean(axis=1, keepdims=True)
        gradient = (score * (advantage / advantage.std())[:, :, None]).mean(axis=(0, 1))
        m, s = 0.9 * m + 0.1 * gradient, 0.999 * s + 0.001 * gradient**2           # Adam
        k = k + rate * (m / (1 - 0.9**it)) / (np.sqrt(s / (1 - 0.999**it)) + 1e-8)
        if it > iterations // 2:
            mean += k / (iterations - iterations // 2)                              # average the second half
    return Candidate("policy gradient on the reward of the course", stationary(mean), uses="simulator",
                     episodes=iterations * batch)


def first_gain(A, B, steps):
    """The gain of the first force of the plan with the least effort which
    brings s to rest in `steps` decisions (according to the model)."""
    if steps < 2:
        raise ValueError("the two-state reachability matrix needs at least two steps")
    reach = np.array([np.linalg.matrix_power(A, steps - 1 - t) @ B for t in range(steps)]).T
    return (reach.T @ np.linalg.solve(reach @ reach.T, np.linalg.matrix_power(A, steps)))[0]


def plan_open_loop(starts=BANK):
    """The forces of least effort which bring every start to exactly zero at the
    deadline, computed once from the model and then played back."""
    A, B = linear_model()
    steps = int(round(DEADLINE / DT))
    reach = np.array([np.linalg.matrix_power(A, steps - 1 - t) @ B for t in range(steps)]).T
    forces = -(reach.T @ np.linalg.solve(reach @ reach.T, np.linalg.matrix_power(A, steps) @ starts.T))
    return Candidate("plan of least effort, played back", plan=np.vstack([forces, np.zeros((HORIZON - steps, len(starts)))]))


def replan(arrive=DEADLINE, shortest=2):
    """The same plan, computed again from the measured state at every
    decision (model-predictive control).  It never plans over fewer than
    `shortest` decisions, which bounds its gains."""
    A, B = linear_model()
    last = int(round(arrive / DT))
    gains = np.array([first_gain(A, B, max(last - t, shortest)) for t in range(HORIZON)])
    name = "replanning at every decision" if shortest == 2 else \
        f"replanning, arrival at {arrive:.1f}, horizon at least {shortest}"
    return Candidate(name, gains)


def tune_feedback(dampings=(DAMPING,), grid=np.linspace(0.0, 3.0, 61)):
    """Fixed gains with the least effort which meet the deadline for the
    given dampings: a search over a grid, on the simulator."""
    k1, k2 = [g.ravel() for g in np.meshgrid(grid, grid, indexing="ij")]
    ok, effort = np.ones(len(k1), bool), np.zeros(len(k1))
    for damping in dampings:
        x, v = np.tile(BANK[:, 0], (len(k1), 1)), np.tile(BANK[:, 1], (len(k1), 1))
        used, late = np.zeros(x.shape), np.zeros(len(k1))
        for t in range(HORIZON):
            f = np.clip(-k1[:, None] * x - k2[:, None] * v, -LIMIT, LIMIT)
            v = v + DT * (-x - damping * v + f)
            x = x + DT * v
            used += DT * f**2
            if DT * (t + 1) >= DEADLINE - 1e-9:
                late = np.maximum(late, np.hypot(x, v).max(axis=1))
        ok &= late <= TOLERANCE
        effort = np.maximum(effort, used.mean(axis=1))
    if not ok.any():
        raise ValueError("no gain on this grid meets the deadline")
    best = np.where(ok, effort, np.inf).argmin()
    name = "fixed gains tuned at the nominal damping" if len(dampings) == 1 else "fixed gains tuned over the range"
    return Candidate(name, stationary([k1[best], k2[best]]), uses="simulator", tuned_on=tuple(dampings),
                     episodes=len(k1) * len(BANK) * len(dampings))


def tune_guard(arrivals=np.arange(5.0, 2.9, -0.2), shortest=(6, 8, 10, 12, 15), seeds=(101, 102)):
    """Replanning with the least effort which keeps a margin of one
    decision under noise, for the ends and the middle of the range.  The
    seeds of the noise are not those of the verifier."""
    best, cost, episodes = None, np.inf, 0
    for arrive in arrivals:
        for n in shortest:
            candidate = replan(arrive, n)
            worst = 0.0
            for damping in (RANGE[0], DAMPING, RANGE[1]):
                for seed in seeds:
                    worst = max(worst, settling_time(simulate(candidate, damping, SENSOR_NOISE, seed)[0]))
                    episodes += len(BANK)
            effort = simulate(candidate)[1].mean()
            episodes += len(BANK)  # nominal effort is also simulated
            if worst <= DEADLINE - DT + 1e-9 and effort < cost:
                best, cost = candidate, effort
    if best is None:
        raise ValueError("no replanning candidate meets the requested margin")
    best.uses, best.tuned_on, best.episodes = "model and simulator", (RANGE[0], DAMPING, RANGE[1]), episodes
    return best


TOOLS = {"learn": learn_policy, "regulator": design_lqr, "plan": plan_open_loop, "replan": replan,
         "feedback": tune_feedback, "robust feedback": lambda: tune_feedback((RANGE[0], DAMPING, RANGE[1])),
         "guard": tune_guard}


# ---------------------------------------------------------------- agent 3
def diagnose(candidate, benchmark):
    """What is wrong with a verified candidate, in one of a few words."""
    passed = {check: verdict[0] for check, verdict in candidate.verdicts.items()}
    if not passed["nominal"]:
        return "misses the deadline"
    if not passed["damping"]:
        return "no feedback" if candidate.plan is not None else "tuned at one damping"
    if benchmark is None:
        return "benchmark unknown"
    if not passed["noise"]:
        return "amplifies noise" if np.abs(candidate.gains).max() > 10 else "no margin"
    return "wasteful" if candidate.verdicts["nominal"][2] > 1.15 * benchmark else "accept"


REMEDY = {"start": "learn",                         # begin with what the course has: the reward and its two solvers
          "benchmark unknown": "plan",                  # compute the exact-arrival benchmark
          "no feedback": "feedback",                # act on what is measured
          "tuned at one damping": "robust feedback",
          "no margin": "replan",                    # combine the plan with feedback
          "wasteful": "replan",
          "amplifies noise": "guard"}               # bound the gains


class Scientist:
    """Agent 3: design, verify, diagnose, choose a remedy, and stop for a
    reason."""

    def __init__(self, budget=12):
        self.record, self.log, self.budget = [], [], budget
        self.benchmark, self.calls = None, 0

    def next_step(self):
        """The policy: which tool to call next, or None to stop."""
        if self.calls >= self.budget:
            return None
        if not self.record:
            return REMEDY["start"]
        if len(self.record) == 1:
            return "regulator"                      # the same objective by an independent route
        finding = diagnose(self.record[-1], self.benchmark)
        if finding == "accept":
            return None
        return REMEDY[finding]

    def run(self):
        while (tool := self.next_step()) is not None:
            candidate = TOOLS[tool]()
            self.calls += 1
            for check in CHECKS:                    # the verifier decides, not the designer
                candidate.verdicts[check] = verify(candidate, check)
            if candidate.plan is not None and candidate.verdicts["nominal"][0]:
                self.benchmark = candidate.verdicts["nominal"][2]        # exact arrival under nominal dynamics
            self.record.append(candidate)
            self.log.append((tool, candidate.name, diagnose(candidate, self.benchmark)))
        return self

    def best(self):
        accepted = [c for c in self.record if all(v[0] for v in c.verdicts.values())]
        return min(accepted, key=lambda c: c.verdicts["nominal"][2]) if accepted else None

    def report(self):
        """The record as text: every candidate, every check, the diagnosis."""
        lines = ["   candidate                                            effort  nominal   damping   noise     diagnosis"]
        for number, ((tool, name, finding), c) in enumerate(zip(self.log, self.record), 1):
            marks = "  ".join(f"{'pass' if c.verdicts[k][0] else 'FAIL'} {c.verdicts[k][1]:3.1f}" for k in CHECKS)
            lines.append(f"{number:2d} {name:52s} {c.verdicts['nominal'][2]:5.3f}   {marks}  {finding}")
        chosen = self.best()
        if chosen is None:
            return lines + ["No candidate passed every check."]
        if self.benchmark is None:
            return lines + [f"Best passing candidate so far: {chosen.name}. No benchmark computed."]
        lines.append(f"Recommended: {chosen.name} (effort {chosen.verdicts['nominal'][2]:.3f}, "
                     f"{chosen.verdicts['nominal'][2] / self.benchmark:.2f} times the exact-arrival benchmark {self.benchmark:.3f}; "
                     f"at most {max(v[2] for v in chosen.verdicts.values()):.3f} mean effort over tested cases)")
        lines.append(f"Assumptions which were tested: damping in {RANGE}, sensor noise {SENSOR_NOISE}.  "
                     f"Not tested: delays, a force limit other than {LIMIT}, other starts.")
        return lines


if __name__ == "__main__":
    print("The instruction in numbers: radius at most", TOLERANCE, "from time", DEADLINE, "through the simulated horizon, for 256 starts, |f| <=", LIMIT)
    plan = plan_open_loop()
    scaled = Candidate("96 percent of the plan", plan=0.96 * plan.plan)
    radius, effort = simulate(scaled)
    print(f"Scaled plan at nominal damping: effort {effort.mean():.5f}, "
          f"largest radius from the deadline {radius[int(round(DEADLINE / DT))-1:].max():.5f}")
    one, two = learn_policy(), design_lqr()
    for agent, c in (("Agent 1", one), ("Agent 2", two)):
        radius, effort = simulate(c)
        passed = sum(verify(c, check)[0] for check in CHECKS)
        print(f"{agent}: {c.name}: gains {c.gains[0].round(2)}, at rest after {settling_time(radius):.1f}, "
              f"effort {effort.mean():.3f}, checks passed {passed} of 3, episodes used {c.episodes}")
    print("Agent 3:")
    scientist = Scientist().run()
    print("\n".join("  " + line for line in scientist.report()))
    print(f"  {scientist.calls} designs, {3 * scientist.calls} verifications, "
          f"{sum(c.episodes for c in scientist.record)} simulated episodes in the designs")
    chosen = scientist.best()
    print("Effort of the recommended controller against the damping: "
          + ", ".join(f"{b}: {simulate(chosen, b)[1].mean():.3f}" for b in (0.05, 0.10, 0.15, 0.20, 0.25)))
    print("The largest gains: replanning at every decision", np.abs(replan().gains).max().round(1),
          "; recommended", np.abs(chosen.gains).max().round(1))
    noisy = simulate(replan(), noise=0.005, seed=1)
    print(f"Replanning at every decision with sensor noise 0.005: effort {noisy[1].mean():.2f}, "
          f"radius at the deadline up to {noisy[0][49:].max():.2f}")
