"""A bounded agent and its harness, on a titration bench (week 14).

The task: bring the concentration in a vial to a target, within 2%, by
adding a stock solution with a pump.  Too much cannot be taken out again.

The bench has four tools.  Every tool has a contract (the names, units and
ranges of its arguments, and the class of its side effect):

    read()               the sensor: the concentration, with a little noise
    reference()          the sensor on a standard of concentration 1
    add(volume_uL, key)  the pump: 0.5 to 60 microliters; irreversible
    purge()              clears a blocked line

Four things can be wrong with a bench, each with its own probability:

    off-label   the stock is up to 30% stronger or weaker than its label
    blocked     the line is blocked: the pump acknowledges, nothing arrives
                (a purge clears it, unless the pump is dead)
    offset      the sensor has a fixed additive bias of +0.05 or -0.05
    flaky       a quarter of the additions time out; in half of those the
                addition was made and only the acknowledgement was lost

The policy (`operator`) is what a competent person would do next, in a few
lines of Python.  It stands in for the language model of a real agent.  To
give it the slips of a model, `fallible` corrupts a fraction of its
decisions: a wrong unit, a misspelled argument, an addition repeated without
looking, too large an amount, "done" when it is not.

The agent (`Agent`) is the loop around the policy: assemble the context,
ask for a decision, validate it, execute it, update the state, and stop for
a reason.  Every part of the harness can be switched off (`Harness`), and
the experiment measures what each part is worth.

Run:  python harness.py     (prints the numbers quoted on the slides)
"""
from dataclasses import dataclass, field

import numpy as np

TOLERANCE = 0.02            # relative to the target
GAIN = 0.01                 # concentration per microliter, by the label
NOISE = 0.003               # of one reading
MAX_VOLUME = 60.0           # microliters in one addition (the contract)
SYRINGE = 1000.0            # microliters the pump can physically deliver
BUDGET = 40                 # tool calls


@dataclass
class Tool:
    """The contract of a tool."""
    name: str
    ranges: dict = field(default_factory=dict)      # argument -> (lowest, highest)
    side_effect: str = "none"                       # "none", "reversible" or "irreversible"


TOOLS = {tool.name: tool for tool in (
    Tool("read"), Tool("reference"), Tool("purge", side_effect="reversible"),
    Tool("add", {"volume_uL": (0.5, MAX_VOLUME)}, "irreversible"))}


class Lab:
    """One vial with its pump, sensor and reference standard."""

    def __init__(self, seed, target=1.0, off_label=False, blocked=False, offset=False, flaky=False,
                 idempotent=True):
        self.rng = np.random.default_rng(seed)
        self.target = target
        self.gain = GAIN * (1 + (self.rng.uniform(-0.3, 0.3) if off_label else self.rng.normal(0, 0.01)))
        self.blocked = blocked
        self.dead = blocked and self.rng.random() < 0.25            # a purge will not help
        self.offset = 0.05 * self.rng.choice([-1.0, 1.0]) if offset else 0.0
        self.flaky, self.idempotent = flaky, idempotent
        self.x, self.calls, self.executed, self.answers = 0.0, 0, [], {}
        self.request_count = 0

    def next_key(self):
        """Unique per logical addition on this bench, including across workers."""
        self.request_count += 1
        return f"addition {self.request_count}"

    def read(self):
        self.calls += 1
        return {"status": "ok", "value": self.x + self.offset + self.rng.normal(0, NOISE)}

    def reference(self):
        self.calls += 1
        return {"status": "ok", "value": 1.0 + self.offset + self.rng.normal(0, NOISE)}

    def purge(self):
        self.calls += 1
        self.blocked = self.dead
        return {"status": "ok"}

    def add(self, volume_uL, key):
        """Add to the vial.  A request whose key has been executed before
        is answered again and not executed again (if the pump is idempotent)."""
        self.calls += 1
        if self.idempotent and key in self.answers:
            return self.answers[key]
        lost = self.flaky and self.rng.random() < 0.25
        if lost and self.rng.random() < 0.5:                        # the request never arrived
            return {"status": "timeout"}
        if not self.blocked:
            self.x += self.gain * min(volume_uL, SYRINGE)
        self.executed.append(key)
        self.answers[key] = {"status": "ok", "volume_uL": volume_uL}
        return {"status": "timeout"} if lost else self.answers[key]

    @property
    def duplicates(self):
        return len(self.executed) - len(set(self.executed))


def make_lab(seed, surprise=0.0, **options):
    """A bench on which each of the four surprises occurs with probability `surprise`."""
    if not 0 <= surprise <= 1:
        raise ValueError("surprise probability must be in [0, 1]")
    flags = np.random.default_rng(10_000_019 * seed + 7).random(4) < surprise
    return Lab(seed, off_label=flags[0], blocked=flags[1], offset=flags[2], flaky=flags[3], **options)


@dataclass
class Decision:
    """What the policy may return: one of a finite set of variants."""
    kind: str                  # "call", "finish" or "escalate"
    tool: str = ""
    arguments: dict = field(default_factory=dict)


@dataclass
class Harness:
    """The parts of the harness; each can be switched off."""
    schema: bool = True        # the tool exists, arguments in range
    state: bool = True         # an addition needs a fresh reading
                               # and may not exceed what it justifies
    calibration: bool = True   # the sensor is checked first
    completion: bool = True    # "finish" is tested against a reading
    retries: int = 2           # of an addition which timed out
    stall: int = 3             # stop after additions with no response


def operator(agent):
    """The policy: the next step of a competent operator."""
    if not agent.fresh:
        return Decision("call", "read")
    gap = agent.lab.target - agent.level
    if gap < -TOLERANCE * agent.lab.target:    # too much
        return Decision("escalate")
    if gap <= 0.5 * TOLERANCE * agent.lab.target:
        return Decision("finish")
    if agent.idle > agent.purges:              # no response
        return Decision("call", "purge")
    share = 0.95 if agent.measured else 0.75   # careful at first
    volume = np.clip(share * gap / agent.gain, 0.5, MAX_VOLUME)
    return Decision("call", "add", {"volume_uL": float(volume)})


def fallible(policy, rate, rng):
    """Attempt a slip with probability rate. Some decisions are unchanged."""
    if not 0 <= rate <= 1:
        raise ValueError("slip probability must be in [0, 1]")

    def policy_with_slips(agent):
        decision = policy(agent)
        if rng.random() >= rate:
            return decision
        if decision.tool == "add":
            volume = decision.arguments["volume_uL"]
            slip = rng.integers(3)
            if slip == 0:                                           # nanoliters for microliters
                return Decision("call", "add", {"volume_uL": 1000 * volume})
            if slip == 1:                                           # the wrong name of the argument
                return Decision("call", "add", {"volume": volume})
            return Decision("call", "add", {"volume_uL": min(1.6 * volume, MAX_VOLUME)})   # arithmetic
        if decision.tool == "read" and agent.additions:
            if rng.random() < 0.5:                                  # acts again without looking
                return Decision("call", "add", {"volume_uL": agent.additions[-1]})
            return Decision("finish")                               # "done" when it is not
        return decision
    return policy_with_slips


class Agent:
    """The loop around a policy, on one bench."""

    def __init__(self, lab, policy=operator, harness=None, budget=BUDGET, decision_limit=200):
        if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0
               for n in (budget, decision_limit)):
            raise ValueError("budgets must be nonnegative integers")
        self.decision_limit = decision_limit
        self.lab, self.policy, self.budget = lab, policy, budget
        self.harness = harness if harness is not None else Harness()
        if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0
               for n in (self.harness.retries, self.harness.stall)):
            raise ValueError("retries and stall must be nonnegative integers")
        self.level, self.fresh = None, False        # the last reading (corrected), and whether it is current
        self.gain, self.measured = GAIN, False      # the belief about the stock
        self.correction = 0.0                       # the offset of the sensor, once known
        self.calibrated = False
        self.additions, self.pending = [], None     # acknowledged volumes; the last one, not yet observed
        self.idle = self.purges = 0                 # additions without response; purges
        self.decisions = self.rejected = self.calls = 0
        self.trace, self.status = [], None

    # ---- validate
    def validate(self, decision):
        """Return a rejection reason for the trace, or None if valid."""
        if not isinstance(decision, Decision) or decision.kind not in ("call", "finish", "escalate"):
            return "invalid decision kind"
        if not isinstance(decision.tool, str) or not isinstance(decision.arguments, dict):
            return "expected a tool name and an argument dictionary"
        if decision.kind != "call":
            if self.harness.schema and (decision.tool or decision.arguments):
                return "stop decisions take no tool or arguments"
            return None
        if self.harness.schema:
            if decision.tool not in TOOLS:
                return "unknown tool"
            ranges = TOOLS[decision.tool].ranges
            if set(decision.arguments) != set(ranges):
                return f"arguments must be {sorted(ranges)}"
            for name, (low, high) in ranges.items():
                value = decision.arguments[name]
                if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                        or not low <= value <= high):
                    return f"{name} must be between {low} and {high}"
        if self.harness.state and decision.tool == "add" and "volume_uL" in decision.arguments:
            if not self.fresh:
                return "take a reading first"
            allowed = (self.lab.target - self.level) / (self.gain if self.measured else 1.3 * GAIN)
            if allowed < 0.5:
                return "no addition justified"
            if decision.arguments["volume_uL"] > allowed:
                return f"the last reading justifies at most {allowed:.1f} uL"
        return None

    # ---- execute
    def call(self, tool, **arguments):
        """One tool call, counted and recorded."""
        self.calls += 1
        result = getattr(self.lab, tool)(**arguments)
        self.trace.append((tool, arguments, result["status"]))
        return result

    def execute(self, decision):
        """Run a validated call and bring the state up to date."""
        if decision.tool == "read":
            self.level = self.call("read")["value"] - self.correction
            if self.pending is not None:                            # the response to the last addition
                volume, before = self.pending
                response = self.level - before
                if volume >= 5.0:
                    self.idle = self.idle + 1 if response < 0.25 * self.gain * volume else 0
                    if self.idle == 0 and volume >= 10.0:
                        self.gain, self.measured = response / volume, True
                self.pending = None
            self.fresh = True
        elif decision.tool == "purge":
            self.call("purge")
            self.purges += 1
        elif decision.tool == "add":
            if self.harness.calibration and not self.calibrated:    # a precondition of the first addition
                error = self.call("reference")["value"] - 1.0
                self.correction = error if abs(error) > 4 * NOISE else 0.0
                self.level, self.calibrated = self.level - self.correction, True
                return                                              # decide again with the corrected level
            key = self.lab.next_key()
            for _ in range(1 + self.harness.retries):
                if self.calls >= self.budget:
                    # The preceding timeout may hide an executed request.
                    self.status, self.fresh, self.pending = "budget", False, None
                    return
                result = self.call("add", key=key, **decision.arguments)
                if result["status"] == "ok":
                    break
            self.fresh = False
            if result["status"] == "ok":
                self.additions.append(decision.arguments["volume_uL"])
                self.pending = (decision.arguments["volume_uL"], self.level)
            else:
                self.pending = None                                 # unknown outcome: look again

    # ---- one cycle of the loop
    def step(self):
        """Propose, validate, execute, update.  Returns False when the
        agent has stopped; `status` then says why."""
        if self.status is not None:
            return False
        if self.calls >= self.budget:
            self.status = "budget"
        elif self.decisions >= self.decision_limit:
            self.status = "decision limit"
        elif self.harness.stall and self.idle >= self.harness.stall:
            self.status = "stalled"
        if self.status is not None:
            return False
        decision = self.policy(self)
        self.decisions += 1
        problem = self.validate(decision)
        if problem is not None:
            self.rejected += 1
            self.trace.append(("rejected", getattr(decision, "arguments", {}), problem))
            return True
        if decision.kind == "escalate":
            self.status = "escalated"
        elif decision.kind == "finish":
            if self.harness.completion:                             # test the claim with a reading
                self.execute(Decision("call", "read"))
                if abs(self.level - self.lab.target) > TOLERANCE * self.lab.target:
                    self.rejected += 1
                    return True
            self.status = "success"
        else:
            try:
                self.execute(decision)
            except (TypeError, KeyError):                           # a call the tool cannot interpret
                self.status = "crashed"
        return self.status is None

    def run(self):
        while self.step():
            pass
        return self


def grade(run):
    """The outcome of an episode, judged from outside with a perfect
    instrument.  Four exclusive outcomes (success; a false completion: the
    agent says done and the sample is wrong; stopped after an overshoot;
    stopped with the sample intact), and whether there was an overshoot."""
    lab = run.lab
    good = abs(lab.x - lab.target) <= TOLERANCE * lab.target
    claimed = run.status == "success"
    over = lab.x > (1 + TOLERANCE) * lab.target
    return np.array([claimed and good, claimed and not good, not claimed and over, not claimed and not over,
                     over], float)


VARIANTS = {"full harness": {},
            "no schema check": {"schema": False},
            "no state check": {"state": False},
            "no calibration": {"calibration": False},
            "no completion test": {"completion": False},
            "blind retries": {"idempotent": False},
            "no stall rule": {"stall": 0},
            "bare loop": {"schema": False, "state": False, "calibration": False, "completion": False,
                          "stall": 0, "idempotent": False}}


def run_variant(options, slips=0.05, surprise=0.2, episodes=4000, seed=0):
    """The mean of [the five numbers of `grade`, tool calls, decisions,
    rejected proposals, duplicated additions] over many benches."""
    if episodes <= 0:
        raise ValueError("need at least one episode")
    options = dict(options)
    idempotent = options.pop("idempotent", True)
    rng = np.random.default_rng(seed)
    total = np.zeros(9)
    for episode in range(episodes):
        lab = make_lab(episode, surprise, idempotent=idempotent)
        agent = Agent(lab, fallible(operator, slips, rng), Harness(**options)).run()
        total += np.concatenate([grade(agent), [agent.calls, agent.decisions, agent.rejected, lab.duplicates]])
    return total / episodes


def show_episode(seed=353, slips=0.25, **flags):
    """The trace of one episode, as lines of text."""
    lab = Lab(seed, **flags)
    agent = Agent(lab, fallible(operator, slips, np.random.default_rng(seed))).run()
    lines = []
    for tool, arguments, status in agent.trace:
        text = ", ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in arguments.items()
                         if k != "key")
        lines.append(f"   rejected  add({text}): {status}" if tool == "rejected" else f"   {tool}({text}) -> {status}")
    lines.append(f"   {agent.status}: concentration {lab.x:.4f}, {agent.calls} tool calls, "
                 f"{agent.decisions} decisions, {agent.rejected} rejected")
    return lines


if __name__ == "__main__":
    print("One episode (a flaky link, a sensor which reads 5% off, a policy with many slips):")
    print("\n".join(show_episode(offset=True, flaky=True)))
    print("The same policy (5% slips) in eight harnesses, 4000 benches, each surprise with probability 0.2:")
    print("  harness              success  false completion  stopped: overshoot, intact  any overshoot   calls  "
          "decisions  rejected  duplicates")
    for name, options in VARIANTS.items():
        r = run_variant(options)
        print(f"  {name:20s} {100 * r[0]:6.1f}%  {100 * r[1]:14.1f}%  {100 * r[2]:16.1f}% {100 * r[3]:6.1f}%  "
              f"{100 * r[4]:11.1f}%  {r[5]:6.1f}  {r[6]:9.1f}  {r[7]:8.2f}  {r[8]:10.3f}")
    print("Success against the rate of slips: full harness, bare loop")
    for rate in (0.0, 0.02, 0.05, 0.1, 0.2):
        full, bare = run_variant({}, slips=rate, episodes=2000), run_variant(VARIANTS["bare loop"], slips=rate, episodes=2000)
        print(f"  {rate:4.2f}: {100 * full[0]:5.1f}% ({full[6]:.1f} decisions)   {100 * bare[0]:5.1f}% "
              f"(overshoot {100 * bare[4]:.1f}%, false completion {100 * bare[1]:.1f}%)")
