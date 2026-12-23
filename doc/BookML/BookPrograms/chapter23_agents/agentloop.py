"""An agent loop with tools, memory and a stopping rule (week 11).

The task, in words: "Report the length of a pi pulse for this qubit, to 2%."
The qubit has a Rabi frequency Omega which the agent does not know; a pulse
of length tau excites it with probability sin^2(Omega tau / 2), and the
answer is tau_pi = pi / Omega.

The environment is a small laboratory with three tools.  Every tool has a
schema (names, units and valid ranges of its arguments); a call which
violates it returns an error and does nothing, and every call is logged.

    lookup(key)           the data sheet: a nominal Omega and its stated
                          uncertainty (free; possibly out of date)
    measure(tau, shots)   single-shot measurements (cost: the shots)
    answer(tau_pi)        ends the episode

Three controllers stand for three ways of building a system around the same
tools.  None of them is a language model: the policy is a few lines of
Python, so that the loop itself can be seen.  In an agent built on a
language model the policy is the model; the loop is the same.

    from_document    look it up, answer
    fixed_pipeline   look it up, run a fixed sweep, fit, answer
    closed_loop      look it up, then repeat: think (posterior from the
                     memory), stop if sure enough, otherwise choose the
                     next measurement

Run:  python agentloop.py     (prints the numbers quoted on the slides)
"""
import numpy as np

SCHEMA = {"lookup": {"key": ("rabi_frequency",)},
          "measure": {"tau": (0.01, 40.0), "shots": (1, 100)},       # valid ranges, ends included
          "answer": {"tau_pi": (0.01, 40.0)}}
DATASHEET = (2.0, 0.1)                                               # nominal Omega, stated uncertainty
TOLERANCE = 0.02
OMEGA_GRID = np.linspace(1.0, 4.0, 3001)


class Lab:
    """The environment: a qubit, a data sheet, and a log of all calls."""

    def __init__(self, omega, seed=0):
        self.omega, self.rng = omega, np.random.default_rng(seed)
        self.log, self.shots, self.done, self.success = [], 0, False, False

    def call(self, name, **arguments):
        """Validate against the schema, execute, log, return an observation."""
        observation = self._execute(name, arguments)
        self.log.append((name, arguments, observation))
        return observation

    def _execute(self, name, arguments):
        if self.done:
            return {"error": "episode already closed"}
        if not isinstance(name, str) or name not in SCHEMA or set(arguments) != set(SCHEMA[name]):
            return {"error": f"unknown tool or arguments: {name}{tuple(arguments)}"}
        for key, allowed in SCHEMA[name].items():
            value = arguments[key]
            if isinstance(allowed[0], str):
                if not isinstance(value, str) or value not in allowed:
                    return {"error": f"{key} must be one of {allowed}"}
            elif isinstance(value, (bool, np.bool_)) or not isinstance(
                    value, (int, float, np.integer, np.floating)):
                return {"error": f"{key} must be a number"}
            elif key == "shots" and not isinstance(value, (int, np.integer)):
                return {"error": "shots must be an integer"}
            elif not allowed[0] <= value <= allowed[1]:
                return {"error": f"{key} must lie in [{allowed[0]}, {allowed[1]}]"}
        if name == "lookup":
            return {"value": DATASHEET[0], "uncertainty": DATASHEET[1]}
        if name == "measure":
            tau, shots = arguments["tau"], int(arguments["shots"])
            self.shots += shots
            return {"excited": int(self.rng.binomial(shots, np.sin(self.omega * tau / 2)**2)), "shots": shots}
        self.done = True
        self.success = abs(arguments["tau_pi"] - np.pi / self.omega) < TOLERANCE * np.pi / self.omega
        return {"accepted": True}


def posterior(memory, prior=None, trust=1.0):
    """The 'thinking' step: mean and standard deviation of Omega given the
    measurements in the memory and, if given, the data sheet as a Gaussian
    prior whose width is the stated uncertainty divided by `trust`."""
    log_p = np.zeros_like(OMEGA_GRID)
    if prior is not None and trust > 0:
        log_p -= 0.5 * ((OMEGA_GRID - prior["value"]) * trust / prior["uncertainty"])**2
    for tau, shots, excited in memory:
        p = np.clip(np.sin(OMEGA_GRID * tau / 2)**2, 1e-9, 1 - 1e-9)
        log_p += excited * np.log(p) + (shots - excited) * np.log(1 - p)
    p = np.exp(log_p - log_p.max())
    p /= p.sum()
    mean = float(p @ OMEGA_GRID)
    return mean, float(np.sqrt(p @ (OMEGA_GRID - mean)**2))


def from_document(lab, trace=None):
    sheet = lab.call("lookup", key="rabi_frequency")
    lab.call("answer", tau_pi=np.pi / sheet["value"])


def fixed_pipeline(lab, trace=None, shots=30):
    """A sweep designed for the nominal frequency, then one fit."""
    lab.call("lookup", key="rabi_frequency")
    memory = []
    for tau in np.arange(1, 11) * 0.4:
        result = lab.call("measure", tau=float(tau), shots=shots)
        memory.append((tau, shots, result["excited"]))
    lab.call("answer", tau_pi=np.pi / posterior(memory)[0])


def closed_loop(lab, trace=None, trust=1.0, shots=20, max_calls=40):
    """Stop at the uncertainty threshold or after max_calls measurement
    attempts, including refused requests. Lookup and answer are separate."""
    if not isinstance(max_calls, (int, np.integer)) or max_calls < 0:
        raise ValueError("max_calls must be a nonnegative integer")
    if not np.isfinite(trust) or trust < 0:
        raise ValueError("trust must be finite and nonnegative")
    sheet = lab.call("lookup", key="rabi_frequency")
    memory, scale = [], 1.0
    for _ in range(max_calls):
        mean, std = posterior(memory, sheet, trust)                  # think
        if trace is not None:
            trace.append(f"thought: Omega = {mean:.3f} +- {std:.3f}")
        if std / mean < TOLERANCE / 3:                               # sure enough: stop
            break
        tau = scale / std                                            # act: longer pulses as std shrinks
        result = lab.call("measure", tau=tau, shots=shots)
        if trace is not None:
            trace.append(f"action:  measure(tau={tau:.2f}, shots={shots}) -> "
                         + ("refused" if "error" in result else f"{result['excited']} excited"))
        if "error" in result:
            if tau <= SCHEMA["measure"]["tau"][1]:
                raise ValueError(result["error"])
            scale *= 0.5
            continue
        memory.append((tau, shots, result["excited"]))
    # At the budget boundary, the last observation still counts.
    mean, _ = posterior(memory, sheet, trust)
    lab.call("answer", tau_pi=np.pi / mean)
    if trace is not None:
        trace.append(f"action:  answer(tau_pi={np.pi / mean:.4f}) -> {'right' if lab.success else 'wrong'}")


def run_many(controller, center, spread=0.1, devices=400, seed=0, **kwargs):
    """Many devices with Omega ~ N(center, spread^2).  Returns the share of
    right answers and the mean numbers of shots, of tool calls, and of
    calls which the schema refused."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(devices):
        lab = Lab(rng.normal(center, spread), seed=1000 + d)
        controller(lab, **kwargs)
        rows.append((lab.success, lab.shots, len(lab.log), sum("error" in entry[2] for entry in lab.log)))
    return tuple(np.mean(rows, axis=0))


CONTROLLERS = (("from the document", from_document, {}),
               ("fixed pipeline", fixed_pipeline, {}),
               ("closed loop, trusts the data sheet", closed_loop, dict(trust=1.0)),
               ("closed loop, data sheet as a hint", closed_loop, dict(trust=0.2)),
               ("closed loop, uniform prior", closed_loop, dict(trust=0.0)))


if __name__ == "__main__":
    lab, trace = Lab(2.13, seed=1), []
    closed_loop(lab, trace)
    print(f"One episode of the closed loop (true Omega 2.13, tau_pi {np.pi / 2.13:.4f}):")
    for line in trace:
        print("  ", line)
    print(f"   {len(lab.log)} tool calls, {lab.shots} shots")
    for label, center in (("The data sheet is right: Omega ~ N(2.0, 0.1^2)", 2.0),
                          ("The data sheet is out of date: Omega ~ N(2.5, 0.1^2)", 2.5)):
        print(label + " (400 devices): right answers, shots, tool calls, refused calls")
        for name, controller, kwargs in CONTROLLERS:
            s, n, c, refused = run_many(controller, center, **kwargs)
            print(f"  {name:36s} {100 * s:5.1f}%   {n:6.1f}   {c:5.1f}   {refused:.2f}")
