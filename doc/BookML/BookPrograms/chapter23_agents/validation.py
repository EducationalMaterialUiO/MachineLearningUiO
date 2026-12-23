"""Plausible output is not validation: a ladder of tests for generated code (week 13).

The task: simulate a driven two-level system,

    H = (Delta/2) sigma_z + (Omega/2) sigma_x,     hbar = 1,

starting in |0>, and return the state after a pulse of duration T.  This is
the kind of function one asks a coding assistant to write.  Next to a
correct implementation there are eight implementations with an error of the
kind which occurs in practice: a factor of two, a unit, a sign, swapped
arguments, a wrong initial state, a crude integrator.

Every implementation is run through a ladder of tests, from "the plot looks
reasonable" to analytical solutions and an independent solver.  The table
shows which test catches which error, and what each error would have cost:
the fidelity of the pi pulse which the faulty code recommends, on the true
system.

Run:  python validation.py     (prints the numbers quoted on the slides)
"""
import numpy as np

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
KET_0 = np.array([1, 0], dtype=complex)
KET_1 = np.array([0, 1], dtype=complex)


def hamiltonian(delta, omega):
    """H = (delta/2) sigma_z + (omega/2) sigma_x; hbar = 1."""
    return 0.5 * delta * SIGMA_Z + 0.5 * omega * SIGMA_X


def propagate(H, duration, psi0=KET_0, sign=-1.0):
    """exp(sign * i H T) psi0 for a constant Hermitian H."""
    energies, vectors = np.linalg.eigh(H)
    return vectors @ (np.exp(sign * 1j * energies * duration) * (vectors.conj().T @ psi0))


def correct(delta, omega, duration):
    return propagate(hamiltonian(delta, omega), duration)


# ---- eight implementations with one error each
def factor_two(delta, omega, duration):
    """H = (delta/2) sigma_z + omega sigma_x: the 1/2 of the drive is missing."""
    return propagate(0.5 * delta * SIGMA_Z + omega * SIGMA_X, duration)


def frequency_in_hertz(delta, omega, duration):
    """omega and delta taken as frequencies and multiplied by 2 pi."""
    return propagate(hamiltonian(2 * np.pi * delta, 2 * np.pi * omega), duration)


def detuning_ignored(delta, omega, duration):
    return propagate(hamiltonian(0.0, omega), duration)


def detuning_doubled(delta, omega, duration):
    """H = delta sigma_z + (omega/2) sigma_x."""
    return propagate(delta * SIGMA_Z + 0.5 * omega * SIGMA_X, duration)


def arguments_swapped(delta, omega, duration):
    return propagate(hamiltonian(omega, delta), duration)


def wrong_start(delta, omega, duration):
    """The state vector is ordered (|1>, |0>): the system starts in |1>."""
    return propagate(hamiltonian(delta, omega), duration, psi0=KET_1)


def euler_steps(delta, omega, duration, steps=2000):
    """2000 explicit Euler steps of the Schroedinger equation."""
    psi, H = KET_0.copy(), hamiltonian(delta, omega)
    for _ in range(steps):
        psi = psi - 1j * (duration / steps) * (H @ psi)
    return psi


def sign_of_time(delta, omega, duration):
    """exp(+i H T) in place of exp(-i H T)."""
    return propagate(hamiltonian(delta, omega), duration, sign=+1.0)


CANDIDATES = {"correct": correct, "factor of two in the drive": factor_two,
              "frequencies in hertz": frequency_in_hertz, "detuning ignored": detuning_ignored,
              "detuning doubled": detuning_doubled, "arguments swapped": arguments_swapped,
              "starts in the wrong state": wrong_start, "Euler integrator": euler_steps,
              "sign of the time evolution": sign_of_time}


def population(f, delta, omega, duration):
    return abs(f(delta, omega, duration)[1])**2


# ---- the ladder of tests: each returns True if the implementation passes
def test_plausible(f):
    """What a look at the plot checks: at resonance the population is a
    smooth oscillation between 0 and 1 (within 3%)."""
    p = np.array([population(f, 0.0, 1.0, t) for t in np.linspace(0, 12, 241)])
    return bool(np.all(np.isfinite(p)) and p.min() > -0.03 and p.max() < 1.03 and p.max() - p.min() > 0.9
                and np.abs(np.diff(p)).max() < 0.2)


def test_zero_duration(f):
    return bool(np.allclose(f(0.3, 1.2, 0.0), KET_0, rtol=0.0, atol=1e-8))


def test_norm(f):
    return bool(all(abs(np.linalg.norm(f(d, w, t)) - 1) < 1e-8
                    for d, w, t in ((0.4, 1.0, 2.0), (-1.3, 0.7, 9.0), (0.0, 2.0, 30.0))))


def test_resonant(f):
    """P1(T) = sin^2(Omega T / 2) at Delta = 0."""
    return bool(all(abs(population(f, 0.0, w, t) - np.sin(w * t / 2)**2) < 1e-6
                    for w in (0.7, 1.0, 2.3) for t in np.linspace(0.1, 9, 12)))


def test_detuned(f):
    """The Rabi formula: P1 = (Omega/W)^2 sin^2(W T / 2), W^2 = Omega^2 + Delta^2."""
    ok = True
    for d, w in ((0.5, 1.0), (-1.2, 0.8), (2.0, 1.5)):
        W = np.hypot(d, w)
        ok &= all(abs(population(f, d, w, t) - (w / W)**2 * np.sin(W * t / 2)**2) < 1e-6
                  for t in np.linspace(0.1, 9, 12))
    return bool(ok)


def test_phase(f):
    """An observable which sees the sign of the evolution: <sigma_y> at
    resonance is -sin(Omega T)."""
    sigma_y = np.array([[0, -1j], [1j, 0]])
    ok = True
    for t in (0.4, 1.1, 2.6):
        psi = f(0.0, 1.0, t)
        ok &= abs((psi.conj() @ sigma_y @ psi).real + np.sin(t)) < 1e-6
    return bool(ok)


def reference_solver(delta, omega, duration, steps=4000):
    """An independent solver: fourth-order Runge-Kutta, written separately."""
    if steps < 1:
        raise ValueError("RK4 needs at least one step")
    # Build the equations from the specification, without hamiltonian()
    # or the shared initial-state constant used by the candidates.
    psi, h = np.array([1.0, 0.0], complex), duration / steps

    def rhs(v):
        return -0.5j * np.array([delta * v[0] + omega * v[1],
                                 omega * v[0] - delta * v[1]])

    for _ in range(steps):
        k1 = rhs(psi); k2 = rhs(psi + 0.5 * h * k1); k3 = rhs(psi + 0.5 * h * k2); k4 = rhs(psi + h * k3)
        psi = psi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return psi


def test_independent(f):
    """Agreement of the state with the independent solver at parameters
    which no formula in the tests above uses."""
    return bool(all(np.allclose(f(d, w, t), reference_solver(d, w, t), rtol=0.0, atol=1e-6)
                    for d, w, t in ((0.37, 1.21, 3.3), (-0.9, 0.55, 7.1))))


TESTS = {"plausible plot": test_plausible, "zero duration": test_zero_duration, "norm": test_norm,
         "resonant formula": test_resonant, "detuned formula": test_detuned,
         "phase observable": test_phase, "independent solver": test_independent}


def recommended_pulse(f, omega=1.0):
    """The duration of the first maximum of P1 at resonance according to
    the implementation f, and the population which a pulse of that duration
    produces on the true system.  (nan, nan) if f shows no maximum."""
    grid = np.linspace(0.0, 8.0, 801)
    p = np.array([population(f, 0.0, omega, t) for t in grid])
    peaks = np.flatnonzero((p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > 0.5)) + 1
    if len(peaks) == 0:
        return np.nan, np.nan
    i = peaks[0]                                         # refine with a parabola through three points
    best = grid[i] + 0.5 * (grid[1] - grid[0]) * (p[i - 1] - p[i + 1]) / (p[i - 1] - 2 * p[i] + p[i + 1])
    return float(best), float(np.sin(omega * best / 2)**2)


def ladder():
    """The table: for every implementation, which tests it passes."""
    return {name: [test(f) for test in TESTS.values()] for name, f in CANDIDATES.items()}


if __name__ == "__main__":
    table = ladder()
    print("Passes (+) and failures (-) for the tests: " + ", ".join(TESTS))
    for name, row in table.items():
        duration, achieved = recommended_pulse(CANDIDATES[name])
        print(f"  {name:28s} " + " ".join("+" if ok else "-" for ok in row)
              + f"   pi pulse at T = {duration:5.3f}, true P1 = {achieved:.3f}")
    wrong = [name for name in table if name != "correct"]
    print(f"Of {len(wrong)} faulty implementations, each test rejects: "
          + ", ".join(f"{t} {sum(not table[n][i] for n in wrong)}" for i, t in enumerate(TESTS)))
    survivors = [n for n in wrong if all(table[n][:5])]
    print("Faulty implementations which pass the first five tests:", survivors)
    print("  and all seven:", [n for n in wrong if all(table[n])])
