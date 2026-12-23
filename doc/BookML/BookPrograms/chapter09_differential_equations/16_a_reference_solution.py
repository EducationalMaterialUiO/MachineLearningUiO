"""Chapter 9: listing 16, from the section on a reference solution.

Extracted from doc/BookML/chapter9.tex.
"""

import numpy as np
from scipy.linalg import solve_banded

L, a, b, V0 = 10.0, 4.0, 5.0, 20.0    # box, barrier; hbar = m = 1
x0, k0, sigma = 2.0, 5.0, 0.5         # the packet


def packet(x):
    wall = np.tanh(x / 0.5) * np.tanh((L - x) / 0.5)
    return wall * np.exp(-(x - x0)**2 / (4 * sigma**2)
                         + 1j * k0 * (x - x0))


fine = np.linspace(0, L, 20001)
norm = np.sqrt(np.sum(np.abs(packet(fine))**2) * (fine[1] - fine[0]))


def crank_nicolson(nx, dt, t_end=1.0):
    """The wave function at t_end on nx nodes."""
    x = np.linspace(0, L, nx)
    h = x[1] - x[0]
    V = V0 * ((x > a) & (x < b))
    V = np.where(np.isclose(x, a) | np.isclose(x, b), V0 / 2, V)
    diag, off = 1 / h**2 + V[1:-1], -0.5 / h**2
    z = 0.5j * dt
    band = np.zeros((3, nx - 2), complex)
    band[0, 1:], band[2, :-1] = z * off, z * off
    band[1] = 1 + z * diag
    u = packet(x)[1:-1] / norm
    for _ in range(int(round(t_end / dt))):
        rhs = (1 - z * diag) * u
        rhs[:-1] -= z * off * u[1:]
        rhs[1:] -= z * off * u[:-1]
        u = solve_banded((1, 1), band, rhs)
    return x, np.concatenate([[0], u, [0]])


print(" nodes        norm    P(x > b)")
for nx in (201, 401, 801, 1601):
    x, psi = crank_nicolson(nx, 5e-4)
    h, density = x[1] - x[0], np.abs(psi)**2
    beyond = h * (density[x > b + h / 2].sum()
                  + 0.5 * density[np.isclose(x, b)].sum())
    print(f"{nx:6d} {h * density.sum():11.8f} {beyond:11.5f}")
