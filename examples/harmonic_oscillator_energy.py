"""
Study the long-term energy conservation of the Euler, RK2
and RK4 methods for the harmonic oscillator u'' = -u.

The initial conditions are u(0) = 0 and u'(0) = 1, and the
equation is solved over 50 oscillation periods using the
same time step for all three methods.

The exact energy E = (u'**2 + u**2) / 2 is conserved.
We plot the relative energy error |E(t) - E(0)| / E(0)
on a logarithmic scale to illustrate the long-term
energy drift of each method.
"""

from math import pi

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk2, rk4, solve


def harmonic_oscillator(t, y):
    return np.array([y[1], -y[0]])


y0 = np.array([0.0, 1.0])
e0 = 0.5
t_f = 100 * pi
N = 10000

methods = (
    ("Euler", euler, "tab:blue"),
    ("RK2", rk2, "tab:orange"),
    ("RK4", rk4, "tab:green"),
)

plt.figure(figsize=(6.4, 4.8))

for name, method, color in methods:
    t, y = solve(
        harmonic_oscillator,
        0,
        t_f,
        y0,
        N=N,
        method=method,
    )

    energy = 0.5 * (y[:, 0]**2 + y[:, 1]**2)
    energy_error = np.abs(energy - e0) / e0

    plt.plot(t[1:], energy_error[1:], color=color, label=name)

plt.yscale("log")
plt.xlabel(r"$t$")
plt.ylabel("Relative energy error")
plt.grid(True, which="major", alpha=0.25)
plt.legend()
plt.title("Energy conservation in the harmonic oscillator")
plt.tight_layout()

# Uncomment to regenerate the README figure from the project root.
# plt.savefig(
#     "docs/figures/harmonic_oscillator_energy.png",
#     dpi=150,
#     bbox_inches="tight",
# )

plt.show()
