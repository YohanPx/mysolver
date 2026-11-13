"""
Example: solve u'' = -u on [0, 100π] with the initial conditions
u(0) = 0 and u'(0) = 1.

This ODE can be rewritten as the first-order system
y' = (v, -u), where y = (u, v) and v = u'.

The numerical solutions obtained with Euler, RK2 and RK4 are compared
with the exact solution u(t) = sin(t).
The temporal evolution of the energy E = (u' ** 2 + u ** 2) / 2 is
also plotted for each method.

The long-term evolution illustrates the accumulation of numerical
errors and the energy drift of the different methods.
"""

from math import pi

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk2, rk4, solve


def harmonic_oscillator(t, y):
    return np.array([y[1], -y[0]])


y0 = np.array([0.0, 1.0])
t_f = 100 * pi

fig, ax = plt.subplots(3, 3, figsize=(24, 12))

methods = (
    ("Euler", euler),
    ("RK2", rk2),
    ("RK4", rk4),
)

for i, (name, method) in enumerate(methods):
    t, y = solve(
        harmonic_oscillator,
        0,
        t_f,
        y0,
        N=1000,
        method=method,
    )

    u_exact = np.sin(t)
    error = np.abs(y[:, 0] - u_exact)
    energy = 0.5 * (y[:, 0] ** 2 + y[:, 1] ** 2)

    ax[i, 0].plot(t, y[:, 0], label=name)
    ax[i, 0].plot(t, u_exact, label="Exact solution")
    ax[i, 0].set_title(f"{name} solution")
    ax[i, 0].set_xlabel("t")
    ax[i, 0].set_ylabel("u")
    ax[i, 0].legend()

    ax[i, 1].plot(t, error)
    ax[i, 1].set_title(f"{name} error")
    ax[i, 1].set_xlabel("t")
    ax[i, 1].set_ylabel("Absolute error")
    ax[i, 1].set_yscale("log")

    ax[i, 2].plot(t, energy, label=name)
    ax[i, 2].axhline(0.5, linestyle="--", label="Exact energy")
    ax[i, 2].set_title(f"{name} energy")
    ax[i, 2].set_xlabel("t")
    ax[i, 2].set_ylabel("Energy")
    ax[i, 2].legend()


fig.tight_layout()
plt.show()
