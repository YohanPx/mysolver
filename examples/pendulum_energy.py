"""
Example: study the conservation of energy for the nonlinear
pendulum equation

theta'' + sin(theta) = 0

The conserved energy is
E = 0.5 * theta' ** 2 - cos(theta).

We compare the numerical conservation of energy for Euler,
RK2 and RK4 by plotting E(t) - E(0).
"""

from math import pi

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk2, rk4, solve


def pendulum(t, y):
    return np.array([
        y[1],
        -np.sin(y[0]),
    ])


def energy(theta, theta_dot):
    return 0.5 * (theta_dot ** 2) - np.cos(theta)


y0 = np.array([pi / 4, 0])
t_f = 10 * pi

fig, ax = plt.subplots(1, 3, figsize=(15, 6))

methods = (
    ("Euler", euler),
    ("RK2", rk2),
    ("RK4", rk4),
)

for i, (name, method) in enumerate(methods):
    t, y = solve(
        pendulum,
        0,
        t_f,
        y0,
        N=1000,
        method=method,
    )

    delta_energy = energy(y[:, 0], y[:, 1]) - energy(y0[0], y0[1])

    ax[i].plot(t, delta_energy)
    ax[i].set_title(f"{name} energy")
    ax[i].set_xlabel(r"$t$")
    ax[i].set_ylabel(r"$E(t) - E(0)$")


fig.tight_layout()
plt.show()
