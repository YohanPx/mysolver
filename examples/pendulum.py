"""
Example: solve the (non-linear) pendulum equation
theta'' + sin(theta) = 0
for various numerical methods.
"""

from math import pi

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk2, rk4, solve


def pendulum(t, y):
    return np.array([
        y[1],
        -np.sin(y[0])
    ])


y0 = np.array([pi / 4, 0])
t_f = 10 * pi

fig, ax = plt.subplots(2, 3, figsize=(15, 12))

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

    ax[0, i].plot(t, y[:, 0])
    ax[0, i].set_title(f"{name} solution")
    ax[0, i].set_xlabel(r"$t$")
    ax[0, i].set_ylabel(r"$\theta$")

    ax[1, i].plot(y[:, 0], y[:, 1])
    ax[1, i].set_title(f"{name} phase portrait")
    ax[1, i].set_xlabel(r"$\theta$")
    ax[1, i].set_ylabel(r"$\dot{\theta}$")


fig.tight_layout()
plt.show()
