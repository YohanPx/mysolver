"""
Example: solve the nonlinear pendulum equation
theta'' + sin(theta) = 0
with the initial conditions
theta(0) = theta0 and theta'(0) = 0.

We compare the numerical solutions obtained with Euler, RK2
and RK4 for different initial angles by plotting the temporal
evolution and phase portraits.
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


theta0_denominators = [12, 4, 2]
t_f = 10 * pi

fig, ax = plt.subplots(2, 3, figsize=(15, 12))

methods = (
    ("Euler", euler),
    ("RK2", rk2),
    ("RK4", rk4),
)

for i, (name, method) in enumerate(methods):
    for theta0_denominator in theta0_denominators:
        y0 = np.array([pi / theta0_denominator, 0])
        t, y = solve(
            pendulum,
            0,
            t_f,
            y0,
            N=1000,
            method=method,
        )

        label = rf"$\theta_0 = \pi / {theta0_denominator}$"

        ax[0, i].plot(t, y[:, 0], label=label)
        ax[1, i].plot(y[:, 0], y[:, 1], label=label)

    ax[0, i].set_title(f"{name} solution")
    ax[0, i].set_xlabel(r"$t$")
    ax[0, i].set_ylabel(r"$\theta$")
    ax[0, i].legend()

    ax[1, i].set_title(f"{name} phase portrait")
    ax[1, i].set_xlabel(r"$\theta$")
    ax[1, i].set_ylabel(r"$\dot{\theta}$")
    ax[1, i].set_aspect("equal")
    ax[1, i].legend()


fig.tight_layout()
plt.show()
