"""
Example: solve the Lotka-Volterra predator-prey equations
x' = alpha * x - beta * x * y
y' = -gamma * y + delta * x * y

We compare the numerical solutions obtained with Euler, RK2
and RK4 by plotting the population dynamics and phase portraits.

The long-term evolution illustrates the differences in
numerical behavior between the methods.
"""

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk2, rk4, solve

alpha = 1.1
beta = 0.4
gamma = 0.1
delta = 0.4


def lotka_volterra(t, y):
    return np.array([
        alpha * y[0] - beta * y[0] * y[1],
        -gamma * y[1] + delta * y[0] * y[1],
    ])


y0 = np.array([10.0, 10.0])
t_f = 500

fig, ax = plt.subplots(2, 3, figsize=(15, 12))

methods = (
    ("Euler", euler),
    ("RK2", rk2),
    ("RK4", rk4),
)

for i, (name, method) in enumerate(methods):
    t, y = solve(
        lotka_volterra,
        0,
        t_f,
        y0,
        N=3000,
        method=method,
    )

    ax[0, i].plot(t, y[:, 0], label="Prey")
    ax[0, i].plot(t, y[:, 1], label="Predators")
    ax[0, i].set_title(f"{name} solution")
    ax[0, i].set_xlabel(r"$t$")
    ax[0, i].set_ylabel("Populations")
    ax[0, i].legend()

    ax[1, i].plot(y[:, 0], y[:, 1])
    ax[1, i].set_title(f"{name} phase portrait")
    ax[1, i].set_xlabel("Prey")
    ax[1, i].set_ylabel("Predators")


fig.tight_layout()
plt.show()
