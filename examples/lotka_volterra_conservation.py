"""
Example: for the Lotka_Volterra equations
x' = alpha * x - beta * x * y
y' = -gamma * y + delta * x * y
study the conserved quantity
H(x, y) = delta * x - gamma * ln(x) + beta * y - alpha * ln(y)
and its evolution for various numerical methods.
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
        -gamma * y[1] + delta * y[0] * y[1]
    ])


def h(x, y):
    return delta * x - gamma * np.log(x) + beta * y - alpha * np.log(y)


y0 = np.array([10.0, 10.0])
t_f = 500

fig, ax = plt.subplots(1, 3, figsize=(15, 6))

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
        N=15000,
        method=method,
    )

    delta_h = h(y[:, 0], y[:, 1]) - h(y0[0], y0[1])

    ax[i].plot(t, delta_h)
    ax[i].set_title(f"{name}")
    ax[i].set_xlabel(r"$t$")
    ax[i].set_ylabel(r"H(t) - H(0)")


fig.tight_layout()
plt.show()
