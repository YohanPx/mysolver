"""
Example: solve y' = y on [0, 1] with the initial condition y(0) = 1.

The numerical solutions obtained with Euler and RK4 are compared
with the exact solution y(t) = exp(t).
"""

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk4, solve


def exponential_growth(t, y):
    """Right-hand-side of y' = y."""
    return y


y0 = np.array([1.0])

fig, ax = plt.subplots(1, 3, figsize=(18, 6))

t_exact = np.linspace(0, 1, 200)
ax[0].plot(t_exact, np.exp(t_exact), label="Exact solution")

methods = (
    ("Euler", euler),
    ("RK4", rk4),
)

for i, (name, method) in enumerate(methods):
    t, y = solve(
        exponential_growth,
        0,
        1,
        y0,
        N=50,
        method=method,
    )

    y_exact = np.exp(t)
    error = np.abs(y[:, 0] - y_exact)

    ax[0].plot(t, y[:, 0], label=name)
    ax[i + 1].plot(t, error)
    ax[i + 1].set_title(f"{name} error")
    ax[i + 1].set_yscale("log")
    ax[i + 1].set_xlabel("t")
    ax[i + 1].set_ylabel("Absolute error")


ax[0].set_title("Solutions")
ax[0].set_xlabel("t")
ax[0].set_ylabel("y")
ax[0].legend()

fig.tight_layout()
plt.show()
