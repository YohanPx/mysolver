"""
Example: compare the accuracy of Euler, RK2 and RK4 for y' = y
with y(0) = 1 on [0, 1].

The computational cost is measured by the number of evaluations
of f(t, y). We plot the final absolute error as a function of
this cost for each method.
"""

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk2, rk4
from mysolver.analysis import convergence_study


def f(t, y):
    return y


methods = {
    "Euler": (euler, 1, "tab:blue"),
    "RK2": (rk2, 2, "tab:orange"),
    "RK4": (rk4, 4, "tab:green"),
}

nb_calls = np.arange(20, 201, 20)

plt.figure(figsize=(6.4, 4.8))

for name, (method, cost, color) in methods.items():
    N_values = nb_calls // cost

    _, errors, _ = convergence_study(
        f,
        0,
        1,
        1,
        N_values,
        method,
        np.exp,
    )

    plt.plot(nb_calls, errors, color=color, label=name)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Number of function evaluations")
plt.ylabel(r"Absolute error at $t = 1$")
plt.grid(True, which="major", alpha=0.25)
plt.legend()
plt.title("Accuracy vs computational cost")
plt.tight_layout()

# Uncomment to regenerate the README figure from the project root.
# plt.savefig(
#     "docs/figures/accuracy_cost.png",
#     dpi=150,
#     bbox_inches="tight",
# )

plt.show()
