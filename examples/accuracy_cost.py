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
    "Euler": (euler, 1),
    "RK2": (rk2, 2),
    "RK4": (rk4, 4),
}


nb_calls = np.arange(20, 201, 20)


for name, (method, cost) in methods.items():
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

    plt.plot(nb_calls, errors, label=name)


plt.xscale("log")
plt.yscale("log")
plt.xlabel("Number of evaluations of f(t,y)")
plt.ylabel("Absolute error")
plt.legend()
plt.title("Error vs computational cost for y' = y")
plt.show()
