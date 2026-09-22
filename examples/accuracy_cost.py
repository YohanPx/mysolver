"""

"""

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk2, rk4, solve
from mysolver.analysis import convergence_study


def f(t, y):
    return y


methods = {
    "Euler": (euler, 1),
    "RK2": (rk2, 2),
    "RK4": (rk4, 4),
}


nb_calls = np.arange(20, 201, 20)


for method in methods:
    N_values = nb_calls // methods[method][1]

    _, errors, _ = convergence_study(
        f,
        0,
        1,
        1,
        N_values,
        methods[method][0],
        np.exp,
    )

    plt.plot(nb_calls, errors, label=method)


plt.xscale("log")
plt.yscale("log")
plt.xlabel("Number of calls of f(t,y)")
plt.ylabel("Absolute error")
plt.legend()
plt.title("Error vs Cost for y' = y")
plt.show()
