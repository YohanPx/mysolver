"""
Example: solve the two-body problem
r'' = - r / (|r| ** 3)
where r = (x, y) is a two-dimensional vector representing the
position of the test mass.

Angular momentum L and energy E are both conserved and given by
L = x * y' - x' * y
E = 0.5 * (x' ** 2 + y' ** 2) - 1 / sqrt(x ** 2 + y ** 2)

Trajectories are bounded for E < 0 and unbounded for E >= 0.

We use RK4 to compute elliptic, parabolic and hyperbolic
trajectories by integrating both forward and backward in time.

We also study the numerical conservation of energy and angular
momentum by plotting E(t) - E(0) and L(t) - L(0).
"""

import numpy as np
import matplotlib.pyplot as plt

from mysolver import rk4, solve


def two_body(t, y):
    return np.array([
        y[2],
        y[3],
        - y[0] / ((y[0] ** 2 + y[1] ** 2) ** 1.5),
        - y[1] / ((y[0] ** 2 + y[1] ** 2) ** 1.5),
    ])


def energy(x, y, vx, vy):
    return 0.5 * (vx ** 2 + vy ** 2) - 1 / np.sqrt(x ** 2 + y ** 2)


def angular_momentum(x, y, vx, vy):
    return x * vy - vx * y


initial_conditions = [
    np.array([0.5, 0, 0, 1.9]),
    np.array([0.5, 0, 0, 2]),
    np.array([0.5, 0, 0, 2.1]),
]

t_f = 150

fig, ax = plt.subplots(1, 3, figsize=(18, 8))

for y0 in initial_conditions:
    energy_0 = energy(y0[0], y0[1], y0[2], y0[3])
    l_0 = angular_momentum(y0[0], y0[1], y0[2], y0[3])

    t_forward, y_forward = solve(
        two_body,
        0,
        t_f,
        y0,
        N=3000,
        method=rk4,
    )

    _, y_backward = solve(
        two_body,
        0,
        -t_f,
        y0,
        N=3000,
        method=rk4,
    )

    y = np.concatenate((np.flip(y_backward, 0), y_forward[1:]))

    energy_values = energy(
        y_forward[:, 0],
        y_forward[:, 1],
        y_forward[:, 2],
        y_forward[:, 3],
    )

    l_values = angular_momentum(
        y_forward[:, 0],
        y_forward[:, 1],
        y_forward[:, 2],
        y_forward[:, 3],
    )

    ax[0].plot(
        y[:, 0],
        y[:, 1],
        label=rf"$E = {energy_0:.2f}$",
    )

    ax[1].plot(
        t_forward,
        energy_values - energy_0,
        label=rf"$E = {energy_0:.2f}$",
    )

    ax[2].plot(
        t_forward,
        l_values - l_0,
        label=rf"$L = {l_0:.2f}$",
    )


ax[0].plot(0, 0, 'o')
ax[0].set_xlabel(r"$x$")
ax[0].set_ylabel(r"$y$")
ax[0].set_aspect("equal")
ax[0].set_xlim(-5, 1)
ax[0].set_ylim(-5, 5)
ax[0].legend()
ax[0].set_title("Numerical trajectories")

ax[1].set_xlabel(r"$t$")
ax[1].set_ylabel(r"$E(t) - E_0$")
ax[1].legend()
ax[1].set_title("Energy error")

ax[2].set_xlabel(r"$t$")
ax[2].set_ylabel(r"$L(t) - L_0$")
ax[2].legend()
ax[2].set_title("Angular momentum error")

fig.tight_layout()
plt.show()
