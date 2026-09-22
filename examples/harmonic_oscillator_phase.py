"""
Example: solve u'' = -u on [0, 100π] with the initial conditions
u(0) = 0 and u'(0) = 1 and plot the phase portrait.

This ODE can be rewritten as the first-order system
y' = (u', v') = (v, -u).

The numerical solutions obtained with Euler, RK2 and RK4 are compared
with the exact solution in the phase plane (u, u').
"""

from math import pi

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk2, rk4, solve


def harmonic_oscillator(t, y):
    return np.array([y[1], -y[0]])


y0 = np.array([0.0, 1.0])
t_f = 100 * pi
N = 1000

methods = (
    ("Euler", euler),
    ("RK2", rk2),
    ("RK4", rk4),
)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

for name, method in methods:
    _, y = solve(
        harmonic_oscillator,
        0,
        t_f,
        y0,
        N=N,
        method=method,
    )

    u, u_dot = y[:, 0], y[:, 1]

    ax[0].plot(u, u_dot, label=name)
    ax[1].plot(u, u_dot, label=name)


theta = np.linspace(0, 2 * pi, N)
ax[0].plot(np.sin(theta), np.cos(theta), label="Exact")
ax[1].plot(np.sin(theta), np.cos(theta), label="Exact")

for axis in ax:
    axis.set_xlabel(r"$u$")
    axis.set_ylabel(r"$u'$")
    axis.set_aspect("equal")
    axis.legend()

ax[0].set_title("Phase portrait for the harmonic oscillator")
ax[1].set_title("Zoom near the unity circle")

ax[1].set_xlim(-1.2, 1.2)
ax[1].set_ylim(-1.2, 1.2)

fig.tight_layout()
plt.show()
