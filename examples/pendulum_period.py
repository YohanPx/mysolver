"""
Example: for the (non-linear) pendulum equation
theta'' + sin(theta) = 0
study the period as a function of the initial angle.
"""

from math import pi

import numpy as np
import matplotlib.pyplot as plt

from mysolver import rk4, solve


def pendulum(t, y):
    return np.array([
        y[1],
        -np.sin(y[0])
    ])


theta0_values = np.arange(pi / 96, pi / 2, pi / 96)
T_values = []
t_f = 50 * pi

fig, ax = plt.subplots(1, 1, figsize=(10, 6))

for theta0 in theta0_values:
    y0 = np.array([theta0, 0])
    t, y = solve(
        pendulum,
        0,
        t_f,
        y0,
        N=2000,
        method=rk4,
    )

    theta = y[:, 0]
    crossings = np.where(
        (theta[:-1] > 0) &
        (theta[1:] <= 0)
    )[0]

    crossing_times = []

    for i in crossings:
        t_left, t_right = t[i], t[i+1]
        theta_left, theta_right = theta[i], theta[i + 1]

        t_cross = t_left - theta_left * (t_right - t_left) / (theta_right - theta_left)
        crossing_times.append(t_cross)

    crossing_times = np.array(crossing_times)
    periods = np.diff(crossing_times)
    T = np.mean(periods)
    T_values.append(T)


ax.plot(theta0_values, T_values, label="Numerical period")
ax.axhline(2 * pi, linestyle="--", color="r", label=r"$T = 2\pi$")
ax.set_xlabel(r"$\theta_0$")
ax.set_ylabel(r"$T$")
ax.legend()
fig.suptitle("Period of the non-linear pendulum")
fig.tight_layout()
plt.show()
