"""
Example: study the stability of y' = lambda_ * y on [0, 1]
with y(0) = 1.

The stability criterion is |R(lambda_ * h)| <= 1, where R(z)
is the amplification factor of the numerical method and h
is the time step.

We plot the stability boundaries |R(z)| = 1 in the complex
plane and solve the equation with different numbers of steps,
illustrating how an excessively large time step can lead
to numerical instability.
"""

import numpy as np
import matplotlib.pyplot as plt

from mysolver import euler, rk2, rk4, solve


lambda_ = -100


def f(t, y):
    return lambda_ * y


def R_euler(z):
    return 1 + z


def R_rk2(z):
    return 1 + z + (z ** 2) / 2


def R_rk4(z):
    return 1 + z + (z ** 2) / 2 + (z ** 3) / 6 + (z ** 4) / 24


fig = plt.figure(figsize=(20, 18), layout="constrained")

gs = fig.add_gridspec(4, 2)


ax_stability = fig.add_subplot(gs[0, :])

ax_euler_solution = fig.add_subplot(gs[1, 0])
ax_euler_error = fig.add_subplot(gs[1, 1])

ax_rk2_solution = fig.add_subplot(gs[2, 0])
ax_rk2_error = fig.add_subplot(gs[2, 1])

ax_rk4_solution = fig.add_subplot(gs[3, 0])
ax_rk4_error = fig.add_subplot(gs[3, 1])

methods = (
    ("Euler", euler, R_euler, "tab:blue"),
    ("RK2", rk2, R_rk2, "tab:orange"),
    ("RK4", rk4, R_rk4, "tab:green"),
)

N_values = {
    "Euler": [49, 50, 51, 500],
    "RK2": [49, 50, 51, 500],
    "RK4": [35, 36, 500],
}

axes = {
    "Euler": (ax_euler_solution, ax_euler_error),
    "RK2": (ax_rk2_solution, ax_rk2_error),
    "RK4": (ax_rk4_solution, ax_rk4_error),
}


X, Y = np.meshgrid(np.linspace(-4, 4, 1000), np.linspace(-4, 4, 1000))
Z = X + Y * 1j

for name, method, R_method, color in methods:
    R = R_method(Z)

    ax_stability.contour(
        X,
        Y,
        np.abs(R),
        levels=[1],
        colors=color,
    )

    ax_stability.plot([], [], color=color, label=name)

    ax1, ax2 = axes[name]

    for N in N_values[name]:
        t, y = solve(
            f,
            0,
            1,
            1,
            N=N,
            method=method,
        )
        error = np.abs(y[:, 0] - np.exp(lambda_ * t))

        ax1.plot(t, y[:, 0], label=f"N={N}, z={lambda_ / N:.3f}")
        ax2.plot(t, error, label=f"N={N}, z={lambda_ / N:.3f}")

    ax1.set_xlabel("t")
    ax1.set_ylabel("y(t)")
    ax1.set_title(f"{name} stability for y' = {lambda_}y")
    ax1.legend()
    ax2.set_xlabel("t")
    ax2.set_ylabel("Absolute error")
    ax2.set_title("Error evolution")
    ax2.legend()


ax_stability.axhline(0, color="gray", linewidth=0.5)
ax_stability.axvline(0, color="gray", linewidth=0.5)
ax_stability.set_xlabel("Re(z)")
ax_stability.set_ylabel("Im(z)")
ax_stability.set_title("Stability boundaries")
ax_stability.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.45),
    ncol=3,
)
ax_stability.set_aspect("equal")


plt.show()
