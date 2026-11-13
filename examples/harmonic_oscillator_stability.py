"""
Example: study the stability of the harmonic oscillator y'' = -y.

The stability criterion is |R(ih)| <= 1, where R(z) is the
stability polynomial of the method and h is the time step.

Since the eigenvalues of the harmonic oscillator are lambda = +/- i,
we study |R(ih)| along the imaginary axis.

We then plot the energy of the numerical solutions obtained
with RK4 for various time steps above and below the stability
limit.
"""

from math import pi

import numpy as np
import matplotlib.pyplot as plt

from mysolver import rk4, solve


def f(t, y):
    return np.array([y[1], -y[0]])


y0 = np.array([0, 1])
t_f = 100 * pi


def R_euler(z):
    return 1 + z


def R_rk2(z):
    return 1 + z + (z ** 2) / 2


def R_rk4(z):
    return 1 + z + (z ** 2) / 2 + (z ** 3) / 6 + (z ** 4) / 24


methods = (
    ("Euler", R_euler),
    ("RK2", R_rk2),
    ("RK4", R_rk4),
)


fig, ax = plt.subplots(1, 2, figsize=(12, 6))

h = np.linspace(0, 4, 1000)

for name, R in methods:
    ax[0].plot(h, np.abs(R(h * 1j)), label=name)

ax[0].axhline(
    1,
    color="gray",
    linestyle="--",
    label=r"$|R(ih)|=1$",
)
ax[0].set_xlabel(r"$h$")
ax[0].set_ylabel(r"$|R(ih)|$")
ax[0].legend()
ax[0].set_title("Amplification along the imaginary axis")


N_values = [110, 111, 112]

for N in N_values:
    t, y = solve(
        f,
        0,
        t_f,
        y0,
        N=N,
        method=rk4,
    )

    energy = 0.5 * (y[:, 0] ** 2 + y[:, 1] ** 2)
    ax[1].plot(t, energy, label=f"N={N}, h={t_f / N:.3f}")


ax[1].set_yscale("log")
ax[1].set_xlabel(r"$t$")
ax[1].set_ylabel(r"Energy of the numerical solution")
ax[1].legend()
ax[1].set_title("RK4 energy near the stability threshold")

fig.tight_layout()
plt.show()
