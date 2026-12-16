"""
Plot the absolute stability boundaries of the Euler, RK2
and RK4 methods for the linear test equation y' = lambda * y.

The absolute stability region of each method is defined by
|R(z)| <= 1, where R(z) is the amplification factor and
z = lambda * h, with h the time step.

The boundaries |R(z)| = 1 are plotted in the complex plane.
"""

import numpy as np
import matplotlib.pyplot as plt


def R_euler(z):
    return 1 + z


def R_rk2(z):
    return 1 + z + z**2 / 2


def R_rk4(z):
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24


X, Y = np.meshgrid(np.linspace(-4, 4, 1000), np.linspace(-4, 4, 1000))
Z = X + Y * 1j

methods = (
    ("Euler", R_euler, "tab:blue"),
    ("RK2", R_rk2, "tab:orange"),
    ("RK4", R_rk4, "tab:green"),
)

plt.figure(figsize=(6, 5))

for name, R, color in methods:
    plt.contour(X, Y, np.abs(R(Z)), levels=[1], colors=color)
    plt.plot([], [], color=color, label=name)

plt.xlim(-3.5, 1)
plt.ylim(-3.5, 3.5)
plt.axhline(0, color="gray", linewidth=0.5)
plt.axvline(0, color="gray", linewidth=0.5)
plt.xlabel(r"$\mathrm{Re}(z)$")
plt.ylabel(r"$\mathrm{Im}(z)$")
plt.title("Absolute stability boundaries")
plt.legend()
plt.gca().set_aspect("equal")
plt.tight_layout()

# Uncomment to regenerate the README figure from the project root.
# plt.savefig(
#     "docs/figures/stability.png",
#     dpi=150,
#     bbox_inches="tight",
# )

plt.show()
