"""
Test: solve u'' + u = 0 on [0, 4π] with the initial conditions
u(0) = 0 and u'(0) = 1.

Check that the solution obtained with rk4 is close to the exact
solution u(t) = sin(t), and that the energy
E = (u' ** 2 + u ** 2) / 2
is approximately conserved.

The solution obtained with Euler is expected to deviate quickly
from the exact solution, and energy is expected to grow as
E_n = ((1 + h ** 2) ** n) * E_0, where E_n is the energy at step n.
Note that with the chosen initial conditions, E_0 = 1/2.
"""

from math import pi

import numpy as np

from mysolver import euler, rk4, solve


def harmonic_oscillator(t, y):
    return np.array([y[1], -y[0]])


y0 = np.array([0.0, 1.0])


def test_rk4_harmonic_oscillator():
    t, y = solve(
        harmonic_oscillator,
        0,
        4 * pi,
        y0,
        N=50,
        method=rk4,
    )
    assert np.max(np.abs(y[:, 0] - np.sin(t))) < 1e-3


def test_rk4_harmonic_oscillator_energy():
    _, y = solve(
        harmonic_oscillator,
        0,
        4 * pi,
        y0,
        N=50,
        method=rk4,
    )
    energy = 0.5 * (y[:, 0] ** 2 + y[:, 1] ** 2)
    assert np.max(np.abs(energy - 0.5)) < 1e-3


def test_euler_harmonic_oscillator_energy():
    N = 50
    _, y = solve(
        harmonic_oscillator,
        0,
        4 * pi,
        y0,
        N=N,
        method=euler,
    )
    energy = 0.5 * (y[:, 0] ** 2 + y[:, 1] ** 2)

    h = (4 * pi) / N
    expected_energy = 0.5 * ((1 + h ** 2) ** np.arange(N + 1))

    assert np.max(np.abs(energy - expected_energy)) < 1e-10
