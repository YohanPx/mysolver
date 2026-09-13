"""
Test: solve y' = y on [0, 1] with the initial condition y(0) = 1.

Check that all methods give y(1) = e up to some small error.
Check the order of all methods.
"""

import math
from functools import partial

import numpy as np
import pytest

from mysolver import euler, rk2, rk4, solve
from mysolver.analysis import convergence_study


# Heun's method corresponds to RK2 with alpha = 1.
heun = partial(rk2, alpha=1)


def exponential_growth(t, y):
    return y


y0 = np.array([1.0])


@pytest.mark.parametrize(
    "method, tolerance",
    [
        (euler, 1e-1),
        (heun, 1e-3),
        (rk2, 1e-3),
        (rk4, 1e-7),
    ],
)
def test_convergence(method, tolerance):
    _, y = solve(
        exponential_growth,
        0,
        1,
        y0,
        N=50,
        method=method,
    )

    assert np.abs(y[-1, 0] - math.e) < tolerance


def test_rk2_invalid_alpha():
    method = partial(rk2, alpha=0)

    with pytest.raises(ValueError):
        solve(
            exponential_growth,
            0,
            1,
            y0,
            N=50,
            method=method,
        )


@pytest.mark.parametrize(
    "method, expected_order",
    [
        (euler, 1),
        (rk2, 2),
        (heun, 2),
        (rk4, 4),
    ],
)
def test_order(method, expected_order):
    _, _, order = convergence_study(
        exponential_growth,
        0,
        1,
        y0,
        range(10, 101, 10),
        method,
        np.exp,
        )

    assert abs(order - expected_order) < 0.1


def test_backward_integration():
    yf = np.array([math.e])
    t, y = solve(
        exponential_growth,
        1,
        0,
        yf,
        N=50,
    )

    assert t[0] == 1
    assert t[-1] == 0
    assert np.abs(y[-1, 0] - 1) < 1e-7
