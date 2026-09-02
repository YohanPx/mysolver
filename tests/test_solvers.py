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


def exponential_growth(t, y):
    return y


y0 = np.array([1.0])


def test_euler():
    _, y = solve(
        exponential_growth,
        0,
        1,
        y0,
        N=50,
        method=euler,
    )

    assert np.abs(y[-1, 0] - math.e) < 1e-1
    

def test_rk2():
    _, y = solve(
        exponential_growth,
        0,
        1,
        y0,
        N=50,
        method=rk2,
    )

    assert np.abs(y[-1, 0] - math.e) < 1e-3


def test_heun():
    heun = partial(rk2, alpha=1)

    _, y = solve(
        exponential_growth,
        0,
        1,
        y0,
        N=50,
        method=heun,
    )

    assert np.abs(y[-1, 0] - math.e) < 1e-3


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


def test_rk4():
    _, y = solve(
        exponential_growth,
        0,
        1,
        y0,
        N=50,
        method=rk4,
    )

    assert np.abs(y[-1, 0] - math.e) < 1e-7


def test_order_euler():
    errors = []
    steps = []

    for N in range(10, 101, 10):
        _, y = solve(
            exponential_growth,
            0,
            1,
            y0,
            N=N,
            method=euler,
        )

        errors.append(np.abs(y[-1, 0] - math.e))
        steps.append(1 / N)

    slope = np.polynomial.Polynomial.fit(
        np.log(steps),
        np.log(errors),
        1,
    ).convert().coef[1]

    assert abs(slope - 1) < 0.1


def test_order_rk2():
    errors = []
    steps = []

    for N in range(10, 101, 10):
        _, y = solve(
            exponential_growth,
            0,
            1,
            y0,
            N=N,
            method=rk2,
        )

        errors.append(np.abs(y[-1, 0] - math.e))
        steps.append(1 / N)

    slope = np.polynomial.Polynomial.fit(
        np.log(steps),
        np.log(errors),
        1,
    ).convert().coef[1]
    
    assert abs(slope - 2) < 0.1


def test_order_rk4():
    errors = []
    steps = []

    for N in range(10, 101, 10):
        _, y = solve(
            exponential_growth,
            0,
            1,
            y0,
            N=N,
            method=rk4,
        )

        errors.append(np.abs(y[-1, 0] - math.e))
        steps.append(1 / N)

    slope = np.polynomial.Polynomial.fit(
        np.log(steps),
        np.log(errors),
        1,
    ).convert().coef[1]
    
    assert abs(slope - 4) < 0.1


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
