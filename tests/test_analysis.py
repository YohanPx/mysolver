"""
Various tests to check that the function convergence_study
has the expected behavior in various situations
"""

import math

import numpy as np
import pytest

from mysolver import euler
from mysolver.analysis import convergence_study


def f(t, y):
    return y


def test_N_values_multidimensional():
    N_values = [[10, 20], [10, 20]]

    with pytest.raises(ValueError):
        convergence_study(
            f,
            0,
            1,
            1,
            N_values,
            euler,
            np.exp,
        )


def test_N_values_single_valued():
    N_values = [10]

    with pytest.raises(ValueError):
        convergence_study(
            f,
            0,
            1,
            1,
            N_values,
            euler,
            np.exp,
        )


def test_N_values_not_integer():
    N_values = [10, 20.0, 30]

    with pytest.raises(ValueError):
        convergence_study(
            f,
            0,
            1,
            1,
            N_values,
            euler,
            np.exp,
        )


def test_N_values_non_positive():
    N_values = [10, 0, 30]

    with pytest.raises(ValueError):
        convergence_study(
            f,
            0,
            1,
            1,
            N_values,
            euler,
            np.exp,
        )


def test_a_equal_b():
    with pytest.raises(ValueError):
        convergence_study(
            f,
            0,
            0,
            1,
            [10, 20, 30],
            euler,
            np.exp,
        )


def test_returned_steps():
    N_values = range(10, 101, 10)

    steps, _, _ = convergence_study(
        f,
        0,
        1,
        1,
        N_values,
        euler,
        np.exp,
    )

    assert np.array_equal(steps, np.array([1 / N for N in N_values]))


def test_returned_errors():
    N_values = range(10, 101, 10)

    _, errors, _ = convergence_study(
        f,
        0,
        1,
        1,
        N_values,
        euler,
        np.exp,
    )

    assert np.all(np.diff(errors) < 0)


def test_order_euler():
    N_values = range(10, 101, 10)

    _, _, order = convergence_study(
        f,
        0,
        1,
        1,
        N_values,
        euler,
        np.exp,
    )

    assert abs(order - 1) < 0.1


def test_order_euler_backward():
    N_values = range(10, 101, 10)

    steps, _, order = convergence_study(
        f,
        1,
        0,
        math.e,
        N_values,
        euler,
        np.exp,
    )

    assert np.all(steps > 0)
    assert abs(order - 1) < 0.1
