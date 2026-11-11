"""
Various tests to check that the function solve has the expected
behavior in various situations.
"""

import math

import numpy as np
import pytest

from mysolver import solve


def f(t, y):
    return y


@pytest.mark.parametrize(
    "y0",
    [
        1,
        [1],
        (1,),
        np.array([1]),
    ],
)
def test_y0_types(y0):
    _, y = solve(
        f,
        0,
        1,
        y0,
        N=50,
    )

    assert y.shape == (51, 1)
    assert np.abs(y[-1, 0] - math.e) < 1e-7


def test_y0_complex():
    _, y = solve(
        f,
        0,
        1,
        1 + 1j,
        N=50,
    )

    assert y.dtype == complex
    assert np.abs(y[-1, 0].real - math.e) < 1e-7
    assert np.abs(y[-1, 0].imag - math.e) < 1e-7


def test_y0_multidimensional():
    y0 = [[1, 1], [1, 1]]

    with pytest.raises(ValueError):
        _, _ = solve(
            f,
            0,
            1,
            y0,
            N=50,
        )


def test_y0_empty():
    y0 = []

    with pytest.raises(ValueError):
        _, _ = solve(
            f,
            0,
            1,
            y0,
            N=50,
        )


def test_y0_not_numeric():
    y0 = ["a", "b"]

    with pytest.raises(ValueError):
        _, _ = solve(
            f,
            0,
            1,
            y0,
            N=50,
        )


def test_N_zero():
    with pytest.raises(ValueError):
        _, _ = solve(
            f,
            0,
            1,
            1,
            N=0,
        )


def test_N_negative():
    with pytest.raises(ValueError):
        _, _ = solve(
            f,
            0,
            1,
            1,
            N=-1,
        )


def test_N_not_integer():
    with pytest.raises(ValueError):
        _, _ = solve(
            f,
            0,
            1,
            1,
            N=2.5,
        )


@pytest.mark.parametrize(
    "N",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
    ],
)
def test_N_bool(N):
    with pytest.raises(ValueError):
        _, _ = solve(
            f,
            0,
            1,
            1,
            N=N,
        )


def test_N_numpy_int():
    _, y = solve(
        f,
        0,
        1,
        1,
        N=np.int64(50),
    )

    assert y.shape == (51, 1)
    assert np.abs(y[-1, 0] - math.e) < 1e-7


def test_a_equal_b():
    def f_should_not_be_called(t, y):
        raise AssertionError("f should not be called when a == b.")

    t, y = solve(
        f_should_not_be_called,
        0,
        0,
        1,
        N=50,
    )

    assert np.all(t == 0)
    assert np.all(y == 1)


def test_backward_integration():
    yf = np.array([math.e])
    t, y = solve(
        f,
        1,
        0,
        yf,
        N=50,
    )

    assert t[0] == 1
    assert t[-1] == 0
    assert np.abs(y[-1, 0] - 1) < 1e-7


def test_multiple_initial_conditions():
    y0 = [1, 2]
    _, y = solve(
        f,
        0,
        1,
        y0,
        N=50,
    )

    assert y.shape == (51, 2)
    assert np.abs(y[-1, 0] - math.e) < 1e-7
    assert np.abs(y[-1, 1] - 2 * math.e) < 1e-7
