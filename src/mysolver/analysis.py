"""Tools for analyzing the accuracy of numerical ODE solvers."""

import numpy as np

from mysolver import solve


def convergence_study(f, a, b, y0, N_values, method, sol_exact):
    """
    Study the convergence of a numerical method for an ODE system.

    For each N in N_values, solve y' = f(t, y) on [a, b] with
    N time steps and compute the absolute error in the first
    component of the numerical solution at t = b.
    sol_exact(b) must return the exact value of this component.

    Estimate the convergence order by fitting a straight line
    to log(error) as a function of log(step size).

    N_values must be a 1D sequence containing at least two
    positive integers. The integration interval must satisfy a != b.

    Returns the arrays of step sizes and absolute errors,
    together with the estimated convergence order.
    """
    N_values = np.asarray(N_values)
    if N_values.ndim != 1:
        raise ValueError("N_values must be a 1D sequence of integers")

    if N_values.size < 2:
        raise ValueError("N_values must contain at least two values")

    if not (
        np.issubdtype(N_values.dtype, np.integer)
        and np.all(N_values > 0)
    ):
        raise ValueError("N_values must contain only positive integers")

    if a == b:
        raise ValueError("a and b must be different.")

    errors = np.empty(N_values.size)
    steps = np.empty(N_values.size)

    for i, N in enumerate(N_values):
        _, y = solve(
            f,
            a,
            b,
            y0,
            N,
            method=method,
        )

        errors[i] = np.abs(y[-1, 0] - sol_exact(b))
        steps[i] = abs(b - a) / N

    order = np.polynomial.Polynomial.fit(
        np.log(steps),
        np.log(errors),
        1,
    ).convert().coef[1]

    return steps, errors, order
