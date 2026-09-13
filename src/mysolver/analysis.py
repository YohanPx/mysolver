"""

"""

import numpy as np

from mysolver import solve


def convergence_study(f, a, b, y0, N_values, method, sol_exact):
    N_values = np.asarray(N_values)
    if N_values.ndim != 1:
        # N_values is an array of dimension greater than 1.
        raise ValueError("N_values must be a 1D sequence of integers")

    if N_values.size < 2:
        raise ValueError("N_values must contain at least two values")

    if not (
        np.issubdtype(N_values.dtype, np.integer)
        and np.all(N_values > 0)
    ):
        raise ValueError("N_values must contain only positive integers")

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
        steps[i] = (b - a) / N

    order = np.polynomial.Polynomial.fit(
        np.log(steps),
        np.log(errors),
        1,
    ).convert().coef[1]

    return np.array(steps), np.array(errors), order
