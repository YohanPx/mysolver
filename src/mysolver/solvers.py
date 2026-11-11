import numpy as np


def euler(f, y, t, h):
    """Explicit Euler method."""
    return y + h * f(t, y)


def rk2(f, y, t, h, alpha=0.5):
    """
    Second-order Runge-Kutta method parameterized by alpha.

    The default value alpha=1/2 gives the midpoint method.
    Other RK2 methods can be obtained by fixing alpha, e.g.
    functools.partial(rk2, alpha=1) gives Heun's method.
    alpha must be non-zero.
    """
    if alpha == 0:
        raise ValueError("alpha must be non-zero.")

    k1 = f(t, y)
    k2 = f(t + alpha * h, y + alpha * h * k1)
    return y + h * ((1 - 1 / (2 * alpha)) * k1 + k2 / (2 * alpha))


def rk4(f, y, t, h):
    """Fourth-order Runge-Kutta method."""
    k1 = f(t, y)
    k2 = f(t + h / 2, y + (h / 2) * k1)
    k3 = f(t + h / 2, y + (h / 2) * k2)
    k4 = f(t + h, y + h * k3)
    return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def solve(f, a, b, y0, N, method=rk4):
    """
    Solves the initial value problem y' = f(t, y) on [a, b]
    with y(a) = y0 by using the specified method (set as RK4 by default)
    with N steps. Here y can be an n-dimensional vector, and y0 may be
    a scalar or a one-dimensional sequence of numbers which will be
    converted internally into a np.array.

    The method is a function of the form method(f, y, t, h)
    that computes the next point y(t + h) from the current point y(t),
    where h is the time step.

    Returns t = np.linspace(a, b, N + 1) and an np.ndarray y
    containing the numerical solution, y[i, j] is the value
    of the jth component of y at the ith point.

    If b < a the problem is solved backwards in time, from a to b.
    If b == a then y[i, :] = y0 for any i.

    N must be a positive integer.
    """
    if (
        not isinstance(N, (int, np.integer))
        or isinstance(N, (bool, np.bool_))
        or N <= 0
    ):
        raise ValueError("N must be a positive integer.")

    y0 = np.asarray(y0)
    if y0.ndim == 0:
        # y0 is a scalar.
        y0 = y0.reshape(1)
    elif y0.ndim != 1:
        # y0 is an array of dimension greater than 1.
        raise ValueError("y0 must be a 1D sequence of numbers.")

    if y0.size == 0:
        raise ValueError("y0 must be non-empty.")

    if not np.issubdtype(y0.dtype, np.number):
        raise ValueError("y0 must contain only numeric values.")

    h = (b - a) / N
    t = np.linspace(a, b, N + 1)
    y = np.empty(
        (N + 1, y0.size),
        dtype=np.result_type(y0.dtype, float)
    )
    y[0] = y0

    if b == a:
        y[:] = y0
        return t, y

    for n in range(N):
        y[n + 1] = method(f, y[n], t[n], h)

    return t, y
