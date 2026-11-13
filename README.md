# mysolver

A small Python package for solving ordinary differential equations (ODEs) numerically.

## Installation

Python 3.13 or later is required.

Clone the repository and navigate to the project directory.

Install the package with:

```bash
pip install .
```

For development, including the tests and plotting dependencies:

```bash
pip install -e ".[dev]"
```

## Usage

The package provides three numerical methods:

- `euler`: explicit Euler method
- `rk2`: second-order Runge-Kutta method
- `rk4`: fourth-order Runge-Kutta method

The `solve` function is used to solve an initial value problem of the form

$$
y' = f(t, y)\,, \qquad y(a) = y_0.
$$

`solve` takes `N` equal time steps and returns `(t, y)`.
The array `t` contains `N + 1` time points, including both endpoints.
The solution array `y` has one row per time point and one column per
state component. For a scalar ODE, use `y[:, 0]` to access the solution values.

For example:

```python

from mysolver import solve


def f(t, y):
    return y


t, y = solve(
    f,
    0,
    1,
    1,
    N=50,
)

```

The exact solution in this example is $y(t) = e^t$.

By default, `solve` uses RK4. Other methods can be selected using the `method` argument:

```python
from mysolver import euler

t, y = solve(f, 0, 1, 1, N=50, method=euler)
```

The solver supports scalar and vector-valued initial conditions, as well as backward integration.

## Examples

The `examples/` directory contains numerical experiments illustrating the behavior of different ODE solvers:

- **Exponential growth:** accuracy, computational cost and stability.
- **Harmonic oscillator:** short- and long-term behavior, phase portraits, energy conservation and stability.
- **Lotka-Volterra equations:** predator-prey dynamics and conservation of a first integral.
- **Nonlinear pendulum:** numerical solutions, phase portraits, energy conservation and period dependence on amplitude.
- **Two-body problem:** elliptic, parabolic and hyperbolic trajectories, energy and angular momentum conservation.

Run an example with:
```bash
python examples/exponential.py
```

## Tests

The test suite is based on `pytest`.

Run all tests with:

```bash
pytest
```

The tests check the accuracy and convergence order of the numerical methods, as well as various behaviors of the `solve` function.

## Project status

This is a small personal project developed for learning and experimenting with numerical ODE solvers and Python software development.
