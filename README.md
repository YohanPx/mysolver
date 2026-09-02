# mysolver

A small Python package for solving ordinary differential equations (ODEs) numerically.

## Installation

Clone the repository and install the package with:

```bash
pip install .
```

For development, including the tests and plotting dependencies:

```bash
pip install ".[dev]"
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

For example:

```python

import numpy as np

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

## Examples

The `examples/` directory contains examples illustrating the use of the package:

- `exponential.py`: exponential growth and comparison of Euler and RK4.
- `harmonic_oscillator.py`: numerical solution of the harmonic oscillator, including energy conservation.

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
