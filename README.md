# mysolver

A small Python package for numerically solving ordinary
differential equations (ODEs) using fixed-step methods.

## Installation

Python 3.13 or later is required.

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/YohanPx/mysolver.git
cd mysolver
```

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
- `rk2`: second-order Runge-Kutta method (midpoint by default,
  with a configurable parameter `alpha`)
- `rk4`: classical fourth-order Runge-Kutta method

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

After installing the development dependencies, run an
example with:

```bash
python examples/exponential.py
```

## Numerical results

The following figures illustrate some of the numerical
experiments available in the `examples/` directory.

### Accuracy vs computational cost

Comparison of the Euler, RK2 and RK4 methods for the initial
value problem $y'=y$, with $y(0)=1$, on the interval $[0,1]$.
Computational cost is measured by the number of evaluations
of the right-hand side. For this problem, higher-order methods
achieve significantly better accuracy for the same
computational cost.

![Accuracy versus computational cost](docs/figures/accuracy_cost.png)

Source: [`examples/accuracy_cost.py`](examples/accuracy_cost.py)

### Numerical stability

Applying a numerical method to the linear test equation
$y'=\lambda y$ gives an amplification factor $R(z)$, where
$z=\lambda h$ and $h$ is the time step.

The absolute stability region is defined by $|R(z)|\leq 1$.
The figure shows the corresponding boundaries $|R(z)|=1$
for the Euler, RK2 and RK4 methods.

![Stability regions](docs/figures/stability.png)

Source: [`examples/stability_regions.py`](examples/stability_regions.py)

### Energy conservation

Long-term integration of the harmonic oscillator $u''=-u$,
with initial conditions $u(0)=0$ and $u'(0)=1$, over 50
oscillation periods using 10,000 time steps.

The exact energy $E=(u'^2+u^2)/2$ is conserved.
Euler exhibits exponential energy growth, while RK2
produces a much smaller energy drift. RK4 preserves
the energy with significantly greater accuracy over
the interval considered, although it does not conserve
it exactly.

![Energy conservation](docs/figures/harmonic_oscillator_energy.png)

Source: [`examples/harmonic_oscillator_energy.py`](examples/harmonic_oscillator_energy.py)

## Tests

The test suite is based on `pytest`.

Run all tests with:

```bash
pytest
```

The tests cover numerical accuracy, convergence orders,
energy conservation properties, input validation,
scalar and vector-valued initial conditions, and
backward integration.

## Project status

This is a small personal project developed for learning and experimenting with numerical ODE solvers and Python software development.

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.
