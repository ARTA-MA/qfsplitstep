# qfsplitstep

[![CI](https://github.com/Alisama20/qfsplitstep/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/qfsplitstep/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img align="right" width="300" alt="A wave packet crosses a double slit and interferes with itself" src="docs/images/double_slit.gif">

A small Python library that solves the Schrödinger and Gross-Pitaevskii equations in 1D, 2D and 3D.

- **Evolution in time** with split-step Fourier methods of order 2 and 4, for static and time-dependent potentials.
- **Ground states**, with or without interaction.
- **Bound states** of any potential, without storing a matrix.
- **Absorbing layers** for packets that leave the box.

It only needs NumPy and SciPy. The tests compare every solver with solutions known in closed form. The theory is in the report, in [English](report-en.pdf) and [Spanish](report-es.pdf).

<br clear="right">

## Installation

```bash
pip install git+https://github.com/Alisama20/qfsplitstep
```

## Quick start

A Gaussian packet hits a barrier as high as its mean energy:

```python
import numpy as np
from qfsplitstep import Grid, Hamiltonian, evolve, gaussian_packet

grid = Grid(points=2048, length=400.0)
system = Hamiltonian(grid, lambda x: 0.5 / np.cosh(x) ** 2)
psi = gaussian_packet(grid, center=-50, width=8, wavevector=1.0)

result = evolve(system, psi, dt=0.05, steps=2200)

(x,) = grid.coordinates
transmitted = grid.integrate(abs(result.final) ** 2 * (x > 0))  # 0.690
```

The levels of a double well:

```python
from qfsplitstep import eigenstates

well = Hamiltonian(Grid(512, 12.0), lambda x: (x**2 - 4) ** 2 / 4)
energies, states = eigenstates(well, 6)
```

A condensate in a two-dimensional trap:

```python
from qfsplitstep import ground_state

trap = Hamiltonian(Grid((128, 128), 24.0), lambda x, y: (x**2 + y**2) / 2, interaction=500.0)
result = ground_state(trap)
result.chemical_potential  # 12.678
```

Units are natural by default (`hbar = mass = 1`). Pass `mass` and `hbar` to use any others, SI included.

## Examples

Each script in [`examples/`](examples) writes the figure shown here. They also need Matplotlib and Pillow.

**Tunnelling** ([`tunnelling.py`](examples/tunnelling.py)). The transmission of the packet agrees with the exact result for this barrier to 4e-5.

![Packet before, during and after the barrier, and transmission against barrier height](docs/images/tunnelling.png)

**Two condensates that interfere** ([`condensate.py`](examples/condensate.py)). The ground state of a double well expands after the trap is switched off.

![Density of the condensate at three times](docs/images/condensate.png)

**Double slit** ([`double_slit.py`](examples/double_slit.py)). The colour is the modulus of the state, on its own scale in each frame.

![Modulus of the state at three times](docs/images/double_slit.png)

| Double well ([`bound_states.py`](examples/bound_states.py)) | Error against time step ([`convergence.py`](examples/convergence.py)) |
|:--:|:--:|
| ![Six lowest states of a double well](docs/images/bound_states.png) | ![Error of a coherent state after one period](docs/images/convergence.png) |

**A driven double well** ([`driven_double_well.py`](examples/driven_double_well.py)). A weak periodic tilt transfers population from the ground state to the first excited state and back. The dashed curve is the two-level Rabi prediction.

![First excited state population rising from zero to nearly one and returning to zero](docs/images/driven_double_well.png)

## Validation

| Check | Exact result | Agreement |
|---|---|---|
| Free Gaussian packet | closed form | 1e-10 |
| Coherent state, orders 2 and 4 | closed form | measured order within 0.05 |
| Oscillator pushed by a periodic force | classical trajectory | measured order within 0.1 |
| Packet through an Eckart barrier | analytic transmission | 1e-5 |
| Moving bright soliton | closed form | 1e-7 |
| Oscillator levels in 1D, 2D and 3D | $n + d/2$ | 1e-9 |
| Morse levels, with other `mass` and `hbar` | closed form | 1e-8 |
| Bright soliton as ground state | $\mu = -g^2/8$ | 1e-9 |
| Trapped condensate, strong interaction | Thomas-Fermi limit | 0.1 % |

These are the tolerances of the test suite, which runs on Linux, macOS and Windows.

## Report

A 17-page report explains the mathematics the library is built on, in two languages:

| | PDF | LaTeX source |
|---|---|---|
| English | [Discrete and Fast Fourier Transform](report-en.pdf) | [`latex/main_EN.tex`](latex/main_EN.tex) |
| Español | [Transformada de Fourier Discreta y Rápida](report-es.pdf) | [`latex/main_ES.tex`](latex/main_ES.tex) |

It derives the FFT, builds it in a recursive and an iterative form, and checks both against transforms known in closed form. Then it applies the FFT to the Schrödinger equation, stationary and in time, and finds the ground state of the harmonic oscillator. Its figures come from the first version of the code. The two functions are still here, in [`qfsplitstep.radix2`](src/qfsplitstep/radix2.py), written to be read.

## How it works

The kinetic term is diagonal in Fourier space and the potential in real space, so each step alternates between the two:

```math
e^{-iH\,dt/\hbar} = e^{-iV\,dt/2\hbar}\; e^{-iT\,dt/\hbar}\; e^{-iV\,dt/2\hbar} + O(dt^3)
```

Every factor has modulus one, so the norm is conserved for any `dt`. Order 4 chains three of these steps (Yoshida, 1990). Ground states minimise the energy with a preconditioned conjugate gradient, and bound states use LOBPCG from SciPy.

[`docs/method.md`](docs/method.md) has the details, and how to choose the grid and the time step.

## Limitations

- The box is periodic. Use an absorbing layer, or a box large enough for the packet not to reach the edge.
- One particle, or one condensate in the mean-field approximation. There is no spin and no magnetic field.
- Grids are uniform and Cartesian. Potentials with steep walls need a fine grid.

## Contributing

Bug reports and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the project and run the checks.

## Citation

See [CITATION.cff](CITATION.cff), or use "Cite this repository" on GitHub.

## Author

**Ali-Salem A. Rabah**

Project began as part of the coursework for *Mathematical and Numerical Complements* — Master's Degree in Physics: Radiation, Nanotechnology, Particles and Astrophysics, University of Granada, Spain.

## License

[MIT](LICENSE)
