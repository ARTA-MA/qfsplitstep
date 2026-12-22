# splitstep

[![CI](https://github.com/Alisama20/splitstep/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/splitstep/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Recursive and iterative FFT in Python, and the ground state of the quantum harmonic oscillator computed with them.

```bash
pip install git+https://github.com/Alisama20/splitstep
```

```python
from splitstep.radix2 import fft_iterative, fft_recursive

spectrum = fft_iterative([1, 0, 0, 0])
```

A general solver for the Schrödinger equation is on its way, see [#4](https://github.com/Alisama20/splitstep/issues/4).

The project began as coursework at the University of Granada. The original code and report are in the tag [`coursework`](https://github.com/Alisama20/splitstep/tree/coursework).
