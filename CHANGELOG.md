# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Before 1.0 a minor version can change the interface.

## [Unreleased]

### Added

- A time-dependent double-well example comparing the first excited state population with the Rabi prediction.

## [0.2.0] - 2026-12-22

### Changed

- The package is now `qfsplitstep`. It was `splitstep` in 0.1.0. Only the name in the imports changes.

### Added

- The report on the FFT and its use in quantum mechanics, in English and Spanish, with its LaTeX source.

## [0.1.0] - 2026-12-22

First release as an installable package.

### Added

- `Grid`, `Hamiltonian` and `gaussian_packet`, in 1D, 2D and 3D and in any units.
- `evolve`: split-step evolution of order 2 and 4, with static or time-dependent potentials, contact interaction and absorbing layers.
- `ground_state`: lowest state with or without interaction.
- `eigenstates`: lowest states of a linear Hamiltonian.
- Examples of tunnelling, a double slit, bound states, interference of condensates and convergence.

### Changed

- The FFT functions are now `splitstep.radix2.fft_recursive` and `splitstep.radix2.fft_iterative`.

### Fixed

- The FFT functions refuse empty and multidimensional input. Before, an empty signal caused endless recursion, and a matrix gave a wrong result without an error.
- The rounding error of the FFT functions no longer grows with the length of the signal.

### Removed

- The harmonic oscillator script, the plots of discrete transforms and the coursework report. They are in the tag `coursework`.

[Unreleased]: https://github.com/Alisama20/qfsplitstep/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Alisama20/qfsplitstep/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/qfsplitstep/releases/tag/v0.1.0
