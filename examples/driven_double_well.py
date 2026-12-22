"""Resonant drive of a double well with a time-dependent potential.

Writes ``driven_double_well.png``. In natural units (hbar = 1), drive at
the gap between the two lowest levels to transfer population between them.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qfsplitstep import Grid, Hamiltonian, eigenstates, evolve

IMAGES = Path(__file__).parents[1] / "docs" / "images"


def main():
    grid = Grid(128, 12.0)
    (x,) = grid.coordinates
    # A lower barrier than in bound_states.py gives a larger gap and a shorter run.
    well = (x**2 - 1) ** 2 / 4
    energies, (ground, excited) = eigenstates(Hamiltonian(grid, well), 2)
    gap = energies[1] - energies[0]

    # For a drive F x cos(gap t), the two-level Rabi frequency is F |<1|x|0>|.
    dipole = abs(grid.integrate(excited * x * ground))
    rabi_frequency = 0.02 * gap
    force = rabi_frequency / dipole

    def potential(x, t):
        return well + force * x * np.cos(gap * t)

    system = Hamiltonian(grid, potential, time_dependent=True)
    # One Rabi period spans 50 drive cycles. Save several samples per drive cycle.
    period = 2 * np.pi / rabi_frequency
    steps = 12_000
    result = evolve(system, ground, dt=period / steps, steps=steps, save_every=10)
    population = abs((result.states @ excited) * grid.cell_volume) ** 2
    # The resonant two-level prediction neglects higher states and counter-rotating terms.
    prediction = np.sin(rabi_frequency * result.times / 2) ** 2
    print(f"Maximum population difference: {max(abs(population - prediction)):.4f}")

    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    axis.plot(result.times, population, label="split-step evolution", color="#0072B2")
    axis.plot(result.times, prediction, "--", label="two-level prediction", color="#D55E00")
    axis.set(xlabel="time", ylabel="first excited state population", ylim=(-0.03, 1.03))
    axis.legend(frameon=False)
    figure.savefig(IMAGES / "driven_double_well.png", dpi=150)


if __name__ == "__main__":
    main()
