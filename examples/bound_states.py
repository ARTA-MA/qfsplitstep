"""Lowest states of a double well, and the splitting between the first two.

Writes ``bound_states.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qfsplitstep import Grid, Hamiltonian, eigenstates

IMAGES = Path(__file__).parents[1] / "docs" / "images"


def main():
    grid = Grid(512, 12.0)
    (x,) = grid.coordinates
    system = Hamiltonian(grid, lambda x: (x**2 - 4) ** 2 / 4)
    energies, states = eigenstates(system, 6)
    for level, energy in enumerate(energies):
        print(f"E_{level} = {energy:.8f}")
    print(f"tunnel splitting: {energies[1] - energies[0]:.2e}")

    figure, axis = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    axis.plot(x, system.potential(), color="black", linewidth=1)
    for level, (energy, state) in enumerate(zip(energies, states, strict=True)):
        color = "#0072B2" if level % 2 == 0 else "#D55E00"
        axis.axhline(energy, color="0.8", linewidth=0.8, zorder=0)
        axis.plot(x, energy + 0.45 * state * np.sign(state[x > 0][20]), color=color)
    axis.plot([], [], color="#0072B2", label="even")
    axis.plot([], [], color="#D55E00", label="odd")
    axis.set(xlim=(-4.2, 4.2), ylim=(0, 7.8), xlabel="x", ylabel="energy")
    axis.legend(frameon=False, loc="upper center", ncols=2)
    figure.savefig(IMAGES / "bound_states.png", dpi=150)


if __name__ == "__main__":
    main()
