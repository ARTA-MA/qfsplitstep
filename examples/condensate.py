"""Two condensates released from separate traps overlap and interfere.

Finds the ground state of the Gross-Pitaevskii equation in a double well,
removes the potential and lets the gas expand. Writes ``condensate.png``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qfsplitstep import Grid, Hamiltonian, evolve, ground_state

IMAGES = Path(__file__).parents[1] / "docs" / "images"


def main():
    grid = Grid((384, 256), (48.0, 32.0))
    trap = Hamiltonian(
        grid, lambda x, y: (x**2 + y**2) / 2 + 40 * np.exp(-((x / 1.5) ** 2)), interaction=300.0
    )
    start = ground_state(trap)
    print(f"chemical potential {start.chemical_potential:.6f}, {start.iterations} iterations")
    free = Hamiltonian(grid, interaction=300.0)
    result = evolve(free, start.state, dt=0.002, steps=1000, save_every=500)

    x, y = (axis.ravel() for axis in grid.coordinates)
    window = np.ix_(abs(x) <= 16, abs(y) <= 12)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, layout="constrained")
    for axis, density, time in zip(axes, result.density, result.times, strict=True):
        axis.imshow(density[window].T, extent=(-16, 16, -12, 12), origin="lower", cmap="magma")
        axis.set(title=f"t = {time:.0f}", xlabel="x")
    axes[0].set_ylabel("y")
    figure.savefig(IMAGES / "condensate.png", dpi=150)


if __name__ == "__main__":
    main()
