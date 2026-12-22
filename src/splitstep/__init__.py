"""Split-step Fourier solver for the Schrödinger and Gross-Pitaevskii equations."""

from splitstep.evolution import Evolution, absorbing_layer, evolve
from splitstep.grid import Grid
from splitstep.hamiltonian import Hamiltonian
from splitstep.states import gaussian_packet
from splitstep.stationary import ConvergenceError, GroundState, eigenstates, ground_state

__version__ = "0.1.0"

__all__ = [
    "ConvergenceError",
    "Evolution",
    "Grid",
    "GroundState",
    "Hamiltonian",
    "absorbing_layer",
    "eigenstates",
    "evolve",
    "gaussian_packet",
    "ground_state",
]
