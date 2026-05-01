"""Utilities for multilayer near-field photon-tunnelling calculations.

This package contains research-code routines used for computing the photon-
tunnelling probability xi(omega, beta) in one-dimensional planar multilayer
near-field radiative-transfer structures, with application scripts for
substrate-tailored near-field thermophotovoltaics.
"""

from .compute_transmission import compute_transmit
from .helper_functions import Xi_TM_TE

__all__ = ["compute_transmit", "Xi_TM_TE"]
__version__ = "0.1.0"
