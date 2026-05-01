"""Minimal example: compute photon-tunnelling probability xi(omega, beta).

Run from the repository root after installing with:

    python -m pip install -e .
    python examples/compute_xi_example.py
"""

import numpy as np
from scipy.constants import c, e, hbar

from nf_multilayers.helper_functions import Xi_TM_TE
from nf_multilayers.dielectric_functions import emitter, cell, substrate_general
from nf_multilayers.parameters import infito, wpito, gito, wg, alpha0, ncell, d

# Frequency and normalized in-plane wavevector
omega = 0.40 * e / hbar
beta = 5.0

# Simple multilayer stack:
# ITO emitter / vacuum gap / InAs cell / Drude-like substrate / vacuum
cell_thickness = 10e-9
substrate_thickness = 15e-9
z = np.array([d, d + cell_thickness, d + cell_thickness + substrate_thickness])

eps_emitter = emitter(omega, infito, wpito, gito)
eps_gap = 1.0
eps_cell = cell(omega, wg, alpha0, ncell, c)
eps_substrate = substrate_general(
    omega,
    wpsub=1.33 * e / hbar,
    gsub=0.0,
    wgsub=10.0 * e / hbar,
    alpha0sub=0.0,
    nsub=1.0,
    c=c,
)
eps_final = 1.0

eps_mat = [eps_emitter, eps_gap, eps_cell, eps_substrate, eps_final]

# Transmission from layer 0 to layer 2, corresponding to cell absorption in this example.
xi = Xi_TM_TE(beta, omega, eps_mat, z, a=0, b=2)

print(f"omega = {omega:.6e} rad/s")
print(f"beta  = {beta:.3f}")
print(f"xi    = {xi}")
