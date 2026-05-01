"""
# PEC_objective_vs_delta.py
Created on Sun Jul  6 12:21:46 2025
@author: kartikanimje
"""

# Allow running this script directly from the repository root without installing the package.
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

# Import functions and constants
from scipy.constants import e, hbar
from nf_multilayers.config import integrate_over_w_with_energy
from nf_multilayers.parameters import a, bcellref, bref, d, w_min, w_max

# Global variables
n_param = 3
num_layers = 1
gap = 10e-9
x = [1.36, 1, 100] #[wp2, epsreal2, thickness] Fixed x since it doesn't matter for PEC

def construct_z(vacuum_thickness, cell_thickness, substrate_params):
    """
    Constructs the z array based on layer thicknesses.
    """
    z = [0]  # Start at z=0 (emitter layer)
    z.append(z[-1] + vacuum_thickness)   # Add vacuum gap
    z.append(z[-1] + cell_thickness)     # Add cell
    for layer in substrate_params:
        z.append(z[-1] + layer['thickness'])  # Add substrate layers
    return z

def objective_function(x, grad=None):
    """
    Objective function for multilayer optimization.
    x: Flat list of parameters for all substrate layers.
    """
    global delta
    
    gsub = 0
    alpha0sub = 0
    wgsub = 1.25

    # Extract substrate parameters from x
    # x: [wp2, g2, wg2, alpha02, epsreal2, thickness]
    substrate_params = []
    for i in range(num_layers):
        wpsub, nsub, thickness = x[i * n_param:(i + 1) * n_param] * \
            np.array([e / hbar, 1, 1e-9])
        substrate_params.append({'wpsub': wpsub, 'gsub': gsub, 'wgsub': wgsub,
                                'alpha0sub': alpha0sub, 'nsub': nsub, 'thickness': thickness})

    # Construct z array
    z = construct_z(d, delta * d, substrate_params)  

    scaling_factor = 1e-4

    q_cell = integrate_over_w_with_energy(z, a, bcellref, w_min, w_max, substrate_params) - \
        integrate_over_w_with_energy(
            z, a, bref, w_min, w_max, substrate_params)

    q_ref = integrate_over_w_with_energy(
        z, a, bref, w_min, w_max, substrate_params)

    # Compute objective function
    result = q_cell - q_ref

    res = -result * scaling_factor
    
    return res


# List of delta values
delta_values = [
    0.1,
    0.14508,
    0.21049,
    0.30539,
    0.48626,
    0.70548,
    1,
    1.0235,
    1.4850,
    2.1544,
    3.1257,
    4.5349,
    6.5793,
    10.4760,
    15.1990,
    22.0510,
    25,
    30,
    31.993,
    46.416,
    67.342,
    97.701,
    141.75,
    225.7,
    327.45,
    475.08,
    689.26,
    1000
]

# Evaluate and print
results = []

for delta in delta_values:
    value = objective_function(x, grad=None)
    results.append({'delta': delta, 'objective': -value})
    print(f"PEC objective function value for delta = {delta}: {-value}\n")

# Save to CSV
df = pd.DataFrame(results)
df.to_csv("PEC_psi_vs_delta.csv", index=False)