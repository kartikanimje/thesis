"""
#Fig4_P2V_prev_init.py

Figure 4
Single layer optimization, three parameters
From 0.4 eV ITO, we assume that 
alpha0sub = 0 (wgsub doesn't matters) 

Vary g2  
"""

# Allow running this script directly from the repository root without installing the package.
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import time
import csv
from scipy.io import savemat
from scipy.constants import e, hbar

# NLOPT
try:
    import nlopt
except ImportError:
    raise ImportError("Please install NLOPT for optimization.")

# FUNCTIONS
from nf_multilayers.config import integrate_over_w_with_energy
from nf_multilayers.parameters import a, bcellref, bref, d, w_min, w_max

# Objective function for multilayer optimization
# Parameters 
n_param = 3
num_layers = 1
delta = 1

# NLOPT (especially with LN_COBYLA) returns the last evaluated point, not necessarily the best.
best_result = [np.inf]
best_x = [None]

def construct_z(vacuum_thickness, cell_thickness, substrate_params):
    """
    Constructs the z array based on layer thicknesses.
    """
    z = [0]  # Start at z=0 (emitter layer)
    z.append(z[-1] + vacuum_thickness)   # Add vacuum gap
    z.append(z[-1] + cell_thickness)     # Add cell
    for layer in substrate_params:
        # Add substrates (backed by semi-infinite vacuum)
        z.append(z[-1] + layer['thickness'])
    return z

def objective_function(x, grad=None):
    """
    Objective function for multilayer optimization.
    x: Flat list of parameters for all substrate layers.
    """
    
    global best_result, best_x
   
    alpha0sub = 0
    wgsub = 1.25

    # Extract substrate parameters from x
    # x: [wpsub, g2, wgsub, alpha0sub, nsub, thickness]
    substrate_params = []
    for i in range(num_layers):
        wpsub, nsub, thickness = x[i * n_param:(i + 1) * n_param] * \
            np.array([e / hbar, 1, 1e-9])
        substrate_params.append({'wpsub': wpsub, 
                                 'gsub': gsub, 
                                 'wgsub': wgsub,
                                 'alpha0sub': alpha0sub, 
                                 'nsub': nsub, 
                                 'thickness': thickness})
        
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
    
    # Track best result
    if res < best_result[0]:
        best_result[0] = res
        best_x[0] = x.copy()
    
    # print(x, res)
    
    return res

# gsub = 2
# x = [ 0 , 1, 10]
# value = objective_function(x, grad=None)
# print(value)

###############################################################################
# Optimization setup for COBYLA (gradient-free)

gsub_list = [
    1.51926744E+10,
    1.92789114E+10,
    2.44641867E+10,
    3.10440989E+10,
    3.93937509E+10,
    4.99891336E+10,
    6.34342611E+10,
    8.04956037E+10,
    1.02145782E+11,
    1.29619014E+11,
    1.64481474E+11,
    2.08720576E+11,
    2.64858272E+11,
    3.36094818E+11,
    4.26491218E+11,
    5.41200724E+11,
    6.86762613E+11,
    8.71474974E+11,
    1.10586776E+12,
    1.40330306E+12,
    1.78073686E+12,
    2.25968563E+12,
    2.86745294E+12,
    3.63868596E+12,
    4.61735059E+12,
    5.85923784E+12,
    7.43514432E+12,
    9.43490820E+12,
    1.03945359E+13,
    1.06344428E+13,
    1.08743498E+13,
    1.13541636E+13,
    1.51926744E+13,
    1.59523081e+13,                 # Point added: 1.05e-2 eV
    1.67119418e+13,                 # Point added: 1.10e-2 eV
    1.74715756e+13,                 # Point added: 1.15e-2 eV
    1.79273558e+13,                 # Point added: 1.18e-2 eV 
    1.88903480e+13,                 # Point added: 1.243e-2 eV
    1.98381476e+13, #added (higher than vac)
    2.03120474e+13, #added  (higher than vac)
    2.03194521e+13, #added (higher than vac)
    2.03231544e+13, #added (higher than vac)
    2.03250056e+13, #added (higher than vac)
    2.03259312e+13,  #added (higher than vac)
    2.03263940e+13,  #added (slightly higher than vac)
    # 2.03268568e+13, #added (slightly lower than vac)
    # 2.05489973e+13, #added (lower than vac)
    # 3.81622727E+13,
    # 9.58592950E+13,
    # 2.40787662E+14,
    # 6.04831262E+14,
    # 1.51926744E+15,
]

# Initialization: Optimal parameters for delta = 1, g2 = 0
init_param = [ 1.33061708,  1.00000601, 15.40813452]  # wpsub (eV), nsub, thickness (nm)
# init_param = [0,  1. , 10]  # Vacuum (but the upper bound for wpopt = 0)


# Vacuum objective function for delta = 1
# psi_vac = 36.32339912050155
# psi_pec = 

# Tolerance setting for all runs
ftol = 1e-4 

# Store results
# all_optimal_params = []
# all_g2_values_eV = []
# all_psi_opt = []  

gamma_optimal_params_list = [] #for final run

# Loop through g2_list
for idx, gsub in enumerate(gsub_list):

    best_result[0] = np.inf
    best_x[0] = None

    # Bounds for current run
    param_lower_bounds = [0 * init_param[0], 1, 0.1 * init_param[2]]
    param_upper_bounds = [3 * p for p in init_param]

    # Set up optimizer
    opt = nlopt.opt(nlopt.LN_COBYLA, n_param * num_layers)
    opt.set_min_objective(objective_function)
    opt.set_lower_bounds(param_lower_bounds)
    opt.set_upper_bounds(param_upper_bounds)
    opt.set_xtol_rel(1e-3)
    opt.set_ftol_rel(ftol)
    opt.set_maxeval(100)

    print(f"\n--- Optimization for gsub = {gsub*hbar/e:.3e} ---")

    # Run optimization
    start_time = time.time()
    optimal_params = opt.optimize(init_param)
    optimal_value = opt.last_optimum_value()
    num_iterations = opt.get_numevals()
    end_time = time.time()

    # Print and store results
    print("Damping rate:", gsub)
    print("Initial parameters:", init_param)
    print("Optimal parameters:", best_x[0])
    print("Optimal objective function value:", -best_result[0])
    print("Number of iterations:", num_iterations)
    print("Runtime (seconds):", end_time - start_time)
    
    # all_psi_opt.append(-best_result[0])
    # all_optimal_params.append(best_x[0])
    # all_g2_values_eV.append(g2*hbar/echarge)
    
    gamma_optimal_params_list.append((gsub, best_x[0], ftol))

    # Update init_param for next iteration
    init_param = best_x[0]
    

# Save results to CSV
# output_file = "Fig4_optimization_results_newITO_29Jun2025.csv"
# with open(output_file, mode="w", newline="") as file:
#     writer = csv.writer(file)
#     writer.writerow(["g2_rads-1", "g2_eV", "wpopt_eV", "epsrealopt", "thickness_nm", "Psi_opt_Wcm-2"])

#     for g2_val, g2_eV_val, params, psi_opt in zip(g2_list, all_g2_values_eV, all_optimal_params, all_psi_opt):
#         wpopt, epsrealopt, thickness = np.array(params)
#         writer.writerow([g2_val, g2_eV_val, wpopt, epsrealopt, thickness, psi_opt])


# # Save results to .mat file
# output_mat_file = "Fig4_optimization_results_newITO_29Jun2025.mat"

# wpopt_list = []
# epsrealopt_list = []
# thickness_list = []

# for params in all_optimal_params:
#     wpopt, epsrealopt, thickness = np.array(params)
#     wpopt_list.append(wpopt)
#     epsrealopt_list.append(epsrealopt)
#     thickness_list.append(thickness)

# # Prepare dictionary for saving
# mat_data = {
#     "g2_rads": np.array(g2_list),
#     "g2_eV": np.array(all_g2_values_eV),
#     "wpopt_eV": np.array(wpopt_list),
#     "epsrealopt": np.array(epsrealopt_list),
#     "thickness_nm": np.array(thickness_list),
#     "Psi_opt_Wcm2": np.array(all_psi_opt),
# }

# # Save to .mat file
# savemat(output_mat_file, mat_data)