"""
# Fig2_optimal_substrate.py
Created on Sat Jul  5 19:32:10 2025
@author: kartikanimje

This script can work with any value of ITO provided the parameters are changed 
in parameters.py

Figure 2
Single layer optimization, three parameters
g2 = 0
alpha02 = 0 
wg2 doesn't matters  

"""

# Allow running this script directly from the repository root without installing the package.
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import time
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



# NLOPT (especially with LN_COBYLA) returns the last evaluated point, not necessarily the best.
best_result = [np.inf]
best_x = [None]

def objective_function(x, grad=None):
    """
    Objective function for multilayer optimization.
    x: Flat list of parameters for all substrate layers.
    """
    global best_result, best_x
    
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
    
    # Track best result
    if res < best_result[0]:
        best_result[0] = res
        best_x[0] = x.copy()
    
    print(x, res)
    
    return res

# delta = 25 
# x =[   4.14772123  ,  1.68376953 , 100]
# value = objective_function(x, grad=None)
# print(value)

###############################################################################
# Optimization setup for COBYLA (gradient-free)

# Run 1
# [delta, [wpsub, nsub, thickness]]
# List of initial paramters Run 2 for the case: wpito = 0.55 eV (no infito)
#delta_initial_params_list = [
    # (0.1    , [ 0.8842204 ,  1.27101447,  19.80125898]  , 1e-5),         #ftol_rel = 1e-5
    # (0.14508, [ 1.01999803,  1.5003034 ,  30.68399079]  , 1e-5),
    # (0.21049, [ 1.03587282,  1.37139702,  22.01205267]  , 1e-5),
    # (0.30539, [ 1.16169551,  1.43978034,  13.36180502]  , 1e-5),
    # (0.48626, [ 1.36714661,  1.49238619,  7.49997798]   , 1e-5),
    # (0.70548, [ 1.38138857,  1.48889159,  10.99950811]  , 1e-5),
    #(1      ,  [ 1.3306171 ,  1.00000684,  15.40813452], 1e-5),         #Point added [ 1.3548569 ,  1.        ,  13.09254046]
    # (1.0235 , [ 1.38480441,  1.24281088,  13.120858  ]  , 1e-4),         #ftol_rel = 1e-4
    # (1.485  , [ 1.38897593,  1.26294546,  19.92501507]  , 1e-4),         
    # (2.1544 , [ 1.40613001,  1.27241338,  24.06953964]  , 1e-4),
    # (3.1257 , [ 1.40547081,  1.27232995,  35.68409547]  , 1e-4),
    # (4.5349 , [ 1.4051617 ,  1.23150067,  51.08852339]  , 1e-4),
    # (6.5793 , [ 2.01093815,  1.42944458,  28.52158496]  , 1e-3),         #ftol_rel = 1e-3
    # (10.4760, [ 1.54317406,  1.90119423,  1188.44404901], 1e-3),
    # (15.1990, [ 1.74186025,  1.90078969,  708.69806084] , 1e-3),      
    # (22.0510, [ 3.36221076,  1.29389037,  541.47806028] , 1e-3),
    # (25     , [ 6.91280497,   1.5090651,  283.82507846] , 1e-3),         #End point added (comparable to PEC)
    # (30     , [ 6.91280497,   1.5090651,  283.82507846] , 1e-3),         #End point added (comparable to PEC)
    # (31.993     , [ 6.91280497,   1.5090651,  283.82507846] , 1e-3),         #End point added (comparable to PEC)
    # (46.416     , [ 6.91280497,   1.5090651,  283.82507846] , 1e-3),         #End point added (comparable to PEC)
    # (67.342     , [ 6.91280497,   1.5090651,  283.82507846] , 1e-3),         #End point added (comparable to PEC)
#]

# Run 2
delta_initial_params_list = [
 # (0.1,         [ 0.83865419,  1.02852084, 18.3396638 ],          1e-05),
 # (0.14508,   [ 0.99480224,  1.62004842, 23.85474098  ],          1e-05),
 # (0.21049,   [ 1.03572567,  1.35869514, 22.63902057  ],          1e-05),
 # (0.30539,   [ 1.15974695,  1.42609379, 13.36747434  ],          1e-05),
 # (0.48626,   [1.4105379 , 1.55148149, 8.46783906  ],             1e-05),
 # (0.70548,   [ 1.36810535,  1.47067817, 11.27416107  ],          1e-05),
 # (1,         [ 1.33061709,  1.00000641, 15.40813452  ],          1e-05),
 # (1.0235,    [ 1.36737085,  1.26489568, 15.21059816  ],          0.0001),
 # (1.485,     [ 1.38461225,  1.24574097, 20.68217085  ],          0.0001),
 # (2.1544,    [ 1.38365786,  1.25125218, 40.88790236  ],          0.0001),
 # (3.1257,    [ 1.39375761,  1.25310122, 60.6484805   ],          0.0001),
 # (4.5349,    [ 1.40667814,  1.27806755, 83.29816957  ],          0.0001),
 (6.5793,    [ 1.49752142 , 1.30574524 , 60.21051217],          0.001),
 # (10.476,    [1.54470927e+00, 1.89780063e+00, 3.58448703e+03  ], 0.001),
 # (15.199,    [1.66257399e+00, 1.77048735e+00, 2.12699747e+03  ], 0.001),
 # (22.051,    [2.49355378e+00, 1.45048684e+00, 1.78598677e+03  ], 0.001),
 # (25,        [  4.11966469,   1.78620423, 778.49600638  ],       0.001),
 # (30,        [326.63003483,   1.         ,182.51076627],       0.001)
]

# delta_optimal_params_list = []

# Loop over different delta and inital_params values
for delta, initial_params, ftol in delta_initial_params_list:
    
    # Reset best result for each delta run
    best_result[0] = np.inf
    best_x[0] = None
    
    # Bounds
    param_lower_bounds = [0 * initial_params[0], 1, 0.1 * initial_params[2]]
    param_upper_bounds = [3 * p for p in initial_params]
    
    # Update NLOPT optimizer with new bounds
    opt = nlopt.opt(nlopt.LN_COBYLA, n_param * num_layers)
    opt.set_min_objective(objective_function)
    opt.set_lower_bounds(param_lower_bounds)
    opt.set_upper_bounds(param_upper_bounds)
    opt.set_xtol_rel(1e-3)
    opt.set_ftol_rel(ftol)
    opt.set_maxeval(100)

    print(f"\n--- Optimization for delta = {delta} ---")
    
    # Run optimization
    start_time = time.time()
    optimal_params = opt.optimize(initial_params)
    optimal_value = opt.last_optimum_value()
    num_iterations = opt.get_numevals()
    end_time = time.time()
    

    print("Initial parameters:", initial_params)
    print("Function tolerance:", ftol)
    # print("Last parameters from NLOPT:", optimal_params)
    # print("Last objective function value:", -optimal_value)
    print("Optimal parameters:", best_x[0])
    print("Optimal objective function value:", -best_result[0])
    print("Number of iterations:", num_iterations)
    print("Runtime (seconds):", end_time - start_time)
    
    # delta_optimal_params_list.append((delta, best_x[0], ftol))

# Extract results and store in a DataFrame
# results = []
# for delta, optimal_params, ftol in delta_optimal_params_list:
#     wpsub = optimal_params[0]
#     nsub = optimal_params[1]
#     thickness = optimal_params[2]
#     # obj_value = -best_result[0]  # Negate since we minimized the negative

#     results.append({
#         "delta": delta,
#         "wpsub_eV": wpsub,
#         "nsub": nsub,
#         "thickness_nm": thickness,
#         # "Psi_Wcm_2": obj_value
#     })

# df = pd.DataFrame(results)
# df.to_csv("Fig2_optimal_substrate_results.csv", index=False)


###############################################################################
'''
NOTES

Why use np.inf?
The first result computed by the objective function (which will be a finite number) 
is guaranteed to be less than np.inf. This ensures that the first result always 
gets stored as the “best so far”. Then, on each subsequent call, only 
better (smaller) values replace it.

'''