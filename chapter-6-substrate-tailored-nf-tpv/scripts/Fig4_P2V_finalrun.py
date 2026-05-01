"""
#Fig4_P2V_finalrun.py

Figure 4
Single layer optimization, three parameters
From 0.4 eV ITO, we assume that 
alpha02 = 0 (wgsub doesn't matters) 

Vary gsub  
Run 2 optimal param as init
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
    # x: [wpsub, gsub, wgsub, alpha0sub, nsub, thickness]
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
# x = [ 0 , 1, 10000]
# value = objective_function(x, grad=None)
# print(value)

###############################################################################
# Optimization setup for COBYLA (gradient-free)

gsub_initial_params_list_run2optimal = [
     # [15192674400.0, [1.33061747,  1.00000563, 15.41077669], 1e-4],
     # [19278911400.0, [1.33061746,  1.00000527, 15.41077669], 1e-4],
     # [24464186700.0, [1.33061745,  1.00000494, 15.41077669], 1e-4],
     # [31044098900.0, [1.33061751,  1.00000462, 15.41359083], 1e-4],
     # [39393750900.0, [1.33073165,  1.00000432, 15.42357935], 1e-4],
     # [49989133600.0, [1.33068643,  1.00000405, 15.4309852 ], 1e-4],
     # [63434261100.0, [1.33043959,  1.0000038 , 15.4497627 ], 1e-4],
     # [80495603700.0, [1.33026916,  1.00000355, 15.47167092], 1e-4],
     # [102145782000.0, [1.33025643,  1.00000332, 15.47931627], 1e-4],
     # [129619014000.0, [1.32988721,  1.00000311, 15.50394199], 1e-4],
     # [164481474000.0, [1.33023765,  1.00000291, 15.51987305], 1e-4],
     # [208720576000.0, [1.32994244,  1.00000273, 15.54692562], 1e-4],
     # [264858272000.0, [1.32994853,  1.00000255, 15.54850946], 1e-4],
     # [336094818000.0, [1.33032506,  1.00000239, 15.56840695], 1e-4],
     # [426491218000.0, [1.33032505,  1.00000224, 15.56840695], 1e-4],
     # [541200724000.0, [1.32984645,  1.0000021 , 15.64104974], 1e-4],
     # [686762613000.0, [1.3278177 ,  1.00000196, 16.43124181], 1e-4],
     # [871474974000.0, [1.3262141 ,  1.00000189, 17.22452517], 1e-4],
     # [1105867760000.0, [1.32547057,  1.00000184, 17.90566759], 1e-4],
     # [1403303060000.0, [1.32417443,  1.00000179, 18.53464962], 1e-4],
     # [1780736860000.0, [1.32538304,  1.00000165, 18.52637293], 1e-4],
     # [2259685630000.0, [1.33052318,  1.00000155, 18.6261078 ], 1e-4],
     # [2867452940000.0, [1.33038831,  1.00000149, 19.46780199], 1e-4],
     # [3638685960000.0, [1.33465077,  1.00000139, 19.50389226], 1e-4],
     # [4617350590000.0, [1.3327627 ,  1.00000136, 20.77912361], 1e-4],
     # [5859237840000.0, [1.33382147,  1.00000131, 22.12382299], 1e-4],
     # [7435144320000.0, [1.33565339,  1.00000127, 23.72794864], 1e-4],
     # [9434908200000.0, [1.33169924,  1.00000109, 40.94575362], 1e-4],
     # [10394535900000.0, [1.33587578,  1.00000095, 72.75375677], 1e-4],
     # [10634442800000.0, [ 1.33655749,   1.00000082, 128.56489311], 1e-4],
     # [10874349800000.0, [ 1.33714023,   1.00000071, 232.55347563], 1e-4],
     # [11354163600000.0, [ 1.33856232,   1.00000061, 420.54011812], 1e-4],
     # [15192674400000.0, [ 1.35834633,   1.00000051, 747.27488017], 1e-4],
     # [15952308100000.0,[1.36337072e+00, 1.00000043e+00, 1.33318030e+03], 1e-4],
     # [16711941800000.0,[1.36904247e+00, 1.00000037e+00, 2.26964766e+03], 1e-3],
     # [17471575600000.0, [1.37648009e+00, 1.00000032e+00, 3.88685884e+03],1e-3],
     # [17927355800000.0,[1.38206710e+00, 1.00000030e+00, 3.89392642e+03], 1e-3],
     # [18890348000000.0,[1.39872702e+00, 1.00000027e+00, 3.90622594e+03], 1e-3],
     # [19838147600000.0,[1.41509404e+00, 1.00000025e+00, 3.90856286e+03], 1e-3],
     # [20312047400000.0,[1.42091779e+00, 1.00000023e+00, 3.91580539e+03], 1e-3],
     # [20319452100000.0,[1.42120375e+00, 1.00000022e+00, 3.91781849e+03], 1e-3],
     # [20323154400000.0,[1.42129931e+00, 1.00000020e+00, 3.91706846e+03], 1e-3],
     # [20325005600000.0,[1.42129931e+00, 1.00000019e+00, 3.91706846e+03], 1e-3],
     # [20325931200000.0,[1.42129931e+00, 1.00000017e+00, 3.91706846e+03], 1e-3],
     # [20326394000000.0,[1.42130783e+00, 1.00000016e+00, 3.91578852e+03], 1e-3],              
    [2.03268568e+13, [0., 1., 10.], 1e-3],                 
    [2.05489973e+13, [0., 1., 10.], 1e-3],
    [3.81622727E+13, [0., 1., 10.], 1e-3],
    [9.58592950E+13, [0., 1., 10.], 1e-3],
    [2.40787662E+14, [0., 1., 10.], 1e-3],
    [6.04831262E+14, [0., 1., 10.], 1e-3],
    [1.51926744E+15, [0., 1., 10.], 1e-3],
]

# Store results
all_optimal_params = []
all_gsub_values = []
all_gsub_values_eV = []
all_psi_opt = []  

# Loop through gsub_list
for gsub, init_param, ftol in gsub_initial_params_list_run2optimal:

    best_result[0] = np.inf
    best_x[0] = None

    # Bounds for current run
    param_lower_bounds = [0 * init_param[0], 1, 0.1 * init_param[2]]
    # param_upper_bounds = [3 * p for p in init_param]
    param_upper_bounds = [5, 5, 3 * init_param[2]] #For vacuum init especially

    # Set up optimizer 
    opt = nlopt.opt(nlopt.LN_COBYLA, n_param * num_layers)
    opt.set_min_objective(objective_function)
    opt.set_lower_bounds(param_lower_bounds)
    opt.set_upper_bounds(param_upper_bounds)
    opt.set_xtol_rel(1e-3)
    opt.set_ftol_rel(ftol)
    opt.set_maxeval(100)

    print(f"\n--- Optimization for gsub = {gsub*hbar/e:.2e} ---")

    # Run optimization
    start_time = time.time()
    optimal_params = opt.optimize(init_param)
    optimal_value = opt.last_optimum_value()
    num_iterations = opt.get_numevals()
    end_time = time.time()

    # Print and store results
    print("Initial parameters:", init_param)
    print("Function tolerance:", ftol)
    print("Optimal parameters:", best_x[0])
    print("Optimal objective function value:", -best_result[0])
    print("Number of iterations:", num_iterations)
    print("Runtime (seconds):", end_time - start_time)
    
    all_psi_opt.append(-best_result[0])
    all_optimal_params.append(best_x[0])
    all_gsub_values.append(gsub)
    all_gsub_values_eV.append(gsub*hbar/e)
    


# # Save results to CSV
output_file = "Fig4_final_opt_vac_results_21Jul2025.csv"
with open(output_file, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["gsub_rads-1", "gsub_eV", "wpsub_eV", "nsub", "thickness_nm", "Psi_opt_Wcm-2"])

    for gsub_val, gsub_eV_val, params, psi_opt in zip(all_gsub_values, all_gsub_values_eV, all_optimal_params, all_psi_opt):
        wpsub, nsub, thickness = np.array(params)
        writer.writerow([gsub_val, gsub_eV_val, wpsub, nsub, thickness, psi_opt])


# Save results to .mat file
# output_mat_file = "Fig4_final_opt_results_20Jul2025.mat"

# wpsub_list = []
# nsub_list = []
# thickness_list = []

# for params in all_optimal_params:
#     wpsub, nsub, thickness = np.array(params)
#     wpsub_list.append(wpsub)
#     nsub_list.append(nsub)
#     thickness_list.append(thickness)

# # Prepare dictionary for saving
# mat_data = {
#     "gsub_rads": np.array(all_gsub_values),
#     "gsub_eV": np.array(all_gsub_values_eV),
#     "wpsub_eV": np.array(wpsub_list),
#     "nsub": np.array(nsub_list),
#     "thickness_nm": np.array(thickness_list),
#     "Psi_opt_Wcm2": np.array(all_psi_opt),
# }

# # Save to .mat file
# savemat(output_mat_file, mat_data)