"""
# helper_functions.py
Created on Sun Jul  6 00:45:13 2025
@author: kartikanimje
"""

import numpy as np
from .compute_transmission import compute_transmit
from scipy.constants import hbar, c, k
from .parameters import infito, wpito, gito, wg, ncell, alpha0, temp, temppv
from .dielectric_functions import emitter, cell, substrate_general, substrate_DLS

def Xi_TM_TE(beta, w, epsMat, z, a, b):
    # Assuming ComputeTransmission returns a 2D array T with size [i, 2]
    T = compute_transmit(a, b, w, beta * (w / c), epsMat, z, np.array([0]), np.array([0]))
    
    # Initialize T_modified as a 2D array of zeros, with the same number of rows as T
    T_modified = np.zeros(T.shape[0])

    # Compute the modified T values
    # 0 is for zl = 0 
    T_modified = ((T[0, 0] + T[0, 1]) * 4 * np.pi**2) / (beta * (w / c))

    return T_modified

def n(w, temp):
    # Define the Bose-Einstein distribution 
    return 1 / (np.exp(hbar * w / (k * temp)) - 1)

def energy(w, hbar):
    return (hbar / (4 * np.pi**2)) * w

# Drude + Semiconductor terms
# def integrand_general(beta, w, z, a, b, c, substrate_params):
#     """
#     Generalized integrand for multilayer setup.
#     substrate_params: List of dicts, each with {'wpsub', 'gsub', 'wgsub', 'alpha0sub', 'nsub'}
#     """
#     eps_mat = [
#         emitter(w, infito, wpito, gito),                        
#         1,                                      
#         cell(w, wg, alpha0, ncell, c), 
#     ]

#     # Add substrate layers
#     for layer in substrate_params:
#         eps_mat.append(substrate_general(w, layer['wpsub'], layer['gsub'], layer['wgsub'], 
#                                          layer['alpha0sub'], layer['nsub'], c))

#     eps_mat.append(1)  # Final vacuum layer

#     # Calculate the different parts of the integrand
#     part1 = Xi_TM_TE(beta, w, eps_mat, z, a, b)
#     part2 = beta
#     part3 = (w / c)**2
#     part4 = n(w, temp) - n(w, temppv)

#     # Return the final integrand as the product of the parts
#     integrand = part1 * part2 * part3 * part4
#     return integrand

# Drude + Lorentz + Semiconductor terms 
def integrand_general(beta, w, z, a, b, c, substrate_params):
    """
    Generalized integrand for multilayer setup.
    substrate_params: List of dicts, each with {'wpsub', 'gsub', 'f1', 'f2', 'w1', 'w2', 'gl1', 'gl2', 'wgsub', 'alpha0sub', 'nsub'}
    """
    eps_mat = [
        emitter(w, infito, wpito, gito),                          
        1,                                      
        cell(w, wg, alpha0, ncell, c), 
    ]

    # Add substrate layers
    for layer in substrate_params:
        eps_mat.append(substrate_DLS(w, layer['wpsub'], layer['gsub'], layer['f1'], layer['f2'], layer['w1'], layer['w2'], layer['gl1'], layer['gl2'], layer['wgsub'], layer['alpha0sub'], layer['nsub'], c))

    eps_mat.append(1)  # Final vacuum layer

    # Calculate the different parts of the integrand
    part1 = Xi_TM_TE(beta, w, eps_mat, z, a, b)
    part2 = beta
    part3 = (w / c)**2
    part4 = n(w, temp) - n(w, temppv)

    # Return the final integrand as the product of the parts
    integrand = part1 * part2 * part3 * part4
    return integrand

# # PEC
# def integrand_general(beta, w, z, a, b, c, substrate_params):
#     """
#     Generalized integrand for multilayer setup.
#     substrate_params: PEC
#     """
#     eps_mat = [
#         emitter(w, infito, wpito, gito),                       
#         1,                                      
#         cell(w, wg, alpha0, ncell, c), 
#     ]

#     # Add substrate layers
#     for layer in substrate_params:
#         eps_mat.append(1e10 + 1j*1e10)

#     eps_mat.append(1)  # Final vacuum layer

#     # Calculate the different parts of the integrand
#     part1 = Xi_TM_TE(beta, w, eps_mat, z, a, b)
#     part2 = beta
#     part3 = (w / c)**2
#     part4 = n(w, temp) - n(w, temppv)

#     # Return the final integrand as the product of the parts
#     integrand = part1 * part2 * part3 * part4
#     return integrand
