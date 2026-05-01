"""
# config.py
Created on Sat Jul  5 18:57:23 2025
@author: kartikanimje
"""

import numpy as np # autograd.numpy 
from scipy.constants import hbar, c
from .helper_functions import integrand_general, energy
from .parameters import beta_upper, w_num # beta_num


# Manual trapezoidal integration function
# def trapezoidal_integration(values, x):
#     dx = x[1] - x[0]
#     return dx * (0.5 * values[0] + np.sum(values[1:-1]) + 0.5 * values[-1])

def trapezoidal_integration(values, x):
    N = len(values) - 1
    total_int = 0
    for i in range(N):
        dx = x[i + 1] - x[i]
        integral = dx * (values[i] + values[i + 1]) / 2
        total_int += integral
    return total_int

def beta_integration(z, a, b, w, substrate_params):
    """
    Inner integration over beta with general epsilon_sub for multilayer setup.
    """
    beta_values = np.concatenate([
    np.linspace(1e-2, 0.99999, 20),  # Linear space from 1e-2 to 0.99999
    np.linspace(1.00001, 5, 20),    # Linear space from 1.00001 to 5
    np.logspace(np.log10(5), np.log10(beta_upper), 20)   # Logarithmic space from 5 to beta_upper
    ])
    
    #beta_values = np.linspace(1e-2, beta_upper, beta_num)  # Discretize beta range
    
    integrand_values = np.array([
        integrand_general(beta, w, z, a, b, c, substrate_params)
        for beta in beta_values
    ])
    # Perform manual trapezoidal integration
    return trapezoidal_integration(integrand_values, beta_values)

def integrate_over_w_with_energy(z, a, b, w_min, w_max, substrate_params):
    """
    Computes integration over angular frequency w, including multilayer parameters.
    substrate_params: List of dictionaries for substrate layers.
    """
    w_values = np.linspace(w_min, w_max, w_num)  # Discretize w range
    integrand_values = np.array([
        beta_integration(z, a, b, w, substrate_params) * energy(w, hbar)
        for w in w_values
    ])
    return trapezoidal_integration(integrand_values, w_values)
