"""
# dielectric_functions.py
Created on Sun Jul  6 01:06:44 2025
@author: kartikanimje
"""

import numpy as np

def emitter(w, inf, wp, g): 
    eps = inf*(1 - (wp**2) / (w**2 + 1j * g * w)) 
    return eps

def cell(w, wg, alpha0, ncell, c):   
    if w < wg:
        alphacell = 0
    else:
        alphacell = alpha0 * np.sqrt((w - wg) / wg)
    epscell = (ncell + 1j * alphacell / (2 * (w / c)))**2
    return epscell

def substrate_general(w, wpsub, gsub, wgsub, alpha0sub, nsub, c):
   
    # Drude model for free electron contribution (typically for metals or doped semiconductors)
    eps_drude = - (wpsub**2) / (w**2 + 1j * gsub * w)
    
    # Semiconductor/InAs model for bound electron contribution (absorption near bandgap)
    if w < wgsub:
        alphasub = 0  # No absorption below the bandgap
    else:
        alphasub = alpha0sub * np.sqrt((w - wgsub) / wgsub)  # Absorption onset above the bandgap
    
    eps_semi = (nsub + 1j * alphasub / (2 * (w / c)))**2

    # Combined dielectric function: sum of Drude and InAs contributions
    epsilon_combined = eps_drude + eps_semi
    return epsilon_combined

def substrate_DLS(w, wpsub, gsub, f1, f2, w1, w2, gl1, gl2, wgsub, alpha0sub, nsub, c):

    # Drude model for free electron contribution (typically for metals or doped semiconductors)
    eps_drude = - (wpsub**2) / (w**2 + 1j * gsub * w)
    
    # Two Lorentz terms 
    eps_lorentz = (f1 * w1**2 / (w1**2 - w**2 - 1j * w * gl1)) + \
               (f2 * w2**2 / (w2**2 - w**2 - 1j * w * gl2))
    
    # Semiconductor/InAs model for bound electron contribution (absorption near bandgap)
    if w < wgsub:
        alphasub = 0  # No absorption below the bandgap
    else:
        alphasub = alpha0sub * np.sqrt((w - wgsub) / wgsub)  # Absorption onset above the bandgap
    
    eps_inas = (nsub + 1j * alphasub / (2 * (w / c)))**2

    # Combined dielectric function: sum of Drude and InAs contributions
    epsilon_combined = eps_drude + eps_lorentz + eps_inas
    return epsilon_combined