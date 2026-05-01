"""
parameters.py
Created on Sun Jul  6 00:49:29 2025
@author: kartikanimje
"""

from scipy.constants import e, hbar

# Emiiter 
infito = 4
wpito =  0.45*e/hbar;
gito = 0.1*e/hbar;  

# InAs cell
wg = 0.36*e/hbar 
ncell = 3.51               
alpha0 = 1.3e6            

# Temperatures
temp = 1000                # Emitter temperature in K
temppv = 300               # Photovoltaic cell temperature in K

# Vacuum gap 
d = 10e-9

# Compute Transmission
a, bcellref, bref = 0, 2, 3

# Integration parameters
beta_upper = 300          
w_min, w_max = 0.1 * wg, 3 * wg
w_num = 50
beta_num = 100   # Number of points for uniform grid