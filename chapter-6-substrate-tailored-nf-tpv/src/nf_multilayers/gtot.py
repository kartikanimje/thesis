"""
# gtot.py
Created on Sun Jul  6 09:55:47 2025
@author: kartikanimje
When using autograd, use autograd.numpy
"""

import numpy as np # autograd.numpy

def conj_autograd(x):
    return np.real(x) - 1j * np.imag(x)

def gtot(A, B, C, D, zs, zl, w, kr, ns, nl):
    """
    Computes the product/sum of the Weyl components of the Green tensors.
    
    Parameters:
        A (2,1 array-like) : coefficients found using the S-matrix (A[0]: p-polarized; A[1]: s-polarized).
        B (2,1 array-like) : B: forward emitted - backward received
        C (2,1 array-like) : C: backward emitted - forward received
        D (2,1 array-like) : D: backward emitted - backward received
        zs (array-like)    : spatial grid for emission (m)
        zl (array-like)    : spatial grid for reception (m)
        w  (float)         : angular frequency (rad.s^-1)
        kr (float)         : parallel component of the angular wavevector (rad.m^-1)
        ns (float)         : complex refractive index of the emitter (-)
        nl (float)         : complex refractive index of the absorber (-)
        
    Returns:
        gt (NumPy array)   : the computed Green's tensor components.
    """
    c = 299792458  # Speed of light in vacuum (m/s)
    
    # Compute the wavenumbers for the emitter and absorber
    ks = w * ns / c
    kl = w * nl / c
    kzs = np.sqrt(ks**2 - kr**2)
    kzl = np.sqrt(kl**2 - kr**2)
    Nzs = len(zs)
    Nzl = len(zl)

    # Initialize the output array for the Green's tensor components
    gt = np.zeros((Nzs, Nzl, 2), dtype=complex)

    # Return if all coefficients are zero
    if np.all(A == 0) and np.all(B == 0) and np.all(C == 0) and np.all(D == 0):
        return gt

    # Definition of the exponential terms
    rm1 = np.exp(np.log(A[0]) / 2 + 1j * (-kzs * zs)) * np.exp(np.log(A[0]) / 2 + 1j * (kzl * zl))
    rm2 = np.exp(np.log(B[0]) / 2 + 1j * (-kzs * zs)) * np.exp(np.log(B[0]) / 2 + 1j * (-kzl * zl))
    rm3 = np.exp(np.log(C[0]) / 2 + 1j * (kzs * zs)) * np.exp(np.log(C[0]) / 2 + 1j * (kzl * zl))
    rm4 = np.exp(np.log(D[0]) / 2 + 1j * (kzs * zs)) * np.exp(np.log(D[0]) / 2 + 1j * (-kzl * zl))
    rt1 = np.exp(np.log(A[1]) / 2 + 1j * (-kzs * zs)) * np.exp(np.log(A[1]) / 2 + 1j * (kzl * zl))
    rt2 = np.exp(np.log(B[1]) / 2 + 1j * (-kzs * zs)) * np.exp(np.log(B[1]) / 2 + 1j * (-kzl * zl))
    rt3 = np.exp(np.log(C[1]) / 2 + 1j * (kzs * zs)) * np.exp(np.log(C[1]) / 2 + 1j * (kzl * zl))
    rt4 = np.exp(np.log(D[1]) / 2 + 1j * (kzs * zs)) * np.exp(np.log(D[1]) / 2 + 1j * (-kzl * zl))

    # Computation of the Weyl components of Green's tensors
    # gerr = 1j * kzl / (2 * ks * kl) * (+rm1 - rm2 - rm3 + rm4)
    # ghtr = np.conj(kl / (2 * ks) * (-rm1 - rm2 + rm3 + rm4))
    # gerz = 1j * kzl * kr / (2 * kzs * ks * kl) * (-rm1 + rm2 - rm3 + rm4)
    # ghtz = np.conj(kl * kr / (2 * ks * kzs) * (+rm1 + rm2 + rm3 + rm4))
    # gett = 1j / (2 * kzs) * (+rt1 + rt2 + rt3 + rt4)
    # ghrt = np.conj(kzl / (2 * kzs) * (+rt1 - rt2 + rt3 - rt4))
    
    gerr = 1j * kzl / (2 * ks * kl) * (rm1 - rm2 - rm3 + rm4)
    ghtr = conj_autograd(kl / (2 * ks) * (-rm1 - rm2 + rm3 + rm4))
    gerz = 1j * kzl * kr / (2 * kzs * ks * kl) * (-rm1 + rm2 - rm3 + rm4)
    ghtz = conj_autograd(kl * kr / (2 * ks * kzs) * (rm1 + rm2 + rm3 + rm4))
    gett = 1j / (2 * kzs) * (rt1 + rt2 + rt3 + rt4)
    ghrt = conj_autograd(kzl / (2 * kzs) * (rt1 - rt2 + rt3 - rt4))
    
    # Compute the total TE and TM terms
    gt_TE = gerr * ghtr + gerz * ghtz
    gt_TM = -gett * ghrt
    
    # Ensure gt_TE and gt_TM have shapes compatible with stacking
    gt_TE = gt_TE.reshape(Nzs, Nzl)
    gt_TM = gt_TM.reshape(Nzs, Nzl)
    
    # Stack the TE and TM components along the last axis
    gt = np.stack((gt_TE, gt_TM), axis=-1)
    
    # Transpose to match the desired shape (2, Nzs, Nzl)
    gt = np.transpose(gt, (2, 0, 1))


    return gt
