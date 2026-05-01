"""
# compute_transmission.py
Created on Sun Jul  6 09:46:10 2025
@author: kartikanimje
"""

import numpy as np #autograd.numpy
from .gtot import gtot

def compute_transmit(a, b, w, kr, epsMat, z, zs, zl):
    """
    Compute the transmission coefficient between several points using
    Fluctuational Electrodynamics formalism.
    
    Parameters:
    a       : int       Starting index for the S-matrix, between 0 and N
    b       : int       Ending index for the S-matrix, between 0 and N
    w       : float     Angular frequency (rad.s^-1)
    kr      : float     Parallel element of k (rad.m^-1)
    epsMat  : ndarray   Dielectric function at w for the different layers (N+1 terms)
    z       : ndarray   Distance matrix (z=0 at the first interface; N terms)
    zs      : ndarray   Spatial grid in layer a (m)
    zl      : ndarray   Spatial grid in layer b (m)
    
    Returns:
    T       : ndarray   Transmission coefficient
    """

    # Speed of light in vacuum (m/s)
    epsMat = np.array(epsMat)
    z = np.array(z)
    zs = np.array(zs)
    zl = np.array(zl)

   # Speed of light in

    # Speed of light in vacuum (m/s)
    c = 299792458

    # Error in input
    if a > b or a < 0 or b > len(z) or len(z) != len(epsMat) - 1:
        S0 = np.nan * np.ones((2, 2, 2))
        S = np.nan * np.ones((2, 2, 2))
        Sn = np.nan * np.ones((2, 2, 2))
        return np.nan

    # Initialize S-matrices
    # S0 = np.zeros((2, 2, 2), dtype=complex)
    # S = np.zeros((2, 2, 2), dtype=complex)
    # Sn = np.zeros((2, 2, 2), dtype=complex)
    
    # S0[:, :, 0] = np.eye(2)
    # S0[:, :, 1] = np.eye(2)
    # S[:, :, 0] = np.eye(2)
    # S[:, :, 1] = np.eye(2)
    
    
    # Compute refractive indices and kz values
    n = np.sqrt(epsMat)
    kz = np.sqrt((w / c)**2 * epsMat - kr**2)
    
    N = len(z)
    
    identity = np.eye(2, dtype=complex)
    
    S0 = identity[:, :, np.newaxis] * np.ones((2, 2, 2), dtype=complex) *n[1]/n[1]
    S = identity[:, :, np.newaxis] * np.ones((2, 2, 2), dtype=complex) *n[1]/n[1]
    # Sn = identity[:, :, np.newaxis] * np.ones((2, 2, 2), dtype=complex) *n[1]/n[1]
   
    # Compute reflection/transmission coefficients
    # r = np.zeros((N, 2), dtype=complex)
    t = np.zeros((N, 2), dtype=complex)
    
    # r[:, 0] = (kz[:N] * epsMat[1:N+1] - kz[1:N+1] * epsMat[:N]) / (kz[:N] * epsMat[1:N+1] + kz[1:N+1] * epsMat[:N])
    # t[:, 0] = 2 * kz[:N] * n[:N] * n[1:N+1] / (kz[:N] * epsMat[1:N+1] + kz[1:N+1] * epsMat[:N])
    # r[:, 1] = (kz[:N] - kz[1:N+1]) / (kz[:N] + kz[1:N+1])
    # t[:, 1] = 2 * kz[:N] / (kz[:N] + kz[1:N+1])
    
    r0 = (kz[:N] * epsMat[1:N+1] - kz[1:N+1] * epsMat[:N]) / (kz[:N] * epsMat[1:N+1] + kz[1:N+1] * epsMat[:N])
    r1 = (kz[:N] - kz[1:N+1]) / (kz[:N] + kz[1:N+1])
    r = np.stack((r0, r1), axis=1)
    
    # r = np.array([1,0])*r0[:,np.newaxis]+np.array([0,1])*r1[:,np.newaxis]
    
    t0 = (2 * kz[:N] * n[:N] * n[1:N+1] / (kz[:N] * epsMat[1:N+1] + kz[1:N+1] * epsMat[:N]))
    t1 = (2 * kz[:N] / (kz[:N] + kz[1:N+1]))
    t = np.stack((t0, t1), axis=1)
    # t = np.array([1,0])*t0[:,np.newaxis]+np.array([0,1])*t1[:,np.newaxis]
    
    E_exp = np.exp(1j * kz[1:N] * (z[1:N] - z[:N-1]))
    E = np.concatenate((np.array([1]), E_exp))
    
    def copy(S):
        if isinstance(S, np.ndarray):
            return np.copy(S)
        else:
            return S
        
    # Compute S0=S(0,s)
    for L in range(a):
        oldS = np.transpose(copy(S0), (0, 2, 1))
        
        # S0[0, 0, :]._value = oldS[0, :, 0] * t[L, :] * E[L] / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        # S0[0, 1, :] = (oldS[0, :, 1] * E[L]**2 - r[L, :]) / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        # S0[1, 0, :] = S0[0, 0, :] * oldS[1, :, 1] * r[L, :] * E[L] / t[L, :] + oldS[1, :, 0]
        # S0[1, 1, :] = oldS[1, :, 1] * (r[L, :] * S0[0, 1, :] + 1) * E[L] / t[L, :]
        
        S0_00 = oldS[0, :, 0] * t[L, :] * E[L] / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        S0_01 = (oldS[0, :, 1] * E[L]**2 - r[L, :]) / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        S0_10 = S0_00 * oldS[1, :, 1] * r[L, :] * E[L] / t[L, :] + oldS[1, :, 0]
        S0_11 = oldS[1, :, 1] * (r[L, :] * S0_01 + 1) * E[L] / t[L, :]
        S0 = np.stack((np.stack((S0_00, S0_01)), np.stack((S0_10, S0_11))))

    # Compute S=S(s,l)
    for L in range(a, b):
        oldS = np.transpose(copy(S), (0, 2, 1))
    
        S_00 = oldS[0, :, 0] * t[L, :] * E[L] / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        S_01 = (oldS[0, :, 1] * E[L]**2 - r[L, :]) / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        S_10 = S_00 * oldS[1, :, 1] * r[L, :] * E[L] / t[L, :] + oldS[1, :, 0]
        S_11 = oldS[1, :, 1] * (r[L, :] * S_01 + 1) * E[L] / t[L, :]
        S = np.stack((np.stack((S_00, S_01)), np.stack((S_10, S_11))))

    # Compute Sn=S(s,N)
    # print(S[0, 0, 0])
    Sn = copy(S)
    for L in range(b, N):
        oldS = np.transpose(Sn, (0, 2, 1))
        
        # Sn[0, 0, :] = oldS[0, :, 0] * t[L, :] * E[L] / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        # Sn[0, 1, :] = (oldS[0, :, 1] * E[L]**2 - r[L, :]) / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        # Sn[1, 0, :] = Sn[0, 0, :] * oldS[1, :, 1] * r[L, :] * E[L] / t[L, :] + oldS[1, :, 0]
        # Sn[1, 1, :] = oldS[1, :, 1] * (r[L, :] * Sn[0, 1, :] + 1) * E[L] / t[L, :]
        
        Sn_00 = oldS[0, :, 0] * t[L, :] * E[L] / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        Sn_01 = (oldS[0, :, 1] * E[L]**2 - r[L, :]) / (1 - oldS[0, :, 1] * r[L, :] * E[L]**2)
        Sn_10 = Sn_00 * oldS[1, :, 1] * r[L, :] * E[L] / t[L, :] + oldS[1, :, 0]
        Sn_11 = oldS[1, :, 1] * (r[L, :] * Sn_01 + 1) * E[L] / t[L, :]
        Sn = np.stack((np.stack((Sn_00, Sn_01)), np.stack((Sn_10, Sn_11))))

    S0 = np.transpose(S0, (0, 2, 1))
    Sn = np.transpose(Sn, (0, 2, 1))
    S = np.transpose(S, (0, 2, 1))
    
    # Calculation of A, B, C, D coefficients
    param = 1e-14
    if a > 0:
        Es = np.ones((2), dtype=complex)
        Bs = (Sn[1, :, 0] / (1 - S0[0, :, 1] * Sn[1, :, 0])).T * Es
        As = S0[0, :, 1].T * Bs
        numB = Bs - S[1, :, 0].T * (As + Es)
        if np.max(np.abs(numB)) < param * np.max(np.abs(Bs)) or b == len(z):
            B = np.zeros((2))
        else:
            B = numB / S[1, :, 1].T
        A = S[0, :, 0].T*(As + Es) + S[0, :, 1].T* B
        Cs = (S0[0, :, 1] / (1 - S0[0, :, 1] * Sn[1, :, 0])).T / Es
        Ds = Sn[1, :, 0].T * Cs
        numD = Ds - S[1, :, 0].T * Cs
        if np.max(np.abs(numD)) < param * np.max(np.abs(Ds)) or b == len(z):
            D = np.zeros((2))
        else:
            D = numD / S[1, :, 1].T
        C = S[0, :, 0].T * Cs + S[0, :, 1].T * D
    else:
        numB = Sn[1, :, 0] - S[1, :, 0]
        limit = (np.abs(numB) < param * np.abs(Sn[1, :, 0].T)) | (b == len(z))
        
        # Directly use the limit to zero out values where the condition is True
        B = np.zeros((2), dtype=complex)
        # B[~limit] = (numB[~limit] / S[1, ~limit, 1])
        B = np.where(~limit, numB / S[1, :, 1], B)
        
        # Fixing NaN values in B where 'limit' is True
        # B[np.isnan(B)] = 0
        B = np.where(np.isnan(B), 0, B)
        
        A = S[0, :, 0] + S[0, :, 1] * B
        C = np.zeros((2), dtype=complex)
        D = np.zeros((2), dtype=complex)

    # Use of the Weyl components, integration over zs
    if a > 0:
        Nzs = len(zs)  # len() now works because zs is a NumPy array
        gtotres = gtot(A, B, C, D, zs, zl, w, kr, np.sqrt(epsMat[a]), np.sqrt(epsMat[b]))
        gt = np.transpose(np.sum((zs[1:Nzs] - zs[:Nzs-1]) / 2 * (gtotres[:, :Nzs-1, :] + gtotres[:, 1:Nzs, :]), axis=1), (0, 2, 1))
    else:
        kzs = np.sqrt(epsMat[a] * (w/c)**2 - kr**2)
        gtotres = np.zeros((2, 1, 1))
        gt = 1 / (2 * np.imag(kzs)) * gtot(A, B, C, D, np.array([0]), zl, w, kr, np.sqrt(epsMat[a]), np.sqrt(epsMat[b]))
        gt = np.transpose(gt, (0, 2, 1)).reshape(2, 1)
        
    # Compute the transmission coefficient
    K1 = 4 * (w / c)**2 * 1j * np.imag(epsMat[a])
    K2 = 1 / (4 * np.pi**2) * kr
    T = K2 * np.real(K1*gt.T)
    
    return T
