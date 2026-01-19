
import numpy as np
OMEGA_E = 7.292115e-5

def R3(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[ c, s, 0.0],
                     [-s, c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=float)

def C_EI(t):  # ECI -> ECEF
    return R3(OMEGA_E * t)

def C_IE(t):  # ECEF -> ECI
    return C_EI(t).T

def eci_to_ecef_r(r_I, t): return C_EI(t) @ r_I
def ecef_to_eci_r(r_E, t): return C_IE(t) @ r_E

def eci_to_ecef_v(v_I, r_E, t):
    return C_EI(t) @ v_I - np.cross([0.0, 0.0, OMEGA_E], r_E)

def ecef_to_eci_v(v_E, r_E, t):
    return C_IE(t) @ (v_E + np.cross([0.0, 0.0, OMEGA_E], r_E))

def wind_ecef_to_eci(w_E, t):
    return C_IE(t) @ w_E
