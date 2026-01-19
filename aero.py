
import numpy as np
def aero_forces_moments(vb,rho,a,S,L):
    V=np.linalg.norm(vb)
    if V<1e-6: return np.zeros(3),np.zeros(3),{}
    q=0.5*rho*V*V; Fx=-q*S*0.3; return np.array([Fx,0,0]),np.zeros(3),{}
