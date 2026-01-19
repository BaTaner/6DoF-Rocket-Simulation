
import numpy as np
G0=9.80665
class Propulsion:
    def __init__(self,T,Isp): self.T=T; self.Isp=Isp
    def step(self,thr,g):
        T=thr*self.T; md=T/(self.Isp*G0)
        return T*g,np.zeros(3),md
