
from frames import eci_to_ecef_r, eci_to_ecef_v
class FrameViews:
    def __init__(self,t,rI,vI):
        self.t=t; self.r_eci=rI; self.v_eci=vI
        self.r_ecef=eci_to_ecef_r(rI,t)
        self.v_ecef=eci_to_ecef_v(vI,self.r_ecef,t)
