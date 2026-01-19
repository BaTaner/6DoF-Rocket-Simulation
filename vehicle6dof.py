import numpy as np
from math3d import quat_kinematics

class Rocket6DOF:
    def __init__(self, m_dry, J_b):
        self.m_dry = float(m_dry)
        self.J_b = np.array(J_b, dtype=float)
        self.Jinv_b = np.linalg.inv(self.J_b)

    def dstate(self, x, F_eci, M_b, mdot):
        """
        State x:
          r_I(3), v_I(3), q_IB(4), w_B(3), m(1)
        Inputs:
          F_eci: total force in ECI
          M_b  : total moment in body
          mdot : mass flow rate (kg/s)
        """
        r = x[0:3]
        v = x[3:6]
        q = x[6:10]
        w = x[10:13]
        m = x[13]

        dx = np.zeros_like(x)
        dx[0:3] = v
        dx[3:6] = F_eci / max(m, 1e-6)

        dx[6:10] = quat_kinematics(q, w)

        Jw = self.J_b @ w
        dx[10:13] = self.Jinv_b @ (M_b - np.cross(w, Jw))

        dx[13] = -float(mdot)
        return dx
