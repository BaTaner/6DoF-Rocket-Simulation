import numpy as np
from dataclasses import dataclass
from math3d import quat_to_dcm

G0 = 9.80665


@dataclass
class ControlCmd:
    throttle: float
    gimbal_dir_b: np.ndarray   # (3,) unit vector in body frame
    M_cmd_b: np.ndarray        # (3,) body torque command (N*m)
    desired_thrust_eci: np.ndarray | None = None  # optional


class ThrustPointingGuidance:
    """
    Guidance: generates desired thrust direction in ECI.
    Modes:
      - vertical hold for t < t_pitch_start
      - smooth pitch program after t_pitch_start towards East
    """
    def __init__(self, t_pitch_start=5.0, pitch_rate=0.015):
        self.t_pitch_start = float(t_pitch_start)
        self.pitch_rate = float(pitch_rate)

    def desired_thrust_dir_eci(self, t, rI):
        up_I = rI / max(np.linalg.norm(rI), 1e-12)

        if t < self.t_pitch_start:
            return up_I

        # East direction (rough): z x up
        z = np.array([0.0, 0.0, 1.0], dtype=float)
        east = np.cross(z, up_I)
        ne = np.linalg.norm(east)
        if ne < 1e-9:
            # Near poles fallback
            east = np.array([0.0, 1.0, 0.0], dtype=float)
            east = east - np.dot(east, up_I) * up_I
            east /= max(np.linalg.norm(east), 1e-12)
        else:
            east /= ne

        theta = self.pitch_rate * (t - self.t_pitch_start)
        # clamp to avoid silly angles in short sims
        theta = float(np.clip(theta, 0.0, np.deg2rad(85.0)))

        dI = np.cos(theta) * up_I + np.sin(theta) * east
        dI /= max(np.linalg.norm(dI), 1e-12)
        return dI


class AttitudePD:
    """
    Tracks desired thrust direction by rotating body +X to match dI.
    Outputs body torque command.
    """
    def __init__(self, k_p=1.2e7, k_d=4.0e6, max_torque=3e7):
        self.k_p = float(k_p)
        self.k_d = float(k_d)
        self.max_torque = float(max_torque)

    def torque_cmd(self, C, wB, dI):
        # body +X axis in ECI
        x_b_I = C[:, 0]

        # rotation error axis in ECI
        eI = np.cross(x_b_I, dI)

        # to body frame
        eB = C.T @ eI

        M = self.k_p * eB - self.k_d * wB

        # torque clamp
        n = np.linalg.norm(M)
        if n > self.max_torque and n > 1e-12:
            M = M * (self.max_torque / n)
        return M


class LaunchAutopilot:
    """
    Single controller object used by sim.step():
      - throttle schedule (ignite + ramp)
      - guidance dI
      - attitude PD -> M_cmd_b
      - keeps gimbal_dir_b = +X (attitude does the pointing)
    """
    def __init__(
        self,
        t_ignite=1.0,
        t_ramp=0.5,
        throttle_max=1.0,
        guidance=None,
        att=None,
    ):
        self.t_ignite = float(t_ignite)
        self.t_ramp = float(t_ramp)
        self.throttle_max = float(throttle_max)
        self.guidance = guidance if guidance is not None else ThrustPointingGuidance()
        self.att = att if att is not None else AttitudePD()

    def throttle_schedule(self, t):
        if t < self.t_ignite:
            return 0.0
        if self.t_ramp <= 1e-9:
            return self.throttle_max
        u = (t - self.t_ignite) / self.t_ramp
        return float(np.clip(u, 0.0, 1.0) * self.throttle_max)

    def step(self, t, x, views, env):
        rI = x[0:3]
        q  = x[6:10]
        wB = x[10:13]

        C = quat_to_dcm(q)  # body -> ECI

        throttle = self.throttle_schedule(t)
        dI = self.guidance.desired_thrust_dir_eci(t, rI)

        M_cmd_b = self.att.torque_cmd(C, wB, dI)

        return ControlCmd(
            throttle=throttle,
            gimbal_dir_b=np.array([1.0, 0.0, 0.0], dtype=float),  # thrust along +X
            M_cmd_b=M_cmd_b,
            desired_thrust_eci=dI,
        )
