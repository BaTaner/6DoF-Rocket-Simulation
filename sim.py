import numpy as np

from math3d import quat_to_dcm, quat_norm
from frames import C_IE
from aero import aero_forces_moments
from views import FrameViews


class Simulator:
    def __init__(self, world, veh, prop, ctrl, S, L):
        self.world = world
        self.veh = veh
        self.prop = prop
        self.ctrl = ctrl
        self.S = S
        self.L = L

        # Pad-hold
        self.on_pad = True
        self.r_pad_eci = None
        self.v_pad_eci = None

    def step(self, t, x, dt):
        # -----------------------------
        # Ground contact (ECEF -> ECI)
        # -----------------------------
        def ground_contact_force_eci(
            r_E, v_E, alt, t,
            ground_alt=0.0,
            k=2e7, c=1e6,
            mu_s=0.8, mu_k=0.6,
            v_s=0.2,
            c_t=2e5
        ):
            pen = ground_alt - alt
            if pen <= 0.0:
                return np.zeros(3)

            up_E = r_E / max(np.linalg.norm(r_E), 1e-12)
            v_up = float(np.dot(v_E, up_E))     # + upward
            pen_dot = max(0.0, -v_up)           # only resist penetration

            N = k * pen + c * pen_dot
            if N < 0.0:
                N = 0.0

            F_n_E = N * up_E

            v_t_E = v_E - v_up * up_E
            v_t = float(np.linalg.norm(v_t_E))

            if v_s <= 1e-6:
                mu = mu_k
            else:
                mu = mu_k + (mu_s - mu_k) * np.exp(-(v_t / v_s) ** 2)

            if v_t > 1e-9:
                t_hat = v_t_E / v_t
            else:
                t_hat = np.zeros(3)

            F_fric_coul_E = -mu * N * t_hat

            F_fric_visc_E = -c_t * v_t_E
            F_fric_visc_mag = float(np.linalg.norm(F_fric_visc_E))
            max_static = mu_s * N
            if F_fric_visc_mag > max_static and F_fric_visc_mag > 1e-12:
                F_fric_visc_E *= max_static / F_fric_visc_mag

            F_E = F_n_E + F_fric_coul_E + F_fric_visc_E
            return C_IE(t) @ F_E

        # -----------------------------
        # Views + env
        # -----------------------------
        rI, vI, q = x[0:3], x[3:6], x[6:10]
        C = quat_to_dcm(q)  # body -> ECI

        views = FrameViews(t, rI, vI)
        env = self.world.env(rI, views.r_ecef, t)

        # Latch pad reference once
        if self.on_pad and self.r_pad_eci is None:
            self.r_pad_eci = rI.copy()
            omega = np.array([0.0, 0.0, 7.292115e-5], dtype=float)
            self.v_pad_eci = np.cross(omega, self.r_pad_eci)

        # -----------------------------
        # Aero (wind is ECEF)
        # -----------------------------
        v_air_ecef = views.v_ecef - env["wind_ecef"]
        v_air_eci = C_IE(t) @ v_air_ecef
        v_air_b = C.T @ v_air_eci

        Fb, Mb, _ = aero_forces_moments(v_air_b, env["rho"], env["a_sound"], self.S, self.L)

        # -----------------------------
        # Control + propulsion
        # -----------------------------
        u = self.ctrl.step(t, x, views, env)
        Ft, Mt, md = self.prop.step(u.throttle, u.gimbal_dir_b)  # Ft is body-frame force

        # Total force in ECI: rotate body forces to ECI + gravity handled by env here
        # IMPORTANT: choose where gravity is applied.
        # If veh.dstate already adds gravity, remove the + m*g term here.
        F = C @ (Fb + Ft) + x[13] * env["g_eci"]

        # -----------------------------
        # Pad constraint until liftoff
        # -----------------------------
        if self.on_pad:
            m = float(x[13])
            gmag = float(np.linalg.norm(env["g_eci"]))
            up_I = rI / max(np.linalg.norm(rI), 1e-12)

            thrust_eci = C @ Ft
            T_up = float(np.dot(thrust_eci, up_I))

            if T_up <= m * gmag:
                x2 = x.copy()
                x2[0:3] = self.r_pad_eci
                x2[3:6] = self.v_pad_eci
                x2[10:13] = 0.0

                # burn propellant even while constrained
                x2[13] = max(0.0, x[13] - md * dt)

                return x2, {"views": views, "env": env, "on_pad": True}
            else:
                self.on_pad = False

        # Optional ground contact near ground (landing later)
        if (not self.on_pad) and (env["alt"] < 2.0):
            F += ground_contact_force_eci(
                r_E=views.r_ecef, v_E=views.v_ecef, alt=env["alt"], t=t,
                ground_alt=0.0, k=2e7, c=1e6, mu_s=0.8, mu_k=0.6, v_s=0.2, c_t=2e5
            )

        # -----------------------------
        # Integrate
        # -----------------------------
        M_total_b = Mb + Mt + u.M_cmd_b
        dx = self.veh.dstate(x, F, M_total_b, md)

        x2 = x + dx * dt
        x2[6:10] = quat_norm(x2[6:10])

        return x2, {
            "views": views,
            "env": env,
            "on_pad": self.on_pad,
            # Useful debug extras:
            "throttle": float(u.throttle),
            "md": float(md),
            "Ft_b": Ft.copy(),
            "Fb_b": Fb.copy(),
        }
