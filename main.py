import csv
import numpy as np
import matplotlib.pyplot as plt

from world3d import World3D, lla_to_ecef
from frames import C_IE, ecef_to_eci_r, OMEGA_E
from math3d import quat_norm, dcm_to_quat
from vehicle6dof import Rocket6DOF
from propulsion import Propulsion

# Use the plug-and-play controller file you have now
from controllers import LaunchAutopilot


def run():
    # -----------------------
    # Launch site definition
    # -----------------------
    lat0 = np.deg2rad(28.5619)    # Cape Canaveral-ish
    lon0 = np.deg2rad(-80.5774)
    alt0 = 3.0                   # meters

    t0 = 0.0
    r0_ecef = lla_to_ecef(lat0, lon0, alt0)
    r0_eci = ecef_to_eci_r(r0_ecef, t0)

    # If "at rest in ECEF", ECI velocity is omega x r
    omega = np.array([0.0, 0.0, OMEGA_E], dtype=float)
    v0_eci = np.cross(omega, r0_eci)

    # -----------------------
    # Attitude: body +X = Up
    # -----------------------
    up_I = r0_eci / max(np.linalg.norm(r0_eci), 1e-12)

    # Build body->ECI DCM with body +X aligned to Up
    x_b_I = up_I
    z_ref = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(np.dot(z_ref, x_b_I)) > 0.95:
        z_ref = np.array([0.0, 1.0, 0.0], dtype=float)

    y_b_I = np.cross(z_ref, x_b_I)
    y_b_I /= max(np.linalg.norm(y_b_I), 1e-12)

    z_b_I = np.cross(x_b_I, y_b_I)
    z_b_I /= max(np.linalg.norm(z_b_I), 1e-12)

    C_IB = np.column_stack((x_b_I, y_b_I, z_b_I))   # body->ECI
    q0 = quat_norm(dcm_to_quat(C_IB))

    w0 = np.zeros(3)

    # -----------------------
    # Vehicle params
    # -----------------------
    m_dry = 25000.0
    m_prop = 80000.0
    m0 = m_dry + m_prop
    J_b = np.diag([8e6, 8e6, 2e6])

    vehicle = Rocket6DOF(m_dry=m_dry, J_b=J_b)
    world = World3D(wind_model_ecef=None)
    prop = Propulsion(T=1.6e6, Isp=300.0)

    # Autopilot (ignite + ramp, pitch program)
    ctrl = LaunchAutopilot(
        t_ignite=1.0,
        t_ramp=0.5,
        throttle_max=1.0,
    )

    # Aero reference geometry
    S = 10.0
    L = 5.0

    from sim import Simulator
    sim = Simulator(world, vehicle, prop, ctrl, S=S, L=L)

    # State vector: [rI(3), vI(3), q(4), wB(3), m(1)] = 14
    x = np.zeros(14)
    x[0:3] = r0_eci
    x[3:6] = v0_eci
    x[6:10] = q0
    x[10:13] = w0
    x[13] = m0

    # -----------------------
    # Run sim
    # -----------------------
    dt = 0.02
    T = 60.0
    N = int(T / dt)

    # Debug CSV
    debug_path = "debug_log.csv"
    f_dbg = open(debug_path, "w", newline="")
    w_dbg = csv.writer(f_dbg)
    w_dbg.writerow([
        "t", "on_pad",
        "alt_m", "lat_rad", "lon_rad",
        "speed_eci", "speed_ecef", "speed_air",
        "mach", "qbar",
        "throttle", "md",
        "m",
        "rI_x", "rI_y", "rI_z",
        "vI_x", "vI_y", "vI_z",
        "rE_x", "rE_y", "rE_z",
        "vE_x", "vE_y", "vE_z",
        "Ft_b_x", "Ft_b_y", "Ft_b_z",
        "Fb_b_x", "Fb_b_y", "Fb_b_z",
        "q0", "q1", "q2", "q3",
        "wB_x", "wB_y", "wB_z",
    ])

    # Histories for plotting
    t_hist = []
    alt_hist = []
    speed_eci_hist = []
    speed_ecef_hist = []
    speed_air_hist = []
    mach_hist = []
    qbar_hist = []

    # rI_hist = []
    # rE_hist = []

    rI_list = []
    rE_list = []

    for k in range(N):
        t = t0 + k * dt
        x, diag = sim.step(t, x, dt)

        views = diag["views"]
        env = diag["env"]
        
        rI_list.append(np.array(x[0:3], dtype=float).copy())
        rE_list.append(np.array(views.r_ecef, dtype=float).copy())

        rI = x[0:3]
        vI = x[3:6]
        q = x[6:10]
        wB = x[10:13]
        m = float(x[13])

        rE = views.r_ecef
        vE = views.v_ecef

        # speeds
        speed_eci = float(np.linalg.norm(vI))
        speed_ecef = float(np.linalg.norm(vE))

        # airspeed computed in ECEF (wind is ECEF)
        v_air_ecef = vE - env["wind_ecef"]
        speed_air = float(np.linalg.norm(v_air_ecef))

        # Mach and qbar
        a = float(env["a_sound"])
        rho = float(env["rho"])
        mach = speed_air / max(a, 1e-6)
        qbar = 0.5 * rho * speed_air * speed_air

        on_pad = bool(diag.get("on_pad", False))
        throttle = float(diag.get("throttle", np.nan))
        md = float(diag.get("md", np.nan))

        Ft_b = diag.get("Ft_b", np.zeros(3))
        Fb_b = diag.get("Fb_b", np.zeros(3))

        w_dbg.writerow([
            float(t), int(on_pad),
            float(env["alt"]), float(env["lat"]), float(env["lon"]),
            speed_eci, speed_ecef, speed_air,
            mach, qbar,
            throttle, md,
            m,
            float(rI[0]), float(rI[1]), float(rI[2]),
            float(vI[0]), float(vI[1]), float(vI[2]),
            float(rE[0]), float(rE[1]), float(rE[2]),
            float(vE[0]), float(vE[1]), float(vE[2]),
            float(Ft_b[0]), float(Ft_b[1]), float(Ft_b[2]),
            float(Fb_b[0]), float(Fb_b[1]), float(Fb_b[2]),
            float(q[0]), float(q[1]), float(q[2]), float(q[3]),
            float(wB[0]), float(wB[1]), float(wB[2]),
        ])

        # store for plots
        t_hist.append(t)
        alt_hist.append(env["alt"])
        speed_eci_hist.append(speed_eci)
        speed_ecef_hist.append(speed_ecef)
        speed_air_hist.append(speed_air)
        mach_hist.append(mach)
        qbar_hist.append(qbar)


    rI_hist_xyz = np.vstack(rI_list)   # (N,3)
    rE_hist_xyz = np.vstack(rE_list)   # (N,3)

    print("rI_hist_xyz shape:", rI_hist_xyz.shape)
    print("rE_hist_xyz shape:", rE_hist_xyz.shape)




    f_dbg.close()
    print(f"Wrote debug CSV: {debug_path}")

    # -----------------------
    # Plots
    # -----------------------
    plt.figure()
    plt.plot(t_hist, alt_hist)
    plt.xlabel("t (s)")
    plt.ylabel("Altitude (m)")
    plt.grid(True)

    plt.figure()
    plt.plot(t_hist, speed_eci_hist, label="speed_eci")
    plt.plot(t_hist, speed_ecef_hist, label="speed_ecef")
    plt.plot(t_hist, speed_air_hist, label="speed_air")
    plt.xlabel("t (s)")
    plt.ylabel("Speed (m/s)")
    plt.grid(True)
    plt.legend()

    plt.figure()
    plt.plot(t_hist, mach_hist, label="Mach")
    plt.xlabel("t (s)")
    plt.ylabel("Mach")
    plt.grid(True)
    plt.legend()

    plt.figure()
    plt.plot(t_hist, qbar_hist, label="qbar")
    plt.xlabel("t (s)")
    plt.ylabel("Dynamic Pressure q̄ (Pa)")
    plt.grid(True)
    plt.legend()

    # # Optional 3D trajectory in ECI
    # rI_hist = np.array([None]*len(t_hist), dtype=object)
    # # re-run quick extraction for plot if you want exact rI history:
    # # easiest is log rI each step above; add it if you want.
    # # Keeping minimal here.

    # print("rI_hist shape:", rI_hist.shape)
    # print("rE_hist shape:", rE_hist.shape)

    plot_earth_and_traj(rI_hist_xyz, title="ECI Trajectory (Earth Sphere)", stride=5)
    plot_earth_and_traj(rE_hist_xyz, title="ECEF Trajectory (Earth Sphere)", stride=5)


    plt.show()



def plot_earth_and_traj(r_hist, title="Trajectory", R_earth=6378137.0, stride=1):
    r_hist = np.asarray(r_hist)

    # If object array (common when Nones sneak in), filter it
    if r_hist.dtype == object:
        r_clean = []
        for p in r_hist:
            if p is None:
                continue
            p = np.asarray(p, dtype=float).reshape(-1)
            if p.size == 3 and np.all(np.isfinite(p)):
                r_clean.append(p)
        if len(r_clean) < 2:
            raise ValueError(f"{title}: not enough valid points after cleaning.")
        r_hist = np.vstack(r_clean)

    # If 1D flat numeric, try reshape
    if r_hist.ndim == 1:
        if r_hist.size % 3 != 0:
            raise ValueError(f"{title}: 1D array size {r_hist.size} not divisible by 3.")
        r_hist = r_hist.reshape((-1, 3))

    r = r_hist[::max(1, int(stride)), :]



    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(title)

    # Earth sphere (wireframe recommended)
    u = np.linspace(0.0, 2.0*np.pi, 40)
    v = np.linspace(0.0, np.pi, 20)
    xs = R_earth * np.outer(np.cos(u), np.sin(v))
    ys = R_earth * np.outer(np.sin(u), np.sin(v))
    zs = R_earth * np.outer(np.ones_like(u), np.cos(v))

    ax.plot_wireframe(xs, ys, zs, rstride=2, cstride=2, linewidth=0.6, alpha=0.35)

    # Trajectory on top
    ax.plot(r[:,0], r[:,1], r[:,2], linewidth=2.5)
    ax.scatter(r[0,0], r[0,1], r[0,2], s=30, marker="o")
    ax.scatter(r[-1,0], r[-1,1], r[-1,2], s=30, marker="x")

    ax.set_box_aspect((1,1,1))

    # Equal axis scaling (matplotlib 3D doesn't do this automatically)
    max_range = np.max(np.ptp(r, axis=0))
    mid = np.mean(r, axis=0)
    half = 0.5 * max_range
    ax.set_xlim(mid[0]-half, mid[0]+half)
    ax.set_ylim(mid[1]-half, mid[1]+half)
    ax.set_zlim(mid[2]-half, mid[2]+half)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    plt.show()


if __name__ == "__main__":
    run()
