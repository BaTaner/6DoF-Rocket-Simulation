import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def savefig(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def main():
    csv_path = "debug_log.csv"
    out_dir = "docs/assets/plots"

    df = pd.read_csv(csv_path)

    t = df["t"].to_numpy()
    alt = df["alt_m"].to_numpy()
    v_eci = df["speed_eci"].to_numpy()
    v_ecef = df["speed_ecef"].to_numpy()
    v_air = df["speed_air"].to_numpy()
    mach = df["mach"].to_numpy()
    qbar = df["qbar"].to_numpy()

    # 1) Altitude
    plt.figure()
    plt.plot(t, alt)
    plt.xlabel("t (s)")
    plt.ylabel("Altitude (m)")
    plt.grid(True)
    savefig(f"{out_dir}/altitude.png")

    # 2) Speeds
    plt.figure()
    plt.plot(t, v_eci, label="speed_eci")
    plt.plot(t, v_ecef, label="speed_ecef")
    plt.plot(t, v_air, label="speed_air")
    plt.xlabel("t (s)")
    plt.ylabel("Speed (m/s)")
    plt.grid(True)
    plt.legend()
    savefig(f"{out_dir}/speeds.png")

    # 3) Mach + qbar
    plt.figure()
    plt.plot(t, mach)
    plt.xlabel("t (s)")
    plt.ylabel("Mach")
    plt.grid(True)
    savefig(f"{out_dir}/mach.png")

    plt.figure()
    plt.plot(t, qbar)
    plt.xlabel("t (s)")
    plt.ylabel("Dynamic Pressure q̄ (Pa)")
    plt.grid(True)
    savefig(f"{out_dir}/qbar.png")

    # 4) Earth plots from CSV positions (ECI + ECEF)
    rI = df[["rI_x","rI_y","rI_z"]].to_numpy(dtype=float)
    rE = df[["rE_x","rE_y","rE_z"]].to_numpy(dtype=float)

    def plot_earth_and_traj(r_hist, title, outpath, R=6378137.0, stride=5):
        r = r_hist[::max(1,int(stride)), :]

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.set_title(title)

        # wireframe Earth (rotates nicely)
        u = np.linspace(0.0, 2.0*np.pi, 40)
        v = np.linspace(0.0, np.pi, 20)
        xs = R * np.outer(np.cos(u), np.sin(v))
        ys = R * np.outer(np.sin(u), np.sin(v))
        zs = R * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_wireframe(xs, ys, zs, rstride=2, cstride=2, linewidth=0.6, alpha=0.35)

        # trajectory
        ax.plot(r[:,0], r[:,1], r[:,2], linewidth=2.0)
        ax.scatter(r[0,0], r[0,1], r[0,2], s=30, marker="o")
        ax.scatter(r[-1,0], r[-1,1], r[-1,2], s=30, marker="x")

        # equal aspect
        max_range = np.max(np.ptp(r, axis=0))
        mid = np.mean(r, axis=0)
        half = 0.5 * max_range
        ax.set_xlim(mid[0]-half, mid[0]+half)
        ax.set_ylim(mid[1]-half, mid[1]+half)
        ax.set_zlim(mid[2]-half, mid[2]+half)
        try:
            ax.set_box_aspect((1,1,1))
        except Exception:
            pass

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

        os.makedirs(os.path.dirname(outpath), exist_ok=True)
        plt.tight_layout()
        plt.savefig(outpath, dpi=160)
        plt.close()

    plot_earth_and_traj(rI, "ECI Trajectory", f"{out_dir}/earth_eci.png")
    plot_earth_and_traj(rE, "ECEF Trajectory", f"{out_dir}/earth_ecef.png")

    print("Wrote plots to", out_dir)

if __name__ == "__main__":
    main()
