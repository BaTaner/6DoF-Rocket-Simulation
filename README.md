## Generate plots
Run the sim to produce `debug_log.csv`, then:

# 6-DOF Rocket Simulation

Physics-based 6-DOF rocket simulation implemented in Python.

## Features
- ECI integration with ECEF views
- Atmosphere, wind, gravity models
- Pad-hold and liftoff logic
- Aerodynamics, thrust, and mass depletion
- Guidance and attitude control architecture
- Offline visualization via logged simulation data

---

## Altitude vs Time
![Altitude](docs/assets/plots/altitude.png)

---

## Speeds
![Speeds](docs/assets/plots/speeds.png)

---

## Mach Number
![Mach](docs/assets/plots/mach.png)

---

## Dynamic Pressure (q̄)
![Dynamic Pressure](docs/assets/plots/qbar.png)

---

## ECI Trajectory
![ECI Trajectory](docs/assets/plots/earth_eci.png)

---

## ECEF Trajectory
![ECEF Trajectory](docs/assets/plots/earth_ecef.png)

```bash
pip install -r requirements.txt
python main.py
python scripts/make_plots.py
