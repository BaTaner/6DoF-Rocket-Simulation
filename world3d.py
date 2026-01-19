import numpy as np

MU = 3.986004418e14  # m^3/s^2
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = 1.0 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A)

def lla_to_ecef(lat, lon, alt):
    """Geodetic (rad, rad, m) -> ECEF (m)."""
    slat, clat = np.sin(lat), np.cos(lat)
    slon, clon = np.sin(lon), np.cos(lon)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * slat * slat)
    x = (N + alt) * clat * clon
    y = (N + alt) * clat * slon
    z = (N * (1.0 - WGS84_E2) + alt) * slat
    return np.array([x, y, z], dtype=float)

def ecef_to_lla(r):
    """
    ECEF (m) -> geodetic lat, lon (rad), alt (m) on WGS84.
    Stable iterative Bowring-style method.
    """
    x, y, z = float(r[0]), float(r[1]), float(r[2])
    lon = np.arctan2(y, x)

    p = np.sqrt(x*x + y*y)
    if p < 1e-12:
        lat = np.sign(z) * (np.pi/2.0)
        alt = abs(z) - WGS84_B
        return lat, lon, alt

    # Initial guess
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    for _ in range(8):
        slat = np.sin(lat)
        N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * slat * slat)
        alt = p / np.cos(lat) - N
        lat_new = np.arctan2(z, p * (1.0 - WGS84_E2 * (N / (N + alt))))
        if abs(lat_new - lat) < 1e-14:
            lat = lat_new
            break
        lat = lat_new

    slat = np.sin(lat)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * slat * slat)
    alt = p / np.cos(lat) - N
    return lat, lon, alt

def isa_density_temp(h):
    """Very simple ISA (troposphere+isothermal stratosphere)."""
    T0 = 288.15
    p0 = 101325.0
    L = -0.0065
    R = 287.05
    g = 9.80665
    ga = 1.4

    if h < 11000.0:
        T = T0 + L * h
        p = p0 * (T / T0) ** (-g / (L * R))
    else:
        T = T0 + L * 11000.0
        p = p0 * np.exp(-g * (h - 11000.0) / (R * T))

    rho = p / (R * T)
    a = np.sqrt(ga * R * T)
    return rho, T, a

def gravity_eci(rI):
    r = np.linalg.norm(rI)
    return -MU * rI / (r**3)

class World3D:
    def __init__(self, wind_model_ecef=None):
        # fn(lat, lon, alt, t) -> wind_ecef (m/s) in ECEF
        self.wind_model_ecef = wind_model_ecef

    def wind_ecef(self, lat, lon, alt, t):
        if self.wind_model_ecef is None:
            return np.zeros(3)
        return np.array(self.wind_model_ecef(lat, lon, alt, t), dtype=float)

    def env(self, rI, rE, t):
        lat, lon, alt = ecef_to_lla(rE)
        rho, T, a = isa_density_temp(alt)
        return {
            "lat": lat, "lon": lon, "alt": alt,
            "rho": rho, "T": T, "a_sound": a,
            "wind_ecef": self.wind_ecef(lat, lon, alt, t),
            "g_eci": gravity_eci(rI),
        }
