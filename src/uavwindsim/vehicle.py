"""Translational point-mass model of a multirotor UAV in steady wind.

State: position ``p`` [m], ground velocity ``v`` [m/s] and the specific thrust
vector ``f`` [m/s^2] (thrust force divided by mass, ENU frame).

Equations of motion::

    dp/dt = v
    dv/dt = f - g e_z + a_drag(v - w)
    df/dt = (f_cmd - f) / tau

* ``w`` is the steady, uniform wind; ``v - w`` is the air-relative velocity.
* ``a_drag`` combines quadratic body drag with separate horizontal and vertical
  drag areas ``C_D A`` and an optional linear rotor drag (H-force) acting on the
  horizontal air velocity.
* The first-order lag with time constant ``tau`` lumps attitude and motor
  response: a multirotor turns its thrust vector by changing attitude, which
  takes time.
* ``f_cmd`` is limited to the thrust envelope: ``T_min <= m |f| <= T_max`` and
  a tilt of the thrust vector from the vertical of at most ``max_tilt``.
  Because the envelope is convex and the lag is a convex combination, the
  actual ``f`` stays inside it.

The default parameters describe a generic 2 kg quadrotor. They are
illustrative; replace them with identified values for a specific vehicle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

E_Z = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class VehicleParams:
    """Parameters of the point-mass multirotor model."""
    mass_kg: float = 2.0                      #: take-off mass m
    max_thrust_to_weight: float = 2.0         #: T_max / (m g)
    min_thrust_to_weight: float = 0.1         #: T_min / (m g), > 0 (rotors do not reverse)
    max_tilt_deg: float = 45.0                #: largest tilt of the thrust vector from vertical
    thrust_time_constant_s: float = 0.15      #: tau of the thrust-vector (attitude + motor) lag
    drag_area_horizontal_m2: float = 0.04     #: C_D A for horizontal air flow
    drag_area_vertical_m2: float = 0.08       #: C_D A for vertical air flow
    rotor_drag_per_s: float = 0.0             #: linear rotor drag coefficient [1/s]
    air_density_kgpm3: float = 1.225          #: air density rho
    gravity_mps2: float = 9.80665             #: gravitational acceleration g

    def __post_init__(self) -> None:
        if not (self.mass_kg > 0 and self.max_thrust_to_weight > 1
                and 0 < self.min_thrust_to_weight < 1
                and 0 < self.max_tilt_deg < 90 and self.thrust_time_constant_s > 0
                and self.drag_area_horizontal_m2 >= 0 and self.drag_area_vertical_m2 >= 0
                and self.rotor_drag_per_s >= 0 and self.air_density_kgpm3 > 0
                and self.gravity_mps2 > 0):
            raise ValueError("invalid vehicle parameters")

    # ------------------------------------------------------------ derived
    @property
    def f_max(self) -> float:
        """Largest specific thrust [m/s^2]."""
        return self.max_thrust_to_weight * self.gravity_mps2

    @property
    def f_min(self) -> float:
        """Smallest specific thrust [m/s^2]."""
        return self.min_thrust_to_weight * self.gravity_mps2

    @property
    def tan_tilt(self) -> float:
        return float(np.tan(np.deg2rad(self.max_tilt_deg)))

    @property
    def quadratic_drag(self) -> np.ndarray:
        """Per-axis coefficient ``rho C_D A / (2 m)`` [1/m]."""
        k = 0.5 * self.air_density_kgpm3 / self.mass_kg
        return k * np.array([self.drag_area_horizontal_m2, self.drag_area_horizontal_m2,
                             self.drag_area_vertical_m2])

    # ------------------------------------------------------------ physics
    def drag_acceleration(self, air_velocity: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """Aerodynamic acceleration [m/s^2] for air-relative velocity ``v - w``."""
        va = np.asarray(air_velocity, dtype=float)
        speed = np.linalg.norm(va, axis=-1, keepdims=True)
        a = -self.quadratic_drag * speed * va
        if self.rotor_drag_per_s:
            a = a - self.rotor_drag_per_s * va * np.array([1.0, 1.0, 0.0])
        return scale * a

    def derivative(self, state: np.ndarray, f_cmd: np.ndarray, wind: np.ndarray) -> np.ndarray:
        """Time derivative of the 9-element state ``[p, v, f]``."""
        v = state[3:6]
        f = state[6:9]
        dv = f - self.gravity_mps2 * E_Z + self.drag_acceleration(v - wind)
        df = (f_cmd - f) / self.thrust_time_constant_s
        return np.concatenate((v, dv, df))

    def limit_thrust(self, f_cmd: np.ndarray) -> tuple[np.ndarray, bool]:
        """Project a commanded specific thrust onto the thrust envelope.

        The vertical component has priority (altitude is kept first); the
        horizontal component is then shortened to meet the tilt and the total
        thrust limit. Returns the limited vector and whether it was changed.
        """
        f = np.asarray(f_cmd, dtype=float).copy()
        fz = float(np.clip(f[2], self.f_min, self.f_max))
        h = f[:2]
        h_norm = float(np.hypot(h[0], h[1]))
        h_max = min(fz * self.tan_tilt, float(np.sqrt(max(self.f_max ** 2 - fz ** 2, 0.0))))
        saturated = fz != f[2]
        if h_norm > h_max:
            h = h * (h_max / h_norm)
            saturated = True
        return np.array([h[0], h[1], fz]), bool(saturated)

    def hover_state(self, position: np.ndarray, wind: np.ndarray | None = None) -> np.ndarray:
        """Equilibrium state at rest (zero ground speed) at ``position``.

        The thrust balances gravity and, in wind, the drag of the air flowing
        past the hovering vehicle.
        """
        w = np.zeros(3) if wind is None else np.asarray(wind, dtype=float)
        f = self.gravity_mps2 * E_Z - self.drag_acceleration(-w)
        return np.concatenate((np.asarray(position, dtype=float), np.zeros(3), f))
