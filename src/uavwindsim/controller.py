"""Trajectory-tracking controller for the point-mass multirotor.

The controller follows the MTSOS reference ``p_r(t), v_r(t), a_r(t)`` with a
PID law plus acceleration and drag feed-forward::

    a_cmd = a_r + K_p (p_r - p) + K_d (v_r - v) + K_i * integral(p_r - p) dt
    f_cmd = a_cmd + g e_z - a_drag_model(v - w_hat)

``w_hat`` is the controller's wind estimate: the planning wind (default), the
true wind or none. ``a_drag_model`` is the vehicle's drag model scaled by
``drag_model_scale`` (1 = perfect model). ``f_cmd`` is limited to the thrust
envelope of the vehicle (vertical priority); the integrator is frozen while
the command saturates (anti-windup).

Gains follow from a closed-loop natural frequency ``omega`` and damping ratio
``zeta`` per axis: ``K_p = omega^2``, ``K_d = 2 zeta omega``. With the thrust
lag ``tau`` the error dynamics are ``tau s^4 + s^3 + K_d s^2 + K_p s + K_i``;
:meth:`ControllerParams.check_stability` applies the Routh-Hurwitz test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vehicle import E_Z, VehicleParams


@dataclass(frozen=True)
class ControllerParams:
    """Gains and options of the tracking controller."""
    horizontal_frequency_radps: float = 2.0   #: closed-loop natural frequency, x and y
    vertical_frequency_radps: float = 2.5     #: closed-loop natural frequency, z
    damping_ratio: float = 0.9                #: zeta for all axes
    integral_gain: float = 0.5                #: K_i [1/s^3]
    integral_limit_mps2: float = 2.0          #: bound on |K_i * integral| per axis
    acceleration_feedforward: bool = True     #: use a_r of the MTSOS reference
    drag_compensation: bool = True            #: cancel the modelled drag
    wind_estimate: str = "planned"            #: "planned", "true" or "none"
    drag_model_scale: float = 1.0             #: controller drag model / true drag
    rate_hz: float = 100.0                    #: control update rate

    def __post_init__(self) -> None:
        if self.wind_estimate not in ("planned", "true", "none"):
            raise ValueError('wind_estimate must be "planned", "true" or "none"')
        if min(self.horizontal_frequency_radps, self.vertical_frequency_radps,
               self.damping_ratio, self.rate_hz) <= 0 or self.integral_gain < 0:
            raise ValueError("controller gains must be positive")

    @property
    def kp(self) -> np.ndarray:
        w = np.array([self.horizontal_frequency_radps] * 2 + [self.vertical_frequency_radps])
        return w ** 2

    @property
    def kd(self) -> np.ndarray:
        w = np.array([self.horizontal_frequency_radps] * 2 + [self.vertical_frequency_radps])
        return 2.0 * self.damping_ratio * w

    def check_stability(self, tau: float) -> bool:
        """Routh-Hurwitz test of the linear error dynamics with thrust lag ``tau``
        (no saturation, perfect drag compensation)."""
        ki = self.integral_gain
        for kp, kd in zip(self.kp, self.kd):
            if ki == 0:
                # tau s^3 + s^2 + kd s + kp: stable iff kd > tau kp
                if not kd > tau * kp:
                    return False
                continue
            # tau s^4 + s^3 + kd s^2 + kp s + ki
            if not (kd > tau * kp and kd * kp > tau * kp ** 2 + ki):
                return False
        return True


class TrackingController:
    """Stateful tracking controller (integrator and saturation memory)."""

    def __init__(self, params: ControllerParams, vehicle: VehicleParams,
                 planned_wind: np.ndarray, true_wind: np.ndarray):
        self.params = params
        self.vehicle = vehicle
        if params.wind_estimate == "planned":
            self.wind_hat = np.asarray(planned_wind, dtype=float)
        elif params.wind_estimate == "true":
            self.wind_hat = np.asarray(true_wind, dtype=float)
        else:
            self.wind_hat = np.zeros(3)
        self.reset()

    def reset(self) -> None:
        self.integral = np.zeros(3)
        self.saturated = False

    def command(self, state: np.ndarray, p_ref: np.ndarray, v_ref: np.ndarray,
                a_ref: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return ``(f_cmd limited, f_cmd unlimited, saturated)`` for one update."""
        prm = self.params
        p, v = state[0:3], state[3:6]
        e_p = p_ref - p
        e_v = v_ref - v
        if prm.integral_gain > 0 and not self.saturated:
            self.integral += e_p * dt
            lim = prm.integral_limit_mps2 / prm.integral_gain
            self.integral = np.clip(self.integral, -lim, lim)
        a_cmd = prm.kp * e_p + prm.kd * e_v + prm.integral_gain * self.integral
        if prm.acceleration_feedforward:
            a_cmd = a_cmd + a_ref
        f_raw = a_cmd + self.vehicle.gravity_mps2 * E_Z
        if prm.drag_compensation:
            f_raw = f_raw - self.vehicle.drag_acceleration(v - self.wind_hat,
                                                          scale=prm.drag_model_scale)
        f_cmd, self.saturated = self.vehicle.limit_thrust(f_raw)
        return f_cmd, f_raw, self.saturated
