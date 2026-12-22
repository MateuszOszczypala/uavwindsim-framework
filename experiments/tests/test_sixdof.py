"""Checks of the 6-DoF adapter on cases outside the study: hover, straight flight, turn, signs."""
import numpy as np
import pytest

pytest.importorskip("rotorpy")

from closedloop import config as C  # noqa: E402
from closedloop.sixdof import attitude, make_vehicle, simulate_sixdof, trimmed_state  # noqa: E402
from uavwindsim import MTSOSSettings, plan_reference, simulate  # noqa: E402


def test_hover_trim_in_wind_is_an_equilibrium():
    veh = C.vehicle()
    quad = make_vehicle(veh)
    w = np.array([12.0, 5.0, 0.0])
    s = trimmed_state(quad, [0, 0, 50.0], w)
    d = quad.statedot(s, {"cmd_acc": np.array([0, 0, veh.gravity_mps2])}, 0.005)
    assert np.linalg.norm(d["vdot"]) < 1e-9
    b3 = attitude(np.array([0.1, -0.2, 1.0]))[:, 2]
    np.testing.assert_allclose(b3, np.array([0.1, -0.2, 1.0]) / np.linalg.norm([0.1, -0.2, 1.0]))
    # the thrust leans into the wind
    from scipy.spatial.transform import Rotation
    z = Rotation.from_quat(s["q"]).as_matrix()[:, 2]
    assert z[0] < 0 and z[1] < 0


def test_shared_physics():
    veh = C.vehicle()
    quad = make_vehicle(veh)
    assert 4 * quad.k_eta * quad.rotor_speed_max ** 2 == pytest.approx(veh.mass_kg * veh.f_max)
    assert 4 * quad.k_eta * quad.rotor_speed_min ** 2 == pytest.approx(veh.mass_kg * veh.f_min)
    assert quad.g == veh.gravity_mps2
    # level attitude: RotorPy's drag equals that of the point-mass model
    va = np.array([8.0, -3.0, 2.0])
    drag = quad.compute_body_wrench(np.zeros(3), np.zeros(4), va)[0] / quad.mass
    np.testing.assert_allclose(drag, veh.drag_acceleration(va), rtol=1e-12)


@pytest.fixture(scope="module")
def straight():
    cp = np.column_stack((np.linspace(0, 120, 6), np.zeros(6), np.full(6, 30.0)))
    return plan_reference(cp, np.array([4.0, 0, 0]), settings=MTSOSSettings(max_arc_step_m=1.0, mode="kinematic_only"))


def test_straight_flight_signs_and_wind_estimate(straight):
    veh, cross = C.vehicle(), np.array([4.0, 6.0, 0.0])
    f = {m: simulate_sixdof(straight, veh, C.controller(m), C.simulation(), cross) for m in ("planned", "true")}
    drift = {m: np.abs(s.position_m[:, 1]).max() for m, s in f.items()}
    assert f["planned"].position_m[:, 1].max() == pytest.approx(drift["planned"])    # pushed downwind, +y
    assert drift["true"] < 0.3 * drift["planned"]                                    # V1 and V2 differ
    low = simulate(straight, veh, C.controller("planned"), C.simulation(), true_wind_enu_mps=cross)
    n = min(len(low), len(f["planned"]))
    assert np.linalg.norm(low.position_m[:n] - f["planned"].position_m[:n], axis=1).max() < 0.6
    assert all(s.termination == "arrived" for s in f.values())


def test_attitude_delay_of_the_calibration_step():
    """Step of the thrust direction by 10 degrees in hover: the mean delay of the tilt is 0.15 s."""
    veh = C.vehicle()
    quad = make_vehicle(veh)
    s = trimmed_state(quad, [0, 0, 50.0], np.zeros(3))
    a = np.deg2rad(10)
    cmd = {"cmd_acc": veh.gravity_mps2 * np.array([np.tan(a), 0, 1.0])}
    from scipy.spatial.transform import Rotation
    h, tilt = 0.001, []
    for _ in range(1500):
        z = Rotation.from_quat(s["q"]).as_matrix()[:, 2]
        tilt.append(np.arctan2(z[0], z[2]))
        s = quad.step(s, cmd, h)
    delay = h * np.sum(1 - np.array(tilt) / a)
    assert tilt[-1] == pytest.approx(a, rel=1e-3)
    assert delay == pytest.approx(C.config()["sixdof"]["attitude_delay_s"], rel=0.05)
