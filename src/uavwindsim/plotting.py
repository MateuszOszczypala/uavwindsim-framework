"""Static summary figure of one simulated flight (matplotlib, optional extra).

:func:`summary_figure` draws six panels at a full page width (7.2 in):

a. top view of the obstacles with the path, start, goal and wind;
b. vertical profile: altitude along the path over the obstacle heights below it;
c. ground speed and airspeed of the flown motion with the MTSOS reference;
d. tracking error (total and cross-track);
e. signed distance to the nearest obstacle with the clearance zone, and the
   collisions and clearance-zone violations of :mod:`uavwindsim.safety` shaded;
f. tilt of the thrust vector with its limit.

Panel titles state the headline number of each panel, so they are computed
from the data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .metrics import safety_signals

BLUE, ORANGE, GREY, GREEN, RED = "#257de0", "#f47230", "#6b6b6b", "#008a17", "#dc3c3d"
COLLISION, ZONE = "#c8302f", "#9a6700"


def summary_figure(sim, reference, environment, path: str | Path | None = None, *,
                   name: str = "", vehicle=None, safety=None):
    """Draw (and optionally save) the summary figure; returns the figure.

    ``safety`` is a :class:`~uavwindsim.safety.SafetyReport` of the flight
    (computed with the default limits when not given).
    """
    import matplotlib
    if path is not None:
        matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    rc = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
          "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
          "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
          "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 300,
          "savefig.bbox": "tight", "pdf.fonttype": 42}
    d = sim.derived()
    s = safety_signals(sim, environment)
    t = sim.time_s
    lim = reference.limits
    with plt.rc_context(rc):
        fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.6), constrained_layout=True)
        (a, b, c), (e, f, g) = axs

        # a. top view
        hm = environment.height_map()
        lo, hi = environment.lower_corner, environment.upper_corner
        a.imshow(np.where(hm.T > 0, hm.T, np.nan), origin="lower", cmap="Greys",
                 vmin=-0.3 * max(hm.max(), 1), vmax=max(hm.max(), 1),
                 extent=(lo[0], hi[0], lo[1], hi[1]), interpolation="nearest")
        curve = reference.curve(1500)
        a.plot(curve[:, 0], curve[:, 1], color=BLUE, lw=1.5)
        a.plot(*reference.start[:2], "o", color=GREEN, ms=5)
        a.plot(*reference.goal[:2], "s", color=RED, ms=5)
        a.set_aspect("equal")
        a.set(xlabel="East (m)", ylabel="North (m)", xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
        a.set_title(f"Path {reference.path_length:.0f} m in "
                    f"{str(environment.name).replace('_', ' ').title()}")
        # dotted limit lines in c, e and f are named in the panel titles

        # b. vertical profile along the reference path
        ref_s = sim.ref_arc_length_m
        idx, inside = environment.voxel_index(sim.ref_position_m)
        below = np.where(inside, hm[idx[:, 0], idx[:, 1]], 0.0)
        b.fill_between(ref_s, 0, below, color="#c9c9c9", lw=0, step="mid", label="obstacles below")
        b.plot(ref_s, sim.position_m[:, 2], color=BLUE, lw=1.5, label="flown altitude")
        top_b = max(float(sim.position_m[:, 2].max()), float(below.max()), 1.0)
        b.set(xlabel="Distance along path (m)", ylabel="Altitude (m)", ylim=(0, 1.6 * top_b))
        b.margins(x=0.01)
        b.legend(loc="upper right", handlelength=1.5)
        b.set_title(f"Cruise up to {sim.position_m[:, 2].max():.0f} m altitude")

        # c. speeds
        c.plot(t, d["ref_ground_speed_mps"], color=GREY, lw=1.0, ls="--", label="MTSOS reference")
        c.plot(t, d["ground_speed_mps"], color=BLUE, lw=1.5, label="ground speed")
        c.plot(t, d["airspeed_mps"], color=ORANGE, lw=1.5, label="airspeed")
        c.axhline(lim.airspeed_max, color=GREY, lw=0.8, ls=":")
        top = max(np.nanmax(d["ground_speed_mps"]), lim.airspeed_max)
        c.set(xlabel="Time (s)", ylabel="Speed (m/s)", ylim=(0, 2.0 * top))
        c.legend(loc="upper right", handlelength=1.8)
        c.set_title(f"Peak airspeed {d['airspeed_mps'].max():.1f} of {lim.airspeed_max:g} m/s")

        # d. tracking error
        e.plot(t, d["tracking_error_m"], color=BLUE, lw=1.5, label="total")
        e.plot(t, d["cross_track_error_m"], color=ORANGE, lw=1.5, ls="--", label="cross-track")
        e.set(xlabel="Time (s)", ylabel="Tracking error (m)",
              ylim=(0, 1.35 * max(d["tracking_error_m"].max(), 1e-3)))
        e.legend(loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.5)
        e.set_title(f"Tracking error below {d['tracking_error_m'].max():.2f} m")

        # e. signed distance to obstacles, with the safety events
        if safety is None:
            from .safety import check_flight
            safety = check_flight(sim, environment)
        zone = safety.thresholds["clearance_m"]
        clr = np.minimum(environment.signed_distance(sim.position_m), 1e6)
        for ev in safety.events:
            if ev.kind in ("collision", "clearance"):
                f.axvspan(ev.start, max(ev.end, ev.start + 1e-3 * t[-1]), lw=0, alpha=0.25,
                          color=COLLISION if ev.kind == "collision" else ZONE)
        f.plot(t, clr, color=BLUE, lw=1.5)
        f.axhline(zone, color=GREY, lw=0.8, ls=":")
        if clr.min() < 0:
            f.axhline(0.0, color=COLLISION, lw=0.8)
        top = min(float(np.nanmax(clr)), max(6 * zone, 40.0))
        f.set(xlabel="Time (s)", ylabel="Distance to obstacles (m)",
              ylim=(min(0.0, 1.05 * float(clr.min())), top * 1.05))
        n_col, n_zone = len(safety.of_kind("collision")), len(safety.of_kind("clearance"))
        f.set_title(f"Min. distance {np.nanmin(clr):.1f} m (zone {zone:g})" if not n_zone else
                    f"{n_col} collision{'s' * (n_col != 1)}, {n_zone} zone entr"
                    f"{'ies' if n_zone != 1 else 'y'}")

        # f. tilt
        g.plot(t, d["tilt_deg"], color=BLUE, lw=1.5)
        tilt_max = vehicle.max_tilt_deg if vehicle is not None else None
        if tilt_max:
            g.axhline(tilt_max, color=GREY, lw=0.8, ls=":")
        g.set(xlabel="Time (s)", ylabel="Thrust tilt (deg)", ylim=(0, (tilt_max or 45) * 1.15))
        g.set_title(f"Peak tilt {d['tilt_deg'].max():.0f} deg"
                    + (f" (limit {tilt_max:g})" if tilt_max else ""))

        for ax in (c, e, f, g):
            ax.set_xlim(0, t[-1])
        for ax, letter in zip((a, b, c, e, f, g), "abcdef"):
            ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=10,
                    va="bottom")
        w = sim.true_wind_enu_mps
        ws = float(np.hypot(w[0], w[1]))
        wind_txt = (f"wind {ws:.1f} m/s from {np.degrees(np.arctan2(-w[0], -w[1])) % 360:.0f} deg"
                    if ws > 0 else "calm")
        fig.suptitle(f"{name}   {wind_txt}   T_ref {reference.duration:.2f} s".strip(),
                     x=0.01, ha="left", fontsize=9, color=GREY)
        if path is not None:
            fig.savefig(path)
    return fig
