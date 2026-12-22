"""Figure of the safety-check examples (docs/img/safety_examples.png).

Flies the four scenarios of examples/safety/ (and, for comparison, the main
example examples/warsaw_w_10mps.json in its planned wind) and plots, against time, the signed distance to
the nearest building or the altitude, with the violation events shaded.

    python tools/plot_safety.py [output.png] [--cache DIR]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from uavwindsim.pipeline import run_scenario
from uavwindsim.scenario import Scenario

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY = "#257de0", "#6b6b6b"
KIND_COLOR = {"collision": "#c8302f", "clearance": "#9a6700",
              "altitude_low": "#c2185b", "altitude_high": "#c2185b"}
ALPHA = {"collision": 0.4, "clearance": 0.22, "altitude_low": 0.22, "altitude_high": 0.22}
CAP_M = 30.0                      # distance axes are capped here


def fly(path, cache):
    sc = Scenario.from_json(path)
    return run_scenario(sc, None, cache_dir=cache, viewer=False, figure=False, verbose=False)


def shade(ax, report, kinds):
    for e in report.events:
        if e.kind in kinds:
            ax.axvspan(e.start, max(e.end, e.start + 0.25), color=KIND_COLOR[e.kind],
                       alpha=ALPHA[e.kind], lw=0)


def distance_panel(ax, run, zone):
    sim = run.simulation
    d = np.minimum(run.environment.signed_distance(sim.position_m), 1e6)
    shade(ax, run.safety, ("collision", "clearance"))
    ax.plot(sim.time_s, d, color=BLUE, lw=1.2)
    ax.axhline(zone, color=GREY, lw=0.8, ls=":")
    ax.axhline(0.0, color=KIND_COLOR["collision"], lw=0.8)
    ax.set_ylim(min(-1.0, 1.08 * float(d.min())), CAP_M)
    ax.set_xlim(0, sim.time_s[-1])
    ax.set_ylabel("Distance to buildings (m)")
    return d


def make_figure(cache=None):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "axes.titlelocation": "left", "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
    folder = ROOT / "examples" / "safety"
    runs = {key: fly(folder / f"{key}.json", cache) for key in (
        "collision_warsaw_direct", "clearance_vienna_no_zone", "altitude_sao_paulo",
        "wind_mismatch_warsaw")}
    planned = fly(ROOT / "examples" / "warsaw_w_10mps.json", cache)

    fig, axs = plt.subplots(2, 2, figsize=(7.05, 4.6), constrained_layout=True)
    (a, b), (c, d) = axs

    # a. collisions on a direct route
    run = runs["collision_warsaw_direct"]
    zone = run.safety.thresholds["clearance_m"]
    distance_panel(a, run, zone)
    n = len(run.safety.of_kind("collision"))
    a.set_title(f"Direct route at 30 m: {n} collisions (Warsaw)")
    a.text(0.01, zone + 0.6, f"{zone:g} m zone", transform=a.get_yaxis_transform(),
           va="bottom", fontsize=7, color=GREY)
    a.text(0.99, -0.6, "building surface", transform=a.get_yaxis_transform(),
           ha="right", va="top", fontsize=7, color=KIND_COLOR["collision"])

    # b. clearance-zone entries without a collision
    run = runs["clearance_vienna_no_zone"]
    distance_panel(b, run, zone)
    b.set_ylim(0, CAP_M)
    n = len(run.safety.of_kind("clearance"))
    b.set_title(f"Planned without the {zone:g} m zone: {n} zone entries (Vienna)")
    b.text(0.01, zone + 0.4, f"{zone:g} m\nzone", transform=b.get_yaxis_transform(),
           va="bottom", linespacing=1.0, fontsize=7, color=GREY)

    # c. altitude band
    run = runs["altitude_sao_paulo"]
    sim, th = run.simulation, run.safety.thresholds
    shade(c, run.safety, ("altitude_low", "altitude_high"))
    c.plot(sim.time_s, sim.position_m[:, 2], color=BLUE, lw=1.2)
    for z in (th["altitude_max_m"], th["altitude_min_m"]):
        c.axhline(z, color=GREY, lw=0.8, ls=":")
    c.text(0.02, th["altitude_max_m"] + 2, f"{th['altitude_max_m']:g} m ceiling",
           transform=c.get_yaxis_transform(), fontsize=7, color=GREY, va="bottom")
    c.text(0.30, th["altitude_min_m"] + 2, f"{th['altitude_min_m']:g} m floor",
           transform=c.get_yaxis_transform(), fontsize=7, color=GREY, va="bottom")
    hi_t = sum(e.duration for e in run.safety.of_kind("altitude_high"))
    lo_t = sum(e.duration for e in run.safety.of_kind("altitude_low"))
    c.set(xlim=(0, sim.time_s[-1]), ylim=(0, 145), xlabel="Time (s)", ylabel="Altitude (m)")
    c.set_title(f"Above the ceiling {hi_t:.0f} s, below the floor {lo_t:.1f} s (São Paulo)")

    # d. certified path, wrong wind
    run = runs["wind_mismatch_warsaw"]
    dp = np.minimum(planned.environment.signed_distance(planned.simulation.position_m), 1e6)
    shade(d, run.safety, ("collision", "clearance"))
    d.plot(planned.simulation.time_s, dp, color=GREY, lw=1.0, ls="--")
    dm = np.minimum(run.environment.signed_distance(run.simulation.position_m), 1e6)
    d.plot(run.simulation.time_s, dm, color=BLUE, lw=1.2)
    d.axhline(zone, color=GREY, lw=0.8, ls=":")
    d.axhline(0.0, color=KIND_COLOR["collision"], lw=0.8)
    d.set(xlim=(0, max(run.simulation.time_s[-1], planned.simulation.time_s[-1])),
          ylim=(min(-12.0, 1.08 * float(dm.min())), CAP_M), xlabel="Time (s)",
          ylabel="Distance to buildings (m)")
    n = len(run.safety.of_kind("collision"))
    d.set_title(f"Certified path: {n} collisions in reversed wind (Warsaw)")
    d.text(0.01, -1.5, "- - in the planned wind, 10 m/s from W",
           transform=d.get_yaxis_transform(), fontsize=7, color=GREY, va="top")
    d.text(0.01, -6.0, "— in 10 m/s wind from E", transform=d.get_yaxis_transform(),
           fontsize=7, color=BLUE, va="top")

    a.set_xlabel("Time (s)")
    b.set_xlabel("Time (s)")
    for ax, letter in zip((a, b, c, d), "abcd"):
        ax.text(-0.13, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=9,
                va="bottom")
    handles = [Patch(color=KIND_COLOR["collision"], alpha=0.5, label="collision"),
               Patch(color=KIND_COLOR["clearance"], alpha=0.3, label="in clearance zone"),
               Patch(color=KIND_COLOR["altitude_high"], alpha=0.3, label="outside altitude band")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    return fig, runs, planned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", nargs="?", default=str(ROOT / "docs" / "img" / "safety_examples.png"))
    ap.add_argument("--cache", default=str(ROOT / "output" / "mtsos_cache"))
    args = ap.parse_args()
    fig, _, _ = make_figure(args.cache)
    fig.savefig(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
