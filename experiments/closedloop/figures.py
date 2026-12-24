"""Figures of the article, drawn only from ``data/`` (no number is typed here).

``python -m closedloop figures [name ...]`` writes ``../paper/figures/fig_<name>.png``, 16 cm wide.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import config as C
from .analysis import LIMIT_NAMES, load
from .geometry import load_paths

OUT = C.ROOT.parent / "paper" / "figures"
RESULTS = C.DATA_DIR / "results"
WIDTH = 6.3
GREY, LIGHT, DARK = "#6B6B6B", "#D9D9D9", "#222222"
#: One colour, marker and dash per variant and per model, the same in every figure.
VARIANT = {"V1": ("#C8501E", "o", "-"), "V2": ("#7A5AA6", "s", "--"), "V3": ("#1F77B4", "^", ":")}
MODEL = {"L3": ("#1F77B4", "o"), "L4": ("#C8501E", "D")}
WIND_STYLE = {"W10": ("#222222", "o"), "W08": ("#1F77B4", "s"), "D+030": ("#7A5AA6", "^"), "D180": ("#C8501E", "D")}
LIMIT_LABEL = {"airspeed": "Airspeed", "climb_speed": "Climb rate", "descent_speed": "Descent rate",
               "tangential_accel": "Tangential acc.", "normal_accel": "Normal acc.", "total_accel": "Total acc.",
               "upward_accel": "Upward acc.", "downward_accel": "Downward acc."}
RC = {"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
      "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False,
      "axes.spines.right": False, "axes.titlelocation": "left", "axes.linewidth": 0.7, "lines.linewidth": 1.2,
      "xtick.major.width": 0.7, "ytick.major.width": 0.7, "figure.constrained_layout.use": True, "savefig.dpi": 400}


def wind_label(wid: str) -> str:
    w = C.winds()[wid]
    if w.group in ("calm", "speed", "nominal"):
        return f"{w.speed_mps:g}"
    return f"{w.angle_deg:+g}°".replace("-", "−") if abs(w.angle_deg) < 180 else "180°"


WIND_ORDER = ("W00", "W05", "W08", "W10", "W12", "W15", "D-090", "D-030", "D-015", "D+015", "D+030", "D+090", "D180")


def wind_axis(ax, order=WIND_ORDER, title=None):
    """Winds as categories: speeds along the forecast, then directions at 10 m/s. ``title``: height of the group names."""
    n = sum(1 for w in order if w.startswith("W"))
    x = np.array([i + (0.7 if i >= n else 0.0) for i in range(len(order))])
    ax.set_xticks(x, [wind_label(w) for w in order])
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    if title:
        lo = title
        trans = ax.get_xaxis_transform()
        ax.text(x[:n].mean(), lo, "Speed (m/s)", ha="center", va="top", transform=trans, fontsize=8)
        ax.text(x[n:].mean(), lo, "Direction error at 10 m/s", ha="center", va="top", transform=trans, fontsize=8)
    return x


def letter(ax, s, rise=5):
    ax.annotate(s, (0, 1), (-16, rise), xycoords="axes fraction", textcoords="offset points", fontweight="bold",
                fontsize=9, ha="left", va="bottom")


# ------------------------------------------------------------------------------- figures
def levels():
    fig = plt.figure(figsize=(WIDTH, 3.0), layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 100), ylim=(0, 48))
    ax.axis("off")
    blue, grey, orange = ("#DCE9F5", "#1F77B4"), ("#EFEFEF", GREY), ("#FBE6DB", "#C8501E")

    def box(x, y, w, h, text, style, bold=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=style[0], ec=style[1], lw=0.9))
        if bold:
            ax.text(x + w / 2, y + h - 1.6, bold, ha="center", va="top", fontsize=8, fontweight="bold", color=DARK)
            ax.text(x + w / 2, (y + h - 4.4 + y) / 2, text, ha="center", va="center", fontsize=7, color=DARK, linespacing=1.25)
        else:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=DARK, linespacing=1.25)

    def arrow(a, b, style="-|>", **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=7, lw=0.9, color=DARK, shrinkA=0, shrinkB=0, **kw))

    box(1, 37, 16, 9, "voxel map,\nB-spline path", grey)
    box(1, 25, 16, 9, "forecast wind,\nplanning limits", grey)
    box(1, 13, 16, 9, "true wind", grey)
    box(1, 1, 16, 9, "vehicle, controller,\nwind estimate", grey)
    box(22, 35, 18, 11, "certification of the\nwhole path", blue, "L1")
    box(22, 21.5, 18, 10, "minimum-time\nprofile for the\nforecast wind", blue)
    box(45, 21, 18, 11, "reference check in\nthe true wind", blue, "L2")
    ax.add_patch(FancyBboxPatch((45, 0.8), 32, 17, boxstyle="round,pad=0,rounding_size=0.9", fc="white", ec=GREY, lw=0.8, ls=(0, (3, 2))))
    ax.text(61, 16.4, "closed-loop flight of the reference", ha="center", va="top", fontsize=7, color=DARK)
    for x, name, text in ((46, "L3", "reduced-order\nmodel"), (61.5, "L4", "6-DoF model\n(RotorPy)")):
        box(x, 1.8, 14.5, 11.3, text, blue, name)
    box(82.5, 0.8, 16.5, 17, "one evaluation:\ntracking error,\nbuilding distance,\nplanning limits", blue)
    box(82.5, 21, 16.5, 11, "accept, reject\nor recompute\nthe profile", orange)
    arrow((17, 41.5), (22, 41.5))
    arrow((17, 29.5), (22, 28))
    arrow((31, 35), (31, 31.5))
    arrow((40, 26.5), (45, 26.5))
    ax.plot([17, 42.5, 42.5], [17.5, 17.5, 23], color=DARK, lw=0.9)
    arrow((42.5, 23), (45, 23))
    ax.plot([42.5, 42.5], [17.5, 12], color=DARK, lw=0.9)
    arrow((42.5, 12), (45, 12))
    arrow((17, 5.5), (45, 5.5))
    arrow((54, 21), (54, 17.8))
    arrow((63, 26.5), (82.5, 26.5))
    arrow((77, 9), (82.5, 9))
    arrow((90.7, 17.8), (90.7, 21))
    ax.text(72.7, 27.2, "required airspeed", ha="center", va="bottom", fontsize=7, color=GREY)
    return fig


def paths():
    from uavwindsim.cities import load_city
    all_paths, rows = load_paths(), pd.read_csv(RESULTS / "cities.csv").set_index("city")
    fig, axs = plt.subplots(2, 4, figsize=(WIDTH, 3.75))
    cmap = ["#1F77B4", "#C8501E", "#2B8A6E", "#7A5AA6", "#8C6D1F"]
    for ax, city in zip(axs.flat, C.config()["cities"]):
        h = load_city(city).height_map()
        h = h.reshape(250, 4, 250, 4).max(axis=(1, 3))
        ax.imshow(np.where(h > 0, h, np.nan).T, origin="lower", extent=(0, 1000, 0, 1000), cmap="Greys", vmin=-45, vmax=130,
                  interpolation="nearest")
        lo = load_city(city).lower_corner
        for p in (p for p in all_paths.values() if p["city"] == city):
            from uavwindsim.planning import clamped_uniform_knots
            from scipy.interpolate import BSpline
            cp = np.asarray(p["control_points_m"]) - np.r_[lo[:2], 0]
            q = BSpline(clamped_uniform_knots(len(cp)), cp, 3)(np.linspace(0, 1, 400))
            k = int(p["pair"].rsplit("p", 1)[-1]) - 1
            ax.plot(q[:, 0], q[:, 1], color=cmap[k], lw=0.75)
            ax.plot(*q[0, :2], "o", ms=3, mfc="white", mec=cmap[k], mew=0.9, zorder=5)
            ax.plot(*q[-1, :2], "s", ms=3, color=cmap[k], zorder=5)
        ax.set(xlim=(0, 1000), ylim=(0, 1000), xticks=[], yticks=[], aspect="equal", title=rows.loc[city, "name"])
        for s in ax.spines.values():
            s.set_visible(True)
    ax = axs[1, 0]
    ax.plot([0, 500], [-60, -60], color=DARK, lw=1.5, clip_on=False)
    ax.text(250, -90, "500 m", ha="center", va="top", fontsize=7)
    ax.annotate("", (960, -60), (640, -60), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=DARK, mutation_scale=8), annotation_clip=False)
    ax.text(800, -90, "forecast wind", ha="center", va="top", fontsize=7)
    return fig


def warsaw():
    from uavwindsim import Scenario
    d = pd.read_csv(C.DATA_DIR / "warsaw" / "series.csv.gz")
    env = Scenario.from_json(C.ROOT.parent / "examples" / "warsaw_w_10mps.json").load_environment()
    style = {"A": (DARK, "-", "A: forecast wind"), "B'": (*VARIANT["V1"][::2], "V1: old profile, wrong estimate"),
             "B": (*VARIANT["V2"][::2], "V2: old profile, true estimate"), "C": (*VARIANT["V3"][::2], "V3: new profile")}
    fig = plt.figure(figsize=(WIDTH, 4.4))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.02, 1))
    axs = [fig.add_subplot(grid[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
    ax, lo, ref = axs[0], env.lower_corner, d[d.case == "A"]
    b = d[d.case == "B'"]
    line = ref[["ref_x_m", "ref_y_m", "ref_z_m"]].to_numpy()
    off = np.array([np.linalg.norm(line - p, axis=1).min() for p in b[["x_m", "y_m", "z_m"]].to_numpy()])
    c = b.iloc[int(off.argmax())]
    h = env.height_map()
    small = ax.inset_axes((0.6, 0.0, 0.4, 0.4))
    for a in (ax, small):
        a.imshow(np.where(h > 0, h, np.nan).T, origin="lower", extent=(lo[0], lo[0] + h.shape[0], lo[1], lo[1] + h.shape[1]),
                 cmap="Greys", vmin=-45, vmax=130, interpolation="nearest")
    small.set_facecolor("white")
    ax.plot(ref.ref_x_m, ref.ref_y_m, color="#2B8A6E", lw=3.2, alpha=0.5, label="planned path")
    small.plot(ref.ref_x_m, ref.ref_y_m, color="#2B8A6E", lw=1.2)
    for name in ("B'", "B", "C"):
        s = d[d.case == name]
        ax.plot(s.x_m, s.y_m, color=style[name][0], ls=style[name][1], lw=1.2)
    r = 75.0
    ax.set(xlim=(c.x_m - r, c.x_m + r), ylim=(c.y_m - r, c.y_m + r), xlabel="East (m)", ylabel="North (m)", aspect="equal",
           title="Largest deviation, reversed wind")
    small.add_patch(plt.Rectangle((c.x_m - r, c.y_m - r), 2 * r, 2 * r, fc="none", ec=DARK, lw=0.8))
    small.set(xticks=[], yticks=[], xlim=(lo[0], lo[0] + h.shape[0]), ylim=(lo[1], lo[1] + h.shape[1]))
    for e in small.spines.values():
        e.set_visible(True)
    ax.annotate("", (c.x_m - r + 6, c.y_m + r - 8), (c.x_m - r + 31, c.y_m + r - 8), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=DARK, mutation_scale=8))
    ax.text(c.x_m - r + 34, c.y_m + r - 8, "true wind", fontsize=7, va="center")
    ax = axs[1]
    for name, label in (("A", "in the forecast wind"), ("B", "in the reversed wind"), ("C", "recomputed profile")):
        s = d[(d.case == name)]
        s = s[s.time_s <= s.time_s.max()]
        ax.plot(s.time_s, s.ref_airspeed_mps, color=style[name][0], ls=style[name][1], label=label)
    ax.axhline(C.limits().airspeed_max, color=GREY, lw=0.8)
    ax.text(ax.get_xlim()[1], C.limits().airspeed_max + 0.6, "limit", ha="right", va="bottom", fontsize=7, color=GREY)
    ax.set(xlabel="Time (s)", ylabel="Airspeed (m/s)", title="Airspeed that the reference requires")
    ax.set_ylim(0, 47)
    ax.legend(loc="upper left", ncols=2, borderaxespad=0.1, columnspacing=1.0)
    ax = axs[2]
    s = d[d.case == "A"]
    s = s[(s.time_s >= 8) & (s.time_s <= 30)]
    ax.plot(s.time_s, s.ref_tangential_mps2, color="#2B8A6E", lw=1.6, alpha=0.7, label="reference")
    ax.plot(s.time_s, s.tangential_mps2, color=DARK, lw=1.0, label="flight, forecast wind")
    for y in (-1, 1):
        ax.axhline(y * C.limits().tangential_accel, color=GREY, lw=0.8, ls=(0, (1, 1)))
    ax.set(xlabel="Time (s)", ylabel="Tangential acc. (m/s²)", title="Overshoot at switches of the profile")
    ax.set_ylim(-5.4, 7.6)
    ax.legend(loc="upper right", ncols=2)
    ax = axs[3]
    for name in ("A", "B'", "B", "C"):
        s = d[d.case == name]
        ax.semilogy(s.time_s, s.tracking_error_m.clip(lower=1e-3), color=style[name][0], ls=style[name][1], label=style[name][2], lw=1.1)
    ax.set(xlabel="Time (s)", ylabel="Tracking error (m)", title="Distance to the reference at the same instant")
    ax.set_ylim(1e-2, 4e4)
    ax.set_yticks([1e-2, 1e-1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.legend(loc="upper left", borderaxespad=0.1, labelspacing=0.25)
    for a, t in zip(axs, "abcd"):
        letter(a, t)
    return fig


def _rate(r, **sel):
    for k, v in sel.items():
        r = r[r[k] == v]
    return r


def added(tol: str = "0p1"):
    """What each level adds for V1 by wind."""
    r = pd.read_csv(RESULTS / "rates.csv.gz", dtype={"tolerance": str})
    r = r[(r.variant == "V1") & (r.tolerance == tol)]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 4.7), height_ratios=(1, 1.45))
    x = wind_axis(ax)
    passed = [_rate(r, winds=w, population="all", outcome="l2_pass").iloc[0] for w in WIND_ORDER]
    y = np.array([100 * p.city_mean for p in passed])
    ax.bar(x, y, width=0.62, color="#DCE9F5", ec="#1F77B4", lw=0.9)
    err = np.array([[100 * (p.city_mean - p.ci_low), 100 * (p.ci_high - p.city_mean)] for p in passed]).T
    ax.errorbar(x, y, yerr=np.maximum(err, 0), fmt="none", ecolor=DARK, elinewidth=0.8, capsize=2)
    for a, p in zip(x, passed):
        ax.text(a, 100 * max(p.ci_high, p.city_mean) + 2.5, f"{int(p.num)}", ha="center", va="bottom", fontsize=7)
    ax.set(ylim=(0, 119), yticks=[0, 25, 50, 75, 100], ylabel="Accepted\nreferences (%)", title="Check of the unchanged reference in the true wind, L2 (count above the bar)")
    names = ["limit"] + [f"limit:{n}" for n in ("tangential_accel", "total_accel", "normal_accel", "upward_accel", "downward_accel",
                                                "airspeed", "climb_speed", "descent_speed")] + ["zone", "overlap"]
    text = {"limit": "Any limit", "zone": "Clearance zone", "overlap": "Building overlap",
            **{f"limit:{k}": v for k, v in LIMIT_LABEL.items()}}
    z, n = np.full((len(names), len(WIND_ORDER)), np.nan), []
    for j, w in enumerate(WIND_ORDER):
        s = _rate(r, winds=w, population="l2_pass").set_index("outcome")
        n.append(int(s.den.iloc[0]))
        z[:, j] = [100 * s.loc[k, "city_mean"] if s.loc[k, "den"] else np.nan for k in names]
    cmap = LinearSegmentedColormap.from_list("share", ["#FFFFFF", "#F2B79C", "#C8501E", "#7A2A08"])
    wind_axis(bx, title=-0.1)
    for i in range(len(names)):
        for j, a in enumerate(x):
            v = z[i, j]
            bx.add_patch(plt.Rectangle((a - 0.5, i - 0.5), 1, 1, fc=cmap(v / 100) if v == v else "#EEEEEE", ec="white", lw=0.6))
            s = "–" if v != v else ("0" if v == 0 else (f"{v:.1f}" if v < 1 else f"{v:.0f}"))
            bx.text(a, i, s, ha="center", va="center", fontsize=7, color="white" if v == v and v > 55 else DARK)
    bx.set_yticks(range(len(names)), [text[k] for k in names])
    bx.set_ylim(len(names) - 0.5, -0.5)
    bx.tick_params(length=0)
    for s in bx.spines.values():
        s.set_visible(False)
    bx.set_title("Reduced-order simulation, L3: flights with each violation among the accepted references (%)")
    letter(ax, "a"), letter(bx, "b")
    return fig


def paired():
    m = pd.read_csv(RESULTS / "magnitudes.csv.gz")
    m = m[m.population == "all"].set_index(["winds", "variant", "outcome"])
    r = pd.read_csv(RESULTS / "rates.csv.gz", dtype={"tolerance": str})
    r = r[(r.tolerance == "0p1") & (r.population == "all")].set_index(["winds", "variant", "outcome"])
    p = pd.read_csv(RESULTS / "paired.csv")
    p = p[p.comparison == "V2->V3"].set_index(["winds", "outcome"])
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 4.6))
    order = [w for w in WIND_ORDER]
    for ax, (name, title, unit) in zip(axs.flat, (("tracking_error_max_m", "Largest tracking error", "m"),
                                                  ("path_distance_max_m", "Largest distance from the path", "m"),
                                                  ("zone", "Flights that enter the clearance zone", "%"),
                                                  ("time", "Planned time of V3 relative to V2", "%"))):
        x = wind_axis(ax, order)
        if name == "time":
            q = [p.loc[(w, "time_reference_percent")] if w != "W10" else None for w in order]
            med = np.array([0.0 if v is None else v.diff_median for v in q])
            lo = np.array([0.0 if v is None else v.diff_q05 for v in q])
            hi = np.array([0.0 if v is None else v.diff_q95 for v in q])
            q1 = np.array([0.0 if v is None else v.diff_q25 for v in q])
            q3 = np.array([0.0 if v is None else v.diff_q75 for v in q])
            c = VARIANT["V3"][0]
            ax.vlines(x, lo, hi, color=c, lw=0.9)
            ax.vlines(x, q1, q3, color=c, lw=3.2, alpha=0.45)
            ax.plot(x, med, VARIANT["V3"][1], color=c, ms=4)
            ax.axhline(0, color=GREY, lw=0.7, zorder=0)
        else:
            for k, v in enumerate(VARIANT):
                c, mk, _ = VARIANT[v]
                a = x + (k - 1) * 0.24
                if name == "zone":
                    q = [r.loc[(w, v, name)] for w in order]
                    y = np.array([100 * s.city_mean for s in q])
                    ax.vlines(a, [100 * s.ci_low for s in q], [100 * s.ci_high for s in q], color=c, lw=0.9)
                else:
                    q = [m.loc[(w, v, name)] for w in order]
                    y = np.array([s["median"] for s in q])
                    ax.vlines(a, [s["q05"] for s in q], [s["q95"] for s in q], color=c, lw=0.9)
                ax.plot(a, y, mk, color=c, ms=3.4, label=v, mfc="white" if v == "V2" else c, mew=0.9)
        if name.endswith("_m"):
            ax.set_yscale("log")
            lo, hi = ax.get_ylim()
            ticks = [t for t in (0.01, 0.1, 1, 10, 100) if lo <= t <= hi]
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
        ax.set_ylabel({"m": "Metres", "%": "Share (%)" if name == "zone" else "Change (%)"}[unit])
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=60)
    axs[0, 0].legend(loc="upper left", ncols=3, handletextpad=0.1, columnspacing=0.8)
    for ax in axs[1]:
        trans = ax.get_xaxis_transform()
        ax.text(2.5, -0.33, "Speed (m/s)", ha="center", va="top", transform=trans, fontsize=8)
        ax.text(9.5, -0.33, "Direction error at 10 m/s", ha="center", va="top", transform=trans, fontsize=8)
    for a, t in zip(axs.flat, "abcd"):
        letter(a, t)
    return fig


def margin():
    m = pd.read_csv(RESULTS / "margin.csv")
    loop = json.loads((C.DATA_DIR / "verification" / "loop.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
    series = [("pointmass", 1.0, "reduced-order, speeds × 1.00", MODEL["L3"][0], "o", "-", "white"),
              ("pointmass", 0.95, "reduced-order, speeds × 0.95", MODEL["L3"][0], "o", "--", MODEL["L3"][0]),
              ("sixdof", 0.95, "6-DoF, speeds × 0.95", MODEL["L4"][0], "D", "-", MODEL["L4"][0])]
    for mod, sp, label, c, mk, ls, face in series:
        s = m[(m.model == mod) & (m.speed_factor == sp)].sort_values("accel_factor")
        if s.empty:
            continue
        axs[0].plot(s.accel_factor, 100 * s.any_limit_0p1 / s.flights, marker=mk, color=c, ls=ls, mfc=face, ms=4, label=label)
        axs[1].plot(s.accel_factor, s.tangential_accel_ratio_median, marker=mk, color=c, ls=ls, mfc=face, ms=4)
        axs[1].fill_between(s.accel_factor, s.tangential_accel_ratio_q05, s.tangential_accel_ratio_q95, color=c, alpha=0.12, lw=0)
        if mod == "pointmass":
            axs[2].plot(s.accel_factor, s.extra_percent_median, marker=mk, color=c, ls=ls, mfc=face, ms=4)
            axs[2].fill_between(s.accel_factor, s.extra_percent_q05, s.extra_percent_q95, color=c, alpha=0.12, lw=0)
    f = np.linspace(0.5, 1, 11)
    axs[1].plot(f, f * loop["switch_ratio_horizontal"], color=DARK, lw=0.9, ls=(0, (1, 1)), label="linear loop")
    axs[1].legend(handles=[axs[1].lines[-1]], loc="upper right", fontsize=7, handlelength=2.0)
    axs[1].axhline(1, color=GREY, lw=0.8)
    axs[0].set(ylabel="Flights above a limit (%)", title="Any limit exceeded", ylim=(-4, 136), yticks=[0, 25, 50, 75, 100])
    axs[1].set(ylabel="Peak tangential acc. / limit", title="Peak in the flight")
    axs[2].set(ylabel="Extra planned time (%)", title="Price in flight time")
    axs[0].legend(loc="upper left", borderaxespad=0, handlelength=1.8, labelspacing=0.2)
    for a, t in zip(axs, "abc"):
        a.set_xlim(1.03, 0.47)
        a.set_xticks([1, 0.9, 0.8, 0.7, 0.6, 0.5])
        a.set_xlabel("Factor of acc. limits")
        letter(a, t)
    return fig


def agreement(tol: str = "0p1"):
    from .analysis import agreement as compare
    _, _, j = compare(load("main"), load("sixdof"))
    j = j[j.distinct]
    t = pd.read_csv(RESULTS / "agreement_tables.csv")
    t = t[t.group == "all"].set_index("decision")
    a = t.loc["arrived"]
    t.loc["no_arrival", ["both_yes", "only_l3", "only_l4", "both_no"]] = [a.both_no, a.only_l4, a.only_l3, a.both_yes]
    over = j.tilt_max_deg_l4 > 90
    fig = plt.figure(figsize=(WIDTH, 5.1))
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.3))
    axs = [fig.add_subplot(grid[0, k]) for k in range(3)]
    ax4 = fig.add_subplot(grid[1, :])
    panels = (("tracking_error_max_m", "Largest tracking error (m)", True), ("tangential_accel_ratio", "Peak tangential acc. / limit", True),
              ("signed_distance_min_m", "Distance to buildings (m)", False))
    for ax, (name, title, log) in zip(axs, panels):
        a, b = j[f"{name}_l3"].astype(float), j[f"{name}_l4"].astype(float)
        for w, (c, mk) in WIND_STYLE.items():
            k = j.wind_id == w
            ax.plot(a[k], b[k], mk, color=c, ms=2.8, mfc="none", mew=0.7, label=wind_label(w) + (" m/s" if w.startswith("W") else ""))
            ax.plot(a[k & over], b[k & over], mk, color=c, ms=2.8, mew=0.7)
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        pad = (hi / lo) ** 0.05 if log else 0.05 * (hi - lo)
        lim = (lo / pad, hi * pad) if log else (lo - pad, hi + pad)
        if log:
            ax.set_xscale("log"), ax.set_yscale("log")
            ticks = [v for v in ((0.1, 1, 10, 100) if hi / lo > 30 else (1, 2, 3, 5, 10, 20)) if lim[0] <= v <= lim[1]]
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks]), ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
            ax.minorticks_off()
        else:
            v = C.config()["evaluation"]["clearance_m"]
            ax.axhline(v, color=GREY, lw=0.6), ax.axvline(v, color=GREY, lw=0.6)
        ax.plot(lim, lim, color=GREY, lw=0.8, ls=(0, (1, 1)), zorder=0)
        ax.set(xlim=lim, ylim=lim, title=title, xlabel="Reduced-order model", aspect="equal")
    axs[0].set_ylabel("6-DoF model")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, [f"true wind {t}" for t in labels], loc="outside upper center", ncols=4, handletextpad=0.1)
    rows = [f"limit_{tol}"] + [f"limit:{n}:{tol}" for n in ("tangential_accel", "total_accel", "normal_accel", "upward_accel", "downward_accel",
                                                            "airspeed", "climb_speed", "descent_speed")] + ["zone_violation", "overlap", "no_arrival"]
    text = [("Any limit")] + [LIMIT_LABEL[r.split(":")[1]] for r in rows[1:9]] + ["Clearance zone", "Building overlap", "No arrival at the goal"]
    parts = (("both_yes", "violation in both models", "#7A5AA6", ""), ("only_l3", "only reduced-order", MODEL["L3"][0], "////"),
             ("only_l4", "only 6-DoF", MODEL["L4"][0], "\\\\\\\\"), ("both_no", "no violation in either", "#E8E8E8", ""))
    left = np.zeros(len(rows))
    for key, label, c, hatch in parts:
        v = np.array([t.loc[r, key] for r in rows], float)
        ax4.barh(range(len(rows)), v, left=left, color=c, ec="white", lw=0.5, hatch=hatch, label=label, height=0.84)
        for i, (a, b) in enumerate(zip(left, v)):
            if b >= 12:
                ax4.text(a + b / 2, i, f"{int(b)}", ha="center", va="center_baseline", fontsize=7, color=DARK if key == "both_no" else "white",
                         bbox=dict(fc=c, ec="none", pad=0.6) if hatch else None)
        left += v
    ax4.set_yticks(range(len(rows)), text)
    ax4.set_ylim(len(rows) - 0.4, -0.6)
    ax4.set(xlabel="Distinct flights", xlim=(0, left.max()))
    ax4.set_title("Decisions of the two models on the same reference", pad=17)
    ax4.legend(loc="lower left", bbox_to_anchor=(0, 0.99), ncols=4, borderaxespad=0.1, columnspacing=1.2, handlelength=1.4)
    for a, s in zip([*axs, ax4], "abcd"):
        letter(a, s, rise=17 if a is ax4 else 5)
    return fig


def cost():
    s = pd.read_csv(C.DATA_DIR / "timing" / "stages.csv")
    first = s.sort_values("repetition").groupby(["path_id", "stage"]).seconds.last().unstack("stage")
    shown = [("route_and_smoothing", "Route search and smoothing", GREY), ("certificate", "Certification of the path (L1)", "#2B8A6E"),
             ("reference_plain", "Minimum-time reference", GREY), ("reference_further_wind", "Reference, further wind of the path", GREY),
             ("reference_read", "Reading a stored reference", GREY), ("l2_check", "Check of the reference (L2)", "#7A5AA6"),
             ("linear_prediction", "Linear prediction of the flight", "#7A5AA6"),
             ("l3_total", "Reduced-order flight and evaluation (L3)", MODEL["L3"][0]), ("l4_total", "6-DoF flight and evaluation (L4)", MODEL["L4"][0])]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    for i, (key, _, c) in enumerate(shown):
        v = first[key].to_numpy()
        ax.plot(v, np.full(len(v), i), "o", ms=3.6, color=c, alpha=0.6, mew=0)
        ax.plot(np.median(v), i, "|", ms=13, mew=2, color=c)
        ax.text(v.max() * 1.18, i, f"{np.median(v):.2g} s", va="center", fontsize=7)
    ax.set_xscale("log")
    ax.set_yticks(range(len(shown)), [t for _, t, _ in shown])
    ax.set_ylim(len(shown) - 0.5, -0.5)
    ticks = [1e-3, 1e-2, 1e-1, 1, 10, 100]
    ax.set_xticks(ticks, ["0.001", "0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlim(right=ax.get_xlim()[1] * 1.8)
    ax.set_xlabel("Wall time per path and wind (s)")
    return fig


FIGURES = {f.__name__: f for f in (levels, paths, warsaw, added, paired, margin, agreement, cost)}


def draw(name: str, out: Path = OUT):
    with plt.rc_context(RC):
        fig = FIGURES[name]()
        out.mkdir(parents=True, exist_ok=True)
        file = out / f"fig_{name}.png"
        fig.savefig(file)
    return fig, file
