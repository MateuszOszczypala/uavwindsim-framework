"""Overview figure of the bundled city maps (docs/img/cities.png).

    python tools/plot_cities.py [output.png]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import BSpline

from uavwindsim import Scenario
from uavwindsim.cities import CITIES, city_metadata, load_city

ROOT = Path(__file__).resolve().parents[1]
# Greys from light grey (low buildings, still visible on white ground) to black.
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "buildings", plt.get_cmap("Greys")(np.linspace(0.28, 1.0, 256)))


def make_figure():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.titlelocation": "left",
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.15), constrained_layout=True)
    for ax, key in zip(axes.ravel(), CITIES):
        meta = city_metadata(key)
        hmap = load_city(key).height_map()
        h = np.ma.masked_equal(np.minimum(hmap, 120).T, 0.0)      # ground stays white
        im = ax.imshow(h, origin="lower", extent=(0, 1000, 0, 1000), cmap=CMAP, vmin=0, vmax=120,
                       interpolation="nearest")
        sc = Scenario.from_json(ROOT / "examples" / "cities" / f"{key}.json")
        n = len(sc.control_points)
        knots = np.r_[0, 0, 0, np.linspace(0, 1, n - 2), 1, 1, 1]
        p = BSpline(knots, sc.control_points, 3)(np.linspace(0, 1, 4000))
        ax.plot(p[:, 0], p[:, 1], color="#D55E00", lw=1.1, label="example path")
        ax.plot(*meta["start_m"][:2], marker="^", color="#0072B2", ms=5, ls="none", label="start")
        ax.plot(*meta["goal_m"][:2], marker="s", color="#0072B2", ms=4.5, ls="none", label="goal")
        st = meta["statistics"]
        ax.set_title(f"{CITIES[key].name}: {100 * st['prohibited_fraction']:.0f} % prohibited")
        ax.set_xticks([0, 500, 1000]); ax.set_yticks([0, 500, 1000])
        ax.tick_params(length=2, pad=1)
        if key not in ("warsaw", "chicago"):
            ax.set_yticklabels([])
        if key in ("warsaw", "london", "vienna", "new_york"):
            ax.set_xticklabels([])
    axes[1, 0].set_xlabel("x east [m]"); axes[1, 0].set_ylabel("y north [m]")
    axes[0, 0].set_ylabel("y north [m]")
    cb = fig.colorbar(im, ax=axes, shrink=0.55, pad=0.01, label="Building height [m] (top 120 m)")
    cb.set_ticks([0, 40, 80, 120])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, handlelength=1.5)
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "img" / "cities.png"
    make_figure().savefig(out)
    print(f"wrote {out}")
