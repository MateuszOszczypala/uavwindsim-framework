"""Statistical analysis (protocol, Sections 6 and 7): ``data/`` -> ``data/results/``.

Reads only the versioned tables written by :mod:`closedloop.tables`. Every number of the
manuscript that describes the experiment comes from the files written here.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import sparse

from . import config as C
from .evaluate import LIMIT_NAMES, tolerance_tag
from .tables import write_csv

OUT = C.DATA_DIR / "results"
VARIANTS = ("V1", "V2", "V3")
FORECAST = "W10"
#: Groups of limits of the supplementary outcomes (protocol 1.1).
LIMIT_GROUPS = {"speeds": ("airspeed", "climb_speed", "descent_speed"),
                "all_but_tangential": tuple(n for n in LIMIT_NAMES if n != "tangential_accel")}
#: A change of a continuous outcome below this is "unchanged" (protocol, Section 6).
UNCHANGED = {"tracking_error_max_m": 0.01, "tracking_error_rms_m": 0.01, "path_distance_max_m": 0.01,
             "signed_distance_min_m": 0.01, "time_reference_s": 0.01, "time_arrival_s": 0.01}
#: +1: a larger value is better, -1: a smaller value is better.
SENSE = {"tracking_error_max_m": -1, "tracking_error_rms_m": -1, "path_distance_max_m": -1,
         "signed_distance_min_m": 1, "time_reference_s": -1, "time_arrival_s": -1}


def tags() -> list[str]:
    return [tolerance_tag(t) for t in C.config()["evaluation"]["limit_tolerances"]]


# ------------------------------------------------------------------------------- loading
def load(series: str) -> pd.DataFrame:
    """One row per position with the results of its trial and derived decisions."""
    pos = pd.read_csv(C.DATA_DIR / f"positions_{series}.csv.gz").drop(columns=["ref_key", "status"])
    trials = pd.read_csv(C.DATA_DIR / f"trials_{series}.csv.gz").drop(columns=["path_id", "wind_id"])
    d = pos.merge(trials, on="key", how="left", validate="many_to_one")
    d = d.copy()
    d["path_no"] = d.path_id.str.extract(r"-r(\d+)$")[0].astype(int)
    d["group"] = d.wind_id.map({w.id: w.group for w in C.winds().values()})
    return decisions(d)


def decisions(d: pd.DataFrame) -> pd.DataFrame:
    ok = d.status == "ok"
    for name in ("spatial_violation", "collision_free_arrival", "arrived"):
        d[name] = d[name].where(ok).astype("boolean")
    d["zone_violation"] = (d.clearance_count > 0).where(ok).astype("boolean")
    d["overlap"] = (d.collision_count > 0).where(ok).astype("boolean")
    d["centre_inside"] = (d.centre_inside_time_s > 0).where(ok).astype("boolean")
    d["altitude_violation"] = ((d.altitude_low_count + d.altitude_high_count) > 0).where(ok).astype("boolean")
    d["left_tile"] = (d.outside_domain_count > 0).where(ok).astype("boolean")
    d["saturated"] = (d.saturation_time_s > 0).where(ok).astype("boolean")
    for t in tags():
        d[f"l2_pass_{t}"] = (~d[f"l2_any_limit_{t}"].astype("boolean")).where(ok)
        d[f"limit_{t}"] = d[f"any_limit_{t}"].astype("boolean").where(ok)
        pre = f"pre_contact_any_limit_{t}"
        before = d[pre].astype("boolean") if pre in d else pd.Series(pd.NA, d.index, dtype="boolean")
        d[f"limit_before_contact_{t}"] = before.where(d.overlap.fillna(False).astype(bool), d[f"limit_{t}"])
        d[f"rejected_{t}"] = d[f"limit_{t}"] | d.spatial_violation | ~d.collision_free_arrival
    return d


# --------------------------------------------------------------------- block bootstrap
class Blocks:
    """Bootstrap of start-goal pairs within the fixed set of cities. All paths, winds and variants
    of a pair stay together; the same resamples are used for every statistic."""

    def __init__(self, d: pd.DataFrame):
        cfg = C.config()["bootstrap"]
        self.level = cfg["level"]
        self.pairs = {c: sorted(d.loc[d.city == c, "pair"].unique()) for c in C.config()["cities"]}
        rng = np.random.default_rng(cfg["seed"])
        self.weight = {}
        for c, p in self.pairs.items():
            if p:
                draw = rng.integers(len(p), size=(cfg["replicates"], len(p)))
                self.weight[c] = np.array([(draw == k).sum(axis=1) for k in range(len(p))], float).T

    def ratios(self, d: pd.DataFrame, num, den) -> tuple[list[dict], np.ndarray]:
        """sum(num) / sum(den) for every column of ``num`` and ``den`` (rows as in ``d``): pooled, by city,
        and the mean over cities with equal weights and its interval. Cities with an empty denominator have
        no estimate and are left out of the mean (listed). Second result: shares by column and city."""
        num, den = (np.asarray(x, float).reshape(len(d), -1) for x in (num, den))
        cities = [c for c, p in self.pairs.items() if p]
        code = {(c, p): k for k, (c, p) in enumerate((c, p) for c in cities for p in self.pairs[c])}
        rows = np.fromiter((code[cp] for cp in zip(d.city, d.pair)), int, len(d))
        member = sparse.csr_array((np.ones(len(d)), (rows, np.arange(len(d)))), shape=(len(code), len(d)))
        n, m = member @ num, member @ den
        columns, a = num.shape[1], (1 - self.level) / 2
        by_city = np.full((columns, len(cities)), np.nan)
        total, count, start = 0.0, 0, 0
        for k, c in enumerate(cities):
            part = slice(start, start + len(self.pairs[c]))
            start = part.stop
            with np.errstate(invalid="ignore", divide="ignore"):
                by_city[:, k] = n[part].sum(0) / m[part].sum(0)
                rep = (self.weight[c] @ n[part]) / (self.weight[c] @ m[part])
            known = ~np.isnan(rep)
            total, count = total + np.where(known, rep, 0.0), count + known
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / count
        some = count.any(axis=0)
        interval = np.full((2, columns), np.nan)
        if some.any():
            interval[:, some] = np.nanquantile(mean[:, some], [a, 1 - a], axis=0)
        out = []
        for j in range(columns):
            x, known = by_city[j], by_city[j][~np.isnan(by_city[j])]
            one_out = [y[~np.isnan(y)].mean() for y in (np.delete(x, k) for k in range(len(x))) if (~np.isnan(y)).any()]
            stat = (lambda f, v: float(f(v)) if len(v) else np.nan)
            sn, sm = float(n[:, j].sum()), float(m[:, j].sum())
            out.append({"num": sn, "den": sm, "pooled": sn / sm if sm else np.nan, "city_mean": stat(np.mean, known),
                        "ci_low": float(interval[0, j]), "ci_high": float(interval[1, j]),
                        "city_min": stat(np.min, known), "city_max": stat(np.max, known),
                        "leave_one_out_min": stat(np.min, one_out), "leave_one_out_max": stat(np.max, one_out),
                        "cities_without_estimate": " ".join(c for c, y in zip(cities, x) if np.isnan(y))})
        return out, by_city

    def ratio(self, d: pd.DataFrame, num, den) -> dict:
        return self.ratios(d, num, den)[0][0]


def quantiles(x: pd.Series, prefix: str = "") -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna()
    q = x.quantile([0.05, 0.25, 0.5, 0.75, 0.95]) if len(x) else pd.Series([np.nan] * 5)
    names = ("q05", "q25", "median", "q75", "q95")
    return {f"{prefix}n": len(x), **{prefix + n: float(v) for n, v in zip(names, q)},
            f"{prefix}min": float(x.min()) if len(x) else np.nan, f"{prefix}max": float(x.max()) if len(x) else np.nan}


def wind_sets() -> dict[str, list[str]]:
    w = C.winds()
    other = [i for i in w if i != FORECAST]
    out = {"nominal": [FORECAST], "other": other,
           "speed": [i for i in other if w[i].group in ("speed", "calm")],
           "direction": [i for i in other if w[i].group == "direction"],
           "moderate": [i for i in other if np.linalg.norm(w[i].enu - w[FORECAST].enu) < 5.5]}
    return {**out, **{i: [i] for i in w}}


# ------------------------------------------------------------------------------ outcomes
def rates(d: pd.DataFrame, b: Blocks) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shares of flights with each kind of violation, for all flights and for those that pass L2."""
    rows, city_rows = [], []
    for ws, ids in wind_sets().items():
        for v in VARIANTS:
            s = d[d.wind_id.isin(ids) & (d.variant == v) & (d.status == "ok")]
            if s.empty:
                continue
            keys, num, den = [], [], []
            for t in tags():
                passed = s[f"l2_pass_{t}"].astype(bool).to_numpy()
                every = np.ones(len(s), bool)
                outcomes = {"limit": s[f"limit_{t}"], "limit_before_contact": s[f"limit_before_contact_{t}"],
                            "spatial": s.spatial_violation, "zone": s.zone_violation, "overlap": s.overlap,
                            "centre_inside": s.centre_inside, "altitude": s.altitude_violation,
                            "left_tile": s.left_tile, "not_arrived": ~s.arrived, "rejected": s[f"rejected_{t}"],
                            **{f"limit:{n}": s[f"{n}_time_{t}_s"] > 0 for n in LIMIT_NAMES},
                            **{f"limit:{g}": (s[[f"{n}_time_{t}_s" for n in names]] > 0).any(axis=1)
                               for g, names in LIMIT_GROUPS.items()}}
                fixed = s["l2_pass_0p1"].astype(bool).to_numpy()       # accepted at 0.1 %, whatever the threshold at L3
                for cond, mask in (("all", every), ("l2_pass", passed), ("l2_fail", ~passed), ("l2_pass_0p1", fixed)):
                    for name, flag in outcomes.items():
                        keys.append({"winds": ws, "variant": v, "tolerance": t, "population": cond, "outcome": name})
                        num.append(flag.astype(bool).to_numpy() & mask)
                        den.append(mask)
                keys.append({"winds": ws, "variant": v, "tolerance": t, "population": "all", "outcome": "l2_pass"})
                num.append(passed)
                den.append(every)
            result, cities = b.ratios(s, np.array(num).T, np.array(den).T)
            rows += [{**k, **r} for k, r in zip(keys, result)]
            if ws in ("nominal", "other"):
                names = [c for c, p in b.pairs.items() if p]
                city_rows += [{**k, "city": c, "share": x} for k, xs in zip(keys, cities) for c, x in zip(names, xs)
                              if k["outcome"] in ("limit", "spatial", "rejected", "l2_pass", "limit:speeds",
                                                  "limit:all_but_tangential")]
    return pd.DataFrame(rows), pd.DataFrame(city_rows)


CONTINUOUS = ("tracking_error_max_m", "tracking_error_rms_m", "path_distance_max_m", "path_distance_rms_m",
              "signed_distance_min_m", "time_reference_s", "time_arrival_s", "saturation_time_s", "tilt_max_deg",
              "thrust_to_weight_max", "l2_airspeed_max", "l2_required_tilt_max_deg",
              "l2_required_thrust_to_weight_max", "centre_inside_time_s", "clearance_time_s", "clearance_depth_max_m",
              "collision_time_s", "collision_depth_max_m")


def magnitudes(d: pd.DataFrame) -> pd.DataFrame:
    """Quantiles of continuous outcomes, including peak ratios and durations of exceedances."""
    names = list(CONTINUOUS) + [f"{n}_ratio" for n in LIMIT_NAMES] + \
        [f"{n}_time_{t}_s" for n in LIMIT_NAMES for t in tags()] + [f"any_limit_time_{t}_s" for t in tags()]
    rows = []
    for ws, ids in wind_sets().items():
        for v in VARIANTS:
            s = d[d.wind_id.isin(ids) & (d.variant == v) & (d.status == "ok")]
            ok = s.l2_pass_0p1.astype(bool)
            for cond, sub in (("all", s), ("l2_pass", s[ok]), ("l2_fail", s[~ok])):
                if sub.empty and cond != "all":
                    continue
                rows += [{"winds": ws, "variant": v, "population": cond, "outcome": n, **quantiles(sub[n])} for n in names]
    return pd.DataFrame(rows)


def paired(d: pd.DataFrame, b: Blocks) -> pd.DataFrame:
    """V1 -> V2 and V2 -> V3 on identical path-wind pairs outside the forecast wind."""
    flags = [f"{k}_{t}" for t in tags() for k in ("limit", "rejected")] + ["spatial_violation", "zone_violation", "overlap"]
    keep = ["city", "pair", "path_id", "wind_id", "status"] + list(SENSE) + flags + \
        [f"any_limit_time_{t}_s" for t in tags()]
    wide = {v: d.loc[(d.variant == v) & (d.wind_id != FORECAST), keep].set_index(["path_id", "wind_id"]) for v in VARIANTS}
    rows = []
    for a, z in (("V1", "V2"), ("V2", "V3")):
        x, y = wide[a], wide[z].reindex(wide[a].index)
        full = (x.status == "ok") & (y.status == "ok")
        for ws, ids in wind_sets().items():
            sel = full & x.index.get_level_values("wind_id").isin(ids)
            if not sel.any():
                continue
            p, q = x[sel], y[sel]
            key = {"comparison": f"{a}->{z}", "winds": ws, "pairs": int(sel.sum())}
            for name, sense in SENSE.items():
                diff = pd.to_numeric(q[name]) - pd.to_numeric(p[name])
                known = diff.notna()
                gain = sense * diff[known]
                mean = b.ratio(p[known], diff[known], np.ones(known.sum())) if known.any() else {}
                rows.append({**key, "outcome": name, "compared": int(known.sum()),
                             "improved": int((gain > UNCHANGED[name]).sum()), "worsened": int((gain < -UNCHANGED[name]).sum()),
                             "unchanged": int((gain.abs() <= UNCHANGED[name]).sum()), **quantiles(diff, "diff_"),
                             **{f"mean_{k}": mean.get(k) for k in ("city_mean", "ci_low", "ci_high")}})
                if name.startswith("time_"):
                    rel = 100 * diff / pd.to_numeric(p[name])
                    rows.append({**key, "outcome": name.replace("_s", "_percent"), "compared": int(known.sum()),
                                 **quantiles(rel, "diff_")})
            for name in flags:
                before, after = p[name].astype(bool), q[name].astype(bool)
                change = b.ratio(p, after.astype(float) - before.astype(float), np.ones(len(p)))
                rows.append({**key, "outcome": name, "compared": len(p), "improved": int((before & ~after).sum()),
                             "worsened": int((~before & after).sum()), "unchanged": int((before == after).sum()),
                             "before": int(before.sum()), "after": int(after.sum()),
                             **{f"mean_{k}": change[k] for k in ("city_mean", "ci_low", "ci_high")}})
            for t in tags():
                name = f"any_limit_time_{t}_s"
                diff = q[name] - p[name]
                rows.append({**key, "outcome": name, "compared": len(p), "improved": int((diff < -0.01).sum()),
                             "worsened": int((diff > 0.01).sum()), "unchanged": int((diff.abs() <= 0.01).sum()),
                             **quantiles(diff, "diff_")})
    return pd.DataFrame(rows)


def criteria(t: str) -> dict:
    """Rules that reject a flight at L3 in the planner's decision. The first is the rule of the protocol, the
    other two are exploratory (they were added when the pilot had shown that every flight exceeds one limit)."""
    lost = lambda g: g.spatial_violation.astype(bool) | ~g.collision_free_arrival.astype(bool)      # noqa: E731
    others = [f"{n}_time_{t}_s" for n in LIMIT_GROUPS["all_but_tangential"]]
    return {"any": lambda g: g[f"rejected_{t}"].astype(bool),
            "without_tangential": lambda g: (g[others] > 0).any(axis=1) | lost(g), "spatial": lost}


def planner(d: pd.DataFrame, b: Blocks) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Is the fastest reference that passes L2 rejected at L3, and is there an alternative among the
    six paths of the pair? Ties of the planned time within 1e-6 s go to the lower path number."""
    cases = []
    empty = {"chosen": None, "chosen_time_s": np.nan, "rejected": False, "pass_l3": 0, "alternative": None, "extra_time_s": np.nan}
    for v in ("V1", "V3"):
        for (city, pair, wid), g in d[(d.variant == v) & (d.status == "ok")].groupby(["city", "pair", "wind_id"]):
            g = g.assign(rank=(g.time_reference_s / 1e-6).round()).sort_values(["rank", "path_no"])
            for t in tags():
                ok2 = g[g[f"l2_pass_{t}"].astype(bool)]
                for rule, reject in criteria(t).items():
                    row = {"variant": v, "tolerance": t, "rule": rule, "city": city, "pair": pair, "wind_id": wid,
                           "paths": len(g), "pass_l2": len(ok2), **empty}
                    if len(ok2):
                        bad = reject(ok2)
                        good = ok2[~bad]
                        row.update(chosen=ok2.iloc[0].path_id, chosen_time_s=ok2.iloc[0].time_reference_s,
                                   rejected=bool(bad.iloc[0]), pass_l3=len(good))
                        if len(good):
                            row.update(alternative=good.iloc[0].path_id,
                                       extra_time_s=good.iloc[0].time_reference_s - ok2.iloc[0].time_reference_s)
                    cases.append(row)
    cases = pd.DataFrame(cases)
    rows = []
    for (v, t, rule), g in cases.groupby(["variant", "tolerance", "rule"]):
        for ws, ids in wind_sets().items():
            s = g[g.wind_id.isin(ids)]
            if s.empty:
                continue
            has = s.pass_l2 > 0
            rej = has & s.rejected
            alt = rej & s.extra_time_s.notna()
            share = b.ratio(s, rej, has)
            extra = s.loc[alt, "extra_time_s"]
            rows.append({"variant": v, "tolerance": t, "rule": rule, "winds": ws, "cases": len(s),
                         "no_path_passes_l2": int((~has).sum()),
                         "chosen_accepted_by_l3": int((has & ~rej).sum()), "chosen_rejected_by_l3": int(rej.sum()),
                         "rejected_with_alternative": int(alt.sum()), "rejected_without_alternative": int((rej & ~alt).sum()),
                         "share_rejected": share["city_mean"], "ci_low": share["ci_low"], "ci_high": share["ci_high"],
                         **quantiles(extra, "extra_time_"),
                         "extra_time_percent_median": float((100 * extra / s.loc[alt, "chosen_time_s"]).median()) if alt.any() else np.nan})
    return cases, pd.DataFrame(rows)


def margins() -> pd.DataFrame | None:
    """S1: flights planned with tighter limits, judged against the unchanged limits of the study."""
    file = C.DATA_DIR / "trials_margin.csv.gz"
    if not file.exists():
        return None
    d = pd.read_csv(file)
    base = d[(d.model == "pointmass") & (d.accel_factor == 1) & (d.speed_factor == 1)].set_index("path_id").time_reference_s
    d["extra_percent"] = 100 * (d.time_reference_s / d.path_id.map(base) - 1)
    rows = []
    for key, g in d.groupby(["model", "speed_factor", "accel_factor"]):
        row = dict(zip(("model", "speed_factor", "accel_factor"), key), flights=len(g), arrived=int(g.arrived.sum()),
                   spatial=int(g.spatial_violation.sum()), **quantiles(g.extra_percent, "extra_percent_"),
                   **quantiles(g.tracking_error_max_m, "tracking_error_"))
        for t in tags():
            row[f"any_limit_{t}"] = int(g[f"any_limit_{t}"].astype(bool).sum())
            row.update({f"{n}_{t}": int((g[f"{n}_time_{t}_s"] > 0).sum()) for n in LIMIT_NAMES})
            row.update({f"{k}_{t}": int((g[[f"{n}_time_{t}_s" for n in names]] > 0).any(axis=1).sum())
                        for k, names in LIMIT_GROUPS.items()})
        for n in LIMIT_NAMES:
            row.update(quantiles(g[f"{n}_ratio"], f"{n}_ratio_"))
        rows.append(row)
    return pd.DataFrame(rows)


def model_pairs() -> pd.DataFrame | None:
    """S1 and S4: decisions of L3 and L4 on the same reference and wind, speed factor 0.95, references that pass L2
    at 0.1 %. ``any limit`` and every limit alone; the thresholds apply to L3 and L4."""
    rows = []
    for series in ("margin", "transfer"):
        file = C.DATA_DIR / f"trials_{series}.csv.gz"
        if not file.exists():
            continue
        d = pd.read_csv(file)
        d = d[d.speed_factor == 0.95]
        if series == "margin":
            d = d.assign(wind_id=FORECAST, variant="V1", l2_any_limit_0p1=False)
        x = d.set_index(["accel_factor", "wind_id", "variant", "path_id"])
        a, z = x[x.model == "pointmass"], x[x.model == "sixdof"]
        z = z.reindex(a.index)
        a, z = a[~a.l2_any_limit_0p1.astype(bool)], z[~a.l2_any_limit_0p1.astype(bool)]
        cell = pd.Series([f"{w} {v}" for _, w, v, _ in a.index], a.index)
        for accel in sorted(a.index.unique("accel_factor"), reverse=True):
            for group in ["all", *cell.unique()]:
                m = (a.index.get_level_values("accel_factor") == accel) & ((cell == group) | (group == "all")).to_numpy()
                for t in tags():
                    for name in ("any", *LIMIT_NAMES):
                        p, q = ((k.loc[m, f"any_limit_{t}"].astype(bool) if name == "any" else k.loc[m, f"{name}_time_{t}_s"] > 0) for k in (a, z))
                        rows.append({"series": series, "accel_factor": accel, "group": group, "tolerance": t, "decision": name, "flights": int(m.sum()),
                                     "both_yes": int((p & q).sum()), "only_l3": int((p & ~q).sum()), "only_l4": int((~p & q).sum()), "both_no": int((~p & ~q).sum())})
    return pd.DataFrame(rows) if rows else None


def transfer(main: pd.DataFrame, b: Blocks) -> pd.DataFrame | None:
    """S4: two margins on 40 other paths in three winds, judged against the unchanged limits. ``share``: flights above a
    limit at L4 among those that pass L2 (0.1 %) and exceed no limit at L3, by the threshold at L3 and L4."""
    file = C.DATA_DIR / "trials_transfer.csv.gz"
    if not file.exists():
        return None
    d = pd.read_csv(file)
    base = main.set_index(["path_id", "wind_id", "variant"]).time_reference_s
    d["extra_percent"] = 100 * (d.time_reference_s / base.loc[list(zip(d.path_id, d.wind_id, d.variant))].to_numpy() - 1)
    index, rows = ["accel_factor", "wind_id", "variant", "path_id"], []
    a, z = (d[d.model == m].set_index(index).sort_index() for m in ("pointmass", "sixdof"))
    assert a.index.equals(z.index)
    cell = a.index.get_level_values("wind_id") + " " + a.index.get_level_values("variant")
    for accel in sorted(a.index.unique("accel_factor"), reverse=True):
        for group in ("all", *dict.fromkeys(cell)):
            m = (a.index.get_level_values("accel_factor") == accel) & ((cell == group) | (group == "all"))
            p, q = a[m], z[m]
            ok = ~p.l2_any_limit_0p1.astype(bool)
            row = {"accel_factor": accel, "group": group, "flights": len(p), "l2_pass": int(ok.sum()), **quantiles(p.extra_percent, "extra_percent_")}
            for t in tags():
                clean = ok & ~p[f"any_limit_{t}"].astype(bool)
                over = clean & q[f"any_limit_{t}"].astype(bool)
                r = b.ratio(p.reset_index(), over, clean)
                row |= {f"clean_l3_{t}": int(clean.sum()), f"over_l4_{t}": int(over.sum()), f"share_{t}": r["pooled"], f"share_mean_{t}": r["city_mean"],
                        f"ci_low_{t}": r["ci_low"], f"ci_high_{t}": r["ci_high"], f"over_l3_{t}": int((ok & ~clean).sum()),
                        f"over_l4_all_{t}": int((ok & q[f"any_limit_{t}"].astype(bool)).sum())}
            for lv, k in (("l3", p), ("l4", q)):
                for pop, g in (("", k[ok]), ("_l2_fail", k[~ok])):
                    row |= {f"zone{pop}_{lv}": int((g.clearance_count > 0).sum()), f"overlap{pop}_{lv}": int((g.collision_count > 0).sum()),
                            f"altitude{pop}_{lv}": int((g.altitude_low_count + g.altitude_high_count > 0).sum()), f"arrived{pop}_{lv}": int(g.arrived.astype(bool).sum()),
                            f"tilt_over_90{pop}_{lv}": int((g.tilt_max_deg > 90).sum()), f"distance_min{pop}_{lv}": g.signed_distance_min_m.min(),
                            f"tracking_error_median{pop}_{lv}": g.tracking_error_max_m.median(), f"tracking_error_max{pop}_{lv}": g.tracking_error_max_m.max()}
            rows.append(row)
    return pd.DataFrame(rows)


def attitude() -> pd.DataFrame | None:
    """S3: L4 with other attitude dynamics against L3 on the V1 flights of the pilot paths."""
    file = C.DATA_DIR / "verification" / "attitude.csv"
    if not file.exists():
        return None
    d = pd.read_csv(file)
    base = d[d.case == "L3"].set_index(["path_id", "wind_id"])
    rows = []
    for case, g in d[d.case != "L3"].groupby("case"):
        g = g.set_index(["path_id", "wind_id"])
        b = base.loc[g.index]
        row = {"case": case, "flights": len(g), **quantiles(g.tracking_error_max_m, "tracking_error_"),
               **quantiles(g.tangential_accel_ratio, "tangential_ratio_"), **quantiles(g.rotor_saturation_s, "rotor_saturation_"),
               "not_arrived": int((g.termination != "arrived").sum()), "ground_impact": int((g.termination == "ground_impact").sum()),
               "zone_l4": int((g.clearance_count > 0).sum()), "zone_l3": int((b.clearance_count > 0).sum()),
               "zone_differs": int(((g.clearance_count > 0) != (b.clearance_count > 0)).sum())}
        for t in tags():
            row[f"any_limit_{t}"] = int(g[f"any_limit_{t}"].astype(bool).sum())
            for n in LIMIT_NAMES:
                a, z = g[f"{n}_time_{t}_s"] > 0, b[f"{n}_time_{t}_s"] > 0
                row[f"{n}_{t}"], row[f"{n}_{t}_differs"] = int(a.sum()), int((a != z).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def prediction(d: pd.DataFrame) -> pd.DataFrame | None:
    """Exploratory: peaks and decisions of the linear loop (``linear.py``) against the L3 flights, one row per
    distinct flight, separately for references that pass and fail L2."""
    file = C.DATA_DIR / "linear.csv.gz"
    if not file.exists():
        return None
    d = d[(d.status == "ok") & ((d.variant == "V1") | (d.group != "nominal"))]
    x = d.merge(pd.read_csv(file), on=["path_id", "wind_id", "variant"], suffixes=("", "_linear"), validate="one_to_one")
    ok = x.l2_pass_0p1.astype(bool)
    rows = []
    for group, g in (("l2_pass", x[ok]), ("l2_pass_unsaturated", x[ok & (x.saturation_time_s == 0)]), ("l2_fail", x[~ok])):
        for name in ("tracking_error", *LIMIT_NAMES):
            col = "tracking_error_max_m" if name == "tracking_error" else f"{name}_ratio"
            # per cent of the limit; the tracking error has none and is compared with the flown value
            e = 100 * (g[f"{col}_linear"] - g[col]) / (g[col] if name == "tracking_error" else 1)
            row = {"group": group, "quantity": name, "flights": len(g), "median_abs_pct": e.abs().median(),
                   "p95_abs_pct": e.abs().quantile(0.95), "max_abs_pct": e.abs().max(), "bias_pct": e.median()}
            if name != "tracking_error":
                for t in tags():
                    a, p = g[f"{name}_time_{t}_s"] > 0, g[f"{name}_time_{t}_s_linear"] > 0
                    row |= {f"flown_{t}": int(a.sum()), f"predicted_{t}": int(p.sum()), f"agree_{t}": int((a == p).sum()),
                            f"missed_{t}": int((a & ~p).sum()), f"false_{t}": int((p & ~a).sum())}
            rows.append(row)
    return pd.DataFrame(rows).assign(median_ms=1000 * x.seconds.median())


SHARP_1PM = 1.0


def without_sharp_bends(d: pd.DataFrame, b: Blocks) -> pd.DataFrame:
    """S2: the shares of ``rates`` without the paths whose peak curvature exceeds 1 1/m."""
    p = pd.read_csv(C.DATA_DIR / "paths.csv").set_index("path_id").curvature_max_1pm
    r, _ = rates(d[d.path_id.map(p) <= SHARP_1PM], b)
    return r[r.winds.isin(["nominal", "other"])].assign(paths=int((p <= SHARP_1PM).sum()))


# ----------------------------------------------------------------------- L3 against L4
AGREEMENT = ("tracking_error_max_m", "tracking_error_rms_m", "path_distance_max_m", "signed_distance_min_m",
             "airspeed_max", "tangential_accel_max", "normal_accel_max", "total_accel_max", "climb_speed_max",
             "descent_speed_max", "upward_accel_max", "downward_accel_max", "tilt_max_deg", "thrust_to_weight_max",
             "time_arrival_s", "simulation_s")


def agreement(main: pd.DataFrame, six: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """2 x 2 tables and differences L4 - L3 for the same reference, wind and estimate."""
    index = ["path_id", "wind_id", "variant"]
    m = main.set_index(index)
    s = six.set_index(index)
    j = s.join(m[[c for c in m.columns if c in s.columns]], lsuffix="_l4", rsuffix="_l3").reset_index()
    j = j[(j.status_l3 == "ok") & (j.status_l4 == "ok")]
    j["distinct"] = ~j.duplicated("key_l4")
    decisions_ = ["zone_violation", "altitude_violation", "spatial_violation", "overlap", "arrived", "collision_free_arrival"] + \
        [f"{k}_{t}" for t in tags() for k in ("limit", "rejected")] + \
        [f"limit:{n}:{t}" for n in LIMIT_NAMES for t in tags()]
    for n in LIMIT_NAMES:
        for t in tags():
            for lv in ("l3", "l4"):
                j[f"limit:{n}:{t}_{lv}"] = j[f"{n}_time_{t}_s_{lv}"] > 0
    groups = {"all": j[j.distinct]}
    groups.update({f"{w}": j[j.distinct & (j.wind_id == w)] for w in C.config()["sixdof"]["winds"]})
    groups.update({f"{v} positions": j[j.variant == v] for v in VARIANTS})
    groups["L2 passed"] = j[j.distinct & j.l2_pass_0p1_l3.astype(bool)]
    groups["L2 failed"] = j[j.distinct & ~j.l2_pass_0p1_l3.astype(bool)]
    tables, diffs = [], []
    for g, x in groups.items():
        for name in decisions_:
            a, z = x[f"{name}_l3"].astype(bool), x[f"{name}_l4"].astype(bool)
            tables.append({"group": g, "decision": name, "flights": len(x), "both_no": int((~a & ~z).sum()),
                           "only_l3": int((a & ~z).sum()), "only_l4": int((~a & z).sum()), "both_yes": int((a & z).sum())})
        for name in AGREEMENT:
            diff = pd.to_numeric(x[f"{name}_l4"]) - pd.to_numeric(x[f"{name}_l3"])
            diffs.append({"group": g, "outcome": name, "l3_median": pd.to_numeric(x[f"{name}_l3"]).median(),
                          "l4_median": pd.to_numeric(x[f"{name}_l4"]).median(), "bias": diff.mean(),
                          "mae": diff.abs().mean(), "abs_q90": diff.abs().quantile(0.9), **quantiles(diff, "diff_")})
        for name in ("model_distance_max_m", "model_distance_rms_m", "rotor_saturation_s", "body_rate_max_radps"):
            if name in x:
                diffs.append({"group": g, "outcome": name, **quantiles(x[name], "diff_")})
    return pd.DataFrame(tables), pd.DataFrame(diffs), j


def roll_over(joined: pd.DataFrame) -> pd.DataFrame:
    """Exploratory: the distinct flights in which the body axis of L4 passed the horizontal, i.e. attitude control was lost."""
    j = joined[joined.distinct & (joined.tilt_max_deg_l4 > 90)]
    both = [f"{c}_{lv}" for c in ("tilt_max_deg", "tracking_error_max_m", "path_distance_max_m", "signed_distance_min_m", "termination") for lv in ("l3", "l4")]
    return j[["path_id", "wind_id", "variant", "l2_pass_0p1_l3", *both, "altitude_min_m_l4", "rotor_saturation_s"]].rename(
        columns={"l2_pass_0p1_l3": "l2_pass"}).sort_values(["path_id", "wind_id", "variant"])


def rotor_saturation(joined: pd.DataFrame) -> pd.DataFrame:
    """Exploratory: L3 against L4 on the distinct flights, in thirds of the time with saturated rotors at L4."""
    j = joined[joined.distinct]
    third = pd.qcut(j.rotor_saturation_s, 3, labels=["low", "middle", "high"])
    rows = []
    for name, g in [("all", j), *j.groupby(third, observed=True)]:
        sat = g.rotor_saturation_s
        over = {k: (g[f"upward_accel_time_0p1_s_{k}"] > 0) | (g[f"downward_accel_time_0p1_s_{k}"] > 0) for k in ("l3", "l4")}
        row = {"group": name, "flights": len(g), "saturation_min_s": sat.min(), "saturation_max_s": sat.max(), "saturation_median_s": sat.median(),
               "vertical_l3": int(over["l3"].sum()), "vertical_l4": int(over["l4"].sum()), "vertical_only_l4": int((over["l4"] & ~over["l3"]).sum()),
               "vertical_only_l3": int((over["l3"] & ~over["l4"]).sum())}
        for c in ("tracking_error_max_m", "path_distance_max_m", "tangential_accel_ratio"):
            row |= {f"{c}_l3": g[f"{c}_l3"].median(), f"{c}_l4": g[f"{c}_l4"].median()}
        rows.append(row)
    return pd.DataFrame(rows)


def counts(main: pd.DataFrame, six: pd.DataFrame) -> dict:
    report = json.loads((C.DATA_DIR / "completeness.json").read_text(encoding="utf-8"))
    out = {}
    for name, d in (("main", main), ("sixdof", six)):
        t = d.drop_duplicates("key")
        out[name] = {**report[name], "termination_of_distinct_trials": t.termination.value_counts().to_dict(),
                     "status_of_distinct_trials": t.status.value_counts().to_dict(),
                     "termination_of_positions": d.termination.value_counts().to_dict(),
                     "path_wind_pairs": int(len(d[["path_id", "wind_id"]].drop_duplicates())),
                     "complete_triples": int((d[d.status == "ok"].groupby(["path_id", "wind_id"]).size() == 3).sum())}
    p = pd.read_csv(C.DATA_DIR / "paths.csv")
    out["paths"] = {"total": len(p), "by_city": p.city.value_counts().to_dict(), "pairs": int(p.pair.nunique()),
                    **{c: quantiles(p[c]) for c in ("length_m", "detour_ratio", "curvature_max_1pm", "turning_deg",
                                                    "altitude_max_m", "clearance_min_m", "clearance_median_m",
                                                    "share_within_10m", "control_points")}}
    a = pd.DataFrame(json.loads((C.DATA_DIR / "path_attempts.json").read_text(encoding="utf-8")))
    real = a[a.attempt.notna()]
    out["generation"] = {"attempts": len(real), "outcomes": real.outcome.value_counts().to_dict(),
                         "other_rows": a[a.attempt.isna()].outcome.value_counts().to_dict(),
                         "l1_rejections": int(real.outcome.str.startswith("certificate").sum()),
                         "certified": int(real.length_m.notna().sum()) if "length_m" in real else None}
    return out


def by_city(d: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_csv(C.DATA_DIR / "paths.csv")
    a = pd.DataFrame(json.loads((C.DATA_DIR / "path_attempts.json").read_text(encoding="utf-8")))
    c = pd.read_csv(C.DATA_DIR / "cities.csv").set_index("city")
    rows = []
    for city in C.config()["cities"]:
        q = p[p.city == city]
        rows.append({"city": city, "name": c.loc[city, "city.name"] if "city.name" in c else city, "paths": len(q),
                     "share_height_imputed": c.loc[city, "statistics.height_source_share_by_area.imputed"],
                     "share_height_floors": c.loc[city, "statistics.height_source_share_by_area.num_floors"],
                     "occupied_fraction": c.loc[city, "statistics.occupied_fraction"],
                     "building_height_max_m": c.loc[city, "statistics.max_building_height_m"],
                     "attempts": int((a[(a.city == city)].attempt.notna()).sum()),
                     **{f"{k}_{n}": f for k in ("length_m", "turning_deg", "clearance_min_m", "altitude_max_m")
                        for n, f in (("min", q[k].min()), ("median", q[k].median()), ("max", q[k].max()))}})
    return pd.DataFrame(rows)


def mechanism(d: pd.DataFrame) -> pd.DataFrame:
    """How far one quantity known before the flight explains the L2 decision: the airspeed added by
    the wind error along the path, for V1/V2 references outside the forecast wind."""
    s = d[(d.variant == "V1") & (d.status == "ok") & (d.wind_id != FORECAST)]
    bins = [-np.inf, -10, -5, -2, 0, 2, 5, 10, np.inf]
    g = s.groupby(pd.cut(s.wind_error_along_min_mps, bins), observed=True)
    return g.agg(flights=("path_id", "size"), l2_pass=("l2_pass_0p1", lambda x: int(x.astype(bool).sum())),
                 spatial=("spatial_violation", lambda x: int(x.astype(bool).sum())),
                 error_median_m=("tracking_error_max_m", "median")).reset_index().astype({"wind_error_along_min_mps": str})


def l2_severity(d: pd.DataFrame) -> pd.DataFrame:
    """Does the size of the L2 violation tell more than the decision? Flights of V1 outside the
    forecast wind by the airspeed that the reference requires, relative to its limit. Added after
    the main series had been inspected (exploratory). ``auc`` is the share of pairs (one flight with
    a spatial violation, one without) that the ratio orders correctly, among the L2 rejections."""
    s = d[(d.variant == "V1") & (d.status == "ok") & (d.wind_id != FORECAST)]
    bins = [0, 1.001, 1.1, 1.2, 1.3, 1.4, 1.6, 2.1]
    g = s.groupby(pd.cut(s.l2_airspeed_ratio, bins), observed=True)
    out = g.agg(flights=("path_id", "size"), spatial=("spatial_violation", lambda x: int(x.astype(bool).sum())),
                overlap=("overlap", lambda x: int(x.astype(bool).sum())),
                error_median_m=("tracking_error_max_m", "median"),
                error_q95_m=("tracking_error_max_m", lambda x: x.quantile(0.95)),
                error_max_m=("tracking_error_max_m", "max"),
                distance_median_m=("path_distance_max_m", "median"),
                distance_q95_m=("path_distance_max_m", lambda x: x.quantile(0.95))).reset_index()
    f = s[~s.l2_pass_0p1.astype(bool)]
    yes = f.spatial_violation.astype(bool).to_numpy()
    rank, n1, n0 = f.l2_airspeed_ratio.rank().to_numpy(), yes.sum(), (~yes).sum()
    out["auc"] = (rank[yes].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
    out["smallest_ratio_with_violation"] = f.l2_airspeed_ratio[yes].min()
    out["shortest_saturation_with_violation_s"] = f.saturation_time_s[yes].min()
    return out.astype({"l2_airspeed_ratio": str})


def run() -> dict:
    main, six = load("main"), load("sixdof")
    b = Blocks(main)
    r, rc = rates(main, b)
    cases, plan = planner(main, b)
    tab, diff, joined = agreement(main, six)
    frames = {"rates": r, "rates_by_city": rc, "magnitudes": magnitudes(main), "paired": paired(main, b),
              "planner_cases": cases, "planner": plan, "agreement_tables": tab, "agreement_differences": diff,
              "cities": by_city(main), "mechanism": mechanism(main), "l2_severity": l2_severity(main),
              "rates_without_sharp_bends": without_sharp_bends(main, b), "margin": margins(),
              "model_pairs": model_pairs(), "transfer": transfer(main, b),
              "attitude": attitude(), "prediction": prediction(main),
              "rotor_saturation": rotor_saturation(joined), "roll_over": roll_over(joined)}
    for name, f in frames.items():
        if f is None:
            continue
        big = name in ("rates", "magnitudes", "planner_cases", "rates_without_sharp_bends", "rates_by_city")
        write_csv(f, OUT / f"{name}.csv{'.gz' if big else ''}")
    c = counts(main, six)
    (OUT / "counts.json").write_text(json.dumps(c, indent=1), encoding="utf-8")
    return c
