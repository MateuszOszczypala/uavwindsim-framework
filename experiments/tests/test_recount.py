"""The published tables against a recount from the flight tables that uses none of the analysis code."""
import numpy as np
import pandas as pd
import pytest
from closedloop import config as C

LIMITS = dict(airspeed=20, climb_speed=4, descent_speed=3, tangential_accel=3, normal_accel=5, total_accel=5, upward_accel=3, downward_accel=3)


@pytest.fixture(scope="module")
def flights():
    out = {}
    for name in ("main", "sixdof"):
        t = pd.read_csv(C.DATA_DIR / f"trials_{name}.csv.gz").copy()
        t["accepted"] = t.l2_airspeed_max <= 20 * 1.001
        t["any"] = np.any([t[f"{k}_max"] > 1.001 * v for k, v in LIMITS.items()], axis=0)
        t["zone"] = t.signed_distance_min_m < 5 - 0.01
        t["spatial"] = t.zone | (t.altitude_min_m < 2 - 0.01) | (t.altitude_max_m > 120.01)
        out[name] = t.rename(columns={"first_variant": "variant"}).set_index(["path_id", "wind_id", "variant"])
    return out


def test_shares_of_the_main_series(flights):
    rates = pd.read_csv(C.DATA_DIR / "results" / "rates.csv.gz", dtype={"tolerance": str})
    d = flights["main"].reset_index()
    for winds, part in (("nominal", d[d.wind_id == "W10"]), ("other", d[d.wind_id != "W10"])):
        for v in ("V1",) if winds == "nominal" else ("V1", "V2", "V3"):
            x = part[part.variant == v]
            for outcome, population, count, total in (("l2_pass", "all", x.accepted.sum(), len(x)), ("limit", "l2_pass", (x["any"] & x.accepted).sum(), x.accepted.sum()),
                                                      ("spatial", "l2_pass", (x.spatial & x.accepted).sum(), x.accepted.sum()), ("spatial", "all", x.spatial.sum(), len(x))):
                row = rates.query("outcome == @outcome and winds == @winds and variant == @v and tolerance == '0p1' and population == @population")
                assert (row.num.item(), row.den.item()) == (count, total), (outcome, winds, v, population)
    share = d[(d.wind_id != "W10") & (d.variant == "V1")].groupby("city").accepted.mean().mean()
    assert rates.query("outcome == 'l2_pass' and winds == 'other' and variant == 'V1' and tolerance == '0p1' and population == 'all'").city_mean.item() == pytest.approx(share)


def test_paired_changes(flights):
    paired = pd.read_csv(C.DATA_DIR / "results" / "paired.csv").set_index(["outcome", "comparison", "winds"])
    d = flights["main"].query("wind_id != 'W10'")
    a, b, c = (d.xs(v, level="variant").sort_index() for v in ("V1", "V2", "V3"))
    change = b.tracking_error_max_m - a.tracking_error_max_m
    row = paired.loc[("tracking_error_max_m", "V1->V2", "other")]
    assert (row.improved, row.worsened) == ((change < -0.01).sum(), (change > 0.01).sum())
    assert row.diff_median == pytest.approx(change.median())
    percent = 100 * (c.time_reference_s / b.time_reference_s - 1)
    row = paired.loc[("time_reference_percent", "V2->V3", "other")]
    assert (row.diff_q05, row.diff_q95) == pytest.approx(tuple(percent.quantile([0.05, 0.95])))


def test_two_by_two_table_of_the_models(flights):
    table = pd.read_csv(C.DATA_DIR / "results" / "agreement_tables.csv").query("group == 'all'").set_index("decision")
    j = flights["sixdof"].join(flights["main"], lsuffix="_4", rsuffix="_3")
    for name, a, b in (("zone_violation", j.zone_3, j.zone_4), ("arrived", j.termination_3 == "arrived", j.termination_4 == "arrived"),
                       *((f"limit:{k}:0p1", j[f"{k}_max_3"] > 1.001 * v, j[f"{k}_max_4"] > 1.001 * v) for k, v in LIMITS.items())):
        row = table.loc[name]
        assert (row.both_yes, row.only_l3, row.only_l4, row.both_no) == ((a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum()), name
