"""Selection rules of the supplementary analysis S4."""
from closedloop import config as C
from closedloop.geometry import load_paths
from closedloop.runner import sixdof_paths
from closedloop.transfer import flights, key_of, transfer_paths
from closedloop.runner import environment


def test_transfer_paths_are_new_at_l4_and_cover_every_pair():
    paths = load_paths()
    new, old = transfer_paths(paths), sixdof_paths(paths)
    assert len(new) == len(set(new)) == 40
    assert not set(new) & set(old)
    assert {p.rsplit("-", 1)[0] for p in new} == {p.rsplit("-", 1)[0] for p in old}


def test_design_has_five_distinct_flights_per_factor_and_distinct_keys():
    assert flights() == [("W10", "V1"), ("D+030", "V1"), ("D+030", "V3"), ("D180", "V1"), ("D180", "V3")]
    path = load_paths()[transfer_paths(load_paths())[0]]
    env = environment(path["city"])
    keys = {key_of(path, env, a, 0.95, w, v, m) for a in C.config()["transfer"]["accel_factors"]
            for w, v in flights() for m in ("pointmass", "sixdof")}
    assert len(keys) == 20


def test_repetition_covers_pilot_lost_flights_and_margins():
    from closedloop import rerun as R
    from closedloop.verify import lost
    todo, old = R.jobs(), R.recorded()
    keys = {(s, p, w, v, a, m) for p, x in todo.items() for s, w, v, a in x for m in R.SERIES}
    assert len(keys) == sum(map(len, todo.values())) * 2 == 326 and keys <= set(old)
    assert {("main", *x, 1.0, "sixdof") for x in lost()} <= keys
    row = old[next(k for k in keys if k[0] == "main" and k[-1] == "sixdof" and k[1:4] == lost()[0])]
    assert not R.flags(row)["arrived"] and R.flags(row)["spatial"]
