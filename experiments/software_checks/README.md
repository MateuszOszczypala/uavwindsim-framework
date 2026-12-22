# Numerical checks of the package

`run_checks.py` checks UAVWINDSIM on the examples that come with the package: the mesh study and the reversed wind
of the Warsaw example, a straight segment with a closed-form minimum time, the signed distance against brute force,
the detection of events between samples, the stability of the controller, the integration step, and one example per
city in a wind of 5 m/s. The eight city examples are a separate series, because neither their paths nor their planning
wind occur in the main experiment.

```bash
python software_checks/run_checks.py        # from experiments/, about 20 minutes
```

| File in `data/` | Content |
|---|---|
| `mesh_study.csv` | Warsaw example planned with five meshes and flown in the forecast wind |
| `warsaw_reversed_wind.csv` | the same path in the reversed wind, cases A, B, B' and C |
| `straight_segment.csv` | solver against the closed-form minimum time |
| `integration_step_study.csv` | flight of the Warsaw example with four integration steps |
| `city_examples.csv` | reference and flight of the eight city examples |
| `log.txt` | printed log with all further checks and the wall times |

`cross_track_max` is the component of the tracking error perpendicular to the tangent of the reference at the same
instant. It is not the distance to the path: in the reversed wind it reaches 16.07 m (case B') and 15.01 m (case B),
whereas the largest distances to the nearest point of the whole curve are 10.84 m and 9.97 m (`../data/warsaw/`).
