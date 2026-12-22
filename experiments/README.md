# Experiment: what does closed-loop simulation add to checks of the reference?

240 certified B-spline paths in eight city models, 13 winds and three execution variants, judged at four
levels: L1 geometric certificate, L2 re-check of the reference in the true wind, L3 point-mass closed loop
(UAVWINDSIM), L4 rigid-body closed loop (RotorPy 3.0.0). The rules are in [`protocol.md`](protocol.md), all
numerical settings in [`config.json`](config.json).

## Reproduce

Python 3.10 or newer, from the root of a clone:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[plot]" -r experiments/requirements.txt
cd experiments
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1     # one thread per process

python -m closedloop check                          # sizes of the design, versions
python -m pytest tests -q                           # tests of the experiment code
```

Tables, figures and the statistics from the versioned results (minutes, no flights):

```bash
python -m closedloop analyse                        # data/ -> data/results/
python -m closedloop figures                        # data/ -> ../paper/figures/
python ../paper/build_docx.py                       # needs pandoc >= 3.1
```

Everything from the beginning (about eight hours on four cores; every series can be interrupted and started
again, finished trials are recognised by a key made of their inputs, settings and code):

```bash
python -m closedloop paths                          # 240 paths -> data/paths.json, data/path_attempts.json
python -m closedloop run pilot                      # pilot, L3
python -m closedloop run pilot-sixdof               # pilot, L4
python -m closedloop run main --workers 4           # L2 and L3: 3120 references, 8880 flights
python -m closedloop run sixdof --workers 4         # L4: 400 flights
python -m closedloop collect                        # tables of the series, needed by the next steps
python -m closedloop margin --workers 4             # S1: tighter planning limits
python -m closedloop transfer --workers 4           # S4: two margins on 40 other paths in three winds, L3 and L4
python -m closedloop linear --workers 4             # exploratory: limit violations predicted without a flight
python -m closedloop verify                         # numerical verification, S3, lost flights of L4
python -m closedloop warsaw                         # mechanism example
python -m closedloop bench                          # stage times; idle machine, one process
python -m closedloop collect && python -m closedloop analyse && python -m closedloop figures
python -m closedloop manifest                       # sizes and SHA-256 of data/
```

A part of the study can be repeated in another software environment without touching the recorded results
(326 flights, about half an hour on four cores):

```bash
python -m closedloop rerun --workers 4              # -> data/verification/rerun.csv, rerun.json
```

`python -m closedloop status main` reports finished, missing and failed trials.

## Files

| Path | Content |
|---|---|
| `closedloop/` | paths, runner, evaluation, RotorPy adapter, verification, statistics, figures |
| `data/paths.json`, `data/path_attempts.json` | control points of the studied paths; every draw and attempt with its outcome |
| `data/positions_*.csv.gz` | one row per position (path, wind, variant) with the key of its flight |
| `data/trials_*.csv.gz` | one row per distinct flight: L2, L3 or L4 metrics |
| `data/trials_margin.csv.gz`, `data/trials_transfer.csv.gz` | flights of the supplementary analyses S1 and S4, L3 and L4 |
| `data/linear.csv.gz` | the same limits judged on the linear prediction of every flight |
| `data/solves.csv.gz` | one row per distinct reference: time, solver statistics |
| `data/results/` | tables of the statistical analysis |
| `data/verification/`, `data/timing/`, `data/warsaw/` | numerical checks, stage times, mechanism example |
| `data/MANIFEST.csv` | size and SHA-256 of every data file |
| `software_checks/` | numerical checks of the package on its own examples: mesh, integration step, signed distance, reversed wind |
| `runs/` | logs of the runs (JSON Lines, not versioned) |

The three variants have identical inputs in the forecast wind and share one flight, so `positions_main` has
9360 rows and `trials_main` 8880. Solve times in `solves.csv.gz` were recorded while four processes ran in
parallel; the times quoted in the article come from `data/timing`.

City models: © OpenStreetMap contributors, Overture Maps Foundation, ODbL 1.0.
