# Run log of 22 December 2026

Commands that were really run for the results in `data/`, what went wrong and how it was handled. All times are UTC.
Machine: see `data/timing/machine.json`. Every command was run from `experiments/` with one thread per process.
The work was done in a private development repository that also holds the manuscript. The script `paper/build_docx.py`, which
only formats the manuscript, is not part of this repository. The commits were copied here without the folder `paper/`, with their
original dates; their identifiers therefore differ.

| Start | Command | Result |
|:---|:---|:---|
| 09:42 | `python -m closedloop paths` | 240 paths, 476 logged draws and attempts, 191 s of computation |
| 09:49 | `python -m closedloop run pilot` | 8 paths × 4 winds × 3 variants at L3, no errors |
| 09:54 | `python -m closedloop verify identity` | V1 = V2 = V3 in the forecast wind, bit for bit, on all 8 pilot paths |
| 09:59 | `python -m closedloop run pilot-sixdof` | 80 distinct L4 flights, no errors |
| 10:00 | `python -m closedloop verify line` | closed-form minimum time on straight segments |
| 10:02 | `python -m closedloop run main --workers 4` | 3120 references and 8880 flights, no errors; ended at 12:50 (stopped once, see below) |
| 10:09 | `python -m closedloop warsaw` | mechanism example, all four cases |
| 10:19 | `python -m closedloop verify loop` | linear loop (exploratory) |
| 12:51 | `python -m closedloop run sixdof --workers 4` | 400 L4 flights, no errors, 3 flights ended on the ground; ended at 13:40 |
| 12:54 | `python -m closedloop linear` | linear prediction of all 8880 flights (exploratory) |
| 13:38 | `python -m closedloop verify l2`, `detector`, `step`, `inner`, `mesh`, `attitude`, `saturation` (one after another) | no errors; ended at 15:07 |
| 13:40 | `python -m closedloop margin` | 720 flights and 480 references (40 paths, 12 pairs of factors), no errors; ended at 15:23 |
| 13:41 | `python -m closedloop collect`, then `analyse` | all planned positions present in both series |
| 13:42 | `python -m closedloop verify impact` | the three lost L4 flights repeated with four settings (exploratory) |
| 15:07 | `python -m closedloop verify integrator` | tighter tolerances of the L4 integrator at the same step |
| 15:25 | `python -m closedloop bench` | stopped twice by mistakes in the timing program (see below), complete run 15:31–16:06 |
| 16:06 | `python -m closedloop collect`, `analyse`, `figures`, `manifest` | final tables and figures, all planned positions present |
| 16:09 | `python -m pytest tests` in the root (package) and in `experiments/` | package: 75 passed, 2 skipped (video tests, Playwright not installed for Python); experiments: 31 passed |
| 16:10 | `python paper/build_docx.py --pdf` | manuscript, supplement and highlights, no missing value |
| 16:56 | `python software_checks/run_checks.py` | numerical checks of the package on its own examples, no errors; ended at 17:19 |
| 18:49 | commit `db28873` of 22 December 2026 (`bb485f4` in the private development repository) | protocol 1.2 with the rules, factors, paths and winds of analysis S4, pushed before its first flight |
| 18:49 | `python -m closedloop transfer --workers 4` | analysis S4: 240 references and 800 flights (400 at L3, 400 at L4), no errors; ended at 20:11 |
| 18:51 | `python -m closedloop verify loop` | the same values as at 10:19, and the linear attitude loop of L4 (`attitude_loop.csv`, exploratory) |
| 20:05 | `python -m closedloop rerun --workers 4` | in a separate installation (Python 3.11.18, NumPy 2.0.2, SciPy 1.13.1, CasADi 3.6.7, RotorPy 3.0.0): 114 references and 326 flights, no decision changed; ended at 20:33 |
| 20:12 | `python -m closedloop verify impact` | repeated because the table now holds the L3 tracking error up to the end of the lost flights; all earlier columns unchanged |
| 20:12 | `python -m closedloop collect`, `analyse`, `figures` | tables with S4 and the paired decisions of L3 and L4; no figure changed |
| 20:20 | `python -m pytest tests` in `experiments/` | 36 passed |
| 20:35 | `python -m closedloop manifest`, then `python paper/build_docx.py --pdf` | manuscript, supplement and highlights, no missing value |

## Error report

**Computation.**

- *Interrupted once.* The process of the main series was stopped at about 12:03 by the two-hour limit of the environment for background
  commands. The same command was started again and continued with the missing trials. The logs hold no error row and no repeated key.
- *Failed solver calls:* 0 of 3120. *Failed flights:* 0 of 8880 at L3 and 0 of 400 at L4. All L3 flights arrived. Three L4 flights
  (chicago-p2-r6, reversed wind, V1–V3) ended on the ground after a loss of attitude control. They are results, not errors, and stay in
  every table. A five times faster update of the rotor commands gives the same end; with half the moments of inertia the flights arrive.
- *Path generation:* every rejected draw and attempt with its reason is in `data/path_attempts.json`.
- *Timing program:* the first two starts of `bench` stopped after the first path with a `TypeError`, because the true wind was passed to
  `simulate` by position and `run_scenario` has no argument `reference`. The calls were corrected and the whole timing was repeated on
  the idle machine. No timing of the stopped starts is used.
- *Duplicate check stopped by hand:* a second start of `verify l2 mesh …` at 15:23 was stopped within one minute, because these checks had
  already been completed.
- *Start without the virtual environment:* the first start of `verify impact` failed at import and was repeated at once.

**Not done.** No comparison with flight data, no gusts or resolved wind fields, no hardware test.
