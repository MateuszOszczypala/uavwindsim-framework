# Study protocol

**Version 1.2, 22 December 2026.** Version 1.0 was written before any path of the study was generated and
before any flight. Version 1.1 was fixed after the pilot and before the main series. Version 1.2 was fixed after the
results of version 1.1 were known and before the flights of the supplementary analysis S4, which it adds; Section 9
lists every change. Section 10 lists the exploratory analyses that were added after results had been seen. All
numerical settings are in `config.json`; this file states the rules and the analysis plan.

## 1. Questions and hypotheses

- **RQ1.** How often do trajectories that pass geometric and wind-aware kinematic checks violate the same
  constraints during closed-loop execution?
- **RQ2.** How do wind speed and direction errors affect tracking, obstacle clearance and constraint
  violations, and what changes when the controller receives the true wind?
- **RQ3.** To what extent does recomputing the speed profile along the same geometric path reduce
  violations, and how much additional flight time does it require or save?
- **RQ4.** How closely does the reduced-order simulator agree with a six-degree-of-freedom model on
  individual feasibility decisions, and at what computational cost?

Hypotheses, each of which may turn out null or reversed: (H1) closed-loop execution adds limit violations to
references that pass L1 and L2; (H2) correcting only the wind estimate of the controller removes a part of
the violations; (H3) recomputing the speed profile for the true wind removes more of them, at a cost or gain
in time that depends on the direction of the wind error. Flight time, tracking error, spatial violations and
limit violations are judged separately.

## 2. Paths (level L1)

Eight city tiles of the package (1000 x 1000 x 120 m, 1 m voxels, 5 m clearance zone): Warsaw, London,
Vienna, New York, Chicago, Sao Paulo, Singapore, Osaka. 5 start-goal pairs per city, 6 paths per pair, 240
paths. The generator is seeded; the seed of every draw is (study seed, city, stratum, redraw, attempt).

**Pairs.** The bearing from start to goal is stratified into five 72-degree sectors with a random offset per
city. The start is drawn uniformly from the points at 5 m altitude that lie in the largest connected free
region with a 3 m margin to the clearance zone and at least 25 m from the tile edge. The goal is drawn at a
distance of 450-1050 m with a bearing inside the sector and moved to the nearest such point within 20 m. End
points of different pairs are at least 50 m apart. At most 2000 draws per pair.

**Paths.** Attempt 0 is a weighted-A* route between the end points. Each further attempt passes a random via
point beside the straight line (lateral offset 40-250 m, altitude 5-60 m) and draws the margin to the
clearance zone (1, 2 or 4 m), the weight of vertical motion (1.5, 3 or 6), the corner length (10, 20 or 40 m)
and the ceiling (30, 60 or 118 m). The route is shortened by line of sight and smoothed into a clamped
cubic B-spline.

**Acceptance uses geometry only.** The smoothed curve must (a) be certified as a whole against the prohibited
voxels and the 2-120 m altitude band by exact subdivision (this is L1), (b) be at most twice as long as the
straight line, (c) differ from every accepted path of the pair by a symmetric mean distance of at least 10 m
and a Hausdorff distance of at least 25 m. At most 24 attempts per pair. A pair with fewer than six paths is
dropped as a whole and redrawn in the same sector, at most 10 times; if that fails, the pair stays missing.
Every draw, attempt and rejection is logged. No path is replaced after the evaluation of flights begins, and
no path is chosen or rejected because of a flight result.

Since certification is an inclusion criterion, all studied paths pass L1 by design; the rate of L1 rejections
is reported for the generator only.

## 3. Winds

Steady, uniform, horizontal wind. The forecast is 10 m/s from the west, vector (10, 0, 0) m/s in
east-north-up axes. 13 true winds: calm; 5, 8, 10 (forecast), 12, 15 m/s along the forecast vector; 10 m/s
turned by -15, +15, -30, +30, -90, +90 and 180 degrees. Angles are those of the vector, counter-clockwise from
east towards north. The 180-degree case is an extreme test. The set is a list of fixed test conditions, not a
climatology, and rates over it are not probabilities.

## 4. Variants

| Variant | Wind of the speed profile | Wind estimate of the controller |
|---|---|---|
| V1 | forecast | forecast |
| V2 | forecast | true |
| V3 | true | true |

Path, map, initial state (at rest, trimmed in the true wind), vehicle, gains, solver mesh (0.5 m), limits,
time horizon and stopping rules are the same. V1 and V2 fly the same reference. V1 -> V2 isolates the
knowledge of the controller, V2 -> V3 the re-timing of the same curve. V2 and V3 assume a perfectly known
wind. The V3 profile is computed before the flight; the experiment does not test on-line adaptation.

In the forecast wind V1, V2 and V3 have identical inputs, so one simulation serves the three positions.
Planned: 240 x 13 x 3 = 9360 positions, 240 x (1 + 12 x 3) = 8880 distinct flights, 3120 distinct
references. Copies are links to one trial and are never counted as replications.

## 5. Levels

- **L1**: certificate of the whole curve (Section 2).
- **L2**: L1, and the unchanged reference re-checked in the true wind with ideal tracking. Of the planning
  limits only the airspeed limit depends on the wind, because the others bind the motion relative to the
  ground and were certified with the reference. L2 is therefore `max_t |v_ref(t) - w_true| <= 20 m/s`,
  evaluated every 2 ms and at every mesh node. The reference acceleration is at most 5 m/s2, so the sampled
  maximum is at most 0.005 m/s below the true one. Tilt and thrust needed by the reference are recorded as a
  diagnostic and do not enter the decision.
- **L3**: flight of the reference with the UAVWINDSIM point-mass model and controller. L3 is run also when L2
  fails; such flights are marked as diagnostic.
- **L4**: flight of the same reference with the rigid-body multirotor of RotorPy 3.0.0 under the same outer
  loop. One path per start-goal pair, chosen by the rule path index = (city index + pair index) mod 6 + 1 with
  indices from 0 (40 paths), in four winds: forecast, 8 m/s along the forecast, 10 m/s at +30 degrees, 10 m/s
  at 180 degrees. Planned: 480 positions, 400 distinct flights. The attitude gains are set analytically so that
  the first-moment delay of the attitude loop equals the thrust-vector lag of L3 (0.15 s). Hover, straight
  flight and a turn that do not belong to the study check signs and trim. Nothing is tuned on studied paths.
  L4 tests the agreement of two models and is not a validation against flight data.

## 6. Outcomes

**Definitions.** Tracking error: distance to the reference at the same instant (maximum, RMS). Path distance:
distance to the whole curve (maximum, RMS). Signed distance d to the union of occupied voxels, negative
inside. Zone violation d < 5 m, body overlap d < 0.5 m, centre inside d < 0, altitude outside 2-120 m; events
deeper than 1 cm count. These events overlap and are never added up. *Spatial violation*: a zone or altitude
event. Leaving the tile is recorded separately.

**Limits.** Airspeed 20 m/s; climb 4 and descent 3 m/s; tangential 3, normal 5, total 5, upward 3 and downward
3 m/s2. A limit counts as exceeded above 0.1 %; the same trajectories are re-scored at 1 % and 5 %. This
reporting threshold is unrelated to the solver tolerances. Tangential and normal parts are evaluated from a
ground speed of 0.5 m/s; below it only the total and vertical accelerations are checked. *Limit violation*: at
least one limit exceeded. Exceeding a planning limit is not the same as reaching the physical limit of the
propulsion, which is reported as thrust saturation.

**Stopping.** Arrival: at or after the reference time, within 1 m of the goal and below 0.5 m/s. The flight ends
on arrival, on ground contact, or 10 s after the reference time. There is no contact dynamics, so what follows
the first body overlap is diagnostic: limits are also scored up to the first contact, and an arrival after a
contact is not a successful flight.

**Primary outcome.** V1, trajectories that pass L1 and L2: the share of flights with a limit violation at
L3, with numerator and denominator, the share of trajectories that pass L2, and the size and duration of the
exceedance; separately the share with a spatial violation. The forecast wind and the other winds are shown
separately. Flights that end without a decision are listed separately. An empty denominator is reported as "no
estimate".

**Paired comparisons** (12 winds other than the forecast, same path and wind): V1 against V2, V2 against V3;
number improved, worsened, unchanged; changes in reference time, arrival time, minimum distance, tracking
error, limit and spatial violations. Pairs with a missing profile are listed.

**Planner's decision.** For each start-goal pair and wind, among the six paths: is the fastest reference that
passes L2 rejected at L3 (limit violation, spatial violation or no collision-free arrival)? Is there another
path among the six that passes both, and how much longer is its reference? Ties within 1e-6 s go to the lower
path number. Cases without an admissible path are listed. Evaluated for V1 and V3 at each reporting
threshold.

**L3 against L4**: 2 x 2 tables for the zone decision and the limit decision with both directions of
disagreement, bias, mean absolute error and quantiles of differences of continuous outcomes, and time per
flight.

## 7. Analysis

Results are given per city, as the mean over cities with equal weights, and as pooled counts. For the fixed set
of cities, 95 % intervals come from a bootstrap that resamples start-goal pairs within cities (5000
replicates), keeping all paths, winds and variants of a pair together. Cities are left out one at a time as a
sensitivity check. With five blocks per city the intervals are approximate, and an interval for a rate of
exactly 0 or 1 collapses to a point and is not evidence of certainty. No null-hypothesis tests are planned; if
one is added, the family is declared and corrected by Holm's method. Analyses added after the results were
seen are labelled exploratory.

## 8. Verification, pilot and cost

Checks: analytic minimum time on straight segments; solver tolerances; mesh 0.5 against 0.05 m and integration
step 0.01 against 0.001 s (controller fixed at 100 Hz) on the pilot paths, one factor at a time, including
changed decisions; signed distance inside a union of voxels (centre of the shared face of two unit cubes:
-0.5 m); tangency; events between samples, with detector error on one polyline separated from the change of the
polyline by thinning.

Pilot: the L4 path of the first pair of each city in the four L4 winds, all variants, L3 and L4. It checks the
identity of the three nominal results before results are shared, the identity of the V1 and V2 references and
of the V2 and V3 geometry, and gives time, memory and disk for the full series. A change of code or settings
changes the trial keys, so affected trials are recomputed.

Cost: stages are timed separately on one process; L3 and L4 on the same machine over the same span (reference
in memory to metrics) without rendering. Repeated timings do not add independent paths.

## 9. Amendments

Version 1.1, after the pilot (8 paths, 4 winds, 3 variants at L3 and the first L4 flights) and before the
main series. No path, wind, limit, gain, solver setting or evaluation rule was changed.

1. *Definition completed.* A change of a continuous paired outcome counts as "unchanged" below 0.01 m or
   0.01 s. The L2 decision uses the same reporting threshold (0.1, 1 or 5 %) as the L3 decision it is compared
   with.
2. *Pilot finding on the primary outcome.* Every pilot flight exceeded the tangential-acceleration limit, by
   about 30 % or more, also in the forecast wind. The share of flights with any limit violation is therefore expected
   to be close to one and to separate neither winds nor variants. It stays the primary outcome. Two
   supplementary outcomes are reported with it: violation of a speed limit (airspeed, climb, descent) and
   violation of any limit other than the tangential acceleration.
3. *Supplementary analysis S1, planning margin.* The 40 paths of L4 are planned again for the forecast wind with
   all acceleration limits multiplied by 1.0, 0.9, 0.8, 0.7, 0.6 and 0.5 and all speed limits by 1.0 and 0.95,
   and flown in the forecast wind at L3 (and at L4 for the speed factor 0.95). The flights are judged against the
   unchanged limits. S1 describes the price in flight time of a margin; it does not choose a margin for other
   vehicles.
4. *Supplementary analysis S2, sharp bends.* Ten per cent of the generated curves have a point of curvature above
   2.9 1/m, an artefact of the smoothing where control points lie close together. They pass every acceptance rule
   of Section 2 and stay in the study. The main outcomes are repeated without the paths whose peak curvature
   exceeds 1 1/m.
5. *Supplementary analysis S3, attitude loop of L4.* In the pilot, steps of the reference acceleration drove
   single rotors of the 6-DoF model to their speed limits. The gains follow from the rule fixed in version 1.0 and
   were not changed. To show how much L4 depends on them, the pilot paths are also flown in V1 with the damping
   ratio 0.7 at the same delay of 0.15 s (half the stiffness) and with half the moments of inertia.
6. *Mesh check.* The 0.05 m references are computed for two profile winds (forecast and reversed), which covers
   V1 and V2 in all four pilot winds and V3 in two.

Checks of the pilot: V1, V2 and V3 in the forecast wind, each computed separately (V3 with its own solver call),
gave bit-identical flights and metrics on all 8 paths; V1 and V2 share one reference; the curves of V2 and V3 are
identical. Resources for the main series on four processes: about 2.5 h, 0.4 GB of memory per process and less
than 1 GB of disk.

Version 1.2, after the results of all series of version 1.1 were known and before any flight of analysis S4. Nothing in
the earlier series was changed or repeated.

7. *Supplementary analysis S4, transfer of the margin.* In S1, the speed factor 0.95 with the acceleration factor 0.6
   left 9 of 40 flights above a limit at L3 and 34 of 40 at L4, and the factor 0.5 left 0 and 2. S1 covers one wind and
   the 40 paths of L4. S4 asks whether the disagreement of the two models about a margin also appears on other paths and
   in other winds.
   - *Paths:* one per start-goal pair, path index = (city index + pair index + 3) mod 6 + 1 with indices from 0. None of
     these 40 paths was flown at L4 before. They belong to the main series and were flown there at L3 with the unchanged
     limits.
   - *Factors:* 0.95 for all speeds, with 0.6 and 0.5 for all accelerations. They were chosen from S1 and stay fixed.
   - *Winds:* forecast, 10 m/s at +30 degrees and 10 m/s at 180 degrees. *Variants:* V1 and V3, which coincide in the
     forecast wind. V1 shows what the margin does for an unnoticed wrong forecast, V3 gives an accepted reference in
     every wind.
   - *Size:* 240 references and 400 distinct flights at each of L3 and L4.
   - *Main outcome:* among the flights that pass L2 (0.1 % threshold) and exceed no limit at L3, the share that exceeds
     at least one limit at L4, with numerator and denominator, by factor, wind and variant, and pooled with a bootstrap
     interval as in Section 7. The unchanged limits of Section 6 are the criterion.
   - *Also reported:* the opposite disagreement, the same counts at 5 %, the limits concerned, the number of references
     rejected by L2, zone and altitude violations, arrivals, the smallest distance to the buildings, and the planned time
     relative to the reference of the same path and wind with the unchanged limits.

## 10. Exploratory analyses added after results had been seen

Added on 22 December 2026 without a change of any path, wind, limit, gain, setting or evaluation rule. They
explain findings of the planned analyses and are labelled exploratory in the article.

1. *Linear loop* (after the pilot): overshoot of the linearised closed loop, and the peak values that it predicts
   for every flight of the main series from the reference alone (`verify loop`, `linear`).
2. *Rotor saturation at L4* (after the pilot): coincidence of the exceeded vertical accelerations with saturated
   rotor commands on the pilot paths (`verify saturation`), and the differences between L3 and L4 in thirds of the
   saturated time.
3. *Origin of the spatial violations* (after the main series): spatial violations of V1 by the largest shortfall of
   the true wind along the path, and by the largest airspeed that the unchanged reference requires.
4. *Lost flights at L4* (after the L4 series): the flights in which the tilt passed 90 degrees, and a repetition of the
   three flights that ended on the ground with rotor commands updated every 1 ms instead of 5 ms, with the damping
   ratio 0.7 and with half the moments of inertia (`verify impact`).
5. *Integrator of L4* (after the check of the inner step): RotorPy updates the rotor commands once per inner step, so
   the check of the inner step also changes the rate of the attitude loop. The eight V1 flights of the pilot paths in the
   reversed wind were repeated with tighter tolerances at the same step (`verify integrator`).
6. *Comparison of L3 and L4 in more detail* (after all series of version 1.1): the 2 x 2 tables separately for references
   that pass and fail L2, for altitude violations and for arrivals without contact, the paired decisions for every limit
   in S1, the L3 results at 1 % and 5 % for the fixed set of references accepted at 0.1 %, and the L3 tracking error up to
   the end of the three lost flights.
7. *Linear attitude loop of L4* (after all series of version 1.1): poles and step responses for the nominal damping ratios
   1 and 0.7 (`verify loop`). They show that the ratio 0.7 of S3 describes a softer loop with half the stiffness, whose
   complex pair of poles is better damped but whose step response overshoots.
8. *Repetition in another software environment* (after all series of version 1.1): a part of the flights was computed again
   with other versions of Python and of the numerical libraries (`rerun`).
