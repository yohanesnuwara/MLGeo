# PINN plus frozen edit against conventional methods: protocol

Written and committed before any code for the conventional methods, and before any new data.

## Question

With the same inputs, does a trained PINN with the frozen horizon edit (H3, `PLAN_horizon.md`) give a better
velocity model than conventional methods that use no neural network?

**The inputs every method gets:**
- the TRAINING first-arrival picks (5 surface shots; 41 surface plus 19 VSP receivers; 2 ms noise);
- the DT log (with its unknown bias);
- the interpreted horizons (`htools.horizons`).

## Methods

**Our approach** (H3 frozen; nothing about it changes):
- **P0** the PINN, unedited.
- **P1** the PINN plus H3.

**Conventional methods** (no neural network anywhere, including above the log):
- **C2 Grid traveltime tomography.**
  - **Model:** slowness on a 0.02 km grid.
  - **Forward:** fast marching (scikit-fmm, 2nd order) at 0.02 km.
  - **Rays:** traced from each receiver back down the traveltime gradient.
  - **Update:** Gauss-Newton, 8 iterations, with LSQR on [G; lam * L], where L is the 2D second-difference
    smoothing operator.
  - **Choice of lam (discrepancy principle):** the largest lam in {3, 1, 0.3, 0.1} (in units fixed in the design
    phase) whose final training-pick RMS misfit is at most 2.2 ms, i.e. noise x 1.1.  If none reaches that, the
    lowest-misfit lam.
  - **Starting model:** the checkshot-calibrated 1D log column, extended laterally.
- **Calibration without a network.**  The same scan as `welltie.calibrate`.  Above the log (z < 0.10 km), the column
  is the log's top velocity continued upward.
- **C1 Log along horizons.**  The calibrated log carried along the horizons (`htools.log_along_horizons`).  C2 is
  used above 0.10 km and where the mapped depth falls outside the log.
- **C3 Tomography with a structural prior.**  C2's machinery, started from C1, with the regularisation applied to
  the departure from C1: lam_d * I for damping, plus lam * L.  lam is chosen by the same discrepancy rule; lam_d is
  fixed in the design phase.
- **C4 Kriging with an external drift**, simplified for one well.
  - **Drift:** C2.
  - **Well residual:** calibrated log minus C2 at the well.  It is carried along the horizons and weighted by an
    exponential covariance exp(-|x - 1| / a) with a = 0.5 km.
  - **Disclosed:** with one well, a lateral variogram cannot be estimated.  a equals H3's fade length, so the two
    differ in their background model, not their lateral reach.

## Metrics

From `wtools.py`:
- `v_away` (velocity RMSE for |x - 1| > 0.25 km): PRIMARY.
- `tt_fmm` (held-out shots, fast marching through the velocity): GUARD.
- `v_all`.

## Design phase (conventional settings only)

- At most 5 logged passes in `log/cpasses.jsonl`, on the design geologies A, C, M4 and M5, seed 0.  The
  conventional methods have no seeds.  Seed 0 sets which PINN the P0 and P1 reference numbers come from.
- **What may be fixed:** the units of lam, the value of lam_d, and implementation bugs.
- **Goal:** working, reasonably tuned conventional methods.  It is NOT to make them lose.  Any tuning that improves
  them on the design data is kept.
- Their settings freeze before the blind run.

## Blind test (`final_conventional.py`, run once)

- **New geology E**, defined in `core.velocity` in the same commit as this plan.
- **New Marmousi windows:** M8 (x 0.0-2.0, z 1.5-2.5 km) and M9 (x 9.5-11.5, z 1.5-2.5 km).
- Seeds 0-2 for the PINN arms.  The conventional methods are deterministic, given the noisy picks.
- **Secondary, disclosed as seen:** the same comparison on D, M6 and M7.  Those PINNs are saved, so no retraining is
  needed.

## Criteria

- **PRIMARY ("outperforms conventional").**  Over the blind runs, P1's mean `v_away` must be lower than the best
  conventional method's (lowest mean `v_away` among C1-C4).  P1's mean `tt_fmm` must also be no more than 2% worse
  than that method's.
- **Secondary:**
  - P1 against each C method on both metrics, counting the runs where the C method is better on both (dominated);
  - P0 against C2 (does PINN tomography beat grid tomography at all?);
  - results per geology.
- **Expectation, stated now:** given the horizon study, a conventional method (C1 or C3) will likely win on
  `v_away`.  This test is to measure that, not to hide it.

Every run is reported.

## Design phase record (`log/cpasses.jsonl`)

**Fixes before the first scored pass.**  Rays now stop at the fast-marching source circle.  Forward times are now
computed on the 0.01 km grid: coarse-grid times were up to 10 ms wrong next to the source.

`v_away` (km/s) / `tt_fmm` (ms), mean over A, C, M4 and M5 (seed 0):

| Pass | Setting | P0 | P1 | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|---|---|
| 1 | as pre-registered (LAM_D 0.3) | 0.281 / 6.54 | 0.246 / 6.33 | 0.186 / 4.28 | 0.257 / 2.23 | 0.184 / 3.66 | 0.251 / 4.27 |
| 2 | LAM_D 0.1 (C3 underfit the picks: 3-4 ms) | same | same | same | same | 0.184 / 2.88 | same |
| 3 | LAM_D 0.03 (A still underfit) | same | same | same | same | **0.182 / 2.17** | same |

**What the design data already show:**
- **Plain grid tomography (C2)** fits held-out traveltimes at the noise level (2.2 ms, against 6.5 for the PINN).
  Its velocity is also better than the unedited PINN's.
- **With the structural prior (C3)** it is the best method on both metrics.
- **Frozen:** LAM_UNIT 1, LAM_D 0.03, ITERS 8, lam in {3, 1, 0.3, 0.1} by the discrepancy principle, and
  A_KRIG 0.5.  The design phase stopped at 3 of 5 passes.


## Outcome (run once, `log/final_conventional.jsonl`): PRIMARY FAIL

`v_away` (km/s) / `tt_fmm` (ms), mean of 3 PINN seeds.  The conventional methods are deterministic.

| Geology | P0 PINN | P1 PINN + H3 | C1 log along horizons | C2 grid tomography | C3 tomography + prior | C4 kriging |
|---|---|---|---|---|---|---|
| E | 0.137 / 2.59 | 0.109 / 2.49 | 0.233 / 5.68 | 0.291 / 0.84 | 0.229 / 2.95 | 0.287 / 1.20 |
| M8 | 0.502 / 9.12 | 0.440 / 9.10 | 0.299 / 4.59 | 0.721 / 2.88 | 0.286 / 2.93 | 0.699 / 3.21 |
| M9 | 0.494 / 14.37 | 0.441 / 14.25 | 0.456 / 4.02 | 0.838 / 2.40 | 0.444 / 1.96 | 0.837 / 4.56 |
| D (seen) | 0.183 / 3.51 | 0.147 / 3.52 | 0.109 / 5.58 | 0.166 / 1.69 | 0.099 / 2.96 | 0.149 / 1.85 |
| M6 (seen) | 0.510 / 7.81 | 0.445 / 7.80 | 0.315 / 4.54 | 0.966 / 2.36 | 0.302 / 1.67 | 0.967 / 4.40 |
| M7 (seen) | 0.720 / 11.62 | 0.631 / 11.63 | 0.336 / 4.08 | 0.638 / 3.49 | 0.336 / 2.95 | 0.624 / 7.08 |
| **Blind mean** | 0.377 / 8.69 | 0.330 / 8.62 | 0.329 / 4.76 | 0.617 / 2.04 | 0.320 / 2.61 | 0.608 / 2.99 |
| **Seen mean** | 0.471 / 7.64 | 0.408 / 7.65 | 0.253 / 4.74 | 0.590 / 2.51 | 0.246 / 2.53 | 0.580 / 4.44 |

- **PRIMARY: FAIL.**  The best conventional method on velocity is C3, tomography with the structural prior.
  - **Blind:** C3 0.320 km/s / 2.61 ms; P1 0.330 km/s / 8.62 ms.
  - **Seen** D, M6, M7: C3 0.246 / 2.53; P1 0.408 / 7.65.
- **Where the PINN won.**  On the new synthetic geology E, P1 beat every conventional method on velocity: 0.109
  against 0.229 for C3, which is more than twice as good.  It was also better than C3 on traveltimes (2.49 against
  2.95 ms).  On E, carrying the log along the horizons hurt (C1 0.233 / 5.68).
- **Where it lost.**  In the deep Marmousi windows the PINN is the weak part.
  - **M8:** C3 is better on both metrics on all 3 seeds.
  - **M9:** P1 is about level with C3 on velocity (0.441 against 0.444) but has about 7 times the traveltime error.
- **Traveltimes.**  Grid tomography (C2) fits held-out traveltimes at about the noise level everywhere (0.8-3.5 ms).
  The PINN's error is 2-17 ms.  This PINN setup is a markedly weaker traveltime fitter than a standard grid
  inversion, and that gap, not the edit, decides the comparison.
- **Dominance.**  C3 was better than P1 on both metrics in 4 of 9 blind runs and in 9 of 9 seen runs.
- **P0 against C2** (PINN tomography against plain grid tomography): the PINN has a better velocity away from the
  well (blind 0.378 against 0.617 km/s), but fits traveltimes about 4 times worse.  Plain tomography's smooth model
  fits the picks without resolving the deep velocity.
- **Conclusion.**  The edit improves the PINN, and on one geology (E) the edited PINN is the best method.  Overall,
  conventional tomography regularised toward the same log-and-horizon model is as good or better on velocity, and
  far better on traveltimes.  The bottleneck is the base PINN's fit to the data.  A fairer next test of weight-space
  programming would start from a PINN that is a competitive tomographer (more collocation points, longer training,
  better weighting), or would edit the grid-tomography model's own parametrisation.
