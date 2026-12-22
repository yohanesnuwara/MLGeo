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
