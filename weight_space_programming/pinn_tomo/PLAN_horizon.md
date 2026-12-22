# Horizon-guided well-log edits: protocol

Written and committed before any diagnosis, edit or new network.

## Question

Can an edit improve a trained PINN's velocity model away from the well, without retraining, if it carries the well
log along interpreted horizons instead of horizontally?

The well-log study (`PLAN_welllog.md`) failed its blind test.  A 1D log extended sideways ignores dip, and neither
first arrivals nor the PINN's image supply the structure.  Interpreted horizons are the standard source of that
structure, for example the user's regional grid maps.

## Inputs an edit may use

- **The trained network** and the TRAINING picks, including the well receivers.
- **The sonic log**, unchanged from `PLAN_welllog.md`: DT in us/ft, z 0.10-1.00 km, +3% bias, about 1.5% noise.
- **NEW: interpreted horizons** (`htools.horizons`), fixed now:
  1. **Tops.**  Take formation tops at the well: the 4 largest vertical velocity contrasts |dv/dz| of the true
     velocity in the well column, at depths 0.15-0.95 km, at least 0.08 km apart.  These are well data.
  2. **Tracking.**  Auto-track each top sideways on the true velocity image (0.01 km grid), outward from the well,
     one column at a time.  At each column, take the depth of the largest same-sign |dv/dz| within +-0.03 km of
     the previous column's depth.  This is like horizon auto-tracking on a seismic image, and like it, it can jump
     at faults.
  3. **Interpretation error.**  A smooth Gaussian error is added: std 0.010 km, correlation length 0.3 km, seeded
     per model.  Depths are clipped to 0.10-0.99 km.

  Horizons carry where boundaries are, not their velocities.  Disclosed optimism: these horizons are given in depth.
  Real ones are picked in time and need depth conversion, which adds error.
- **Never the true velocity itself.**

## Geologies

- **Design:** A, C, M4 and M5, seeds 0-2: 12 networks, all already trained.  C, M4 and M5 were the blind sets of
  the well-log study, so they are seen now.
- **Blind:** never used for anything until the final test.
  - **Geology D** (synthetic, defined in `core.velocity` in the same commit as this plan): a compaction trend; two
    interfaces dipping in opposite directions; a normal fault at x = 1.35 km that drops the layers on its right
    side by 0.08 km; and a slow lens.
  - **Marmousi M6:** x 3.0-5.0 km, z 1.5-2.5 km.
  - **Marmousi M7:** x 7.0-9.0 km, z 1.5-2.5 km.

  These are deeper windows.  No network has been trained on them.  The full model was displayed earlier, which is
  disclosed.
- **Seeds and recipe:** 0-2 for each, with the unchanged recipe.  The v-net range follows the `PLAN_marmousi.md`
  rule.

## Metrics

The same as the well-log study (`wtools.py`):
- **PRIMARY:** `v_away`, velocity RMSE for |x - 1| > 0.25 km.
- **GUARD:** `tt_fmm`, held-out traveltimes through the velocity.
- **Reported:** `v_well` and `v_all`.

## Design phase

- At most 10 scored passes, logged in `log/hpasses.jsonl`, on the 12 design networks.
- **Eligible if:**
  - mean `v_away` is lower;
  - it is never worse by more than 0.002 km/s on any network (no-ops allowed);
  - mean `tt_fmm` is no more than 2% worse.
- **Choosing the final edit:** the eligible candidate with the lowest mean `v_away`.  If none is eligible, the blind
  test is not run.

## Blind test (`final_horizon.py`, run once)

D, M6 and M7 x seeds 0-2 (9 runs).  Arms:

1. **Unedited.**
2. **Edited:** the frozen horizon edit.
3. **Previous edit:** L3 from the well-log study (no horizons).  This shows what horizons add.
4. **Conventional, no network:** the log, calibrated the same way, carried along the same horizons, below 0.10 km.
   The unedited network is used above 0.10 km.  If this beats the edit, the PINN adds nothing.
5. **Retrain with the same information:** from scratch, with a velocity prior loss pulling the v-net toward arm 4's
   model.  The loss is applied in cells the unedited network's rays do not cover, plus at the log samples; misfit in
   units of 0.05 km/s, weight 1.
6. **Placebo:** the frozen edit fed horizons from another blind model (D gets M6's, M6 gets M7's, M7 gets D's).  If
   this helps as much, the gain is not from structure.

**Criteria:**
- **PRIMARY PASS** needs both, over the 9 runs:
  - mean `v_away` is lower for the edited networks than for the unedited ones;
  - mean `tt_fmm` for the edited networks is no more than 2% worse.
- **Secondary:** per geology; runs improved; the edit against arms 3-6.

Every run is reported.

## Amendment 1 (before any edit or diagnosis): tops must be real boundaries

**Problem.**  A first check of `htools.horizons` on design geology A (one dipping interface) returned 4 tops at the
well: 0.38, 0.47, 0.56 and 0.64 km.  Only 0.56 is the interface.  The other three are its flanks, because the
smoothed boundary has a large |dv/dz| over about 0.1 km.  Tracked sideways, all four climb onto the same interface.

**Fix.**  A top must now be a local maximum of |dv/dz| in the well column, at least 2.0 km/s per km.  That is about
twice the compaction gradient, so it marks a real boundary and not the background trend.  At most 4 tops, still at
least 0.08 km apart.  Tracking, error and everything else are unchanged.  This was checked only on the design
geologies (A, C, M4, M5), never on D, M6 or M7.

## Design phase record (`log/hpasses.jsonl`, `log/diagnose_horizon.txt`)

Mean `v_away` change on the 12 design networks (A, C, M4, M5 x 3 seeds):

| Pass | Edit | Mean change | Better | Worst | `tt_fmm` | Verdict |
|---|---|---|---|---|---|---|
| 1 | H1: calibrated log along horizons, where no rays | -0.0765 | 10/12 | +0.0262 (M4 s2) | -0.9% | not eligible |
| 2 | H2: H1 tied per column to the network where rays reach | -0.0782 | 10/12 | +0.0432 (M4 s2) | -2.2% | not eligible |
| 3 | H3: H2 with influence fading over 0.5 km from the well | -0.0323 | 12/12 | -0.0011 | -1.4% | **ELIGIBLE, frozen** |

**What the diagnostics showed:**
- **M4 is not mainly a calibration problem.**  H1 with the true s = 1.03 is still worse on M4 s2.
- **Location of the loss.**  The carried log matches the truth right of the well (RMSE 0.03-0.08 km/s), but deep to
  the left it is 0.16-0.26 km/s too slow (RMSE 0.36-0.50 km/s).  That is a faster block under plausible horizons,
  which neither horizons nor rays reveal.
- **Choice for H3.**  The distance fade is the honest prior: a log represents only its surroundings.  Its length
  (0.5 km) is fixed, not fitted per network.

**Freeze.**  The design phase stopped at 3 of 10 passes.  H3 is frozen as `edits_horizon/H3_tied_and_local.py` and
is set in `final_horizon.py`.
