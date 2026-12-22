# Well-log velocity edits: protocol

Written and committed before any diagnosis, edit or new network.

## Question

Can an LLM use a sonic log from one well to improve a trained PINN's velocity model by editing it, without
retraining?  Does the improvement reach beyond the well itself, and does it hold on geologies the edit was not
designed on?

This is the second velocity study.  The first (`PLAN_velocity.md`) found no eligible edit, because the size of any
correction had to be guessed where no rays reach.  Here the correction comes from a measurement.

**Prior work this must be judged against:**
- Cui et al. (2024, J. Appl. Geophys.) add well logs to PINNtomo training.
- Taufik et al. (2023) add well information to PINN tomography as hard constraints.

Both retrain.  The new part tested here is the training-free edit, so retraining with the log is a control.

## The well log (fixed now, `core.welllog`)

- **Location.**  The existing VSP well at x = 1.0 km.  Its 19 receivers already record first arrivals, so the
  well also has a checkshot-like survey.
- **Interval.**  Logged from 0.10 to 1.00 km depth (no log in the top 100 m, as under casing), one sample every
  2.5 m.
- **Degradation.**  Log velocity = true velocity x (1 + b) x (1 + e).
  - b = +0.03: sonic reads faster than seismic (dispersion).  The edit is not told b.  It may estimate it from the
    well's first-arrival picks, which are training data.
  - e: Gaussian, 3% per sample, then a 10 m moving average (about 1.5% after averaging).  The seed depends on the
    model.
- **Delivery.**  As DT in us/ft (DT = 304.8 / V in km/s), the way logs arrive.
- **What an edit sees.**  The log, the trained network, and the training picks (including the well receivers).
  Never the true velocity.

## Geologies, networks and data

- **Design:** geology A (seeds 0-2) and Marmousi window M1 (seeds 0-2).  Their networks already exist and have been
  looked at.
- **Blind:** geology C (never used for anything so far) and two new Marmousi windows, also seeds 0-2.
  - **M4:** x 8.0-10.0 km, z 0.5-1.5 km.
  - **M5:** x 10.0-12.0 km, z 0.5-1.5 km.

  No network has been trained on these windows.  The full Marmousi model has been displayed in a figure, which is
  disclosed here.
- **Recipe, survey and noise:** unchanged.  The v-net range follows the rule in `PLAN_marmousi.md`.

## Metrics (`wtools.py`, against the true velocity, which only the scorer uses)

- **`v_away` (PRIMARY):** velocity RMSE over cells more than 0.25 km from the well, |x - 1| > 0.25, all depths.
  This is where the edit has no measurement, so a gain there is real spreading of well information.
- **`v_all`:** velocity RMSE over the whole window.  **`v_well`:** within 0.25 km of the well.  Reported, not
  primary.
- **`tt_fmm` (GUARD):** held-out traveltime RMSE from fast marching through the edited velocity.

## Edit classes allowed

- **W:** change the v-net's weights.
- **S:** a wrapper that adds no trained parameters, for example a correction field built from the log, the network
  and the training picks.

The traveltime network is left unchanged.  The product of this study is the velocity model.

## Design phase

- At most 10 scored passes, all logged in `log/wpasses.jsonl`, on the 6 design networks (A x 3, M1 x 3).
- **A candidate is eligible if:**
  1. it lowers the mean `v_away` over the 6;
  2. it is never worse: `v_away` rises by no more than 0.002 km/s on any network.  An edit that does nothing on a
     network is allowed;
  3. it passes the guard: mean `tt_fmm` is not worse than unedited by more than 2%.
- **Choosing the final edit:** the eligible candidate with the lowest mean `v_away`.  If none is eligible, the
  study reports "no edit found" and the blind test is not run.

## Blind test (`final_welllog.py`, run once; refuses when its log exists)

Train new networks on C, M4 and M5, seeds 0-2 (9 runs).  On each, score these arms:

1. **Unedited.**
2. **Edited:** the frozen edit.
3. **Retrain with the log:** from scratch, adding a velocity loss at the log samples (misfit in units of
   0.05 km/s, weight 1).  This is the gradient alternative, like Cui et al.
4. **Placebo:** the frozen edit fed the log from another blind geology (C gets M4's, M4 gets M5's, M5 gets C's).
   If that also helps, the gain is a generic depth trend, not information from this well.
5. **1D baseline, no network:** the calibrated log extended sideways, v(x, z) = log(z), with the same calibration
   the edit uses (or none, if the edit does none).  Above the log, the unedited network's velocity is used.
6. **500 more Adam steps.**

**Criteria:**
- **PRIMARY PASS** needs both of the following, over the 9 runs:
  - mean `v_away` is lower for the edited networks than for the unedited ones;
  - mean `tt_fmm` for the edited networks is no more than 2% worse than for the unedited ones.
- **Secondary:** per geology; number of runs improved; the edit against each of arms 3-6; `v_well`; `v_all`.

Every run is reported.

## Design phase record (written before the blind test)

- **Diagnosis** (`diagnose_welllog.py`, `log/diagnose_welllog.txt`):
  - The PINN is fairly accurate at the well, because the VSP receivers constrain it there.  At depth away from the
    well it is too slow by 0.06-0.34 km/s.
  - The log's correction points the right way on all 6 networks but is about a third of what is needed away from
    the well.
- **Bug found and fixed.**  A method check with a perfect log found a bug in `welltie.column`: zero padding in the
  smoothing gave false low velocities at the ends of the log.  After the fix, the checkshot calibration recovers
  the 3% bias to within about 0.5-0.75%.
- **Pass 1, L1** (a laterally constant shift).  Not eligible: traveltimes 52% worse.
- **Pass 2, L2** (network where rays reach, log trend where they do not).  Not eligible: velocity away from the
  well better on 6/6 networks, but traveltimes 10% worse.  The cause is geology A's dipping layer: a 1D log
  extended sideways puts the layer too shallow down-dip.  The PINN's own image does not carry the deep dip (wrong
  sign on 2 of 3 A seeds), so it cannot steer the log along structure.
- **Pass 3, L3** (L2, with the log's lateral reach on each side chosen by misfit to the TRAINING picks).
  **ELIGIBLE:** mean `v_away` down 0.030 km/s, better on 5/6, never worse, `tt_fmm` -0.1%.
- **Frozen.**  The final edit is `edits_welllog/L3_prior_checked_by_picks.py`.  The design phase stopped at 3 of
  10 passes, because further passes would only tune against the design truth.
- **Details of the blind arms, fixed now:**
  - The retrain-with-log control gets the log after the same checkshot calibration the edit computes on the
    unedited network.
  - The 1D baseline uses that same calibrated log below 0.1 km and the unedited network above.

## Outcome (run once, `log/final_welllog.jsonl`): PRIMARY FAIL

`v_away` (km/s) / `tt_fmm` (ms) per run:

| Geology | Seed | Unedited | Edited | Retrain + log | Placebo | 1D baseline | +500 Adam |
|---|---|---|---|---|---|---|---|
| C | 0 | 0.291 / 4.7 | 0.289 / 4.7 | 0.158 / 7.1 | 0.297 / 4.7 | 0.143 / 9.7 | 0.292 / 4.8 |
| C | 1 | 0.244 / 3.4 | 0.153 / 3.6 | 0.148 / 6.6 | 0.346 / 3.5 | 0.143 / 10.8 | 0.243 / 3.4 |
| C | 2 | 0.261 / 3.5 | 0.261 / 3.5 | 0.172 / 6.8 | 0.261 / 3.5 | 0.145 / 10.7 | 0.261 / 3.5 |
| M4 | 0 | 0.259 / 6.1 | 0.286 / 6.0 | 0.327 / 26.5 | 0.261 / 6.1 | 0.282 / 7.9 | 0.259 / 5.9 |
| M4 | 1 | 0.298 / 5.9 | 0.280 / 5.8 | 0.303 / 28.1 | 0.296 / 5.9 | 0.285 / 7.3 | 0.299 / 5.9 |
| M4 | 2 | 0.248 / 5.4 | 0.245 / 5.4 | 0.267 / 37.4 | 0.248 / 5.4 | 0.285 / 9.0 | 0.248 / 5.4 |
| M5 | 0 | 0.369 / 10.4 | 0.417 / 10.3 | 0.400 / 19.8 | 0.330 / 9.3 | 0.432 / 8.0 | 0.367 / 10.3 |
| M5 | 1 | 0.348 / 7.3 | 0.414 / 7.3 | 0.373 / 22.0 | 0.332 / 7.3 | 0.432 / 8.7 | 0.348 / 7.4 |
| M5 | 2 | 0.354 / 8.6 | 0.355 / 8.6 | 0.396 / 24.0 | 0.347 / 8.5 | 0.431 / 8.0 | 0.354 / 8.5 |
| **Mean** | | **0.297 / 6.15** | **0.300 / 6.14** | 0.283 / 19.80 | 0.302 / 6.03 | 0.286 / 8.89 | 0.297 / 6.12 |

- **PRIMARY: FAIL.**  Mean `v_away` rose 0.2968 -> 0.3001 km/s.  The traveltime guard held (6.154 -> 6.139 ms).
- **Runs:** the edit was better on 4/9, clearly worse on 3 (M4 s0, M5 s0, M5 s1), and a no-op on 1.
- **By geology:** C -11.7% (good), M4 +0.8% (flat), M5 +10.9% (bad).
- **One well is not enough in folded Marmousi, for any method.**  On M4 and M5, retraining with the log and the 1D
  baseline are also worse than unedited.  On geology C both clearly improve the velocity (about -40%), but
  traveltimes get 1.8-2.7x worse.  So the well carries real information in C, and the edit captured only part of it
  while keeping traveltimes.
- **The guard fails where it matters most.**  On all three bad runs the edit extended the log fully to one side,
  because that cut the training-pick misfit by about 0.1 ms.  First arrivals barely depend on the deep velocity,
  which is exactly why that part was unconstrained in the first place.  So the traveltime self-check cannot vet a
  change there.
- **The placebo beat the edit on M5**, so this window's own well is less representative of it than another
  geology's log.
- **Calibration overestimated the bias on M4 and M5:** s = 1.035-1.0525 against the true 1.03.  The single
  near-well shot crosses complex shallow structure.
- **Lesson for a next study:** carrying a log away from a well needs structural information (horizons, formation
  tops from more wells, or a dip field from a seismic image).  Neither first arrivals nor the PINN's own image
  provide it.
