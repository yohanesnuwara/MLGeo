# Weight-only edits of the PINN (weight solve): protocol

Written and committed before any new code, edit or data.  The blind windows N7-N9 are added to `core.py` in the same
commit; nothing from them has been generated or looked at.

## Why this study

- In `PLAN_velocity.md` the LLM changed the velocity network's weights, but it could not use the log, the horizons
  or any fitting, so it had nothing to correct the blind area with.  No edit was eligible.
- Every PINN result that worked since then was a *wrapper*, which leaves the weights unchanged.
- In the moonshot (`PLAN_moonshot.md`) the PINN arms beat every conventional method on velocity, but lost on
  traveltimes through their own velocity.

This study asks the original question directly: **can an edit that changes only the PINN's weights improve it,
and beat conventional tomography with the same picks, log and horizons?**

## Who designs the edits (disclosed)

The LLM is Claude in this Claude Code session, as in the earlier studies.  The API harness (`llm_harness/`) is not
used, and its reserved windows N4-N6 are not touched.  Edits are chosen by looking at design-data scores, which
use the truth.

## What an edit may and may not do

An edit is `edits_wsolve/W*.py` defining `edit(get, set, ctx)` (class W).  `wrap` is not allowed.  The T-net is
not changed: the metrics use only the velocity network.

- **It may read:**
  - the weights, and the velocity network's outputs, activations and derivatives with respect to its own weights;
  - the training picks and the acquisition geometry;
  - the DT log, its calibration (`gtomo.calibrate_nonet`) and the interpreted horizons;
  - ray coverage and rays traced through the network's *own* velocity (`vtools.coverage`, `gtomo.forward`).
- **It may solve for weights in closed form:** linearised least squares (Gauss-Newton or Levenberg-Marquardt) on any
  of the velocity network's weights, with at most 10 linearisations.  This is the "weight solve".
- **It may not:**
  - read the true velocity or the held-out shots;
  - run Adam or any other iterative optimiser of the PINN loss, or touch the T-net;
  - use C1-C4 velocity models as targets or starting points;
  - change the network's shape.
- **It must be a rule** that works on any trained network.  Any choice of damping or weighting must be made inside
  the edit by a truth-free rule (for example the discrepancy principle, or leave-one-training-shot-out).

## Metrics (the same as the moonshot)

- **PRIMARY:** `v_away`, velocity RMSE where |x - 1| > 0.25 km, against the truth.
- **GUARD:** `tt_fmm`, held-out-shot traveltime RMSE by fast marching through the velocity.
- Also reported: `tt_train`, the training-pick misfit through the velocity (truth-free).

## Network-must-matter control (pre-registered)

Each frozen edit is also applied, unchanged, to an **untrained** network of the same shape (random weights, seed
10000 + seed) and the same v range.  This is arm **R\***.  If the edit does as well on random weights as on the
trained PINN, the PINN is not what makes it work, and the result is reported that way.

## Design phase

- **Networks (13):**
  - N1, N2, N3 at seeds 0-2: the R5 networks of the moonshot blind test (`*_blindS`).  Those windows have been
    opened, so they are design data now.
  - F, G, M8 and M10 at seed 0: the R5 networks of moonshot pass 1 (`*_MP1`).
- **Budget:** at most 8 scored passes, all logged in `log/wspasses.jsonl`, failures included.
- **References** on the same networks: unedited (S0); C1-C4 (already logged for N1-N3, computed once for F, G, M8
  and M10).
- **Eligible:**
  - the mean `v_away` change over the 13 networks is below -0.005 km/s;
  - the worst single change is at most +0.01 km/s;
  - the mean `tt_fmm` is not above the unedited mean.
- **Freeze rule:** among eligible passes, the lowest mean `v_away` among those whose mean `tt_fmm` is at most
  1.02 x the mean of C3's.  If none qualifies, the eligible pass with the lowest mean of
  `v_away / v_away(C3) + tt_fmm / tt_fmm(C3)`.  If nothing is eligible, the result is "no weight edit found", and
  the blind test is not run.

## Blind data (new, never opened)

- **The model:** the same 3D elastic Marmousi P velocity as N1-N6.  Only its axis ranges were checked.
- **Windows** (2 x 1 km, z 0.3-1.3 km, fixed now):
  - **N7:** y = 1.8 km, x 0.0-2.0 km;
  - **N8:** y = 2.7 km, x 0.9-2.9 km;
  - **N9:** y = 4.5 km, x 2.8-4.8 km.
- **Seeds 0-2**, so 9 networks, trained fresh with recipe R5.  Noise, log and horizon seeds are fixed in the code
  now.

## Blind test (`final_wsolve.py`, run once)

**Arms:** S0 (unedited), W\* (frozen edit), R\* (frozen edit on random weights), C1-C4.

**Criteria (means over the 9 networks):**

1. **EDIT (does weight editing work?):** W\* `v_away` < S0 `v_away`, and W\* `tt_fmm` <= S0 `tt_fmm`.
2. **MOONSHOT-W:** with C\* the conventional method with the lowest mean `v_away`, W\* `v_away` < C\* `v_away`, and
   W\* `tt_fmm` <= 1.02 x C\* `tt_fmm`.  This is the moonshot rule.
3. **STRONG:** W\* beats every one of C1-C4 on both means.
4. **NETWORK MATTERS:** W\* is better than R\* on both means.

Every arm is reported per window and seed, whatever the outcome.

## Amendment 1 (before any freeze or blind result; nothing from the blind windows was scored or looked at)

**The blind windows move from N7-N9 to N10-N12.**

- **Reason:** the user's repository (`pinn-tomo-wsp`, branch `transactions-studies`) already reserves N7-N9 for its
  paused study `PLAN_regularised.md`, at different coordinates.  This study's N7 (y = 1.8 km, x 0.0-2.0) overlaps
  that study's N7 (y = 1.8 km, x 0.4-2.4) by 80%, and its N9 overlaps by 30%.  Running this blind test would have
  partly opened that study's blind data.  The clash was found when the repository was cloned, after design pass 3,
  and has nothing to do with any result.
- **What was done with the old windows:** their 9 networks had been trained but never scored; they were deleted, with
  their cached picks.  In this repository N7-N9 now carry the `pinn-tomo-wsp` coordinates and stay unopened.
- **New windows** (2 x 1 km, z 0.3-1.3 km), at y positions no earlier window uses:
  - **N10:** y = 0.9 km, x 2.8-4.8 km;
  - **N11:** y = 2.1 km, x 0.0-2.0 km;
  - **N12:** y = 3.3 km, x 2.8-4.8 km.
- N13-N15 are reserved for the harness study `PLAN_llm_weightsolve.md` and must not be opened here.
- Everything else is unchanged: arms, criteria, seeds 0-2, recipe R5.

## Outcome (2026-12-26): EDIT and NETWORK MATTERS pass; MOONSHOT-W and STRONG fail

### Design phase

- **6 of 8 passes used**, all logged in `log/wspasses.jsonl`:

  | Pass | Edit | v_away (km/s) | tt_fmm (ms) | Eligible |
  |---|---|---|---|---|
  | unedited | - | 0.339 | 4.71 | - |
  | 1 | W1 | 0.349 | 4.43 | no |
  | 2 | W2 | 0.334 | 4.20 | yes |
  | 3 | W3 | 0.331 | 4.11 | no |
  | 4 | W4 | 0.324 | 4.21 | yes |
  | 5 | W6 | 0.297 | 4.25 | no |
  | 6 | W7 | 0.296 | 4.17 | yes |

- **W5** (strength by leave-one-shot-out) was written and timed, but never run as a pass.  Its one truth-free check
  switched the prior off.
- **W6/W7, "layers first":** fit the weights to the layered prior, then refit the picks.  This came from
  diagnostic D1 in pinn-tomo-wsp (`check_prior_fit.py`): the network can draw the layers, but W4's short solve
  doesn't get there.
- **W7's guard** (fall back to W4 when the layered start fits the picks 3 x worse than the trained network) was set
  from pass 5.  It separated the one failing network (4.8 x) from the others (2.1 x or less).
- **Frozen by the registered rule:** pass 6, W7 (`log/wsolve_frozen.json`).

### Blind test: N10-N12 x seeds 0-2, run once (`log/final_wsolve.jsonl`, `log/final_wsolve.out`)

| Arm (mean of 9) | v_away (km/s) | tt_fmm (ms) |
|---|---|---|
| S0: trained PINN | 0.267 | 3.83 |
| **W\*: + W7** | **0.262** | **3.04** |
| R\*: untrained + W7 | 0.265 | 6.35 |
| C1 | 0.265 | 7.20 |
| C2 | 0.220 | 3.10 |
| C3 | 0.248 | 3.92 |
| C4 | **0.211** | 3.67 |

| Criterion | Result | Why |
|---|---|---|
| EDIT | **PASS** | both errors lower than the unedited PINN (velocity only slightly: 5 of 9 networks better) |
| MOONSHOT-W | FAIL | velocity behind the best conventional method, C4 (0.262 against 0.211) |
| STRONG | FAIL | same reason |
| NETWORK MATTERS | **PASS** | the trained network beats the untrained control on both errors (0.262 / 3.04 against 0.265 / 6.35); the first weight edit in these studies to pass it |

**Per window:**
- **N11:** "layers first" ran, and velocity improved on all 3 seeds (-0.024 to -0.047 km/s).
- **N10:** "layers first" ran, but velocity got worse on all 3 seeds (+0.010 to +0.026).  The traveltimes still
  improved slightly.
- **N12:** the guard found the prior contradicting the picks (3.6-4.0 x) and fell back to W4.  Velocity was flat.

**What it means:**
- **W7 gives the best traveltime fit of every method,** conventional included: 3.04 ms against C2's 3.10.
- **Its velocity gain is small,** and conventional tomography (C4, C2) is better on velocity on these windows.
- **"Layers first" helps where the carried log is right (N11), and hurts where it isn't (N10).**  The guard catches
  only the worst case (N12).
- **The trained network now matters,** unlike in every earlier weight edit.

### Deviations, disclosed

- **The machines differ.**  Passes 1-6, the freeze and the blind run ran in the cloud session.  Four blind networks
  (N10 seeds 0-2, N11 seed 0) were trained in the cloud.  The other five (N11 seeds 1-2, N12 seeds 0-2) were
  trained on the user's laptop, on the CPU, with the same R5 recipe, because the cloud container kept stopping long
  jobs.  CPU results can differ in the last digits between machines.
- **Pass 5 (W6) and pass 6 (W7)** were run in the cloud, not on the user's machine as `RUN_LOCAL_weightsolve.md`
  first planned.
