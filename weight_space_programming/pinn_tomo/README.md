# PINN eikonal tomography: training-free edits to a trained PINN

**Question.** Can an LLM improve a *trained* physics-informed network for seismic traveltime tomography, using a
change written from a diagnosis rather than from training?  Does the gain hold on a geology it was not designed on?

The setup follows PINNtomo (Waheed et al. 2021):
- a traveltime network `tau(x, z, xs)` with the factored form T = distance x softplus;
- a velocity network `v(x, z)`;
- both trained with Adam on picked first arrivals plus the eikonal residual.

The protocol is fixed in [`PLAN.md`](PLAN.md) and was committed before each phase.

![Results](figures/fig_pinn_tomo.png)

## Setup

- **Survey.** 2 km x 1 km.  10 surface sources and 60 receivers: a 41-receiver surface line and 19 receivers in a
  VSP well at x = 1 km.
- **Picks.** Exact fast-marching times (accurate to 0.1 ms) plus 2 ms noise.
- **Split.**
  - Training sources: 0.1, 0.5, 0.9, 1.3 and 1.7 km.
  - Held-out sources: 0.3, 0.7, 1.1, 1.5 and 1.9 km.  They are never used by training or by an edit, and are
    scored against the noise-free times.
- **Geologies.**
  - A (design): compaction trend, dipping fast layer, gas pocket.
  - B (blind): a different trend, a layer dipping the other way, a fast lens and a slow pocket.  It was written into
    the code before any training and used only in the final test.
- **No closed-form solution** in either geology, so an edit cannot win by writing in a textbook answer.

## What the diagnosis found (geology A, `diagnose.py`)

- **Where the error is.** Unedited held-out RMSE is 3.0-4.3 ms over 3 seeds, while the training sources fit to
  about 1.2 ms.  The error sits at the edge source (x = 1.9 km, beyond the last training source) and between
  training sources 1.3 and 1.7, where the velocity net missed the gas pocket and the dip.
- **Which net is weaker.** The traveltime net is the better of the two.  Fast-marching through the PINN's own
  velocity is worse, at 3-4.5 ms.
- **No single faulty unit.** The 1.7 -> 1.9 km change is spread across many first-layer units: the top 5 of 64
  carry about 20%.  So there was no localized faulty weight to cut, unlike the caliper weight in the MLP study.
- **Two shortcuts checked on exact times, unscored, and dropped:** "copy the slowness of the nearest source"
  (5-14 ms) and "interpolate between neighbouring sources" (7-10 ms at source 1.5).

## The edit: source-receiver reciprocity (`edits/S1b_reciprocity_trust.py`)

- **The physics.** For a source and a receiver both on the surface, T(receiver a; source b) = T(receiver b;
  source a).  The trained network was never told this, so its two directions disagree.  They disagree most where
  one direction extrapolates past the training sources.
- **The edit.**
  - For surface receivers, it blends both directions.
  - Each direction is weighted by how close its *source* is to a training source: weight
    exp(-distance / 0.2 km), where 0.2 km is half the source spacing, set by the geometry.
  - Receivers at depth are left unchanged.
- **What it does not do.** No weights change, nothing is trained or fitted, and nothing reads held-out picks or the
  true velocity.

This edit is **structural (class S)**: a fixed piece of physics wrapped around the trained network, the analogue of
Physics2Weight's "architecture editing".  It is not an in-tensor weight edit.  The diagnosis found no in-tensor
edit to make.

## Results

**Design passes on geology A** (`log/passes.jsonl`): 2 of the 25-pass budget used.

| pass | edit | mean change in held-out RMSE | seeds better |
|---|---|---|---|
| 1 | S1a: reciprocity, plain average | -0.40 ms | 3/3 |
| 2 | S1b: reciprocity, trust-weighted | **-0.49 ms (-14%)** | 3/3 |

**Final test on blind geology B** (`final_test.py`, `log/final_B.jsonl`, run once).  New networks were trained on
B, and the frozen S1b edit was applied to them.

| | seed 0 | seed 1 | seed 2 | **mean RMSE (ms)** | mean MAE (ms) |
|---|---|---|---|---|---|
| unedited PINN | 1.776 | 2.428 | 1.956 | 2.053 | 1.205 |
| **edited (S1b)** | **1.621** | **2.336** | **1.743** | **1.900 (-7.5%)** | **1.076** |
| control: 500 more Adam steps | 1.778 | 2.420 | 1.957 | 2.052 | 1.206 |
| control: retrained with a reciprocity loss | 1.877 | 2.348 | 2.009 | 2.078 | 1.317 |
| control: placebo wrapper (wrong pair) | 154.0 | 153.9 | 154.0 | 154.0 | 60.6 |

**The pre-registered primary criterion passes**: RMSE 2.053 -> 1.900 ms.  The edit is better on all 3 seeds and
also lowers MAE.

- **It beats the gradient alternatives.**  500 more Adam steps change nothing.  Retraining from scratch with the
  same physics as a reciprocity loss (2.078 ms) is no better than the unedited net: adding the constraint during
  training did not reproduce the edit's gain.

## Caveats

- **Not an in-tensor edit.**  The win comes from a structural wrapper.  No in-tensor weight edit was found,
  because the flaw is spread over the network.
- **Velocity is unchanged.**  The edit improves traveltime prediction for new source positions; the velocity image
  is the same (cover-region velocity RMSE 0.117 km/s before and after).  For tomography, where the velocity model is
  the product, the gain is in forward prediction (for example, interpolating missing shots), not in the image.
- **Surface receivers only.**  Errors at the VSP well, which dominate on geology A, are untouched.  For one source the
  edit is slightly worse at a few near offsets (see the figure, x = 0.2 km).
- **Weak placebo.**  It was frozen before the run, but shifting the reversed pair with wraparound ruins the
  predictions.  It shows that averaging with an unrelated evaluation does not help, but it is too weak to say more.
- **Small and synthetic.**  One acquisition geometry, 2D, 3 seeds per geology.  Geology B turned out easier than A
  (2.1 vs 3.6 ms unedited).

## Reproduce

```bash
python train_baselines.py A 0 1 2
python passes.py "note" S edits/S1b_reciprocity_trust.py
python diagnose.py A_s0
python make_figure.py
```

`final_test.py` refuses to run again once `log/final_B.jsonl` exists.  Networks (`nets/*.pt`) are not committed;
the training scripts rebuild them.  The code needs `scikit-fmm` in addition to the main requirements.

## Marmousi test of the frozen reciprocity edit ([`PLAN_marmousi.md`](PLAN_marmousi.md))

**Question.**  Does the reciprocity edit, frozen after geologies A and B, still help on a standard and much harder
benchmark?

**Setup.**
- **Model.**  The Madagascar data server no longer serves Marmousi, so the plan was amended, before reading the
  file, to use the Devito project's copy.
- **Windows.**  Three 2 x 1 km windows (M1-M3) were fixed by coordinate before the model was read.  The left window
  is gentle; the two in the faulted centre are not.
- **Training.**  New PINNs per window, 3 seeds each, same recipe and acquisition.  The edit file is unchanged.
- **Placebo.**  A new one: the same blend, but averaging over nearby source positions in place of the reciprocal.

![Marmousi](figures/fig_marmousi.png)

**Result: PRIMARY PASS.**
- **Overall.**  Mean held-out traveltime RMSE over 9 runs: 5.277 -> 5.066 ms (-4.0%).  Better on 9/9 runs and on
  every window.  MAE 3.17 -> 2.87 ms.
- **More training does nothing:** 500 more Adam steps, 5.282 ms.
- **The placebo is worse than the edit on every run** (mean 5.837 ms).  The gain is mostly reciprocity, not
  smoothing.

**The honest qualifier.**
- **Retraining wins here.**  Retraining from scratch with a reciprocity loss is better still on Marmousi: 4.868 ms,
  beating the edit on 5/9 runs, mostly in the faulted windows.  On geology B the edit had beaten that retraining.
- **So the claim narrows.**  The training-free edit transfers and always helps.  When a full retraining with the
  same physics is affordable, that retraining can do more on complex models.
- **What the edit does not touch.**  It does not change the velocity image, and the PINN baselines themselves are
  much less accurate on Marmousi (5.3 ms vs 2.1 ms on B).

**Explanatory figures** (`viz_marmousi.py`; loss curves from `hist_marmousi.py`, which retrains seed 0 with a loss
recorder and reproduces the logged networks exactly):

- **The model and the survey.**  Marmousi, the three windows, and window M3 with its shots, receivers, wavefronts and
  rays.  ![survey](figures/fig_marmousi_1_survey.png)
- **The inversion.**  True velocity, the initial PINN (about constant), the inverted PINN and the residual.  First
  arrivals resolve only the shallow, ray-covered part.  The faulted windows keep large errors.
  ![inversion](figures/fig_marmousi_2_inversion.png)
- **Convergence.**  Training-pick misfit falls to the 2 ms noise level.  Held-out misfit plateaus early on M2 and
  M3 (about 8 and 6 ms) and creeps up slightly: a generalisation gap, not a fit problem.
  ![convergence](figures/fig_marmousi_3_convergence.png)
- **Forward view of the edit.**  A held-out shot gather before and after the edit (the shot with the median
  improvement).  The panels give the per-shot RMSE for all 5 held-out shots (one gets worse) and the reciprocity
  error of the unedited PINN, which the edit targets.  ![forward](figures/fig_marmousi_4_forward.png)

Reproduce with:

```bash
python -I build_marmousi.py --devito PATH/TO/devitocodes-data/Simple2D/vp_marmousi_bi
python final_marmousi.py
python make_marmousi_figure.py
```

## A stronger base PINN: the edit still helps, conventional still wins overall ([`PLAN_strongpinn.md`](PLAN_strongpinn.md))

**Diagnosis.**  The eikonal term was weighted too weakly, so the traveltime network could fit the picks with an
inconsistent velocity.

**Recipe search.**  Five logged passes, chosen only by how well fast marching through the PINN's velocity fits the
TRAINING picks: no truth, no held-out shots.  The frozen recipe is eikonal weight 100, 20000 steps and 6000
collocation points.  It cut that misfit 6.1 -> 3.35 ms on the design data.

![Stronger PINN](figures/fig_strongpinn.png)

Velocity sections (seed 0).  On faulted geology G, the edited PINN removes the baseline's large slow and fast errors.
Tomography with the prior has edge artefacts at the bottom left.  In deep Marmousi, only the tomography with the
prior recovers the dipping layers; the PINN stays smooth.

![Velocity sections](figures/fig_sections_strongpinn.png)

All models, all three blind geologies, including the stronger PINN before and after the edit:

![Velocity models](figures/fig_models_strongpinn.png)

**Blind result** (new geologies F and G, plus the fresh deep Marmousi window M10):
- **PRIMARY: PASS.**  The frozen H3 edit still improves the stronger PINN: 0.246 -> 0.212 km/s (-14%), better on
  **9/9** runs, with traveltimes slightly better.
- **The stronger recipe itself:** traveltimes 5.88 -> 3.86 ms.  With the edit, velocity error falls 25% from the
  baseline PINN.
- **CO-PRIMARY: FAIL.**  Tomography with the structural prior is still better overall: 0.158 km/s / 2.1 ms against
  0.212 / 3.7.
  - On geology G the edited PINN has the best velocity of any method.
  - On F it is close.
  - On deep Marmousi it is far behind.

## PINN + edit against conventional methods: FAILED to outperform ([`PLAN_conventional.md`](PLAN_conventional.md))

**Question.**  With the same picks, log and horizons, does the PINN with the frozen horizon edit beat conventional
methods that use no neural network?

**Conventional methods:**
- **Log along horizons.**
- **Grid traveltime tomography:** fast marching, traced rays, smoothing, the regularisation weight chosen by the
  discrepancy principle.
- **Grid tomography regularised toward the log-and-horizon model.**
- **Kriging** of the well residual onto the tomography.

Their settings were tuned in 3 logged design passes, then frozen.

![Conventional comparison](figures/fig_conventional.png)

**Blind result** (new geology E plus deep Marmousi windows M8 and M9): **FAIL.**
- **Best conventional method:** tomography with the structural prior, 0.320 km/s / 2.6 ms.
- **Edited PINN:** 0.330 km/s / 8.6 ms.
- **The PINN won clearly on geology E:** 0.109 against 0.229 km/s, and better traveltimes.
- **It lost in deep Marmousi:** on M8 by a large margin; on M9 it was level on velocity with far worse traveltimes.
- **The deciding factor is not the edit.**  Grid tomography fits held-out traveltimes at the noise level (about
  2 ms), while this PINN misses by 2-17 ms.  A competitive comparison needs a stronger base PINN.

## Horizon-guided well-log edits: blind test PASSED, but not better than conventional ([`PLAN_horizon.md`](PLAN_horizon.md))

**Question.**  The well-log edit failed because a log carried sideways ignores structure.  Does it work if the log
is carried along interpreted horizons?

**Horizons.**  Formation tops at the well are auto-tracked sideways and given realistic interpretation error.  They
give positions only, never velocities.

**Design** (A, C, M4, M5 x 3 seeds; 3 of 10 passes used).  The frozen edit H3:
1. Keeps the network where its rays reach.
2. Elsewhere, uses the calibrated log carried along the horizons.
3. Ties that log to the network column by column, where the network is well constrained.
4. Lets the log's influence fade over 0.5 km from the well.  This came from a diagnosed fault block in M4 that the
   log does not represent.

![Horizon blind test](figures/fig_horizon.png)

**Blind result** (new geology D plus deep Marmousi windows M6 and M7, 3 seeds each): **PRIMARY PASS.**
- **Velocity.**  Error away from the well 0.471 -> 0.408 km/s (-13%), better on **9/9** runs.
- **Traveltimes.**  Unchanged (7.645 -> 7.649 ms).
- **The gain comes from the horizons.**  The edit beat the wrong-horizon placebo on 9/9 runs and the no-horizon edit
  on 8/9.

**Honest limit.**  The conventional workflow (the same log along the same horizons, no PINN) gets a much better
velocity model (0.278 km/s).
- On the synthetic geology D it breaks the traveltimes (+86%).
- On deep Marmousi it is better on both metrics: the PINN there is too poor for a partial edit to catch up.
- So the edit improves PINNs reliably, but has not yet been shown to beat conventional use of the same well and
  horizon data.

## Well-log velocity edits: blind test failed ([`PLAN_welllog.md`](PLAN_welllog.md))

**Question.**  Can a sonic log from one well (synthetic, with a 3% sonic bias and noise, delivered as DT) be used to
fix a trained PINN's velocity model by editing it, without retraining, and improve the model *away* from the well?

**Design** (geology A and Marmousi M1, 3 seeds each; 3 of 10 passes used):
- **Diagnosis.**  The PINN is fairly good at the well, where the VSP receivers constrain it, and too slow at depth
  away from it.
- **Calibration.**  A checkshot-style calibration from the well's picks recovers the log's bias.
- **Passes 1-2.**  Extending the log sideways improved the velocity but broke the traveltimes, because geology A's
  layer dips.
- **Pass 3 (eligible, frozen).**  Use the network where rays reach and the calibrated log trend where they do not,
  with the log's lateral reach on each side chosen by misfit to the training picks.

![Well-log blind test](figures/fig_welllog.png)

**Blind result** (geology C plus new Marmousi windows M4 and M5, 3 seeds each): **PRIMARY FAIL.**
- **Overall.**  Mean velocity error away from the well 0.297 -> 0.300 km/s.  Better on 4/9 runs, clearly worse on
  3.  Traveltimes held.
- **By geology.**  Geology C improved (-11.7%), M4 was flat, M5 got worse (+10.9%).
- **Not just the edit.**  In the folded Marmousi windows, *every* way of using the single well made the velocity
  worse, retraining with the log included.  On geology C, retraining with the log and simply extending it sideways
  improved the velocity about 40% but made traveltimes 2-3 times worse.
- **Why the safeguard failed.**  First arrivals barely depend on the deep velocity, which is why it was
  unconstrained in the first place.  So a traveltime check cannot tell a better deep model from a worse one.
- **What it would take.**  Carrying a log away from a well needs structure: horizons, tops from more wells, or a
  dip field from a seismic image.

## Velocity-network weight edits: no eligible edit found ([`PLAN_velocity.md`](PLAN_velocity.md))

**Question.**  Can an in-tensor edit to the trained velocity network (class W: changing the weights themselves,
no wrapper) improve the velocity image?  This is the main product of tomography, which the reciprocity edit left
unchanged.  A new blind geology C was written into the code before the study started.

**Diagnosis on geology A** (from the networks themselves, `vtools.py`):

- **Where the error is.**  75-90% of the squared velocity error lies in the half of the model crossed by fewer than
  3 training rays.  That region is outside a V-shaped zone (diving waves plus the VSP well).  Coverage was computed
  by fast marching through the network's own velocity, so an edit can use it.
- **What goes wrong there.**  Below and outside the V, two seeds stop increasing velocity with depth.  They are too
  slow by up to 0.4 km/s at 0.8-1 km.
- **No unit is "outside only".**  Every unit's variation lies mostly outside coverage, with ratios of 2-6, so no
  unit can be cut cleanly.
- **Redundancy.**  Many unit pairs have activation correlation above 0.98.

**Design passes** (`log/vpasses.jsonl`), mean change over seeds 0-2:

| pass | edit (all class W) | whole-model v RMSE | seeds better | covered-region v RMSE | traveltimes through v |
|---|---|---|---|---|---|
| 1 | V1: cut units that vary mostly outside coverage | +0.008 | 1/3 | +0.008 | worse |
| 2 | V2: write a depth-trend channel into the 5 least-used units | -0.022 | 2/3 | +0.006 | worse |
| 3 | V3: V2, choosing the units whose removal changes the output least | -0.038 | 2/3 (seed 0: no change) | +0.002 | worse on seed 2 |
| 4 | V4: channel gated to the uncovered arms of the V | -0.029 | 2/3 (seed 0: no change) | +0.009 | worse |
| 5 | V5: V4, with units freed by merging near-duplicate units | **-0.040** | 2/3 (seed 0: no change) | +0.003 | worse |

![Velocity edits](figures/fig_velocity_edits.png)

**Result: no candidate met the pre-registered rule** (lower whole-model RMSE on all 3 seeds and no increase in
covered-region RMSE).  The blind test was therefore not run.

**What did work.**  The LLM-written weight construction does what it was designed to do:

- tilted tanh steps trace the arms of the coverage V;
- a second-layer soft AND restricts them to one side;
- a linear-range unit sums them.

This writes a "continue the depth trend" correction into existing weights with no training.  On seeds 1 and 2 it
cut whole-model velocity error by 38% and 19% (V5).

**Why it still failed.**

1. **The deficit can't be read reliably from the network.**  A slope-based measure says seed 0 needs no correction,
   so the edit does nothing there.  A level-based measure says none of the seeds needs one.  Yet the truth shows
   seed 2 is 0.37 km/s too slow at depth.  Choosing whichever measure matches the truth would be tuning on the
   answer.
2. **Making room costs accuracy.**  A 32-unit network has no free units.  Repurposing units, even near-duplicates,
   moved the covered image by about 0.03 km/s and raised covered RMSE on seed 2.
3. **Better velocity, worse traveltimes.**  The velocity got closer to the truth, but traveltimes predicted through
   it got worse in most runs.  The added deep velocity changes rays that the training data had balanced against
   errors elsewhere.

**Conclusion.**

- **This study:** in-tensor editing does not reliably improve this PINN.  The flaw is spread over the network and
  sits where the data are silent, so the edit has to bring in a prior.  The network cannot say how much prior it
  needs.
- **Contrast with the MLP:** the caliper flaw was a single, identifiable input, and one weight edit fixed it on a
  blind well.
- **Contrast with the reciprocity edit:** its physics is exact, and it passed its blind test.

**Caveat.**  All three synthetic geologies have velocity increasing with depth.  So a "continue the trend" prior
favours this setup, and on real data it would be weaker still.

## Moonshot: a PINN on par with conventional tomography, and an edited PINN that beats it (`PLAN_moonshot.md`)

**Blind result: PARITY FAIL, MOONSHOT FAIL.**  Neither claim holds, because both require matching the held-out
traveltimes, and the PINNs did not.  On velocity, every PINN arm beat every conventional method.

**What was tried.**  Three ideas on top of the stronger PINN, with no tomography warm start anywhere:

- (a) Fourier features;
- (b) the log-and-horizon prior inside training;
- (c) the H3 edit followed by a fine-tune that keeps the prior on.

Eight design passes ran on F, G, M8 and M10, and the best unedited (P\*) and best edited (E\*) PINN were frozen by a
pre-registered rule.  The blind run used new slices N1-N3 of the 3D elastic Marmousi model, with 3 seeds each.

Blind means over 9 runs, as velocity error away from the well (km/s) / held-out traveltime error (ms):

| Arm | Mean |
|---|---|
| E\* edited PINN | **0.332** / 6.71 |
| S1 stronger PINN + edit | 0.340 / 5.22 |
| P\* unedited PINN | 0.353 / 9.62 |
| S0 stronger PINN | 0.355 / 5.08 |
| C4 tomography + kriging | 0.466 / 4.47 |
| C2 grid tomography | 0.472 / **3.63** |

![Moonshot blind models](figures/fig_moonshot_blind.png)

![Moonshot blind trade-off](figures/fig_moonshot_tradeoff.png)

**Why the result split.**

- **The log-and-horizon prior is poor on this model.**  The horizon tracker struggles on the steep, faulted slices.
  On N2 the carried log extends a fast bed sideways, past where it ends.  Every method that leans on the prior pays
  in traveltimes.
- **Grid tomography fits the traveltimes partly with a large fast blob at depth.**  That gives a good traveltime fit
  but a poor velocity.

Design-phase figures: `figures/fig_moonshot_design_models.png` and `figures/fig_moonshot_design_tradeoff.png`.

## Weight solve "layers first" (W7): EDIT and NETWORK MATTERS pass, MOONSHOT-W fails ([`PLAN_weightsolve.md`](PLAN_weightsolve.md))

**Blind result (N10-N12 x 3 seeds, run once):** the edit improves the trained PINN on both errors, and the trained
network beats an untrained one given the same edit, for the first time in these studies.  It does not beat
conventional tomography on velocity.

**The edits:**
- They change the velocity network's weights directly, with no retraining: Gauss-Newton solves through rays, using
  the picks, the sonic log and the horizons.
- They were written by Claude in the cloud session, one per design pass (6 of 8 passes used).
- W7, frozen by the registered rule, first fits the weights to the log carried along the horizons, then refits the
  picks.  A truth-free guard falls back to W4 when that layered start contradicts the picks.

| Arm | Design (13 networks) | Unseen N10-N12 (9 networks) |
|---|---|---|
| Trained PINN | 0.339 / 4.71 | 0.267 / 3.83 |
| **+ W7** | **0.296 / 4.17** | 0.262 / **3.04** |
| Untrained network + W7 | 0.273 / 6.43 | 0.265 / 6.35 |
| C3 tomography from the log along the horizons | 0.400 / 4.69 | 0.248 / 3.92 |
| C4 tomography + well correction along the horizons | 0.443 / 4.04 | **0.211** / 3.67 |

Velocity error away from the well (km/s) / held-out traveltime error (ms).

**Verdict:**
- **Design data:** W7 beats every conventional method on both errors.
- **Unseen windows:** it has the best traveltime fit of any method.  But C4 and C3 have the lower velocity error.
- **Per window:** W7 helped where the carried log was right (N11), hurt where it was wrong (N10), and the guard fell
  back to W4 on N12.

![LLM weight-edit series](figures/fig_llm_weightedit_series.png)

![Design and unseen windows](figures/fig_windows_design_unseen.png)
