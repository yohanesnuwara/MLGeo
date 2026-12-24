# Moonshot: a PINN on par with conventional tomography, and an edited PINN that beats it: protocol

Written and committed before any new code, training or data.

## Goal (the user's, stated as a hypothesis, not an expected result)

1. **Parity.**  With the same picks, log and horizons and no tomography warm start, a PINN matches the best
   conventional method.
2. **Moonshot.**  An edited PINN beats the best conventional method.

The test is set up so that either can fail, and every run is reported.

## What may change

All three variants start from the stronger recipe, R5 from `PLAN_strongpinn.md` (lam 100, 20000 steps, 6000
collocation points).  No hybrid: nothing is ever initialised or trained on a tomography result (C2, C3 or C4).

- **(a) Fourier features.**  The v-net input (x, z) is mapped to [sin(2 pi B u), cos(2 pi B u)] with a fixed random
  B of shape (n_ff, 2), with entries ~ N(0, sigma^2).  This lets the velocity hold sharp layers.  Design knobs:
  sigma and n_ff.  The T-net is unchanged.
- **(b) Prior inside training.**  An extra loss w(k) * mean(((v - v_prior) / 0.05)^2) at prior points.
  - The prior is the calibrated log carried along the horizons: `htools.log_along_horizons`, with the calibration
    from `gtomo.calibrate_nonet`.  That is the same log-and-horizon information C1 and C3 use; no tomography enters.
  - The points are a 0.02 km grid inside the log's mapped range.
  - Design knobs: the weight w0, a constant or linear-decay schedule, and an optional distance fade
    exp(-|x - 1| / L).
- **(c) Edit, then fine-tune.**  The frozen H3 edit (`edits_horizon/H3_tied_and_local.py`) is applied to a trained
  PINN.  The whole wrapped model is then trained further on the same loss (picks plus eikonal), with the edit's
  prior blend kept fixed and the network weights trainable.  This tests whether data and edit can be reconciled.
  Design knobs: the number of fine-tune steps and the learning rate.

## Design phase

- **Networks:** the seen geologies F, G, M8 and M10, seed 0.  They include the deep Marmousi windows where the PINN
  lost.  At most 8 logged passes in `log/mpasses.jsonl`.  Each pass trains one configuration on the 4 networks.
- **Each pass reports:**
  - the unedited result;
  - with H3;
  - with H3 plus fine-tune;
  - S0 and C3 for reference.
- **Design metrics:** `v_away` and `tt_fmm`, from the truth, on design data only.
- **Two choices are frozen from design data alone, before the blind run:**
  - **P\* (best unedited PINN configuration).**  Lowest mean `v_away` among configurations whose mean `tt_fmm` is at
    most 1.10 x C3's.  If none qualifies, lowest mean `v_away`.
  - **E\* (best edited PINN).**  The same rule over every edited result: (configuration, H3) or
    (configuration, H3 + fine-tune).
- H3 itself is not changed.

## Blind data (new model, never opened)

- **The model.**  The Devito copy of the 3D elastic Marmousi model, P velocity (`marmousi3D/elastmarm-TrueVp`).
  - **Grid:** 201 x 201 x 60 at 24 m, i.e. 4.8 x 4.8 km laterally and 1.44 km deep.
  - **What was checked:** only array statistics (shape, minimum, maximum, the end-slice means that show the water
    layer) and the SEG-Y headers (24 m spacing).  It was never plotted.
- **Windows** (2D slices, 2 x 1 km, fixed now):
  - **N1:** y = 1.2 km, x 0.4-2.4 km, z 0.3-1.3 km.
  - **N2:** y = 2.4 km, x 2.4-4.4 km, z 0.3-1.3 km.
  - **N3:** y = 3.6 km, x 1.4-3.4 km, z 0.3-1.3 km.
- **Axis convention (disclosed):** axis 0 = y, axis 1 = x (the SEG-Y trace x step), axis 2 = depth.
- The v-net range follows the `PLAN_marmousi.md` rule.  Seeds 0-2, so 9 runs.
- Picks, noise, log and horizons are generated as before, with new seeds.

## Blind arms (`final_moonshot.py`, run once)

- **S0, S1:** stronger recipe, unedited and with H3.
- **P\*:** the frozen best unedited configuration.
- **E\*:** the frozen best edited PINN.
- **C1-C4:** conventional, frozen as in `PLAN_conventional.md`.

## Criteria (over the 9 blind runs; "best conventional" = lowest mean `v_away` among C1-C4)

- **PARITY.**  P\*'s mean `v_away` is within 5% of the best conventional method's, AND P\*'s mean `tt_fmm` is
  within 10% of that method's.
- **MOONSHOT.**  E\*'s mean `v_away` is lower than the best conventional method's, AND E\*'s mean `tt_fmm` is no
  more than 2% worse.
- **Secondary:**
  - E\* against P\* (does editing still help?);
  - P\* against S0;
  - per-window results;
  - the number of runs where the conventional method is better on both metrics.
