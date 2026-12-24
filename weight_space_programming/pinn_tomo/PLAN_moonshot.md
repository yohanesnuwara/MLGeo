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

## Design record (8 of 8 passes, `log/mpasses.jsonl`), written before the blind run

Design means over F, G, M8 and M10, as velocity error away from the well (km/s) / held-out traveltime error (ms).
X0 is unedited, X1 is with H3, and Xft is H3 plus the fine-tune.

The reference is C3 at 0.190 / 2.34.  The selection rule allows a traveltime error of at most 1.10 x 2.336 = 2.570 ms.

| Pass | Configuration | X0 | X1 | Xft |
|---|---|---|---|---|
| 1 | R5 only | 0.306 / 3.88 | 0.265 / 3.83 | 0.253 / 4.31 |
| 2 | Fourier features (64, sigma 4, width 64) | 0.357 / 3.37 | 0.307 / 3.40 | 0.318 / 3.45 |
| 3 | prior w 1, constant | 0.184 / 6.06 | 0.184 / 6.07 | 0.191 / 3.88 |
| 4 | prior w 1, linear decay | 0.181 / 3.76 | 0.179 / 3.77 | 0.200 / 3.67 |
| 5 | prior w 0.1, constant | **0.179** / 4.51 | 0.179 / 4.52 | 0.191 / 3.47 |
| 6 | Fourier features + prior w 1, decay | 0.182 / 4.38 | 0.180 / 4.40 | 0.194 / 3.91 |
| 7 | prior w 1, decay; fine-tune 8000 steps, lr 3e-4 | 0.181 / 3.76 | 0.179 / 3.77 | 0.214 / 3.14 |
| 8 | as 7; fine-tune keeps the prior at w 0.03 and lam 300 | 0.181 / 3.76 | 0.179 / 3.77 | **0.178** / 3.43 |

Fine-tunes in passes 1-6 ran 2000 steps at lr 1e-4.  Passes 4, 7 and 8 share the same training, so they have the same
X0 and X1.

**Disclosed change to the runner.**  `mpasses.py` gained two optional fine-tune keys, `prior_w` and `lam`, before
pass 8.  Earlier passes do not use them and are unaffected.

**Selection.**  No configuration met the traveltime condition, unedited or edited.  So, by the rule, each choice is
the lowest mean `v_away`:

- **P\* = pass 5, unedited.**  Prior w 0.1, constant, on R5: 0.1787 / 4.51.
- **E\* = pass 8, Xft.**  Prior w 1 with linear decay on R5, then H3, then a fine-tune of 8000 steps at lr 3e-4 with
  the prior on at w 0.03 and lam 300: 0.1782 / 3.43.

**Expectation, recorded before the blind run.**  Neither choice met parity on design data, so the traveltime half of
PARITY and of MOONSHOT is expected to fail.  The blind run is still done as registered.

## Outcome (blind, run once: `log/final_moonshot.jsonl`, `log/final_moonshot.out`)

Windows N1-N3 of the 3D elastic Marmousi model, seeds 0-2, 9 runs.  Each cell is mean velocity error away from the
well (km/s) / mean held-out traveltime error (ms).  The conventional methods have no seed, so they have one value per
window.

| Arm | Mean | N1 | N2 | N3 |
|---|---|---|---|---|
| S0 stronger PINN | 0.355 / 5.08 | 0.398 / 6.13 | 0.312 / 3.60 | 0.354 / 5.51 |
| S1 S0 + H3 | 0.340 / 5.22 | 0.396 / 6.20 | 0.283 / 3.89 | 0.342 / 5.57 |
| P\* prior in training | 0.353 / 9.62 | 0.383 / 7.84 | 0.407 / 9.47 | 0.268 / 11.56 |
| E\* edit + joint fine-tune | **0.332** / 6.71 | 0.363 / 6.60 | 0.360 / 6.12 | 0.272 / 7.41 |
| C1 log along horizons | 0.506 / 12.36 | 0.749 / 8.99 | 0.326 / 9.76 | 0.444 / 18.33 |
| C2 grid tomography | 0.472 / **3.63** | 0.728 / 4.91 | 0.263 / 2.43 | 0.424 / 3.56 |
| C3 C2 + prior | 0.494 / 5.73 | 0.742 / 6.01 | 0.311 / 5.85 | 0.428 / 5.34 |
| C4 C2 + kriging | 0.466 / 4.47 | 0.728 / 5.86 | 0.250 / 3.75 | 0.420 / 3.81 |

**Best conventional by `v_away`:** C4 (0.466 / 4.47).

- **PARITY: FAIL.**  The velocity condition is met: P\* 0.353 is below the limit of 0.489, and is in fact 24% *better*
  than C4.  The traveltime condition is not: 9.62 ms against a limit of 4.92.
- **MOONSHOT: FAIL.**  The velocity condition is met: E\* 0.332 against C4's 0.466, 29% lower, and lower in 6 of 9
  runs.  The traveltime condition is not: 6.71 ms against a limit of 4.56.  C4 is better than E\* on both metrics in
  3 of 9 runs, all on N2.

**Secondary results**

- **E\* against P\*:** 0.332 / 6.71 against 0.353 / 9.62.  The edit plus joint fine-tune helps on both metrics.
- **P\* against S0:** 0.353 / 9.62 against 0.355 / 5.08.  On this model, the prior inside training gives no velocity
  gain and nearly doubles the traveltime error.
- **S1 against S0:** H3 helps velocity again (0.355 -> 0.340), but traveltime error is 2.8% worse.

**What the blind model showed that the design data did not**

- **The log-and-horizon prior is poor here.**  C1, the prior alone, is the worst arm: 18.3 ms on N3, and 0.749 km/s
  on N1.  Every method that leans on the prior pays for it in traveltimes: C3 against C2, and P\* against S0.
  - The plain stronger PINN (S0) already beats every conventional method on velocity.
  - The conventional method's traveltime edge, held by C2 alone, comes from fitting the picks through a gridded
    model directly.
- **The design-phase choice did not transfer.**  On design data the prior inside training was the big velocity gain.
  On the blind model it was neutral for velocity and costly for traveltimes.
- **Conclusion.**  A PINN, edited or not, recovers velocity away from the well better than every conventional
  method in this test, on both the design data and the blind data.  It does not yet match grid tomography's fit to
  held-out traveltimes, so neither registered claim holds.
