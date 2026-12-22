# Marmousi test of the frozen reciprocity edit: protocol

Written and committed before the Marmousi model was downloaded or looked at.

## Question

Does the frozen reciprocity edit (`edits/S1b_reciprocity_trust.py`, chosen on geology A and passed on blind
geology B) still lower held-out traveltime error on a much harder, standard benchmark model?

## Model and windows

- **Model:** the original Marmousi P-wave velocity model (IFP, 1988), as distributed by the Madagascar project
  (`marmvel`: 9.2 km x 3 km, 4 m grid).
- **Windows.**  Three 2 km x 1 km windows, fixed now by coordinates.  Shots and receivers sit on each window's top
  edge, as if the data had been redatumed to that depth.
  - **M1:** x 1.0-3.0 km, z 0.5-1.5 km.
  - **M2:** x 4.0-6.0 km, z 0.5-1.5 km (the faulted centre).
  - **M3:** x 6.0-8.0 km, z 0.5-1.5 km.
- **Grid.**  Velocity is interpolated bilinearly onto the experiment grid.  Reference traveltimes come from the same
  2nd-order fast marching at 2.5 m.
- **Survey and split.**  The acquisition, noise (2 ms) and source split are identical to geologies A and B.  The
  edit's constants depend on this geometry, so the edit runs unchanged.

## Networks

- **Recipe.**  Same as before: Adam, 10,000 steps, seeds 0, 1 and 2 per window.
- **One recipe change, fixed now.**  If a window's maximum velocity is above 3.9 km/s, the v-net output range
  becomes 1-6 km/s (v = 1 + 5 sigmoid) instead of 1-4.  The edit does not depend on this.

## Arms (all on the same trained networks unless stated)

1. **Unedited PINN.**
2. **Edited:** the frozen S1b edit, unchanged.
3. **Control, more training:** 500 more Adam steps.
4. **Control, gradient alternative:** retrain from scratch with a reciprocity loss (recip_lam = 1).
5. **Placebo, new:** source smoothing (`edits/placebo_source_smoothing.py`).  It uses the same blend and weights as
   S1b, but in place of the reciprocal evaluation it averages the network's own prediction at sources 0.05 km to
   either side.  This replaces the earlier wrong-pair placebo, which was too destructive to be informative.  If
   S1b's gain came from smoothing rather than from reciprocity, the placebo would gain too.

## Criteria

- **PRIMARY:** mean held-out traveltime RMSE over all 9 runs (3 windows x 3 seeds) is lower for the edited
  networks than for the unedited ones.
- **Secondary:** the number of runs improved; the per-window means; MAE; each control against the edit.
- **Run once.**  `final_marmousi.py` refuses to run again once its log exists.  Every run is reported.

## Notes added before the download

- **Placebo sanity check, on design geology A seed 0 only.**  Held-out RMSE: unedited 3.565 ms, S1b 2.919 ms,
  source-smoothing placebo 5.312 ms.  The placebo hurts, but by an order of magnitude less than the old wrong-pair
  placebo (about 154 ms).  It is kept unchanged.
- **Code changes made for this test:**
  - `core.py` gains the Marmousi windows and a `vspan` buffer (default 3, so the old networks load and score as before;
    checked: A_s0 still scores 3.565 ms).
  - `build_marmousi.py` converts the RSF file to npz.
  - `final_marmousi.py` runs the test once.

## Amendment 1: model source (written before the file was read)

- **The planned source is gone.**  The Madagascar data server no longer serves `marmvel.hh`: every data path on
  ahay.org now redirects to the wiki front page.  The SEG open-data bucket on S3 answers Access Denied.
- **Replacement.**  The 2D Marmousi P-wave model distributed by the Devito project (github.com/devitocodes/data,
  `Simple2D/vp_marmousi_bi`).  The format is the one Devito's `demo_model('marmousi2d-isotropic')` uses: raw float32,
  1601 x 401 samples, x-major, 7.5 m spacing (12 km x 3 km), velocity in km/s.
- **Windows unchanged.**  The same coordinates as before (x 1-3, 4-6 and 6-8 km; z 0.5-1.5 km), now read in this
  file's frame.  They were fixed before any look at the model and are not moved after it.
- **Allowed checks before training.**  Only format checks: the shape, the velocity range, and that the water layer
  (about 1.5 km/s) is at the top.  No look at traveltimes or networks.
- **Not committed.**  The converted file (`data_marmousi/`) is left out of git; `build_marmousi.py --devito PATH`
  rebuilds it.

## Outcome (run once, `log/final_marmousi.jsonl`)

Held-out traveltime RMSE (ms):

| Window | Seed | Unedited | Edited | Placebo | +500 Adam | Recip-loss retrain |
|---|---|---|---|---|---|---|
| M1 | 0 | 1.504 | 1.439 | 3.461 | 1.509 | 1.659 |
| M1 | 1 | 1.469 | 1.376 | 3.297 | 1.468 | 1.485 |
| M1 | 2 | 1.690 | 1.611 | 3.538 | 1.682 | 1.586 |
| M2 | 0 | 8.434 | 8.082 | 8.138 | 8.449 | 7.341 |
| M2 | 1 | 8.393 | 8.249 | 8.534 | 8.383 | 8.338 |
| M2 | 2 | 8.308 | 8.092 | 8.304 | 8.315 | 7.184 |
| M3 | 0 | 6.255 | 5.707 | 5.774 | 6.274 | 5.298 |
| M3 | 1 | 5.830 | 5.505 | 5.671 | 5.827 | 5.598 |
| M3 | 2 | 5.608 | 5.530 | 5.818 | 5.628 | 5.323 |
| **Mean** | | **5.277** | **5.066** | 5.837 | 5.282 | **4.868** |

- **PRIMARY: PASS.**  The mean fell 5.277 -> 5.066 ms (-4.0%).  The edit was better on 9/9 runs and on every window
  (M1 -5.1%, M2 -2.8%, M3 -5.4%).  MAE fell 3.17 -> 2.87 ms.
- **More training does nothing.**  500 more Adam steps: 5.282 ms.
- **Retraining with a reciprocity loss is better on average** (4.868 ms) and beats the edit on 5/9 runs, mostly in
  the harder windows M2 and M3.  On M1 it is worse than the edit.  Unlike on geology B, a full retraining with the
  same physics is the stronger option here.  The edit's advantage is that it needs no retraining.
- **The placebo is worse than the edit on 9/9 runs** (mean 5.837 ms).  It wrecks M1 and is mixed on M2 and M3
  (better than unedited on 4/9 runs).  So most of the gain is reciprocity, not smoothing across source position.
  But on M2 and M3, smoothing alone recovers part of it.
- **Velocity is unchanged,** as expected for a traveltime-only edit (cover-region velocity RMSE 0.119 km/s in both).
