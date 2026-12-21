# PINN eikonal tomography: can LLM-written weight edits improve a trained PINN?

Written and committed before any edit was written or scored.  The geology-A baselines were already training when it was written, and only seed 0's summary metrics had been printed.

## Setup (`core.py`)

- **Problem.** Surface seismic traveltime tomography, 2 km x 1 km, PINNtomo-style.
  - `tau-net (x, z, xs)` gives a factored traveltime T = d * softplus(o).
  - `v-net (x, z)` gives a velocity v in 1-4 km/s.
  - Both nets are trained together with Adam (10,000 steps) on noisy first-arrival picks plus the eikonal residual
    on random collocation points.
- **Acquisition.** 10 surface sources (x = 0.1, 0.3, ..., 1.9 km).  60 receivers: 41 on the surface and 19 in a VSP well
  at x = 1 km.  Picks are reference times from 2nd-order fast marching (accurate to 0.1 ms) plus 2 ms Gaussian
  noise.
- **Split.**
  - Training sources: 0.1, 0.5, 0.9, 1.3, 1.7.
  - Held-out sources: 0.3, 0.7, 1.1, 1.5, 1.9.  They are never used by training or by an edit.
- **Geologies.**
  - **A (design).** Compaction trend, dipping fast layer, gas pocket.  All exploration happens here.
  - **B (blind).** A different trend, a layer dipping the other way, a fast lens and a slow pocket.  The model is
    written in `core.velocity` now.  No data from it is generated until the final test.
- **No closed-form answer.** Neither geology has an analytic traveltime solution, so an edit cannot win by
  writing a textbook formula into the network.

## What counts as an edit

- An edit is a Python file `edits/*.py` defining `edit(get, set, ctx)`.  It runs on a copy of a trained network's
  weights and may read:
  - the weights;
  - the network's own outputs and residuals on points it chooses;
  - the training picks.
- It may not:
  - take a gradient step or run any optimiser;
  - fit by least squares against picks;
  - read held-out picks or the true velocity;
  - multiply a whole tensor by a constant.
- An edit is a rule.  It has to work on any trained network (every seed, and geology B) without hand-tuned
  numbers for that network.

## Amendment 1 (before any edit was scored)

- **What the diagnosis found** (`diagnose.py`, plus the per-source scan in the README):
  - The held-out error comes from two places: source positions beyond the last training source (x > 1.7 km),
    and the gap between training sources 1.3 and 1.7, where the velocity net is wrong.
  - The traveltime net fits the training sources to about 1.2 ms.
  - The change between xs = 1.7 and 1.9 is spread over many first-layer units: the top 5 of 64 carry about 20%.
    There is no localized faulty unit for an in-tensor edit to remove.
  - "Copy the slowness of the nearest source" was checked on the exact traveltimes, with no network.  It gives
    5-14 ms errors, so it was dropped unscored.
- **Second edit class added: S, structural.**  An S edit is a fixed, physics-derived operation wrapped around the
  trained network.  The edit file defines `wrap(net, ctx)`.  It has no new trained parameters and does no fitting,
  and the same rules apply: nothing from held-out sources, nothing from the true velocity.  This is the analogue of
  Physics2Weight's "architecture editing".
- **Edit classes.**  Pure in-tensor edits are class W.  Every pass reports its class.

## Evaluation

- **Metrics.**
  - Primary: traveltime RMSE (ms) on the held-out sources, scored against the noise-free reference.
  - Secondary: traveltime MAE; velocity RMSE in the ray-covered region (x 0.2-1.8 km, z < 0.6 km) and in the
    whole model; eikonal residual RMS.
- **Design phase (geology A).**
  - Seeds 0, 1 and 2.  At most 25 scored edit passes, each logged in `log/passes.jsonl`.
  - A candidate is eligible only if it lowers held-out RMSE on all 3 design seeds.
  - The eligible candidate with the lowest mean RMSE becomes the final edit.  If none is eligible, the result is
    "no edit found", and the final test is still run and reported as such.
- **Final test (`final_test.py`, run once).**
  - Train new networks on geology B with seeds 0, 1 and 2, using the same recipe.
  - Apply the frozen final edit to each.
  - **PRIMARY criterion:** mean held-out traveltime RMSE over the 3 seeds is lower for the edited networks than for
    the unedited ones.
  - Controls on the same networks:
    - (a) 500 more Adam steps, the "just train a bit more" baseline;
    - (b) a random edit to the same weights with the same size, as a placebo.
- **Reporting.** Every pass and every failure is reported.

## Amendment 2 (after 2 of 25 design passes, before geology B was touched)

- **Passes.**  Pass 1 (S1a, plain reciprocity average): -0.40 ms, better on 3/3 seeds.  Pass 2 (S1b,
  trust-weighted reciprocity): -0.49 ms, better on 3/3 seeds.
- **Final edit: S1b**, by the selection rule.
- **Checked unscored on exact traveltimes and dropped.**  Interpolating between the two neighbouring training
  sources is no better than the network (7-10 ms at source 1.5).
- **Controls, made concrete for a class S edit:**
  - (b) Placebo: the same wrapper with a physically wrong (shifted) reverse pair.
  - (c) Added: retrain from scratch with a reciprocity loss.  This tests whether gradient training with the same
    physics does better than the training-free edit.
- **Note on (a).**  The 500 extra Adam steps start from the final, decayed learning rate (5e-5), continuing the
  schedule.
- The final test is `final_test.py`.  It is committed before it is run, and it refuses to run twice.
