# PINN eikonal tomography: can LLM-written weight edits improve a trained PINN?

Written and committed before any edit was written or scored.  The baseline networks for geology A were already training when it was written; none had been looked at.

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
