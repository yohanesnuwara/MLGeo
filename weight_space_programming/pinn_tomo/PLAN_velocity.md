# Velocity-network weight edits: protocol

Written and committed before any velocity-network diagnosis or edit.  Geology C was added to `core.velocity` in
the same commit.  No data from C has been generated.

## Question

Can an in-tensor edit to the trained velocity network improve the tomographic velocity image, and does the edit
hold on a geology it was not designed on?  "In-tensor" means changing the weights themselves; a wrapper around the
network does not count (class W only).

## Networks and data

- **Networks.** The same PINNtomo networks and training recipe as the reciprocity study (`core.py`).  The design
  networks are the existing A seeds 0, 1 and 2.
- **Geology B is not blind any more.**  Its networks were trained and evaluated in the reciprocity study, so it is
  not used here.
- **Geology C (blind)** is an anticline-shaped fast layer, a shallow slow channel and a deep fast block.  It is
  used once, in `final_velocity_test.py`.

## What an edit may and may not read

An edit is `edits/V*.py`, defining `edit(get, set, ctx)` in class W.

- **It may read:**
  - the weights;
  - the networks' outputs and activations at any points;
  - the training picks and the acquisition geometry;
  - ray coverage computed from the network's *own* velocity, for example by fast marching through `v-net`.
- **It may not:**
  - read the true velocity or the held-out shots;
  - take a gradient step, or run any optimiser or least-squares fit;
  - multiply a whole tensor by a constant.
- **It must be a rule.**  It works on any trained network, with no numbers hand-tuned to one seed.

## Metrics

- **PRIMARY:** velocity RMSE over the whole model, `v_rmse_all`, against the true velocity.  The true velocity is
  never used by training or by an edit.
- **Secondary:**
  - velocity RMSE in the ray-covered region, `v_rmse_cover` (x 0.2-1.8 km, z < 0.6 km, fixed earlier);
  - velocity RMSE below 0.6 km;
  - traveltime RMSE on the held-out shots, from fast marching through the edited velocity.

## Design phase (geology A)

- At most 25 scored passes, all logged in `log/vpasses.jsonl`.
- A candidate is eligible if it lowers `v_rmse_all` on all 3 seeds and does not raise mean `v_rmse_cover`.
- The eligible candidate with the lowest mean `v_rmse_all` is the final edit.  If none is eligible, the result is
  "no velocity edit found".  That is reported, and the final test is not run.

## Final test (`final_velocity_test.py`, run once)

- Train new networks on geology C with seeds 0, 1 and 2, using the unchanged recipe, then apply the frozen edit.
- **PRIMARY criterion:** mean `v_rmse_all` over the 3 seeds is lower for the edited networks than for the
  unedited ones.
- **Controls on the same networks:**
  - (a) 500 more Adam steps;
  - (b) a placebo: the same edit applied to randomly chosen units, the same number of units, seeded.
- Every pass and every failure is reported.

## Outcome (after 5 of 25 design passes)

**No eligible velocity edit was found.  As this protocol requires, the final test on geology C was not run, and C
is still unused.**  The design phase was stopped at 5 passes, because each further tweak would have been chosen by
looking at geology A's true velocity.  See `README.md`, section "Velocity-network weight edits".
