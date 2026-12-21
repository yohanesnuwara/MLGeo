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
