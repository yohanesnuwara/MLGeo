# A stronger base PINN, then the frozen edit and the conventional comparison again: protocol

Written and committed before any new training, recipe change or new data.

## Why

In `PLAN_conventional.md` the deciding gap was the base PINN.  Fast marching through its velocity misses held-out
traveltimes by 2-17 ms, while grid tomography fits them at the noise level (about 2 ms).

**Suspected cause.**  The data term is in 10 ms units, while the eikonal residual v^2 |grad T|^2 - 1 has weight 1.
A 10% slowness mismatch costs only 0.01, so the traveltime network can fit the picks with a velocity network that
is inconsistent with it.

## Questions

1. **(PRIMARY)** With a stronger training recipe, does the frozen H3 edit still improve velocity away from the well
   without hurting traveltimes?  This asks whether the edit's benefit survives a better base model.
2. **(Co-primary)** Does the stronger PINN plus H3 now outperform the best conventional method?  Same rule as
   `PLAN_conventional.md`; C1-C4 stay exactly as frozen there.
3. **(Secondary)** Does the stronger recipe close the traveltime gap?

## Recipe search (design phase)

- **Candidates:** recipes that change only training settings of `core.train`.
  - `lam`: eikonal weight 1 -> {10, 30, 100};
  - `n_col`: collocation points 2000 -> up to 8000;
  - `steps`: 10000 -> up to 30000;
  - `lr`.
  The architecture and the loss form stay unchanged.  At most 6 recipes, logged in `log/rpasses.jsonl`.
- **Networks:** the design geologies A, C, M4 and M5, seed 0.
- **Selection criterion (no truth, no held-out shots):** `tt_train_fmm`.  It is the RMS misfit, to the noisy
  TRAINING picks, of fast-marching times through the network's velocity: how well the velocity alone explains the
  data that the PINN was given.  A practitioner can compute it.
  - Choose the recipe with the lowest mean `tt_train_fmm`.
  - Ties within 0.1 ms go to the cheaper recipe.
  - Only `tt_train_fmm`, the training data misfit and the run time are printed during the search.  No velocity error
    and no held-out metric.
- **The recipe freezes before anything else.**  H3 is not re-tuned.

## Blind data (new)

- **Geology F** (synthetic; defined in `core.velocity` in the same commit as this plan): a compaction trend; a
  shallow fast layer that thins to the right; a deeper interface with a gentle syncline; and a low-velocity zone
  under the shallow layer, left of the well.
- **Geology G** (synthetic): three interfaces dipping at different angles, plus a normal fault at x = 0.7 km
  (left side down 0.06 km).
- **Marmousi M10:** x 5.0-7.0, z 1.5-2.5 km.  It is the only remaining deep window that overlaps no window used so
  far.
- Seeds 0-2, so 9 runs.

## Arms (`final_strongpinn.py`, run once)

| Arm | What |
|---|---|
| P0 | baseline-recipe PINN, unedited |
| P1 | baseline-recipe PINN + H3 |
| S0 | stronger-recipe PINN, unedited |
| S1 | stronger-recipe PINN + H3 |
| C1-C4 | conventional methods, as frozen in `PLAN_conventional.md` |

## Criteria

- **PRIMARY.**  Mean `v_away` is lower for S1 than for S0, and mean `tt_fmm` for S1 is no more than 2% worse.
- **Co-primary.**  S1's mean `v_away` is lower than that of the best conventional method (lowest mean `v_away`
  among C1-C4), and S1's mean `tt_fmm` is no more than 2% worse than that method's.
- **Secondary:**
  - S0 against P0 on `tt_fmm` and `v_away`;
  - S1 against C3 per geology, with the number of runs where C3 is better on both;
  - results per geology.

Every run is reported.

## Recipe search record (`log/rpasses.jsonl`)

**Bug fix before any logged pass.**  Worker processes reset themselves to 4 threads on import: 16 threads on
4 CPUs.  The first attempt was stopped, and no pass had been logged.

Mean `tt_train_fmm` over A, C, M4, M5 (seed 0; truth-free):

| Pass | Recipe | `tt_train_fmm` |
|---|---|---|
| R1 | baseline: lam 1, 10000 steps, 2000 collocation points | 6.142 ms |
| R2 | lam 10 | 4.439 ms |
| R3 | lam 100 | 4.293 ms (the PINN's own data fit degrades, 2.7-3.3 ms) |
| R4 | lam 30, 20000 steps, 6000 collocation points | 3.449 ms |
| R5 | lam 100, 20000 steps, 6000 collocation points | **3.350 ms** |

**Frozen: R5.**  R4 and R5 differ by 0.098 ms, within the 0.1 ms tie margin, and cost the same.  The pre-registered
tie rule ("cheaper wins") does not separate them, so the lower mean was taken.  Disclosed.  The search stopped at 5
of 6 recipes.

## Outcome (run once, `log/final_strongpinn.jsonl`)

`v_away` (km/s) / `tt_fmm` (ms), mean of 3 seeds.  The conventional methods are deterministic.

| Geology | P0 baseline | P1 + H3 | S0 stronger | S1 stronger + H3 | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|---|---|---|
| F | 0.201 / 5.55 | 0.166 / 5.50 | 0.139 / 1.39 | 0.111 / 1.37 | 0.100 / 2.76 | 0.234 / 2.22 | **0.098 / 1.24** | 0.265 / 2.86 |
| G | 0.113 / 2.30 | 0.101 / 2.34 | 0.105 / 1.86 | **0.082** / 1.92 | 0.102 / 3.70 | 0.214 / 1.60 | 0.096 / **1.14** | 0.198 / 1.31 |
| M10 | 0.538 / 9.80 | 0.479 / 9.23 | 0.495 / 8.32 | 0.442 / 7.92 | 0.312 / 9.16 | 0.426 / 5.08 | **0.281 / 4.03** | 0.404 / 4.86 |
| **All 9** | 0.284 / 5.88 | 0.249 / 5.69 | 0.246 / 3.86 | **0.212 / 3.74** | 0.172 / 5.21 | 0.291 / 2.97 | **0.158 / 2.14** | 0.289 / 3.01 |

- **PRIMARY: PASS.**  On the stronger PINN, the frozen edit lowers `v_away` 0.2462 -> 0.2117 km/s (-14%), better on
  9/9 runs.  `tt_fmm` also improves, 3.858 -> 3.736 ms.  So the edit's benefit survives a better base model.
- **CO-PRIMARY: FAIL.**  The best conventional method, C3 (tomography with the structural prior), gets 0.158 km/s /
  2.14 ms against S1's 0.212 / 3.74.  C3 is better on both metrics in 5 of 9 runs.
- **The stronger recipe works.**  S0 against P0: traveltimes 5.88 -> 3.86 ms (-34%) and `v_away` 0.284 -> 0.246.
  On F it closes the traveltime gap almost entirely: 1.39 ms, against C3's 1.24.
- **Recipe and edit together:** from the baseline PINN to the stronger PINN plus edit, `v_away` 0.284 -> 0.212
  (-25%) and traveltimes 5.88 -> 3.74 ms (-36%).
- **Where the edited PINN wins.**  On G, S1 has the best velocity of every method: 0.082 against C3's 0.096 (-15%).
  Its traveltimes are worse there (1.92 against 1.14 ms).  On F it is close to C3 on both (0.111 / 1.37 against
  0.098 / 1.24).
- **Where it loses.**  Deep Marmousi (M10) is still far behind: 0.442 / 7.92 against 0.281 / 4.03.  It decides the
  overall mean.
- **Conclusion.**  A better-trained PINN plus the edit is competitive with conventional tomography on the simpler
  geologies.  It is the best on velocity for one of them, and still clearly behind in complex deep Marmousi.  The
  edit adds a reliable 14% on top of whatever base PINN it gets.
