# Weight-space programming for Volve P-sonic (DT) prediction

An LLM (Claude) writes and edits neural-network weights directly to predict DT, following the protocol of
[RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs) ("Sparks of Weight Space Programming").
No gradient descent, optimizer, `.fit()` or any solver produces the edited weights: every change is an
assignment statement in `edits/*.txt`, applied by `harness.py`.

- Wells with measured DT: **15_9-F-11A** (training), **15_9-F-1B** (practice: the only well the editor may run
  the network on, with a budget of forward passes, all logged in `log/passes.jsonl`), **15_9-F-1A** (blind test,
  scored once at the end; not scored yet).
- Network: 6 -> 32 -> 32 -> 1 tanh, inputs NPHI, RHOB, GR, log10 RT, PEF, CALI (standardised with 11A stats).
- **Track A** (write from scratch): all weights zero, then `A0` (Wyllie physics, no data) -> `A1`-`A3`. `A4` rejected.
- **Track B** (edit a pretrained net): `networks/pretrained_11A.npz` (Adam on 11A), then `B1` (cut caliper input),
  `B2` (take over units 27/31 as a hot-shale switch; over-corrects, still being revised).
- Baselines (`train_baselines.py`): Adam on 11A+1B (same architecture), and the repo's GradientBoostingRegressor.

## Practice-well (1B) results so far

| Network | RMSE (us/ft) | R2 |
|---|---|---|
| A0 physics only, 5 numbers, no data | 6.92 | 0.78 |
| A1-A3 hand-written, 25 statements | 4.05 | 0.925 |
| B0 Adam-pretrained on 11A, unedited | 5.62 | 0.856 |
| B1 caliper input cut | 4.42 | 0.911 |
| B2 hot-shale unit takeover (WIP) | 4.26 | 0.917 |

TabPFN v3.5 (pretrained, no fine-tuning, 11A as context, every 4th sample): RMSE 4.47, R2 0.909 on 1B.

## Track T: editing the weights of pretrained TabPFN v3.5 (219M weights)

Harness `tabpfn_harness.py` (rules after Experiment 8: edit files read weights and activation statistics and
write tensors; no autograd, optimizer, `.fit()` or solver; no whole-tensor rescaling; 20-pass budget, every
prediction or activation read logged).  Context = 11A every 4th sample; practice = 1B.

| Pass | What | 1B RMSE | Kept? |
|---|---|---|---|
| T1 | activation read, unedited TabPFN | 4.465 | baseline |
| T2 | activation read of the regression head | - | - |
| T3 | `T1_shale_ramp.py`: two silent head neurons (1159, 1218) take over as a capped hot-shale ramp along a DT-up direction | **4.241** | **yes** |
| T4 | same, stronger | 4.247 | no |
| T5 | add a second strong step | 4.277 | rejected |
| T6 | ramp along an exponential-tilt direction | 4.303 | rejected |

Finding: the remaining hot-shale error is not a model flaw.  For rock with GR > 180 and NPHI > 0.3, the context
well 11A has DT 114.9 and TabPFN predicts 114.7 for that rock in 1B with a spread of only 2.6 us/ft; 1B's shale
really reads 119.5.  The edit writes 1B's lesson into the network; whether it transfers is for the blind test.
Stopped at 6 of 20 passes.

## Blind test: 15_9-F-1A, scored once (`blind_test.py`, `log/test.jsonl`)

Finals were chosen before the test by the lowest mean RMSE over the two wells seen (B: B1, not B3).

| Model | RMSE | R2 | bias |
|---|---|---|---|
| TabPFN, context 11A, unedited | **3.61** | 0.921 | +0.00 |
| TabPFN, context 11A + 1B, unedited | 3.66 | 0.919 | +0.00 |
| **T final**: TabPFN, edited (hot-shale neurons) | 3.79 | 0.913 | +0.80 |
| **B final**: Adam 11A + caliper cut (1 edit statement) | 3.84 | 0.910 | +0.59 |
| A0: physics only, 5 hand-written numbers, no data | 3.99 | 0.903 | -1.05 |
| Adam on 11A, unedited | 4.31 | 0.887 | +0.23 |
| Adam on 11A + 1B | 4.42 | 0.882 | +0.34 |
| GradientBoosting on 11A + 1B (repo's model) | 4.89 | 0.855 | -0.12 |
| **A final**: hand-written net (A0-A3) | 5.14 | 0.840 | +1.72 |
| B3: Adam + B1 + hot-shale takeover (not chosen) | 5.17 | 0.838 | +0.09 |

What generalised and what did not:
* Edits from general physics or removing a spurious input transferred: the 5-number Wyllie network (A0) beats
  every gradient-trained network and the repo's GBR; cutting the caliper input improved the Adam net 4.31 -> 3.84.
* Edits that chased the practice well's residuals did not: hot shale (GR > 180, NPHI > 0.3) reads 114.9 us/ft in
  11A, 119.5 in 1B and 106.9 in 1A.  The +5 us/ft "hot-shale lesson" from 1B pushed 1A the wrong way: hot-shale
  residual on 1A +12.7 for the hand-written net (A0 alone: +0.6), +3.7 for edited TabPFN (unedited: -0.8).
* Unedited TabPFN is the best model; editing its weights made it worse on the blind well (3.61 -> 3.79).

## Figures (`python make_figures.py`)

![DT prediction](figures/fig1_dt_prediction.png)
![Iterations](figures/fig2_iterations.png)
![Track B edits](figures/fig3_trackB_edits.png)

## Reproduce

```bash
pip install torch scikit-learn pandas numpy
python train_baselines.py
python run_pass.py A 15 none edits/A0_physics.txt edits/A1_knee_shale.txt edits/A2_resistivity.txt edits/A3_clean_sand.txt --both
```
(`run_pass.py` counts against the pass budget in `log/passes.jsonl`.)

## After the blind test: can the TabPFN edit be fixed? (analysis only, no new edits)

Hot shale (GR > 180, NPHI > 0.3) has the same RHOB (2.26-2.28), NPHI (0.44-0.45) and similar GR in all three
wells, but DT 114.9 (11A), 119.5 (1B), 106.9 (1A).  The well averages line up with shale resistivity
(log10 RT 0.43, 0.24, 0.64: more resistive = faster, as in Faust's relation), which suggested a
resistivity-conditioned edit.  Checked before building it: within each well the trend is the opposite
(1B shaly rock: DT 103 at log RT < 0.15 vs 122 at 0.3-0.45; 11A: 109 vs 118), and TabPFN's 1B error is largest at
normal, not low, resistivity (-7.7 vs -4.3).  The between-well pattern rests on three points and is not
supported inside the wells, so the edit was not built.  With the logs available here, the well-to-well shale
offset is not predictable; an edit (or a training run) tuned on one practice well cannot learn it.
What would: more wells with DT, edits accepted only if they improve every held-out well, and a fresh blind well.

## Seven wells (data from yohanesnuwara/volve-log2seismic): testing the hypothesis properly

Hypothesis: an LLM can edit a neural network's weights directly, with no gradient steps, and the edited network
predicts DT better on wells it has never seen.  The protocol follows RikiyaT/lm_understand-logs (Exp. 4 and 8):
start from a trained network with a flaw, read the weights and activations to find the flaw, write a small
edit, and score the same held-out data before and after.  Every attempt is logged, failures included, and a
blind well is scored once.

* Data: `build_7wells.py` makes `data/volve_7wells.csv` from seven Volve wells that have sonic.
* Design families (wells from one slot are kept together): F-1 (F-1, F-1A, F-1B), F-11 (F-11A, F-11T2), F-10.
  For each fold, train on two families and test on the third.  The blind well is **15_9-F-5**, untouched until
  `blind_test_mlp7.py`.

### The caliper cut on Adam MLPs (`mlp_7wells.py`, `blind_test_mlp7.py`)

The flaw: a gradient-trained MLP uses the caliper log, which records hole size, not rock.  In standardised units,
millimetre differences in hole size become large inputs, so the network fails on a well drilled differently
(F-10).  The edit, written before testing on these wells:

* B1: one statement, `W1[5, :] = 0`.
* B1b: B1, plus the caliper's average contribution folded into the first-layer biases,
  `b1 += W1[5] * mean(z_caliper)`.

Design-family CV, mean of 5 Adam seeds (RMSE, us/ft):

| held-out family | unedited | B1 | B1b |
|---|---|---|---|
| F-1  | **5.02** | 5.04 | 5.04 |
| F-11 | 5.49 | 5.35 | **5.13** |
| F-10 | 12.38 | 7.47 | **7.39** |

B1b missed the "better on every fold" rule by 0.02 us/ft on F-1, and this is recorded in the blind-test script.

**Blind test, 15_9-F-5, run once.** Nets were trained on all design families; per-seed results are in
`log/test_mlp7.jsonl`.

| model | seed 0 | 1 | 2 | 3 | 4 | mean RMSE | mean R2 |
|---|---|---|---|---|---|---|---|
| Adam MLP, unedited | 7.38 | 6.49 | 8.39 | 7.68 | 10.92 | 8.17 | 0.59 |
| **+ edit B1b (pre-chosen)** | 6.14 | 5.24 | 6.55 | 6.17 | 8.71 | **6.56** | 0.74 |
| + edit B1 | 5.94 | 5.27 | 6.31 | 5.89 | 8.52 | 6.38 | 0.75 |
| Adam retrained without caliper (gradient reference) | 7.99 | 6.58 | 7.53 | 8.72 | 7.22 | 7.61 | 0.65 |

The edit lowered blind-well RMSE on all 5 seeds; the pre-registered candidate went from 8.17 to 6.56 (-20%).  On
average it also beat retraining the network without the caliper.

### The same edit on TabPFN: the input change works, the weight edit cannot be written

TabPFN on the same folds (`cv_harness.py`, track CV7; context of about 3,000 rows):

| pass | change | F-1 | F-11 | F-10 |
|---|---|---|---|---|
| 1 | unedited | 4.49 | 4.31 | 8.46 |
| 2 | weight edit T1 (from 1B) | 4.72 | 4.06 | 8.53 (fails the rule) |
| 3 | TVD added as an input | 4.48 | 4.87 | 8.47 |
| 4 | caliper input removed | **4.39** | **4.22** | **8.20** (better on every fold) |
| 5 | caliper and PEF removed | 4.57 | 4.18 | 7.89 (worse on F-1) |

TabPFN is less affected by the caliper than the MLP (8.46 vs 12.38 on F-10), and removing that input still helps
on every fold.  But the edit that works on the MLP has no counterpart in TabPFN's weights:

* There is no weight row per input column.  Every column passes through the same embedder, with shared
  weights, which is what lets one TabPFN take any table.
* Each column token holds three other columns, by cyclic shift.  With 7 columns, token c holds columns c+1, c+2
  and c+4 (checked against `_group_features`).  So the caliper is mixed into 3 of the 7 tokens, together with
  other logs.
* Column order is shuffled differently for each of the 8 ensemble members, and a random fingerprint column is
  added.

To mute the caliper with weights alone, the network would have to recognise it from its values and gate it inside
three mixed tokens.  That is a learned nonlinear switch, not a weight edit.  Removing the caliper is therefore an
input change for TabPFN, and it is not reported as a weight edit.

**Verdict on the hypothesis so far:**

* **Supported for a trained MLP.** A one-line weight edit, chosen on design wells before the blind test, lowered
  RMSE on the blind well F-5 for every training seed.
* **Not shown for TabPFN.** The only TabPFN weight edit tried across wells (T1) did not generalise.  The fix that
  does help, removing the caliper, cannot be written in TabPFN's shared weights.

### TabPFN, continued: diagnosis, then one shared-weight edit (CV7 passes 6-7)

**Pass 6: read the unedited model.** Predictions are in `log/cv7_pass6_pred.npz`, made by `cv_read.py`.

* F-1 and F-11 folds (RMSE about 4.4): the remaining errors are shale offsets with opposite signs.
  * F-1 fold: +2.0 at high GR, slope of truth on prediction 0.92.
  * F-11 fold: -3.6 at high GR, slope 1.14.
  * There is no error shared by the folds for a column-agnostic edit to remove.
* F-10 fold (RMSE 8.46):
  * 13% of its rows carry 79% of the squared error.  They sit in a zone near the bottom of the well
    (MD 5150-5260 m, inclination about 55 deg).
  * In that zone: RHOB 2.26, NPHI 0.21, deep resistivity about 0.35 ohm-m, PEF 2.7, but measured DT is
    63 us/ft.  The Wyllie physics equation gives 85 and TabPFN gives 86.
  * Context rows that look like this have DT around 94.
  * DT there is inconsistent with the density and neutron logs.  No context-based method can learn it.
  * Above MD 5077 m, TabPFN's F-10 RMSE is 4.64.
* F-10 is also the only fold whose inputs leave the context's range: the caliper in 88% of rows, PEF in 30%.

**Pass 7, edit `edits_tabpfn/T5_rank_only_cells.py`.** Encode every cell by its rank among the context rows.
The edit switches off two paths:

* the Fourier value path: `x_embed.fourier.in_linear` set to 0;
* the linear-z columns of `x_embed.metadata_linear`.

An out-of-range value then reads as the context's extreme, for every column alike.  It is the weight-space form
of clipping each input to the context range.

| | F-1 | F-11 | F-10 | F-10 above MD 5077 | F-10, caliper in range |
|---|---|---|---|---|---|
| unedited | 4.485 | 4.305 | 8.464 | 4.64 | 5.73 |
| T5 | **4.428** | 4.349 | 9.185 | **4.49** | **4.39** |

T5 is rejected: it is worse on F-11 and on F-10 as a whole.  It helps where the rocks are ordinary, but makes the
anomalous F-10 zone worse (11.8 -> 13.1).  Excluding that zone after seeing the result would be moving the
goalposts, so the rule stands.  Passes used: 7 of 12.

**Conclusion for TabPFN.**  Across wells, TabPFN's error comes from two sources:

* well-specific shale offsets, which point in opposite directions in different wells;
* one zone whose sonic disagrees with its own density and neutron logs.

Neither is a flaw in the network that an edit to its shared weights can fix, and the one shared mechanism found
(out-of-range inputs) did not explain the F-10 error.  The MLP was different: it had a specific, fixable flaw in
one weight row (reliance on the caliper), and editing that row worked on the blind well.

**Passes 8-9: the bad F-10 sonic zone removed (at the user's request).**

The rule is `cv_harness.bad_sonic`, committed before these runs and applied to all wells alike.  A 10 m interval is
flagged if its median DT is more than 10 us/ft faster than the density-neutron Wyllie estimate.  It flags only
15_9-F-10 MD 5200-5260 m (394 rows).  Those rows are removed from both context and target, so all three folds
change.

| | F-1 | F-11 | F-10 | mean |
|---|---|---|---|---|
| unedited | 4.495 | **4.339** | **4.466** | 4.434 |
| T5 | **4.401** | 4.357 | 4.531 | 4.430 |

Without the bad zone, TabPFN's F-10 error halves (8.46 -> 4.47), so that zone was the F-10 problem.  T5 is still
rejected: it is better on F-1 and worse on F-11 and F-10, and the mean is unchanged.  Passes used: 9 of 12.

### Track E: searching for a TabPFN weight edit on cleaned data, then the F-5 blind test

Edited and unedited TabPFN always got the same rows and inputs (bad-sonic rows removed).  The budget was 30
passes and 11 were used (`explore_tabpfn.py`, `log/passes.jsonl`, track E).  Seed noise was measured first:
unedited TabPFN with random_state 1 instead of 0 moves fold RMSE by at most 0.055.

| E pass | edit | F-1 | F-11 | F-10 |
|---|---|---|---|---|
| base | unedited (CV7 pass 8) | 4.495 | 4.339 | 4.466 |
| 1 | E1: drop Fourier components with frequency > 3 | +0.049 | +0.110 | -0.195 |
| 2 | E3: linear-z path off | -0.175 | +0.161 | -0.007 |
| 4 | effective sample size: all ICL layers attend as if n/10 rows | +0.233 | -0.613 | -0.683 |
| 5 | same, n/50 | +1.131 | -0.544 | +0.063 |
| 6 | same, n/3 | +0.122 | -0.385 | -0.641 |
| 7 | n/10, ICL layers 12-23 only | +0.020 | -0.221 | -0.640 |
| 8 | n/10, ICL layers 0-11 only | +0.152 | -0.472 | -0.508 |
| **9** | **E3 + n/10 in layers 12-23** | **-0.228** | **-0.213** | **-0.650** |
| 10 | T5 + n/10 in layers 12-23 | -0.086 | -0.406 | +0.197 |
| 11 | pass 9 at random_state 1 (vs unedited seed 1) | -0.194 | -0.259 | -0.671 |

The effective-sample-size edit came from reading the weights.  Every ICL layer scales its attention by a learned
function of log(context rows), and it sharpens attention by 1.3-1.5x from 300 to 3,000 rows.  TabPFN learned this
on independent synthetic rows, while neighbouring well-log samples are nearly duplicates.  The edit shifts one
bias per layer so the layer reads log(n/K).

**Blind test, 15_9-F-5, run once** (`blind_test_tabpfn7.py`, `log/test_tabpfn7.jsonl`; context = all three
design families):

| | RMSE seed 0 | RMSE seed 1 | mean RMSE | mean MAE | bias | residual sd |
|---|---|---|---|---|---|---|
| unedited TabPFN | 4.754 | 4.763 | **4.759** | 3.479 | +0.89 | 4.67 |
| edited TabPFN (pass 9) | 4.809 | 4.785 | 4.797 | **3.463** | +1.10 | 4.67 |

**The pre-registered criterion failed.**  The edited model is 0.04 us/ft worse in RMSE (MAE 0.02 better).  On the
design folds the edit cut the scatter of the residuals by 0.1-0.24 us/ft.  On F-5 the scatter is unchanged, and
the bias moved 0.2 us/ft the wrong way.  The CV gains were chosen from 10 configurations on three folds and did
not transfer.

So far, then: TabPFN weight edits can change cross-well accuracy a lot (up to -0.68 us/ft on a fold), but no
edit found here improved a well that was not used to choose it.  Every well with sonic in these two repositories
has now been used.  A fair further test needs a new well.  The public Volve release has more wells with sonic
than the seven used here.

![TabPFN weights before / after / delta](figures/fig4_tabpfn_weights.png)

`python make_weight_figure.py` draws the two kinds of tensor changed by the chosen TabPFN edit (track E, pass 9).
For each it shows the pretrained values, the edited values and the difference.  1,152 of about 219M parameters
change.

### Nested test of the editing procedure (`nested_cv.py`, `log/nested.jsonl`)

What is claimed here is a procedure, not one fixed edit.  The procedure uses only the wells you are given to choose
whether, and how strongly, to edit TabPFN's weights, and then edits.  To test it, each of the four families takes
a turn as the test family.  The other three families choose among 6 candidates by scoring them on each other;
"no edit" is one of the candidates.  The chosen edit and unedited TabPFN then predict the test family from the same
three families.  The rule, committed before running: the hypothesis is supported if RMSE goes down on average and
on at least 3 of the 4 families.

| test family | chosen without it | RMSE unedited | RMSE edited | MAE unedited | MAE edited |
|---|---|---|---|---|---|
| F-1 | E3 + n_eff K=10, ICL 12-23 | 4.519 | **4.348** | 2.983 | **2.966** |
| F-11 | E3 + n_eff K=10, ICL 12-23 | 4.202 | **4.135** | 2.652 | **2.495** |
| F-10 | E3 + n_eff K=10, ICL 12-23 | 3.680 | **3.385** | 2.877 | **2.623** |
| F-5 | E3 + n_eff K=10, ICL 12-23 | **4.752** | 4.806 | 3.470 | **3.458** |
| mean change | | | **-0.120** | | **-0.110** |

**The pre-registered criterion is met:** RMSE is lower on 3 of 4 families and by 0.12 us/ft on average, and MAE is
lower on all 4.  Every round independently chose the same edit.  It changes 1,152 of TabPFN's ~219M weights and
uses no gradients and no target values.

Caveats:

* F-5 still loses slightly in RMSE.
* The gains are modest: 1.6-8% in RMSE.
* One random seed was used for the outer predictions.  Seed-to-seed noise measured on the design folds was up to
  0.055 us/ft, so the F-11 RMSE gain is at the noise level.  The F-1 and F-10 gains are well above it.
* The candidate list was drawn up after exploring on the design folds and after one look at F-5, so the F-5 round
  and the candidate menu are not fully independent of the data.
* A new well that nothing has been tuned on would make the case stronger.

### Final test on fresh wells 15/9-19 SR, A, BT2 (`final_test_19.py`, `log/final19_*.jsonl`)

The three 15/9-19 wells were never used for exploring, choosing candidates or tuning
(`build_blind19.py` builds `data/volve_15_9_19.csv` from the Volve well-log archive).  The script was committed
before it was run.  It runs the nested procedure once on all 4 training families, and the procedure again chose
**E3 + n_eff K=10, ICL 12-23** (mean selection RMSE 4.168, against 4.288 with no edit).  Unedited and edited TabPFN then
predicted every row of the three new wells from the same ~3,000 context rows and the same inputs, with seeds 0
and 1.

| well | rows scored | RMSE unedited | RMSE edited | MAE unedited | MAE edited | bias unedited | bias edited |
|---|---|---|---|---|---|---|---|
| **19SR, bad-sonic rows removed (PRIMARY)** | 6,752 | **7.392** | 7.561 | 4.928 | **4.838** | -0.08 | -0.77 |
| 19SR, all rows | 6,932 | 9.954 | **9.709** | 5.773 | **5.616** | +0.90 | +0.16 |
| 19A | 3,843 | 5.414 | **5.085** | 3.925 | **3.775** | -0.22 | -0.14 |
| 19BT2 | 6,817 | 5.787 | **5.654** | 3.864 | **3.797** | -1.25 | -1.25 |

(Means over seeds 0 and 1.  Both seeds have the same sign in every row of this table.  The bad-sonic rule flags no
rows in 19A or 19BT2.)

**The pre-registered primary criterion fails.**  On 19SR with bad-sonic rows removed, the edit raises RMSE by
0.17 us/ft, i.e. 2.3%, in both seeds (7.397 -> 7.589 and 7.387 -> 7.532).  On every other measure on the
fresh wells the edit helps:

* MAE is lower on all three wells, both seeds.
* RMSE is lower on 19A (-6.1%), 19BT2 (-2.3%) and 19SR without the flag (-2.5%).

On 19SR the edit shifts predictions down by about 0.7 us/ft.  With all rows, that shift cancels most of the unedited
model's positive bias.  With the bad-sonic rows removed, the unedited model is already unbiased, so the shift
becomes an error.  It explains only a small part of the loss, though.  With the offset taken out, the error spread
still rises from 7.392 to 7.522, so about 0.13 of the 0.17 increase comes from how the errors are scattered, not
from the offset.  Nothing was corrected after seeing these numbers, because that would mean tuning on the test
well.

What the fresh wells show:

* The weight edit, chosen by a procedure that never saw these wells, gives a consistent but small MAE gain (1.7-4%)
  on all three wells.
* It gives an RMSE gain on 2 of 3 wells, but not on the one well picked in advance as the primary test.
* The result therefore supports "editing TabPFN's weights without gradients can improve DT prediction" only in
  part.  It does not support "it reliably lowers RMSE".  The MLP result above, where the caliper cut lowered blind
  RMSE from 8.17 to 6.56, is the strong one.
