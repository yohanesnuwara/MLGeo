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
