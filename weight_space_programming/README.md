# Weight-space programming for Volve P-sonic (DT) prediction  — work in progress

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

Remaining: revise B2, blind-test all models on 1A, final write-up.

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
