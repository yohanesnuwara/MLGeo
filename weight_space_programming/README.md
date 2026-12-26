# Weight-space programming in geoscience

This folder is also published as a standalone repository:
[yohanesnuwara/weight-space-programming-in-geoscience](https://github.com/yohanesnuwara/weight-space-programming-in-geoscience).
In this copy, `harness.py` reads its training table (wells 15/9-F-11A and F-1B) from `../results/wells_for_training_demo.csv`.

**Question.** Can an LLM improve a neural network's prediction of the sonic log (DT) by *editing its weights
directly*, with no gradient descent and no fitting to target values, and does the improvement hold on wells it
has never seen?

The method follows [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs) ("Sparks of
Weight Space Programming"):

1. Diagnose a flaw by reading the network's weights and activations.
2. Write an edit as an explicit assignment to specific weights.  No optimizer, no `.fit()`, no solver on DT and
   no whole-tensor rescaling.
3. Compare the unedited and edited networks on held-out wells, using the same inputs and the same rows for both.
4. Fix the pass/fail rule before looking at the test well, and report failures as failures.

Data: Volve field (Norwegian North Sea).  Inputs are NPHI, RHOB, GR, log10 RT, PEF and CALI; the target is DT
in µs/ft.  Models: a small MLP (6-32-32-1, tanh) and TabPFN v3.5 (~219M weights, used in-context).

![Summary](figures/fig5_summary.png)

## Results

| Test | Unedited RMSE | Edited RMSE | Verdict |
|---|---|---|---|
| **MLP**, caliper-cut edit, blind well 15/9-F-5, 5 seeds | 8.17 | **6.56** (-20%) | **Supported.**  Better on all 5 seeds; also better than retraining without the caliper (7.61). |
| TabPFN, one edit chosen on design wells, blind F-5 | **4.76** | 4.80 | Failed. |
| TabPFN, editing *procedure*, nested leave-one-family-out (4 families) | 4.29 mean | **4.17** mean | Pre-registered rule met: RMSE better on 3 of 4 families, MAE better on 4 of 4. |
| TabPFN, editing procedure, fresh wells 15/9-19 (primary: 19SR, bad sonic removed) | **7.39** | 7.56 (+2.3%) | **Primary criterion failed.**  MAE better on all 3 wells; RMSE better on 19A (-6.1%), 19BT2 (-2.3%) and 19SR with all rows (-2.5%). |
| PINN tomography, weight solve W7 "layers first" (Claude-written), unseen Marmousi windows N10-N12, 9 networks | 0.267 km/s, 3.83 ms | 0.262 km/s, **3.04 ms** | **Edit helps** (and beats the untrained-network control), but conventional tomography C4 is better on velocity (0.211).  See `pinn_tomo/PLAN_weightsolve.md`. |

**Conclusion.**

* **MLP: the hypothesis holds clearly.**  A one-line weight edit, written from a diagnosis of the weights,
  lowered blind-well RMSE by 20%.  The network had learned a shortcut through the caliper log.
* **TabPFN: the hypothesis holds only in part.**  Gradient-free edits to 1,152 of its ~219M weights give a
  small, consistent MAE improvement on every unseen well and usually lower RMSE.  They did not lower RMSE on the
  well fixed in advance as the test, so the claim that editing reliably improves RMSE is not supported.

## What was edited

**MLP: cut the caliper input** (`edits/B1_cut_caliper.txt`; B1b also folds the caliper's training-set mean into
the first-layer bias).  The caliper measures hole size, not rock, yet the gradient-trained net leaned on it, at
about -13 µs/ft per standard deviation.  The edit is the single statement `W1[5, :] = 0`.

**TabPFN** (`edits_tabpfn/`).  The procedure chose this combination of two edits every time it was run:

* **E3, value path off** (`E3_linear_z_off.py`): zero the 3 "linear z-value" columns of the cell embedder,
  `x_embed.metadata_linear.weight[:, 0:3] = 0`.  That path is the only unbounded one, so out-of-range inputs
  extrapolated linearly.  The Fourier and rank encodings are kept.
* **n_eff, K=10, ICL layers 12-23** (`E_neff_k10_L1224.py`): each attention layer sharpens its attention as the
  number of context rows n grows, a rule learned on synthetic tables with independent rows.  Well-log rows are
  strongly autocorrelated, with a correlation length of 50-85 rows.  The edit shifts one bias so that the layer
  reads log(n/10) instead of log(n): `base_mlp.0.bias -= base_mlp.0.weight[:, 0] * log(10)`.

![TabPFN weights before / after / delta](figures/fig4_tabpfn_weights.png)

## Repository layout

| Path | Contents |
|---|---|
| `NOTEBOOK.md` | Full lab notebook: every pass, every rejected edit, every caveat, in the order it happened |
| `edits/`, `edits_tabpfn/` | The weight edits themselves (MLP edits as assignment statements, TabPFN edits as small Python functions) |
| `harness.py`, `tabpfn_harness.py`, `cv_harness.py` | Load data, apply edits to a copy of the weights, score |
| `mlp_7wells.py`, `blind_test_mlp7.py` | MLP caliper-cut CV and the one-shot F-5 blind test |
| `explore_tabpfn.py`, `cv_read.py`, `blind_test_tabpfn7.py` | TabPFN exploration (budgeted passes) and the F-5 blind test |
| `nested_cv.py` | Nested test of the TabPFN editing procedure |
| `build_blind19.py`, `final_test_19.py` | Fresh-well data and the pre-registered final test |
| `build_7wells.py` | Builds `data/volve_7wells.csv` from the Volve LAS files |
| `make_figures.py`, `make_weight_figure.py`, `make_summary_figure.py` | Figures in `figures/` |
| `data/` | Cleaned well-log tables used by every script |
| `log/` | Every scored pass and test (JSON lines) and saved predictions (`.npz`) |
| `networks/` | MLP weights (pretrained, edited and baselines) |

The one-shot test scripts (`blind_test_*.py`, `final_test_19.py`) refuse to run again once their log exists.

## Reproduce

```bash
pip install -r requirements.txt
```

The MLP experiments run on CPU in minutes:

```bash
python mlp_7wells.py cv
```

TabPFN needs the v3.5 checkpoint, which is gated on Hugging Face.  Set `HF_TOKEN`, and `TABPFN_TOKEN` if your
tabpfn version asks for it.  For example, the nested test (resumes from `log/nested.jsonl`):

```bash
python nested_cv.py
```

Rebuild the figures from the logs:

```bash
python make_summary_figure.py && python make_weight_figure.py
```

## Data

The well logs come from the Volve field dataset released by Equinor, via
[yohanesnuwara/volve-log2seismic](https://github.com/yohanesnuwara/volve-log2seismic) and the Volve well-log
archive.  The training wells are 15/9-F-1, F-1A, F-1B, F-11A, F-11T2, F-10 and F-5.  The fresh test wells are
15/9-19 SR, 19A and 19BT2.  A data-quality rule, `cv_harness.bad_sonic`, flags 10 m intervals whose median DT
falls more than 10 µs/ft below the Wyllie estimate.  The rule is applied identically to both models.
