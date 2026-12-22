# MLGeo

This repository is my exploration on bringing machine learning to geoscience use cases. One of the datasets is Volve oil field open dataset disclosed by Equinor since 2018. For more information about this dataset and how to access the original database, see [here](https://www.equinor.com/en/how-and-why/digitalisation-in-our-dna/volve-field-data-village-download.html).

## Can an LLM modify weights of neural network for DT log prediction? ([folder](weight_space_programming))

**Idea:** In this experiment the LLM does not train a model.  Instead it reads a network's weights, diagnoses a
flaw, and edits specific weights by hand: no gradient descent, no fitting to the target log.  The method follows
[Sparks of Weight Space Programming](https://github.com/RikiyaT/lm_understand-logs).  Each edited model is
compared with the unedited one on wells held out from all tuning, using the same inputs.  The pass/fail rule is
fixed before the test well is scored.

**Setup:**

* Volve wells 15/9-F-1, F-1A, F-1B, F-11A, F-11T2, F-10 and F-5 are used for design and blind tests.
* Wells 15/9-19 SR, 19A and 19BT2 are kept as fresh wells that were never looked at during design.
* Inputs: NPHI, RHOB, GR, RT, PEF and CALI.  Target: DT.
* Models: a small MLP (6-32-32-1) and TabPFN v3.5 (~219M weights).

**Result:**

* **MLP:** one edit, cutting the caliper input (`W1[5, :] = 0`), lowered blind-well (F-5) RMSE from 8.17 to
  6.56 µs/ft (-20%), on all 5 seeds.
* **TabPFN:** two edits change 1,152 of its ~219M weights:
  * the cell embedder's unbounded value path is switched off;
  * the attention is told the context holds fewer independent rows than it does, because well-log rows are
    autocorrelated.

  MAE improved on every fresh well.  RMSE improved on 19A (-6.1%) and 19BT2 (-2.3%).  On the pre-registered
  primary well, 19SR with bad sonic removed, RMSE rose from 7.39 to 7.56, so the TabPFN claim is only partly
  supported.

![Edited vs unedited](weight_space_programming/figures/fig5_summary.png)

![TabPFN weights before / after / delta](weight_space_programming/figures/fig4_tabpfn_weights.png)

Early phase: before any editing, the LLM wrote a whole network by hand, with 21 non-zero weights based on the Wyllie
equation and no gradients.  On practice well 15/9-F-1B it matched or beat TabPFN and an Adam-trained net:

![DT prediction](weight_space_programming/figures/fig1_dt_prediction.png)

The full lab notebook, with every pass, rejected edit and caveat, is in
[weight_space_programming/NOTEBOOK.md](weight_space_programming/NOTEBOOK.md).

**Follow-up: PINN eikonal tomography** ([folder](weight_space_programming/pinn_tomo))

The same protocol was applied to a PINNtomo-style physics-informed network for seismic traveltime tomography.
The networks were trained on synthetic 2D geologies, and the edits were designed on one geology and tested once on
a blind one.

* **What the diagnosis found.**  The flaw is spread over the network, so no in-tensor weight edit was found.
* **The edit.**  A training-free structural edit enforces source-receiver reciprocity, which the trained PINN was
  never told.
* **The blind result.**  Held-out traveltime RMSE fell from 2.05 to 1.90 ms (-7.5%), better on all 3 seeds.  It
  beat 500 more Adam steps (2.05) and retraining with a reciprocity loss (2.08).
* **Marmousi (frozen edit, 3 windows x 3 seeds).**  Mean held-out RMSE fell from 5.28 to 5.07 ms (-4.0%), better
  on 9/9 runs; a source-smoothing placebo was worse on every run.  Retraining with a reciprocity loss did better
  still here (4.87 ms), so the edit's advantage on complex models is only that it needs no retraining.
* **Well-log velocity edits (pre-registered, blind test FAILED).**  An edit using a synthetic sonic log from one
  well improved velocity away from the well on synthetic geology C (-12%), but not on folded Marmousi windows (mean
  0.297 -> 0.300 km/s, better on 4/9 runs).  Retraining with the log did no better there.  One well needs
  structural information (horizons) to be carried away from the well.
* **Horizon-guided well-log edit (pre-registered, blind test PASSED).**  Carrying the log along interpreted
  horizons improved velocity away from the well on 9/9 blind runs (0.471 -> 0.408 km/s, -13%) with traveltimes
  unchanged.  But the conventional log-along-horizons model, with no PINN, was more accurate still: the edit improves
  PINNs, and has not yet been shown to beat conventional methods.
* **Against conventional methods (pre-registered, FAILED).**  With the same picks, log and horizons, grid
  tomography regularised toward the log-and-horizon model was as good or better on velocity (blind 0.320 against
  0.330 km/s for the edited PINN), and far better on traveltimes (2.6 against 8.6 ms).  The edited PINN won clearly
  only on one synthetic geology.  The bottleneck is the base PINN's fit to the data, not the edit.
* **A stronger base PINN (pre-registered).**  A recipe chosen without truth (eikonal weight 100, longer
  training) cut traveltime error 34%.  The frozen edit still improved it on 9/9 blind runs (PASS: 0.246 -> 0.212
  km/s).  Conventional tomography with the same well and horizons still won overall (0.158 km/s / 2.1 ms against
  0.212 / 3.7).  The edited PINN won on velocity for one geology and was far behind in deep Marmousi.
* **The limit.**  The edit improves traveltime prediction, not the velocity image.
* **Velocity-network weight edits** (in-tensor, no wrapper): five design passes found no edit that met the
  pre-registered rule.  The best one cut velocity error by 19-38% on 2 of 3 seeds but did nothing on the third and
  made traveltimes worse.  The blind geology was therefore not used.

![PINN tomography](weight_space_programming/pinn_tomo/figures/fig_pinn_tomo.png)

![Marmousi](weight_space_programming/pinn_tomo/figures/fig_marmousi.png)

![Well-log test](weight_space_programming/pinn_tomo/figures/fig_welllog.png)

![Horizon test](weight_space_programming/pinn_tomo/figures/fig_horizon.png)

![Conventional comparison](weight_space_programming/pinn_tomo/figures/fig_conventional.png)

![Stronger PINN](weight_space_programming/pinn_tomo/figures/fig_strongpinn.png)

## P-sonic (DT) log prediction in well 15/9-F-11B and 15/9-F-1C ([Notebook](https://github.com/yohanesnuwara/volve-machine-learning/blob/main/notebook/volve_p_sonic_prediction_final.ipynb))

> I was glad to be invited by NEUSTRA community in collaboration w/ SPE Alexandria University in Egypt in October 29, 2020, where I shared this work and presented a demo. You can see the notebook [here](https://github.com/yohanesnuwara/volve-machine-learning/blob/main/notebook/demo_volve_soniclog_prediction.ipynb) as a shortened version from the original notebook above.

**Background:** Two wells (well 15/9-F-11B and 15/9-F-1C) don't have P-sonic log. 

**Workflow:**

* Well 15/9-F-11A, 15/9-F-11A, and 15/9-F-1B are used as training data.
* The training data are normalized using Yeo-Johnson method of power transformation, and outliers have been removed using One-Class SVM method.
* Regressors in *Scikit-Learn* used are: Linear Regression, Random Forest, Support Vector Machine, Decision Tree, Gradient Boosting, and K-Nearest Neighbors.
* Best performance achieved by Gradient Boosting.
* Hyperparameter tuning showed the best hyperparameter of GB as follows; `n_estimators`=1,000 and `max_depth`=100
* Average R² and RMSE score achieved are .95 and .12 

**Result:**

The predicted results are written in CSV files; well [15/9-F-11B](https://github.com/yohanesnuwara/volve-machine-learning/blob/main/results/15_9-F-11B_Predicted_DT.csv) and [15/9-F-1](https://github.com/yohanesnuwara/volve-machine-learning/blob/main/results/15_9-F-1C_Predicted_DT.csv)

![final-well2](https://user-images.githubusercontent.com/51282928/96087823-aea53500-0eee-11eb-869f-594ff579d528.png)

## Lithology prediction from drilling data
