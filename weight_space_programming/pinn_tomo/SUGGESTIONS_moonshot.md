# How to improve the moonshot result: suggestions for a local GPU run

## Where things stand

The blind test of the moonshot study (`PLAN_moonshot.md`) had a split result:

- **Velocity:** every PINN arm beat every conventional method on velocity away from the well.  The best edited PINN
  scored 0.332 km/s against 0.466 km/s for the best conventional method, tomography plus kriging.
- **Traveltimes:** every PINN arm lost on held-out traveltimes.  Grid tomography scored 3.63 ms; the best PINN by
  traveltime, the stronger PINN, scored 5.08 ms.

Both registered claims, PARITY and MOONSHOT, therefore failed on traveltimes.

**Correction, from a check on the saved networks (`log/diag_capacity.txt`).**  The first cause below is wrong as
first written: the eikonal residual is only about 1-2%, and traveltimes through the PINN's own velocity match the
traveltime network's.  The real gap is **generalisation between shots**:

- The PINN fits its training picks at the noise level, about 2.2-2.6 ms against 2 ms of noise.  M10 is the
  exception at 3.65 ms.
- It predicts held-out shots worse than grid tomography, which fits the same 5 shots: on N1, 6.1 ms against 4.9.
- Tomography's explicit smoothing, with its strength chosen so the misfit matches the noise level, generalises
  better than the PINN's built-in smoothness bias.

So **A1 is deprioritised**.  The new top priorities are:

- **reciprocity** (A0);
- **explicit, noise-calibrated regularisation of v** (A0b);
- **a network-size scaling study** (C9b).

A bigger network helps only where training fit is not yet at the noise level.

### A0. Reciprocity

Hold T(s -> r) = T(r -> s) for surface pairs.  The held-out shot positions are also receiver positions, so this gives
the PINN information there without using held-out data.  Reciprocity was the subject of the first study
(`PLAN.md`, which passed blind test B).  There, an LLM edit improved reciprocity, with a reciprocity loss
(`recip_lam` in `core.train`) as its control.

### A0b. Explicit smoothness of v, calibrated to the noise

Add lam_r * mean(|grad v|^2) at collocation points.  Choose lam_r by the discrepancy principle: the training pick
misfit should be about 2 ms.  This is the PINN version of what makes C2 generalise.

### C9b. Scaling study (design data only)

- v-net width: 32, 64, 128, 256.
- v-net depth: 3, 5, 8.
- T-net width: 64, 128, 256.
- 8 seeds each.
- Plot training fit, held-out traveltime and `v_away` against size, with and without A0b.

**Three causes, in order of size (first version; see the correction above)**

1. **The velocity network fits the picks only indirectly.**  The traveltime network fits the picks.  The velocity
   network follows it only through the eikonal residual, so traveltimes computed through the PINN's own velocity
   drift.  Tomography minimises that misfit directly.
2. **The log-and-horizon prior was poor on the blind model.**  The horizon tracker zigzags on steep, faulted slices,
   and on N2 the carried log extends a fast bed past where it ends.  A fixed prior weight cannot tell good prior from
   bad.
3. **Only 8 design passes, 1 seed each, on 1 CPU core per network.**  That is too little search to tune anything
   carefully.

**What a GPU changes**

- A GPU fixes cause 3 directly.  It does not by itself fix causes 1 and 2: those need method changes, listed below.
- **Don't expect a single 2D run to be much faster.**  Each network is small, with a few thousand weights.  The gain
  comes from training many networks at once, using far more collocation points, L-BFGS, and 3D.
- **6 GB of memory is plenty for these networks.**  Memory starts to matter for 3D wavefields or full-waveform
  inversion (FWI).

## Suggestions, ranked by expected effect on the traveltime gap

### A. Make the PINN's velocity fit the traveltimes directly (cause 1, the biggest)

1. **Make traveltimes consistent with the velocity at the end of training.**
   - After the usual training, run a phase that freezes the velocity network.
   - Re-fit the traveltime network to the eikonal equation only, with no data term and dense collocation points.
   - Then score the data misfit of that traveltime field, and alternate the two steps.
   - This removes the gap between "T fits the picks" and "v explains the picks".
2. **Factored eikonal with a known near-source solution.**  Write T = T0 · tau, where T0 is the straight-ray time in
   a reference velocity (PINNeik, Waheed et al. 2021).  Our T = d · softplus is only partly factored.
3. **Adaptive collocation (residual-based adaptive refinement, RAR).**  Add collocation points where the eikonal
   residual is large, and along the ray paths of the picks.
   - Uniform random points waste most of the effort where no rays go.
   - On a GPU, 50k-200k points per step is cheap.
4. **Adam, then L-BFGS polishing,** with the eikonal weight raised gradually (100 -> 1000+).  This is the standard
   way to get PINN residuals down by orders of magnitude.
   - Use float32 with **TF32 off**: `torch.backends.cuda.matmul.allow_tf32 = False`.
   - Run a float64 check on one geology.
5. **Optional, outside the "pure PINN" rule:** a differentiable eikonal solver (fast sweeping in torch) as an extra
   data loss for the velocity network.  This is not a tomography warm start, but it is a hybrid, so register it as a
   separate arm.

### B. Use the prior only where it agrees with the data (cause 2)

6. **Data-adaptive prior weight.**
   - Split the prior into segments: horizon by horizon, and in blocks of distance from the well.
   - Do a short training pass, then measure each segment's effect on the misfit to the training picks.
   - Down-weight the segments that make it worse.
   - The weights are learned from picks only, never from the truth.
7. **Horizon quality control.**  Score each tracked horizon by its smoothness and the tracker's confidence, and drop
   or down-weight the bad ones.  The blind slices N1 and N3 show the tracker failing.
8. **A gated edit.**  Apply the H3-style blend only where it lowers the truth-free traveltime misfit on training
   picks, as in the earlier `L3_prior_checked_by_picks` idea.  The LLM writes the gate rule; the data decides where
   it applies.

### C. Use the compute for search and stability (cause 3)

9. **Ensembles.**
   - Train 8-32 seeds per configuration at once.  Use `torch.func.stack_module_state` with `vmap`, or simply larger
     batched tensors.
   - Report the mean model and its spread.
   - Choose models by the truth-free `tt_train_fmm` metric, never by `v_away`.
10. **Larger, honest hyperparameter search.**
    - Run Optuna or a grid over lam, the learning rate, the network's width and depth, the Fourier sigma (try 0.5-2
      or a ramp; sigma 4 failed), the prior weight schedule and the fine-tune length.
    - The objective is `tt_train_fmm` on design geologies only.
    - Freeze the choice, then run one blind test on fresh data (see E).
11. **Repeat over seeds everywhere.**  Our design passes used seed 0 only, which is too noisy for picks at the 5%
    level.

### D. Make the comparison fair and informative

12. **Strengthen the conventional baselines as well.**
    - More Gauss-Newton iterations.
    - Regularisation chosen by L-curve or by cross-validation on held-out shots.
    - A finer grid.
    Beating a weak baseline is not a result.
13. **A resolution test.**  Use checkerboard and spike tests with this acquisition, to show which features first
    arrivals can recover at all.  This was planned and not done.
14. **More data.**
    - 21 shots, longer offsets, 2-3 VSP wells.
    - Separate "the method can't" from "the data can't".

### E. Keep the methodology (it is what makes any claim credible)

15. **Pre-register every new study** (copy the `PLAN_*.md` format):
    - design data;
    - a budget;
    - a frozen selection rule;
    - one blind run;
    - failures reported.
16. **Use new blind data, never data already used.**
    - The used blind windows are B, C, D-G, M4-M10 and N1-N3.
    - Fresh options:
      - other slices of the same 3D model, at y = 0.6, 3.0 or 4.2 km;
      - other public models: SEG/EAGE overthrust, BP 2004, Marmousi-2.
    - Choose the windows before opening the data.
17. **Compare LLMs.**  Run the same protocol with different models, with several repeats each.  This tests whether
    edit quality depends on the model (see the main README).

### F. Scale up, where weight editing makes economic sense

18. **Go 3D.**  A 3D PINN on a cube from the 3D model takes GPU-hours to retrain.  That is where an edit that avoids
    retraining starts to pay for itself.  A 6 GB card can hold a 3D eikonal PINN with on the order of 100k
    collocation points per batch.
19. **Reuse one frozen edit across many networks:** time-lapse vintages, neighbouring lines, many wells.  Count the
    cost per use.

## Suggested order for the first local study

1. Port to the GPU (see `../LOCAL_RUN.md`).
2. Check that one design run reproduces the CPU numbers within noise.
3. Run A1, A3 and A4 together: consistency phase, RAR and L-BFGS.  Use 8 seeds on F, G, M8 and M10.
   Target: traveltime error within 10% of C3's on design data.
4. Add B6, the data-adaptive prior weight.  Check that it does not give back the velocity gain.
5. Pre-register.  Freeze the choice by the truth-free rule.  Run one blind test on new slices, against strengthened
   baselines (D12).

**Expectation.**  Compute alone will not flip the result.  Without A and B, a GPU run of the current recipe gives
the same split, only with smaller error bars.
