# Project rules for Claude Code

This project tests whether an LLM can improve trained networks by editing them (weight-space programming).  Every
claim depends on following the protocol below.  These rules override convenience.

## Protocol (never break these)

1. **Pre-register before any new study.**  Write `PLAN_<study>.md` with:
   - the hypothesis;
   - the design data and the blind data;
   - the design budget;
   - a frozen selection rule;
   - the pass/fail criteria.

   Commit it before writing new code or running anything.
2. **Never open blind data before its blind run.**
   - Do not plot, print, score or inspect blind models, windows or networks.
   - Reserved, never-opened windows: **N4, N5, N6** in `pinn_tomo/core.py` (for `llm_harness`).
   - Choose new blind windows before looking at them, and record them in the plan.
3. **Respect the design budget.**  Count every logged pass, including failed ones.  Do not delete log lines or run
   folders to get passes back.
4. **Blind tests run once.**  `final_*.py` and `harness.py blind` refuse to rerun.  Do not work around that: no
   deleting logs, no renaming files, no new script that re-runs an old blind test.
5. **Freeze by the registered rule.**  Use the rule from the design data only.  Never choose using blind results.
6. **Report every outcome,** including FAIL, in the plan's Outcome section and in the READMEs.  Disclose every
   deviation from the plan.
7. **Select using design data, or truth-free metrics,** never blind data.  `tt_train_fmm` and training-pick misfit
   are truth-free; `v_away` uses the truth.

## Layout

- DT-log study (MLP and TabPFN on Volve wells): the top level (`README.md`, `NOTEBOOK.md`, `edits*/`, `log/`).
- PINN tomography: `pinn_tomo/`.
  - Read `pinn_tomo/README.md` first, then the `PLAN_*.md` of the study you are touching.
  - Core code: `core.py` (geologies, picks, PINN, `train`, `apply_edits`), `vtools.py`, `wtools.py` (metrics),
    `htools.py` (horizons, `GridBlend`), `gtomo.py` (conventional methods).
  - Edits: `edits*/`.  Frozen edits must not be modified: copy them under a new name instead.
  - The API harness: `pinn_tomo/llm_harness/` (see its README).
- How to improve the results: `pinn_tomo/SUGGESTIONS_moonshot.md`, which includes the corrected capacity check.

## Running things

- Environment: `uv venv .venv`, install the CUDA build of torch, then `uv pip install -r requirements.txt`.
- Run PINN scripts from `pinn_tomo/`.
- Long runs go in the background, with logs in `pinn_tomo/log/`.  Use one thread per worker in multiprocessing
  pools: `core` sets 4 threads at import, so set `torch.set_num_threads(1)` after importing it.
- GPU: see `LOCAL_RUN.md`.  Keep TF32 off for eikonal training.  Check one design result against the logs after
  any port.
- Secrets: never write API keys or tokens into files.  TabPFN reads `HF_TOKEN` and `TABPFN_TOKEN` from the
  environment.

## Style

- Plots: geophysics conventions (depth down, km and km/s), and true / initial / inverted / residual panels where
  that helps.
- Commit after each meaningful step, with a message that says what changed and why.
