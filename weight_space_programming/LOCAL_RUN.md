# Running this work locally

Everything here was run on CPU in a cloud container: Python 3.13, torch 2.15.  This note says how to set it up on
your own machine and what to change for a GPU.

## Two ways to run the LLM-editing experiments

1. **Claude Code in VS Code.**  Open this folder.  `CLAUDE.md` gives the agent the protocol rules.  Use it for
   exploration and design work.
2. **API harness** (`pinn_tomo/llm_harness/`).  Code enforces the protocol: a sandbox, a budget, a freeze rule and
   a blind test run once.  Use it for publishable runs and for comparing LLMs.  See its README.

## Setup

```bash
uv venv .venv && source .venv/bin/activate
uv pip install torch --index-url <CUDA wheel index from the pytorch.org selector>   # Blackwell: CUDA 12.8 or later
uv pip install -r requirements.txt   # (pyproject.toml lists the same; see the note below)
```

`pyproject.toml` lists the same dependencies for `uv sync` users.  Install torch's CUDA build afterwards, so the
CUDA build is the one that stays installed.

TabPFN, used only in the DT-log study, needs your own tokens in the environment: `HF_TOKEN`, plus `TABPFN_TOKEN`
if your TabPFN version asks for it.  The PINN studies do not need them.

## What is where

| Path | Contents |
|---|---|
| `README.md`, `NOTEBOOK.md` | the DT-log study (MLP and TabPFN weight edits on Volve wells) |
| `data/`, `networks/`, `edits/`, `edits_tabpfn/`, `log/`, `figures/` | its data, trained networks, LLM-written edits, logs, plots |
| `pinn_tomo/README.md` | all PINN tomography studies, with figures |
| `pinn_tomo/PLAN_*.md` | the pre-registered protocols and their outcomes |
| `pinn_tomo/SUGGESTIONS_moonshot.md` | how to improve the moonshot result |
| `pinn_tomo/core.py` | geologies, picks, the PINN and its training |
| `pinn_tomo/vtools.py`, `wtools.py` | velocity grids, metrics |
| `pinn_tomo/htools.py` | horizons, the log carried along horizons, the edit wrapper |
| `pinn_tomo/gtomo.py` | conventional methods C1-C4 |
| `pinn_tomo/edits*/` | the LLM-written edits (H3 is the frozen horizon edit) |
| `pinn_tomo/*passes.py` | design-phase runners |
| `pinn_tomo/final_*.py` | the blind runs |
| `pinn_tomo/make_*figure*.py` | the figure scripts |
| `pinn_tomo/nets/` | trained PINNs (`C.load(name)`) |
| `pinn_tomo/log/` | every logged pass, the blind results, and the pick datasets |

**Velocity models**

| Path | Source | Rebuild with |
|---|---|---|
| `pinn_tomo/data_marmousi/` | 2D Marmousi | `build_marmousi.py` |
| `pinn_tomo/data_em3d/` | 3D elastic Marmousi P velocity, from the public Devito data repository (`marmousi3D/elastmarm-TrueVp.raw.gz`) | `build_em3d.py` |

## Reproducing results

- Run scripts from inside `pinn_tomo/`, e.g. `python make_models_figure.py`.
- The `final_*.py` blind scripts refuse to run if their log already exists.  That is deliberate: each blind test is
  run once.  For a new blind test:
  - write a new plan;
  - choose new windows;
  - write a new `final_*.py`;
  - never re-run an old one to get a better number.
- Design runners have a budget, `BUDGET` in each `*passes.py`.  A new study gets a new runner and a new log file.

## Porting to a GPU

The code is CPU-only as written.  The changes are mechanical.

1. **Choose a device in `core.py`:**
   - `DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
   - Create networks with `.to(DEV)`.
   - Create tensors in `train` (picks, collocation points, prior points) with `device=DEV`.
2. **Move tensors back before NumPy.**  Change `t.detach().numpy()` to `t.detach().cpu().numpy()` in `core.py`,
   `vtools.py` and `htools.py`.
3. **Edit files.**  The edit files in `edits*/` call `.numpy()` on weights.  Either move the network to the CPU
   before `apply_edits`, or make the same `.cpu()` change.  Changing a frozen edit's arithmetic changes the study, so
   keep the change mechanical.
4. **Precision.**  Set `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False`.
   The eikonal loss uses second-order gradients, and TF32 rounding is visible in the traveltimes.
5. **Things that stay on the CPU:** fast marching (`skfmm`), the metrics and the conventional tomography.  They are
   not the bottleneck.
6. **Threads.**  Remove `torch.set_num_threads(4)` in `core.py`, or keep it for the CPU-side work.
7. **Check before trusting anything.**  Re-run one design configuration on F at seed 0 and compare with
   `log/mpasses.jsonl`.  Small differences are expected, because GPU random numbers and arithmetic order differ.
   Differences of more than a few percent mean a bug in the port.

**What speeds up.**  A single 2D run gains little: the networks are tiny.  The gains are in:

- many seeds or configurations at once, with batched tensors or `torch.func.vmap`;
- 10-100 times more collocation points;
- L-BFGS;
- 3D problems.
