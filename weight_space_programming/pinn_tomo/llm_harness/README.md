# LLM weight-editing harness

This is option 2 from our discussion.  An LLM, reached through the Anthropic API, proposes edits, and code enforces
the protocol.  The LLM never sees true models, blind data or the source of `core.py`.  It writes one edit file per
design pass.  The harness:

1. **checks** the code statically: no imports, no file, OS or network access, no truth functions;
2. **applies** it in a **sandbox**, a separate process or a Docker container with no network.  The sandbox is
   staged with copies of the networks, their edit contexts and four helper modules only.  It holds no true
   models, no pick datasets and no blind data;
3. **scores** the edited velocity grid *outside* the sandbox, on the design networks;
4. **feeds the scores back** for the next pass, up to the study's budget.  A failed pass can be repaired up to
   twice, and still counts as one pass;
5. **freezes** the best eligible edit by the pre-registered rule (lowest mean `v_away`), then runs the **blind
   test once**.

## Quick start (run from `pinn_tomo/`)

```bash
ant auth login          # or: export ANTHROPIC_API_KEY=...   (never commit it)
```

```bash
python llm_harness/harness.py design --study llm_harness/studies/horizon_strongpinn.json --passes 1
```

```bash
python llm_harness/harness.py status --study llm_harness/studies/horizon_strongpinn.json
```

Use all 8 design passes before freezing.  When the budget is used up:

```bash
python llm_harness/harness.py freeze --study llm_harness/studies/horizon_strongpinn.json
```

```bash
python llm_harness/harness.py blind --study llm_harness/studies/horizon_strongpinn.json
```

**Pipeline smoke test** (no API call).  It writes to `runs/pipeline_test`; delete that folder afterwards:

```bash
python llm_harness/harness.py design --study llm_harness/studies/pipeline_test.json --offline-edit edits_horizon/H3_tied_and_local.py
```

It should print `mean v_away -0.0241 ... ELIGIBLE`.  These are the logged results of H3 on F and G at seed 0.

## Studies

A study is a JSON file:

| Field | Meaning |
|---|---|
| `name` | the run folder, `runs/<name>/` |
| `goal` | stated to the LLM |
| `design`, `blind` | (geology, seed) pairs |
| `net_suffix`, `recipe` | networks are `{geology}_s{seed}{suffix}`; missing ones are trained with `recipe`, outside the sandbox |
| `budget`, `max_repairs`, `timeout_s` | design passes, repairs per pass, sandbox time limit |
| `rule` | eligibility: `min_mean_improvement`, `max_worst_v_away_increase`, `max_tt_increase_frac` |
| `blind_rule` | the PASS rule for the blind test |
| `example_edit` | an edit shown as a format example (imports stripped) |

- **The study file is frozen at the first design pass.**  The harness refuses to continue if it changes.
- **Write a `PLAN_*.md`** (as for the other studies) before the first pass.

**About `horizon_strongpinn.json`**

- Design networks: F, G and M10 at seeds 0-2.  These are the stronger-PINN networks that already exist in `nets/`.
- Blind networks: **N4-N6**.  These are new, never-opened slices of the 3D elastic Marmousi model, at y = 0.6, 3.0
  and 4.2 km, reserved in `core.py` for this harness.  They are trained the first time `blind` runs; on a GPU that
  takes about 10 minutes each.

## Comparing LLMs

Copy the study file under a new `name` for each model, so every model gets its own budget, freeze and blind test:

```bash
python llm_harness/harness.py design --study llm_harness/studies/horizon_strongpinn_haiku.json --model claude-haiku-5-5
```

Repeat each model 3 or more times, with new names: the same model also varies from run to run.  `usage.jsonl`
records tokens and an estimated cost per call.

**Models and costs**

- The default is `claude-opus-5-6` at effort `high`.
- `claude-opus-5-6` needs 30-day data retention; under zero data retention use `claude-opus-5-5`.
- Rough cost: about $0.3-0.5 per pass with Opus 5.6, and about a cent with Haiku 5.5.
- Server-side refusal fallbacks (`fallbacks: "default"`) are on for the Opus, Sonnet 5.5/5.6 and Fable models.
  Turn them off with `--no-fallbacks`.

## Sandbox modes

- **`--sandbox subprocess` (default):** a separate Python process with `-I`, no API keys in its environment, a time
  limit, and a stage that holds no truth or blind files.  This **is not a security boundary**: the code still runs
  as your user.  The static check and the staging are what keep an honest LLM's code away from the truth.
- **`--sandbox docker` (recommended for real studies):** build the image once with
  `docker build -t pinn-sandbox llm_harness`.  The container has no network, limits on CPU and memory, a read-only
  stage and a non-root user.  This mode was written but **not tested** in the environment where the harness was
  built, because Docker was not available there.  Check it once with the smoke test.

## What is in `runs/<study>/`

| File | Contents |
|---|---|
| `study_registered.json` | the study file as registered |
| `passes.jsonl` | every proposal: name, hypothesis, code, per-network scores, verdict, errors |
| `usage.jsonl` | tokens and estimated cost per LLM call |
| `frozen.json`, `FROZEN_EDIT.py` | the frozen edit |
| `blind.json` | the blind result; it is written once and its existence blocks a rerun |
| `stage_*/`, `out/` | the sandbox stage and its outputs.  They can be large (copies of networks); `runs/` is ignored by git |
