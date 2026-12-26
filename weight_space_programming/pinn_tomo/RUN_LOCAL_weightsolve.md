# Finishing PLAN_weightsolve.md on your machine

The cloud container sleeps between messages and stops long runs, so the last steps of this study run here instead.
The edits are unchanged (W1-W5 were written in the cloud session); only the machine changes.  CPU only.

The design networks and the 4 blind networks trained so far are committed in `nets/`, so pass 5 runs on exactly
the networks of passes 1-4.

From `weight_space_programming/pinn_tomo/` on branch `claude/kind-clarke-e959nx` of MLGeo:

1. Design pass 5 (W5).  About 5 min per network, 26 runs, 4 workers:

```bash
nohup python wspasses.py "W5: W4 with beta chosen by leave-one-training-shot-out from (0, 0.1, 0.3)" edits_wsolve/W5_tied_prior_loso.py > log/wspass5.out 2>&1 &
```

2. Train the 5 missing blind networks (CPU, R5, as the first 4; it skips the existing ones and prints nothing
   about them but their names):

```bash
nohup python train_wsolve_blind.py > log/train_wsolve_blind_local.out 2>&1 &
```

3. Freeze by the registered rule (only after pass 5 has logged):

```bash
python freeze_wsolve.py
```

4. The blind test, once (needs all 9 blind networks):

```bash
nohup python final_wsolve.py > log/final_wsolve.out 2>&1 &
```

Commit and push `log/` after each step.  Paste the outputs of steps 1, 3 and 4 into the cloud session; it writes
the Outcome section.

**Disclosure:** pass 5 and the blind run happen on a different machine from passes 1-4.  CPU results can differ
in the last digits between machines.
