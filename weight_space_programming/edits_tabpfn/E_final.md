# Chosen TabPFN edit (track E, pass 9), fixed before the F-5 blind test

Two weight edits, applied in this order:
1. `E3_linear_z_off.py`: in the cell embedder, zero the 3 columns of `x_embed.metadata_linear` that carry each
   cell's raw standardised value (the only unbounded path).  Cells keep their Fourier and rank features.
2. `E_neff_k10_L1224.py`: in ICL layers 12-23, shift the first bias of the attention-sharpness MLP so it reads
   log(n/10) instead of log(n): the late layers attend as if the context had one tenth as many rows, because
   neighbouring well-log samples are not independent (context correlation length 50-85 rows).

Design-family CV (cleaned data, same rows and inputs for edited and unedited), RMSE us/ft:

| | F-1 | F-11 | F-10 |
|---|---|---|---|
| unedited, seed 0 | 4.495 | 4.339 | 4.466 |
| edited, seed 0 | 4.267 | 4.126 | 3.816 |
| unedited, seed 1 | 4.486 | 4.387 | 4.521 |
| edited, seed 1 | 4.292 | 4.128 | 3.850 |

Chosen from 10 edit configurations tried on these folds (E passes 1-2 and 4-10; log/passes.jsonl), so the CV
numbers are optimistic.  The blind test decides.
