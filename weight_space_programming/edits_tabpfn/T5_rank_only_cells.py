"""T5: encode every cell by its rank in the context, not by its raw value (shared weights, all columns alike).

Diagnosis (CV7 pass 6, unedited TabPFN on the 3 design folds):
  * F-10 is the fold TabPFN fails (RMSE 8.46, bias +4.6).  Its caliper is outside the context's range in 88% of
    rows and its PEF in 30% (F-1 and F-11 folds: ~0%).  Caliper and PEF depend on bit size and mud, not rock.
  * TabPFN sees each cell three ways (x_embed): (1) Fourier features sin/cos(f * z) of the context-standardised
    value z, (2) z itself through the first 3 columns of metadata_linear, (3) sin/cos features of the cell's ECDF
    rank against the context rows, plus NaN flags.  A caliper 6-7 standard deviations below anything in the context
    gives (1) an arbitrary, aliased pattern and (2) a value far outside what the network was trained on; only the
    rank (3) is bounded: it saturates at 0, i.e. "like the lowest context value".
Edit: switch off paths (1) and (2), keep (3) and the NaN flags.  An out-of-range cell is then read as the
context's extreme, which is what clipping each input to the context range would do, for every column alike.
(Zeroing a pathway is an ablation, the same kind of edit as B1's W1[5, :] = 0; nothing is rescaled.)
Pre-stated: kept only if RMSE drops in all three design folds vs CV7 pass 1 (4.485 / 4.305 / 8.464).
"""


def edit(get, set, acts):
    w0 = get("x_embed.fourier.in_linear.weight")
    w0[:] = 0
    set("x_embed.fourier.in_linear.weight", w0)
    w = get("x_embed.metadata_linear.weight")  # columns: 3 values z, 3 NaN flags, 3 x 8 ECDF sin/cos
    w[:, 0:3] = 0
    set("x_embed.metadata_linear.weight", w)
