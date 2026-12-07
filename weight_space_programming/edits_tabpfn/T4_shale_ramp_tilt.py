# REJECTED (pass T6: RMSE 4.303; shaliest rows barely moved, mid rows less corrected than edit 1).
# Track T, edit 4 (replaces edits 1-3).  Same capped ramp as edit 2, but written along a different output
# direction.
# Why: weights-only check after pass T5.  dt_up (edits 1-3) raises the logits of bins near z = 1.9 most
# (pattern peaks there, corr with z only 0.53), so pushing hard collapses rows onto ~106 us/ft and drags the
# shaliest rows (already higher) down - which is what edit 3 did.
# dt_tilt = W_out^T (z - mean z) over bins with |z| < 4, normalised (no solver: a projection of the bin
# centres through the output weights).  Its logit pattern rises with z (corr 0.96) and peaks at z = 2.8
# (~120 us/ft, where 1B's hot shale reads), i.e. an exponential tilt of the predicted distribution upward.
# Program:  1.0 * 4 * [relu(x - 0.5) - relu(x - 2.5)]  along dt_tilt  (neurons 1159, 1218; x = shale projection)
from pathlib import Path
D = np.load(Path(__file__).with_name("directions_T2.npz"))
sp, mh, v = (torch.tensor(D[k], dtype=torch.float32) for k in ("shale_perp", "mean_dir", "dt_tilt"))
K = 4.0
UNITS = [(1159, 0.5, 1.0), (1218, 2.5, -1.0)]


def edit(get, set, acts):
    W0 = get("heads.mlp_regression.mlp.0.weight")
    W2 = get("heads.mlp_regression.mlp.2.weight")
    for j, t, a in UNITS:
        W0[j] = K * (sp - t / 19.38 * mh)
        W2[:, j] = a * v
    set("heads.mlp_regression.mlp.0.weight", W0)
    set("heads.mlp_regression.mlp.2.weight", W2)
