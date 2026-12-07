# NOT KEPT (pass T4: RMSE 4.247, no better than edit 1 at 4.241).
# Track T, edit 2 (replaces edit 1): a hand-designed hot-shale correction inside TabPFN's regression head.
#
# Where: heads.mlp_regression = residual block  h + W2 GELU(W0 norm(h)),  2048 neurons, right before the
# 5000-bin output projection.  On the 1B rows most neurons never fire (pass T2), so two of them
# (1159, 1218: max |activation| = 0) are taken over; nothing the network learned is overwritten there.
#
# Directions (directions_T2.npz, from the pass-T2 activation read; statistics only, no fitting):
#   mean_dir   = mean normalised head input over all 1B rows and estimators (projection ~19.4 +- 2.2)
#   shale_perp = mean(head input | GR > 126) - mean(| GR <= 126), averaged over the two estimator groups,
#                with the mean_dir component removed.  Rows in the top 10 % of this projection are
#                under-predicted by ~5 us/ft, the bottom half by +0.5 (pass T1).
#   dt_up      = d E[DT_z] / d h  read off the output projection:  W_out^T (p * (c - E)),  p = observed bin
#                probabilities of the hot-shale rows, c = bin centres; averaged over the 8 estimators.
#                Gain ~0.14 z (group of estimators 0-3) / ~0.085 z (4-7) per unit; 1 z ~ 15 us/ft.
#
# Program: capped ramp  c(x) = 4 * [relu(x - 0.3) - relu(x - 1.8)]  in units of dt_up, x = shale projection.
#   Threshold t via the near-constant mean_dir projection:  w = 4 * (shale_perp - t/19.38 * mean_dir).
#   k = 4 keeps GELU's negative tail negligible for ordinary rows.  Cap: 4 * 1.5 * alpha units along dt_up;
#   with ~1.75 us/ft per unit (ensemble average)  alpha = (5 / 1.75) / 6 = 0.476  ->  cap ~ +5 us/ft.
from pathlib import Path
D = np.load(Path(__file__).with_name("directions_T2.npz"))
sp, mh, u = (torch.tensor(D[k], dtype=torch.float32) for k in ("shale_perp", "mean_dir", "dt_up"))
J1, J2, K, ALPHA = 1159, 1218, 4.0, 1.0


def edit(get, set, acts):
    W0 = get("heads.mlp_regression.mlp.0.weight")      # (2048, 1024)
    W2 = get("heads.mlp_regression.mlp.2.weight")      # (1024, 2048)
    W0[J1] = K * (sp - 0.5 / 19.38 * mh)
    W0[J2] = K * (sp - 2.0 / 19.38 * mh)
    W2[:, J1] = ALPHA * u
    W2[:, J2] = -ALPHA * u
    set("heads.mlp_regression.mlp.0.weight", W0)
    set("heads.mlp_regression.mlp.2.weight", W2)
# Edit 2 vs edit 1: pass T3 (edit 1, alpha 0.476, ramp 0.3-1.8) moved the GR > 126 residual only from -4.7 to
# -3.2 (a third of the intended +5: the softmax over 5000 bins saturates, the linear gain over-estimates),
# and spilled +0.4 onto GR 58-126 rows.  Here: alpha 0.476 -> 1.0, ramp 0.3-1.8 -> 0.5-2.0.
