# REJECTED (pass T5: RMSE 4.247 -> 4.277; rows with shale projection > 2 moved down, -3.4 -> -4.4).
# Track T, edit 3 (replaces edits 1-2).  Directions: directions_T2.npz (see T1_shale_ramp.py for how).
#
# Pass T4 analysed by shale projection x (offline, from the saved predictions of passes T1/T3/T4):
#   x in 0.5-1.5 : shifted +2.5..+5.4, now slightly over-predicted (+0.6)        -> ease ramp 1: alpha 1.0 -> 0.8
#   x > 2        : shifted only +1.0..+1.9 (~0.25 us/ft per unit along dt_up; these rows already sit near the
#                  top of the 11A context range), still -3.1..-3.4                 -> add a second, stronger step
# Program, in units of dt_up:
#   ramp 1 (neurons 1159, 1218):  0.8 * 4 * [relu(x - 0.5) - relu(x - 2.0)]           cap 4.8 units
#   step 2 (neurons 1139, 1133):  6.0 * 4 * [relu(x - 1.8) - relu(x - 2.3)]           cap 12 units (~ +3 us/ft)
# All four neurons never fire on the 1B rows in the unedited network (pass T2), so nothing learned is lost.
from pathlib import Path
D = np.load(Path(__file__).with_name("directions_T2.npz"))
sp, mh, u = (torch.tensor(D[k], dtype=torch.float32) for k in ("shale_perp", "mean_dir", "dt_up"))
K = 4.0
UNITS = [(1159, 0.5, 0.8), (1218, 2.0, -0.8), (1139, 1.8, 6.0), (1133, 2.3, -6.0)]   # neuron, threshold, out


def edit(get, set, acts):
    W0 = get("heads.mlp_regression.mlp.0.weight")
    W2 = get("heads.mlp_regression.mlp.2.weight")
    for j, t, a in UNITS:
        W0[j] = K * (sp - t / 19.38 * mh)
        W2[:, j] = a * u
    set("heads.mlp_regression.mlp.0.weight", W0)
    set("heads.mlp_regression.mlp.2.weight", W2)
